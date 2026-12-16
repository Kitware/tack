# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree rendered over ranks (plan ``octrees.md``, D12): each rank renders the boxes
whose leaves are all its own, the boxes tile the domain, and the fragments composite to
what one process draws. Ranks are simulated by threads (tack-dataset's octree tests'
``_run``, its local forests' ``parts`` and ``local``), and run under ``mpiexec``
(``_octree_ranks_mpi.py``)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "tack-dataset", "tests"))

from test_octree_ghosts import _run
from test_octree_local import local, parts
from test_octree_volume import (
    SIZE,
    VIEW,
    _constant,
    _flat_table,
    _ramp_table,
    _rays,
    octree,
)

import tack.dataset as td
import tack.rendering as tr
from tack.dataset.ghosts import Ghosts
from tack.rendering._octree import _fragments

pytestmark = pytest.mark.quick

CUTS = ["along the curve", "by trees"]


def _over_ranks(whole, cut, body, size=3, grow=True):
    """``body(part)`` on each rank's part (grown by its ghost ring); results by rank."""
    def run(world):
        part = local(whole, parts(whole, cut, size)[world.rank], world)
        return body(td.ghost_cells(part) if grow else part)
    return _run(size, run)


@pytest.mark.parametrize("cut", [*CUTS, "every third leaf"])
def test_the_ranks_boxes_tile_the_domain(cut):
    """Every rank's boxes, together: no two overlap, each of the whole's leaves is in
    exactly one, and in one of the rank owning it."""
    whole = octree()
    owners = parts(whole, cut, 3)
    boxes = _over_ranks(whole, cut, lambda part: [box for box, _ in _fragments(part)])
    assert all(boxes)
    every = np.array([b for mine in boxes for b in mine])
    lo, hi = every[:, ::2], every[:, 1::2]
    for a in range(len(every)):
        overlap = np.clip(np.minimum(hi[a], hi) - np.maximum(lo[a], lo), 0, None).prod(axis=1)
        overlap[a] = 0
        assert overlap.max() == 0
    assert np.isclose(((hi - lo).prod(axis=1)).sum(), 1.0)           # [0, 1]^3, no holes
    centres = whole.centers() + np.asarray(whole.origin)
    for rank, part in enumerate(owners):
        mine = np.array(boxes[rank])
        inside = ((centres[part][:, None, :] > mine[None, :, ::2]) &
                  (centres[part][:, None, :] < mine[None, :, 1::2])).all(axis=2)
        assert (inside.sum(axis=1) == 1).all()


@pytest.mark.parametrize("mode", ["corners", "tents", "leaf"])
@pytest.mark.parametrize("cut", CUTS)
def test_a_constant_field_over_ranks_gives_the_opacity_of_its_length(cut, mode, backend):
    """Composited, the ranks' fragments of a constant field give each pixel the opacity
    of the length its ray runs in the volume, as one process does."""
    whole = octree(_constant)
    unit = 1.0

    def body(part):
        renderer = tr.OctreeRenderer(part, "f", mode)
        return renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit), \
            renderer.cell, renderer.timings["fragments"]

    out = _over_ranks(whole, cut, body)
    picture, cell, _ = out[0]
    assert all(o[0] is None for o in out[1:])
    assert sum(o[2] for o in out) > 3                       # some rank renders several
    t0, t1 = _rays(VIEW, SIZE, (0, 1, 0, 1, 0, 1))
    length = np.maximum(t1 - t0, 0).reshape(SIZE[1], SIZE[0])
    expected = 1 - (1 - 0.05) ** (length / (unit * cell))
    assert expected.max() > 0.5
    np.testing.assert_allclose(picture[..., 3], expected, atol=5e-4)


@pytest.mark.parametrize("mode", ["corners", "tents", "leaf"])
@pytest.mark.parametrize("cut", CUTS)
def test_the_ranks_picture_is_one_processs(cut, mode, backend):
    """A field with features, through a table hiding half its range: the ranks'
    composited picture is one process's, up to where the steps fall (a fragment
    starts its own), at a fine step."""
    whole = octree()
    table = _ramp_table()
    one = tr.OctreeRenderer(whole, "f", mode)
    lo, hi = one.range
    step = 0.05 if mode == "leaf" else 0.1          # leaf values jump: steps matter more
    expected = one.render(VIEW, SIZE, table, lo, hi, sample_distance=step)

    def body(part):
        renderer = tr.OctreeRenderer(part, "f", mode)
        assert renderer.range == (lo, hi) and renderer.cell == one.cell
        return renderer.render(VIEW, SIZE, table, sample_distance=step)

    picture = _over_ranks(whole, cut, body)[0]
    assert expected[..., 3].max() > 0.05
    assert np.abs(picture - expected).max() < 0.02
    assert np.abs(picture - expected).mean() < 5e-4


@pytest.mark.parametrize("cut", CUTS)
def test_nearer_fragments_cover_farther_ones(cut, backend):
    """A field rising along x, coloured blue to red, nearly opaque within a few cells:
    each pixel shows the nearest fragment's colour, as one process does; composited
    in any other order the farther ones would show through."""
    whole = octree(lambda c: c[:, 0])
    x = np.linspace(0, 1, 64)
    table = np.stack([x, 0.2 + 0 * x, 1 - x, 0.4 + 0 * x], axis=1).astype(np.float32)
    view = tr.perspective((2.6, 0.55, 0.45), (0.5, 0.5, 0.5), (0, 1, 0), 30, 4 / 3, 0.2, 10.0)
    expected = tr.OctreeRenderer(whole, "f").render(view, SIZE, table, 0.0, 1.0)

    def body(part):
        return tr.OctreeRenderer(part, "f").render(view, SIZE, table, 0.0, 1.0)

    picture = _over_ranks(whole, cut, body)[0]
    assert expected[..., 3].max() > 0.9 and expected[..., 0].max() > 0.5
    assert np.abs(picture - expected).max() < 0.02


def test_one_opacity_unit_across_ranks():
    """The finest leaf of any rank sets the opacity's unit: a rank holding only coarse
    leaves does not draw its trees lighter."""
    # Refined toward a corner of tree 0, away from the faces it shares: the other
    # trees' ranks, ring included, hold only coarse leaves.
    whole = octree(_constant, levels=3, balanced=False, chain=True, toward=0.1)
    one = tr.OctreeRenderer(whole, "f", "leaf")
    table = _flat_table(0.05)
    expected = one.render(VIEW, SIZE, table, 0.0, 1.0)

    def body(part):
        renderer = tr.OctreeRenderer(part, "f", "leaf")
        return renderer.cell, part.finest, renderer.render(VIEW, SIZE, table, 0.0, 1.0)

    out = _over_ranks(whole, "by trees", body)
    assert min(o[1] for o in out) < whole.finest              # a rank of coarse leaves
    assert all(o[0] == one.cell for o in out)
    np.testing.assert_allclose(out[0][2], expected, atol=5e-4)


def test_regions_and_frames_over_ranks():
    """Over ranks a region clips every fragment, and ``render_over`` blends the
    composited picture over a frame on rank 0."""
    whole = octree(_constant)
    one = tr.OctreeRenderer(whole, "f")
    table = _flat_table(0.05)
    region = (0, 1, 0, 1, 0.5, 1)
    frame = np.full((SIZE[1], SIZE[0], 4), 128, np.uint8)

    def body(part):
        renderer = tr.OctreeRenderer(part, "f")
        return (renderer.render(VIEW, SIZE, table, 0.0, 1.0, region=region),
                renderer.render_over(frame, VIEW, SIZE, table, 0.0, 1.0))

    clipped, over = _over_ranks(whole, "along the curve", body)[0]
    np.testing.assert_allclose(clipped, one.render(VIEW, SIZE, table, 0.0, 1.0, region=region),
                               atol=5e-4)
    np.testing.assert_allclose(over.astype(int),
                               tr.blend(frame, one.render(VIEW, SIZE, table, 0.0, 1.0))
                               .astype(int), atol=1)


def test_what_rendering_over_ranks_refuses():
    """Samples near a part's edge read the leaves across it: without the ring every
    reconstruction is refused, on every rank. A rank's bad depth buffer is every
    rank's error, before any composites."""
    whole = octree()

    def refused(part):
        for mode in ("corners", "tents", "leaf"):
            with pytest.raises(ValueError, match="ghost_cells"):
                tr.OctreeRenderer(part, "f", mode)
        return True

    assert all(_over_ranks(whole, "along the curve", refused, grow=False))

    def bad_depth(part):
        renderer = tr.OctreeRenderer(part, "f")
        depth = np.zeros((3, 3)) if part.world.rank == 1 else None
        with pytest.raises(ValueError):
            renderer.render(VIEW, SIZE, _ramp_table(), depth=depth)
        return True

    assert all(_over_ranks(whole, "along the curve", bad_depth))


def test_hidden_leaves_over_ranks_show_nothing():
    """A hidden half draws nothing over ranks either."""
    whole = octree(_constant, hide=lambda c: c[:, 0] > 0.5)
    marks = whole.marks.numpy()
    assert ((marks & Ghosts.HIDDENCELL) != 0).any()

    def body(part):
        return tr.OctreeRenderer(part, "f").render(VIEW, SIZE, _flat_table(0.2), 0.0, 1.0,
                                                   region=(0.5, 1, 0, 1, 0, 1))

    assert not _over_ranks(whole, "along the curve", body)[0].any()


def test_octree_rendering_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_octree_ranks_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr
