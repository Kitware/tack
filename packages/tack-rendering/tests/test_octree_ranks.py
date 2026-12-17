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
from tack.rendering._octree import _fragments, _places, _visibility_tree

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


def test_a_rank_of_whole_roots_renders_a_box_of_them():
    """Fragments follow the partition: ranks holding slabs of whole roots, which a
    bisection of the root grid would cut into many nodes, render one box each."""
    whole = octree(levels=2)
    leaf = np.flatnonzero(whole.is_leaf)
    z = whole._tree[leaf] // 4                          # the roots' plane, 2 x 2 x 2

    def run(world):
        part = td.ghost_cells(local(whole, leaf[z == world.rank], world))
        return _fragments(part)

    out = _run(2, run)
    assert [len(mine) for mine in out] == [1, 1]
    assert [box for box, _ in out[0]] == [(0.0, 1.0, 0.0, 1.0, 0.0, 0.5)]


def _pinwheel():
    """Five boxes no axis plane separates (four around a centre, extruded along z),
    dealt to two ranks, and a third's box beside them."""
    return [[(0, 2, 0, 1, 0, 2), (1, 2, 1, 2, 0, 2), (0, 1, 1, 3, 0, 2)],
            [(2, 3, 0, 2, 0, 2), (1, 3, 2, 3, 0, 2)],
            [(3, 5, 0, 3, 0, 2)]]


def _disjoint(rng, count):
    """``count`` disjoint random boxes on a 12^3 lattice, dealt to three ranks."""
    taken = np.zeros((12, 12, 12), bool)
    every = [[], [], []]
    while sum(map(len, every)) < count:
        lo = rng.integers(0, 11, 3)
        hi = np.minimum(lo + rng.integers(1, 5, 3), 12)
        if not taken[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].any():
            taken[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
            every[int(rng.integers(0, 3))].append(
                tuple(int(v) for a in range(3) for v in (lo[a], hi[a])))
    return every


@pytest.mark.parametrize("seed", [None, 0, 1, 2])
def test_the_visibility_tree_orders_any_boxes(seed):
    """The tree over every rank's boxes cuts a box only where no plane separates it
    (a pinwheel), its leaves tile each rank's boxes, and every view orders them
    front to back: where the eye is on one box's side of every plane between two,
    that one comes first."""
    rng = np.random.default_rng(seed)
    every = _pinwheel() if seed is None else _disjoint(rng, 40)
    tree = _visibility_tree(every)
    count = sum(map(len, every))
    if seed is None:
        assert count < len(tree) <= count + 2             # the pinwheel cut once or twice
    for rank, mine in enumerate(every):
        leaves = np.array([box for r, box, _ in tree if r == rank])
        volume = (leaves[:, 1::2] - leaves[:, ::2]).prod(axis=1).sum()
        mine = np.array(mine)
        assert volume == (mine[:, 1::2] - mine[:, ::2]).prod(axis=1).sum()
        assert all(((mine[:, ::2] <= b[::2]) & (b[1::2] <= mine[:, 1::2])).all(1).any()
                   for b in leaves)
    boxes = np.array([box for _, box, _ in tree], float)
    paths = [[] for _ in every]
    keys = []
    for rank, _, path in tree:
        keys.append((rank, len(paths[rank])))
        paths[rank].append(path)
    for _ in range(20):
        eye = rng.uniform(-5, 17, 3)
        up = (0, 0, 1) if np.linalg.norm(np.cross(eye - 6, (0, 0, 1))) > 1 else (0, 1, 0)
        view = tr.perspective(eye, (6, 6, 6), up, 40, 1.0, 0.1, 100.0)
        places = _places(paths, view)
        place = np.array([places[key] for key in keys])
        for a in range(len(boxes)):
            for b in range(len(boxes)):
                below = boxes[a, 1::2] <= boxes[b, ::2]       # a below b along an axis
                above = boxes[a, ::2] >= boxes[b, 1::2]
                a_side = np.where(below, eye < boxes[a, 1::2], eye > boxes[a, ::2])
                if (below | above).any() and a_side[below | above].all():
                    assert place[a] < place[b]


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


# -- moving frames (plan #711) -------------------------------------------------------


def _proxy_centres(renderer):
    dims, origin, side = renderer._proxy_lattice()
    axes = [origin[a] + (np.arange(dims[a]) + 0.5) * side for a in range(3)]
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    return np.stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)], axis=1)


def test_an_octrees_proxy_is_its_field_probed_at_its_centres():
    """The proxy holds the leaf values ``probe`` gives at its cells' centres, and the
    renderer's unit of opacity and range."""
    whole = octree()
    renderer = tr.OctreeRenderer(whole, "f")
    renderer.proxy_cells = 4096
    proxy = renderer.proxy
    (_, box), = list(proxy._source[0])
    held = box.fields["proxy"].values.numpy()
    assert 0 < len(held) <= 4096
    probed = td.probe(whole, _proxy_centres(renderer), fields=["f"])
    valid = probed.fields["valid"].values.numpy() != 0
    assert valid.all()
    np.testing.assert_array_equal(held, probed.fields["f"].values.numpy())
    assert proxy.cell == renderer.cell and proxy.range == renderer.range


def test_an_octrees_moving_frame_is_close_to_the_still_one():
    """The proxy holds each leaf's value (``probe``'s), so its picture is close to the
    leaf reconstruction's; corners and tents are smoother than that within a leaf,
    which on this octree of eight cells along a side shows."""
    whole = octree()
    renderer = tr.OctreeRenderer(whole, "f", "leaf")
    lo, hi = renderer.range
    still = renderer.render(VIEW, SIZE, _ramp_table(), lo, hi)
    moving = renderer.render(VIEW, SIZE, _ramp_table(), lo, hi, moving=True)
    assert renderer.timings["moving"]
    d = np.abs(moving - still)
    assert still[..., 3].max() > 0.05
    assert d.mean() < 1e-3 and d.max() < 0.1, (d.mean(), d.max())
    assert abs(moving[..., 3].mean() - still[..., 3].mean()) < 0.15 * still[..., 3].mean()
    frame = np.full((SIZE[1], SIZE[0], 4), 30, np.uint8)
    over = renderer.render_over(frame, VIEW, SIZE, _ramp_table(), lo, hi, moving=True)
    np.testing.assert_array_equal(over, tr.blend(frame, moving))


@pytest.mark.parametrize("cut", CUTS)
def test_a_moving_frame_over_ranks_is_one_processs(cut):
    """Over ranks the proxy is rank 0's, probed over every rank's leaves at once: its
    picture is one process's bit for bit, and the other ranks get ``None``."""
    whole = octree()
    one = tr.OctreeRenderer(whole, "f")
    lo, hi = one.range
    expected = one.render(VIEW, SIZE, _ramp_table(), lo, hi, moving=True)

    def body(part):
        renderer = tr.OctreeRenderer(part, "f")
        picture = renderer.render(VIEW, SIZE, _ramp_table(), lo, hi, moving=True)
        return picture, renderer.proxy

    out = _over_ranks(whole, cut, body)
    np.testing.assert_array_equal(out[0][0], expected)
    assert all(picture is None and proxy is None for picture, proxy in out[1:])
