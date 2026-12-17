# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The ordered compositor: radix-kr over sparse, interlaced pictures, against the
serial composite, in one process (every piece a participant) and over MPI ranks."""

import os

import _compositing_cases as cases
import numpy as np
import pytest

import tack
from tack import communication as tc
from tack.rendering._compositor import (
    _factors,
    _schedule,
    _smooth,
    composite_ordered,
    composite_reentrant,
)

pytestmark = pytest.mark.quick

W, H = 97, 61


@pytest.fixture
def cpu():
    tack.set_default_device("cpu")
    return tack.device("cpu")


def test_the_schedule_folds_what_small_groups_cannot_take():
    assert [_smooth(n) for n in (1, 7, 11, 13, 16, 17, 22)] == [1, 7, 10, 12, 16, 16, 21]
    assert _factors(16) == [8, 2] and _factors(12) == [6, 2] and _factors(7) == [7]
    folds, members, groups = _schedule(13)
    assert folds == 1 and members[:3] == [0, 2, 3] and groups == [6, 2]


@pytest.mark.parametrize("count", [1, 2, 3, 5, 7, 8, 9, 12, 13, 17])
@pytest.mark.parametrize("interlace", [True, False])
def test_blend_matches_the_serial_composite(cpu, count, interlace):
    every = cases.pieces(count, W, H, seed=count)
    stats = {}
    got = composite_ordered(tc.World(), [p[:3] for p in every], (W, H), cpu,
                            interlace=interlace, tile=16, merge=False, stats=stats)
    assert np.abs(got - cases.blended(every)).max() < 1e-6
    assert stats["rounds"] == len(_schedule(count)[2]) + (_schedule(count)[0] > 0)


@pytest.mark.parametrize("count", [1, 3, 9, 13])
def test_zbuffer_takes_the_nearest(cpu, count):
    every = cases.pieces(count, W, H, seed=count)
    colour, depth = composite_ordered(tc.World(), every, (W, H), cpu, mode="zbuffer",
                                      merge=False, tile=16)
    expected, z = cases.nearest(every)
    assert np.abs(colour - expected).max() < 1e-6 and np.abs(depth - z).max() < 1e-6


def test_sparse_and_dense_pictures_composite_alike(cpu):
    """A piece given the whole view as its rect, on the device, against its own rect:
    empty tiles are dropped either way."""
    every = cases.pieces(6, W, H, seed=4)
    whole = [(p, tack.array(pic.reshape(-1, 4), tack.vec4(tack.f32)), None)
             for p, pic, _, _ in every]
    a = composite_ordered(tc.World(), whole, (W, H), cpu, merge=False)
    b = composite_ordered(tc.World(), [p[:3] for p in every], (W, H), cpu, merge=False)
    np.testing.assert_array_equal(a, b)


def test_no_pieces_and_bad_arguments(cpu):
    assert not composite_ordered(tc.World(), [], (W, H), cpu).any()
    piece = cases.pieces(1, W, H)[0]
    with pytest.raises(ValueError, match="share a place"):
        composite_ordered(tc.World(), [piece[:3], piece[:3]], (W, H), cpu, merge=False)
    with pytest.raises(ValueError, match="mode"):
        composite_ordered(tc.World(), [], (W, H), cpu, mode="max")
    with pytest.raises(ValueError, match="to is a rank"):
        composite_ordered(tc.World(), [], (W, H), cpu, to=1)


def test_over_mpi_ranks(mpiexec):
    """On 2 and 3 ranks, pieces dealt round-robin (several participants a rank, the
    last rank none), merged runs, blend to rank 0 and z-buffer to every rank
    (``_compositor_mpi.py``)."""
    script = os.path.join(os.path.dirname(__file__), "_compositor_mpi.py")
    for ranks in (2, 3):
        done = mpiexec(ranks, script)
        assert done.returncode == 0 and "ok" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("count", [1, 2, 3, 5, 9, 13])
@pytest.mark.parametrize("interlace", [True, False])
def test_reentrant_merges_every_pieces_fragments_by_depth(cpu, count, interlace):
    """Each piece's fragments interleave with the others' along a ray: merged by
    depth over radix-kr, the serial front-to-back blend of them all."""
    w, h = 37, 23
    every = cases.fragment_pieces(count, w, h, seed=count)
    pieces = [(cases.recorded(lists, w, h), None) for lists in every]
    stats = {}
    got = composite_reentrant(tc.World(), pieces, (w, h), cpu, interlace=interlace, tile=16,
                              stats=stats)
    np.testing.assert_allclose(got, cases.merged(every, w, h), atol=1e-6)
    assert stats["fragments"] == sum(len(f) for lists in every for f in lists)


def test_reentrant_keeps_every_fragment_of_a_ray(cpu):
    """A ray's fragments are a chain of a pool's slots, as many as it made (no cap of
    eight a ray): dozens a pixel, over two pieces, merge to the serial blend."""
    w, h = 9, 7
    rng = np.random.default_rng(3)
    every = [[[] for _ in range(w * h)] for _ in range(2)]
    for p in range(w * h):
        edges = np.sort(rng.uniform(0, 10, 2 * 40))
        for s in range(40):
            alpha = float(rng.uniform(0.01, 0.08))
            every[s % 2][p].append((edges[2 * s], edges[2 * s + 1],
                                    (*(rng.uniform(0, 1, 3) * alpha), alpha)))
    pieces = [(cases.recorded(lists, w, h), None) for lists in every]
    stats = {}
    got = composite_reentrant(tc.World(), pieces, (w, h), cpu, tile=16, stats=stats)
    np.testing.assert_allclose(got, cases.merged(every, w, h), atol=1e-6)
    assert stats["fragments"] == 2 * 20 * w * h


def test_reentrant_with_no_fragments(cpu):
    assert not composite_reentrant(tc.World(), [], (8, 5), cpu).any()


@pytest.mark.parametrize("on_device", [False, True])
def test_pictures_cropped_to_their_rects_composite_alike(cpu, on_device):
    """A piece may give its picture of its rect alone (as a renderer that marches its
    screen rect gives it): the same picture as the whole view's, blend and z-buffer."""
    every = cases.pieces(7, W, H, seed=11)

    def cropped(pic, rect):
        r0, r1, c0, c1 = max(rect[0], 0), min(rect[1], H), max(rect[2], 0), min(rect[3], W)
        part = np.ascontiguousarray(pic[r0:r1, c0:c1])
        if on_device:
            part = tack.array(part.reshape(-1, part.shape[-1]) if part.ndim == 3 else
                              part.reshape(-1), tack.vec4(tack.f32) if part.ndim == 3
                              else tack.f32)
        return part, (r0, r1, c0, c1)

    crops = []
    for place, pic, rect, depth in every:
        part, clipped = cropped(pic, rect)
        z, _ = cropped(depth, rect)
        crops.append((place, part, clipped, z))
    whole = composite_ordered(tc.World(), [p[:3] for p in every], (W, H), cpu, merge=False)
    got = composite_ordered(tc.World(), [p[:3] for p in crops], (W, H), cpu, merge=False)
    np.testing.assert_array_equal(got, whole)
    zwhole = composite_ordered(tc.World(), every, (W, H), cpu, mode="zbuffer", merge=False)
    zgot = composite_ordered(tc.World(), crops, (W, H), cpu, mode="zbuffer", merge=False)
    np.testing.assert_array_equal(zgot[0], zwhole[0])
    np.testing.assert_array_equal(zgot[1], zwhole[1])
    with pytest.raises(ValueError, match="holds the view's"):
        composite_ordered(tc.World(), [(0, np.zeros((3, 3, 4), np.float32), (0, 2, 0, 2))],
                          (W, H), cpu)
