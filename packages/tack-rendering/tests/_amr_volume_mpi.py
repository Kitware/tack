# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_volume``'s check under MPI: ``mpiexec -n 3 python _amr_volume_mpi.py
[device]`` (``cpu`` by default; ``metal``, ``cuda``, ...: every rank on that device).
Each rank holds a share of each level's boxes (cut smaller, dealt in turn); the ranks
render and composite, and rank 0 compares the picture with one process's of the whole
hierarchy, from views on several sides, and prints ``ok`` for each or fails; then
again with the regions balanced for the table (``balance=`` and ``rebalance``), which
must move them; then with half of level 0 hidden (``HIDDENCELL``) and its values out
of the range, with the hierarchy 2^23 cells into its domain, and with its finer levels
in a corner, where a region holding no finest box gives opacity per the whole
hierarchy's finest cell all the same. A region no box comes near is refused on every
rank, none left waiting."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_amr_volume as case
from mpi4py import MPI

import tack
import tack.dataset as td
import tack.rendering as tr
from tack import communication as tc

VIEWS = [((1.7, 1.3, 2.4), (0, 1, 0)), ((-1.2, 0.4, -0.9), (0, 1, 0)),
         ((0.5, 3.0, 0.5), (0, 0, 1)), ((0.6, 0.45, 0.55), (0, 1, 0))]


def _cut(lo, hi, most):
    out = []
    for k in range(lo[2], hi[2], most):
        for j in range(lo[1], hi[1], most):
            for i in range(lo[0], hi[0], most):
                out.append(((i, j, k), (min(i + most, hi[0]), min(j + most, hi[1]),
                                        min(k + most, hi[2]))))
    return out


#: How far into its domain the far hierarchy is, in level 0's cells.
FAR = 2 ** 23


#: Finer levels in a corner of level 0: the regions away from it hold no finest box.
CORNER = [case.BOXES[0], [((0, 0, 0), (8, 8, 8))], [((0, 0, 0), (8, 8, 8))]]


def hierarchy(world, field, hide=False, far=False, corner=False):
    """``case.BOXES`` (``CORNER`` with ``corner``) cut into boxes of 8 cells, dealt to
    the ranks in turn. ``hide``: the level-0 boxes from x = 0.5 on hidden, their values
    100. ``far``: the boxes FAR level-0 cells into the domain along x, their values
    those of the near ones."""
    from tack.dataset.ghosts import Ghosts

    levels = []
    for level, boxes in enumerate(CORNER if corner else case.BOXES):
        cut = [b for lo, hi in boxes for b in _cut(lo, hi, 8)]
        mine = cut[world.rank::world.size]
        h = 1.0 / (16 * 2 ** level)
        made = []
        for lo, hi in mine:
            hidden = hide and level == 0 and lo[0] >= 8
            values = (lambda p: np.full(p.shape[:-1], 100.0)) if hidden else field
            if far:
                off = FAR * 2 ** level

                def values(p, near=values):
                    return near(p - (FAR / 16, 0.0, 0.0))

                lo, hi = (lo[0] + off, *lo[1:]), (hi[0] + off, *hi[1:])
            box = case._box(lo, hi, h, values)
            if hidden:
                box.ghosts = Ghosts(cells=tack.full((box.num_cells,), int(Ghosts.HIDDENCELL),
                                                    tack.u8),
                                    points=tack.zeros((box.num_points,), tack.u8))
            made.append(box)
        levels.append(made)
    domain = ((0, 0, 0), (FAR + 16 if far else 16, 16, 16))
    return td.AMRDataSet(levels, ratios=[2, 2], world=world, domain=domain)


def _shared_faces(world):
    """Four boxes in a row, an int field of ones on every other, dealt to the first two
    ranks (a third renders on its default device with no boxes), and an empty finer
    level."""
    boxes = []
    for i in range(4):
        if world.size > 1 and i // 2 != world.rank:
            continue
        box = case._box((2 * i, 0, 0), (2 * i + 2, 4, 4), 1., lambda p: np.ones(len(p)))
        if i % 2:
            box.fields["f"] = td.Field(td.Constant(box), tack.array(np.ones(box.num_cells, np.int32)))
        boxes.append(box)
    return td.AMRDataSet([boxes, []], ratios=[2], world=world)


def check_faces_and_balance(world):
    """Balancing by a table counts each box's visible cells; a ray in a split plane
    belongs to one region (one process's picture either side of it and on it); a bad
    depth, frame or picture size on one rank, or a missing field, fails every rank
    before any message, the timings left as they were."""
    amr = _shared_faces(world)
    table = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], np.float32)
    renderer = tr.AMRRenderer(amr, "f", balance=(table, 1, 1))
    # The constant uses the table's middle (visible); every box has 32 cells.
    np.testing.assert_allclose(renderer._weights, np.full(4, 32.032))
    assert renderer.cell == 1.0 and renderer.device == tack.get_default_device()
    renderer.rebalance(np.array([[1, 1, 1, 0]], np.float32))
    np.testing.assert_allclose(renderer._weights, np.full(4, .032))
    alone = tr.AMRRenderer(_shared_faces(tc.World()), "f") if world.rank == 0 else None
    axis, cut, _, _ = renderer.tree[0]
    assert axis == 0
    # A bad input on one rank must not strand its peers in compositing.
    bad_depth = np.ones((2, 1), np.float32) if world.rank == 1 else None
    with pytest.raises(ValueError, match="depth must be"):
        renderer.render(case.VIEW, (1, 1), table, depth=bad_depth)
    with pytest.raises(ValueError, match="frame rendered first"):
        renderer.rebalance(measured=True)
    frame = np.zeros((2 if world.rank == 1 else 1, 1, 4), np.uint8)
    with pytest.raises(ValueError, match="frame must be"):
        renderer.render_over(frame, case.VIEW, (1, 1), table)
    for x in (cut - .01, cut, cut + .01, 8.0):
        view = case._orthographic((x, 2, 8), (x, 2, 0), (0, 1, 0), -.25, .25, -.25, .25, 1, 12)
        rgba = case._flat_table(.12)
        got = renderer.render(view, (1, 1), rgba)
        if world.rank == 0:
            expected = alone.render(view, (1, 1), rgba)
            assert expected[0, 0, 3] > .3
            np.testing.assert_allclose(got, expected, atol=1e-6)
    before = renderer.timings.copy()
    with pytest.raises(ValueError, match="same picture size"):
        renderer.render(view, (2 if world.rank == 1 else 1, 1), rgba)
    assert renderer.timings == before
    # Every rank must see the error before any can enter the box exchange.
    if world.rank == 1:
        del next(iter(amr))[1].fields["f"]
    with pytest.raises(KeyError, match="f"):
        tr.AMRRenderer(amr, "f")
    with pytest.raises(KeyError, match="f"):
        renderer.rebalance(table)


def check_refined_halo(world):
    """A hot coarse cell refined by a child outside the left region's halo is masked
    where its box is held, as in one process: its tent would make a transparent pixel
    nearly opaque."""
    def hierarchy(w):
        coarse, fine = [], []
        if w.rank == 0:
            def hot(p):
                return (np.floor(p) == (4, 2, 2)).all(axis=1)
            coarse.append(case._box((0, 0, 0), (8, 4, 4), 1., hot))
        if w.rank == w.size - 1:
            fine = [case._box((x, 8, 8), (x + 1, 9, 9), .25, lambda p: np.zeros(len(p)))
                    for x in (12, 19)]
        return td.AMRDataSet([coarse, fine], ratios=[4], world=w)

    renderer = tr.AMRRenderer(hierarchy(world), "f")
    assert renderer.tree[0][:2] == (0, 4)
    view = case._orthographic((3.9, 2.5, 8), (3.9, 2.5, 0), (0, 1, 0),
                              -.25, .25, -.25, .25, 1, 12)
    table = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], np.float32)
    got = renderer.render(view, (1, 1), table, 0, 1, sample_distance=.1)
    if world.rank == 0:
        alone = tr.AMRRenderer(hierarchy(tc.World()), "f")
        expected = alone.render(view, (1, 1), table, 0, 1, sample_distance=.1)
        assert not expected.any()
        np.testing.assert_array_equal(got, expected)


def check_interrupts(world):
    """Rank 0's stop, pressed while it waits for ranks still marching, stops every
    rank; the next frame is the whole picture, bit for bit; a deadline gives a frame
    up on every rank; progressive pictures refine to the whole picture."""
    import time

    ranks = tr.AMRRenderer(hierarchy(world, case._blobs), "f")
    eye, up = VIEWS[0]
    view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
    args = (view, case.SIZE, case._ramp_table(), 0.0, 1.0)
    fine = {"unit_distance": 4.0, "sample_distance": 0.05}
    whole = ranks.render(*args, round_ms=None, **fine)
    assert not ranks.interrupted
    # Rank 0 marches in one launch and is pressed after it; the others take two
    # steps a round, so they are still going.
    asked = [0]

    def stop():
        asked[0] += 1
        return asked[0] > 1

    if world.rank == 0:
        ranks.render(*args, round_ms=None, stop=stop, **fine)
    else:
        ranks.render(*args, budget=2, round_ms=None, **fine)
    assert ranks.interrupted, world.rank
    # No message of the stop is left for the next frame.
    again = ranks.render(*args, budget=2, round_ms=None, **fine)
    assert not ranks.interrupted
    if world.rank == 0:
        np.testing.assert_array_equal(again, whole)
    t = time.perf_counter()
    ranks.render(*args, deadline_ms=1.0, budget=2, round_ms=None, **fine)
    assert ranks.interrupted and time.perf_counter() - t < 5.0
    shown = []
    got = ranks.render(*args, budget=2, round_ms=None, progress=shown.append, progress_ms=1.0,
                       **fine)
    if world.rank == 0:
        assert shown and all(p.shape == whole.shape for p in shown)
        assert all((p[..., 3] <= whole[..., 3] + 1e-6).all() for p in shown)
        assert shown[0][..., 3].sum() < whole[..., 3].sum()
        np.testing.assert_array_equal(got, whole)
        print(f"ok: interrupts, {world.size} ranks, {len(shown)} progressive pictures",
              flush=True)
    else:
        assert got is None and not shown


def check_geometry_first(world):
    """Each rank's own geometry, a square at its own depth (rank 1's over rank 0's in
    part, nearer), composited first: one process's render over the scene's frame and
    depth, every surface hiding the volume behind it."""
    ranks = tr.AMRRenderer(hierarchy(world, case._blobs), "f")
    eye, up = VIEWS[0]
    view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
    w, h = case.SIZE
    background = np.array([10, 20, 30, 255], np.uint8)

    def geometry(rank):
        frame = np.tile(background, (h, w, 1))
        depth = np.ones((h, w), np.float32)
        r0, c0 = h // 4 + rank * h // 8, w // 4 + rank * w // 8
        frame[r0:r0 + h // 3, c0:c0 + w // 3] = (200 - 60 * rank, 40 * rank, 90, 255)
        depth[r0:r0 + h // 3, c0:c0 + w // 3] = 0.9 - 0.05 * rank
        return frame, depth

    frame, depth = geometry(world.rank)
    got = ranks.render_over(frame, view, (w, h), case._ramp_table(), 0.0, 1.0, depth=depth,
                            geometry_first=True, unit_distance=4.0)
    if world.rank != 0:
        assert got is None
        return
    scene, nearest = geometry(0)
    for rank in range(1, world.size):
        other, z = geometry(rank)
        nearer = z < nearest
        scene[nearer], nearest[nearer] = other[nearer], z[nearer]
    alone = tr.AMRRenderer(hierarchy(tc.World(), case._blobs), "f")
    expected = alone.render_over(scene, view, (w, h), case._ramp_table(), 0.0, 1.0,
                                 depth=nearest, unit_distance=4.0)
    worst = int(np.abs(got.astype(int) - expected).max())
    assert worst <= 3, worst
    print(f"ok: geometry first, {world.size} ranks, largest difference {worst}", flush=True)


def check_cuts(world):
    """The renderer's regions are the hierarchy's kd cuts (``renderer.cuts``); a
    hierarchy redistributed into them renders through the cuts it carries, the same
    picture bit for bit (#707)."""
    amr = hierarchy(world, case._blobs)
    renderer = tr.AMRRenderer(amr, "f")
    assert renderer.cuts == td.kd_cuts(amr)
    moved = td.redistribute(amr, renderer.cuts, fields=["f"])
    again = tr.AMRRenderer(moved, "f")
    assert again.cuts is moved.cuts
    eye, up = VIEWS[1]
    view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
    a = renderer.render(view, case.SIZE, case._ramp_table(), 0.0, 1.0, unit_distance=4.0)
    b = again.render(view, case.SIZE, case._ramp_table(), 0.0, 1.0, unit_distance=4.0)
    if world.rank == 0:
        np.testing.assert_array_equal(a, b)
        print(f"ok: cuts, {world.size} ranks", flush=True)


def check_fragments(world):
    """``mode="fragments"``: boxes dealt round-robin stay where they are, each rank's
    rays recording their stretches in its own boxes' cells; one process's picture
    within a step at each crossing, no ray past the cap, and progressive pictures
    ending in the whole picture bit for bit (#707)."""
    for name, field, table in (("blobs", case._blobs, case._ramp_table()),
                               ("constant", case._constant, case._flat_table(0.05))):
        ranks = tr.AMRRenderer(hierarchy(world, field), "f", mode="fragments")
        alone = tr.AMRRenderer(hierarchy(tc.World(), field), "f") if world.rank == 0 else None
        worst = 0.0
        for eye, up in VIEWS:
            view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
            got = ranks.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
            assert ranks.overflow == 0, (name, ranks.overflow)
            if world.rank == 0:
                want = alone.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
                d = np.abs(got - want)
                assert d.max() < 0.05 and d.mean() < 2e-3, (name, d.max(), d.mean())
                worst = max(worst, float(d.max()))
    options = {"unit_distance": 4.0, "budget": 3, "round_ms": None}
    plain = ranks.render(view, case.SIZE, table, 0.0, 1.0, **options)
    shown = []
    got = ranks.render(view, case.SIZE, table, 0.0, 1.0, progress=shown.append,
                       progress_ms=0.0, **options)
    if world.rank == 0:
        assert len(shown) > 1
        np.testing.assert_array_equal(got, plain)
        print(f"ok: fragments, {world.size} ranks, largest difference {worst:.2g}, "
              f"{len(shown)} progressive pictures", flush=True)
    check_fragment_pool(world, ranks, view, table)


def check_fragment_pool(world, ranks, view, table):
    """The fragments' pool (D13): a frame whose pool runs out is marched again with its
    demand, to the picture a pool with room gives, bit for bit, in one launch or in
    rounds, and so is one marched in tiles of rays; the record is let go after the
    frame; an interrupted frame that runs out keeps what fits and warns."""
    import warnings

    args = (view, case.SIZE, table, 0.0, 1.0)
    whole = ranks.render(*args, unit_distance=4.0, budget=None, round_ms=None)
    assert ranks._fragments is None
    room = ranks._room
    # A frame whose pool runs out is marched again: the first pass's picture and
    # record are let go before the second march allocates, so the second starts
    # with no more live than the first did.
    starts = []
    marching = ranks._marching

    def counted(*a, **k):
        tack.sync()
        starts.append(tack.memory_info().live)
        return marching(*a, **k)

    ranks._marching = counted
    try:
        ranks._room = 1
        ranks.render(*args, unit_distance=4.0, budget=None, round_ms=None)
    finally:
        del ranks._marching
    assert len(starts) == 2 and starts[1] <= starts[0], starts
    for options in ({"budget": None, "round_ms": None}, {"budget": 3, "round_ms": None}):
        ranks._room = 1
        got = ranks.render(*args, unit_distance=4.0, **options)
        assert ranks.overflow == 0 and ranks._room == room, (ranks._room, room)
        if world.rank == 0:
            np.testing.assert_array_equal(got, whole)
    for options in ({"budget": None, "round_ms": None}, {"budget": 3, "round_ms": None}):
        ranks.rays_at_once = 997
        got = ranks.render(*args, unit_distance=4.0, **options)
        ranks.rays_at_once = None
        if world.rank == 0:
            np.testing.assert_array_equal(got, whole)
    ranks._room = 1
    rounds = [0]

    def stop():
        rounds[0] += 1
        return rounds[0] > 3

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        ranks.render(*args, unit_distance=4.0, budget=3, round_ms=None, stop=stop)
    spent = world._allgather(ranks.overflow)
    assert ranks.interrupted and any(spent), spent
    assert (ranks.overflow > 0) == any("pool" in str(w.message) for w in said)
    if world.rank == 0:
        print(f"ok: fragments' pool, {world.size} ranks, room {room}", flush=True)


def check_moving(world):
    """Moving frames (#711): the proxy is rank 0's, made from every rank's boxes by one
    probe, so its picture is one process's bit for bit in either mode; the other ranks
    get ``None``."""
    alone = tr.AMRRenderer(hierarchy(tc.World(), case._blobs), "f") if world.rank == 0 else None
    eye, up = VIEWS[0]
    view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
    args = (view, case.SIZE, case._ramp_table(), 0.0, 1.0)
    want = alone.render(*args, unit_distance=4.0, moving=True) if world.rank == 0 else None
    for mode in ("redistribute", "fragments"):
        ranks = tr.AMRRenderer(hierarchy(world, case._blobs), "f", mode=mode)
        got = ranks.render(*args, unit_distance=4.0, moving=True)
        if world.rank == 0:
            np.testing.assert_array_equal(got, want)
        else:
            assert got is None and ranks.proxy is None
    if world.rank == 0:
        print(f"ok: moving frames, {world.size} ranks, both modes", flush=True)


def main():
    comm = MPI.COMM_WORLD
    tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    world = tc.World(comm)
    check_faces_and_balance(world)
    check_interrupts(world)
    check_geometry_first(world)
    check_cuts(world)
    check_fragments(world)
    check_moving(world)
    if world.size == 2:
        check_refined_halo(world)
    for name, field, table in (("blobs", case._blobs, case._ramp_table()),
                               ("constant", case._constant, case._flat_table(0.05))):
        ranks = tr.AMRRenderer(hierarchy(world, field), "f")
        alone = tr.AMRRenderer(hierarchy(tc.World(), field), "f") if comm.rank == 0 else None
        for k, (eye, up) in enumerate(VIEWS):
            view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
            picture = ranks.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
            if comm.rank != 0:
                assert picture is None
                continue
            whole = alone.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
            worst = float(np.abs(picture - whole).max())
            assert whole[..., 3].max() > 0.2, (name, k)
            assert worst < 0.01, (name, k, worst)
            print(f"ok: {name}, view {k}, {comm.size} ranks, largest difference {worst:.2g}",
                  flush=True)
    # Balanced for the blobs' table, made so and rebalanced: other regions (the table
    # shows the blobs alone), the same picture.
    table = case._ramp_table()
    balanced = tr.AMRRenderer(hierarchy(world, case._blobs), "f", balance=(table, 0.0, 1.0))
    moved = tr.AMRRenderer(hierarchy(world, case._blobs), "f")
    before = [tuple(map(tuple, r)) for r in moved.regions]
    moved.rebalance(table, 0.0, 1.0)
    alone = tr.AMRRenderer(hierarchy(tc.World(), case._blobs), "f") if comm.rank == 0 else None
    assert [tuple(map(tuple, r)) for r in balanced.regions] == \
        [tuple(map(tuple, r)) for r in moved.regions]
    assert before != [tuple(map(tuple, r)) for r in moved.regions], before
    for k, (eye, up) in enumerate(VIEWS):
        view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
        pictures = [r.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
                    for r in (balanced, moved)]
        if comm.rank != 0:
            continue
        whole = alone.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
        worst = max(float(np.abs(pic - whole).max()) for pic in pictures)
        assert worst < 0.01, ("balanced", k, worst)
        print(f"ok: balanced, view {k}, {comm.size} ranks, largest difference {worst:.2g}",
              flush=True)
    # Cut again by what each rank's march took: still the same picture.
    view = tr.perspective(VIEWS[0][0], (0.5, 0.5, 0.5), VIEWS[0][1], 40, 4 / 3, 0.05, 10.0)
    moved.rebalance(measured=True)
    picture = moved.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
    if comm.rank == 0:
        whole = alone.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
        worst = float(np.abs(picture - whole).max())
        assert worst < 0.01, ("measured", worst)
        print(f"ok: measured, {comm.size} ranks, largest difference {worst:.2g}", flush=True)
    # Half of level 0 hidden, its values 100: left out of the sampling and the range,
    # which the table spans by default here.
    table = case._ramp_table()
    ranks = tr.AMRRenderer(hierarchy(world, case._blobs, hide=True), "f")
    alone = (tr.AMRRenderer(hierarchy(tc.World(), case._blobs, hide=True), "f")
             if comm.rank == 0 else None)
    assert ranks.range[1] < 1.0, ranks.range
    for k, (eye, up) in enumerate(VIEWS):
        view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
        picture = ranks.render(view, case.SIZE, table, unit_distance=4.0)
        if comm.rank != 0:
            continue
        assert ranks.range == alone.range, (ranks.range, alone.range)
        whole = alone.render(view, case.SIZE, table, unit_distance=4.0)
        worst = float(np.abs(picture - whole).max())
        assert whole[..., 3].max() > 0.2, ("hidden", k)
        assert worst < 0.01, ("hidden", k, worst)
        print(f"ok: hidden, view {k}, {comm.size} ranks, largest difference {worst:.2g}",
              flush=True)
    # 2^23 cells into its domain, seen from as far along: the near hierarchy's picture.
    ranks = tr.AMRRenderer(hierarchy(world, case._blobs, far=True), "f")
    alone = tr.AMRRenderer(hierarchy(tc.World(), case._blobs), "f") if comm.rank == 0 else None
    shift = np.array([FAR / 16, 0.0, 0.0])
    for k, (eye, up) in enumerate(VIEWS):
        view = tr.perspective(np.add(eye, shift), 0.5 + shift, up, 40, 4 / 3, 0.05, 10.0)
        picture = ranks.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
        if comm.rank != 0:
            continue
        view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
        whole = alone.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
        worst = float(np.abs(picture - whole).max())
        assert worst < 0.01, ("far", k, worst)
        print(f"ok: far, view {k}, {comm.size} ranks, largest difference {worst:.2g}",
              flush=True)
    # The finer levels in a corner: a region reaching no level-2 box still gives
    # opacity per level 2's cell, under a flat table, where it shows most.
    table = case._flat_table(0.05)
    ranks = tr.AMRRenderer(hierarchy(world, case._constant, corner=True), "f")
    alone = (tr.AMRRenderer(hierarchy(tc.World(), case._constant, corner=True), "f")
             if comm.rank == 0 else None)
    held = comm.allgather(int(ranks.levels))
    assert min(held) < 3, held       # some region holds no level-2 box
    for k, (eye, up) in enumerate(VIEWS):
        view = tr.perspective(eye, (0.5, 0.5, 0.5), up, 40, 4 / 3, 0.05, 10.0)
        picture = ranks.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
        if comm.rank != 0:
            continue
        whole = alone.render(view, case.SIZE, table, 0.0, 1.0, unit_distance=4.0)
        worst = float(np.abs(picture - whole).max())
        assert worst < 0.01, ("corner", k, worst)
        print(f"ok: corner, view {k}, {comm.size} ranks, largest difference {worst:.2g}",
              flush=True)
    # One box of 64 cells' domain, in its middle: the first region, at the domain's
    # start, has no box near it, and every rank refuses alike.
    box = [case._box((31, 0, 0), (32, 2, 2), 1.0 / 16, case._blobs)] if comm.rank == 0 else []
    lonely = td.AMRDataSet([box], world=world, domain=((0, 0, 0), (64, 2, 2)))
    try:
        tr.AMRRenderer(lonely, "f")
        refused = None
    except ValueError as error:
        refused = str(error)
    assert refused is not None and "has no box near it" in refused, refused
    comm.Barrier()
    if comm.rank == 0:
        print(f"ok: empty region refused, {comm.size} ranks", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # A failure on one rank must not leave the others waiting in a collective.
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
