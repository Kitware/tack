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


def main():
    comm = MPI.COMM_WORLD
    tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    world = tc.World(comm)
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
    main()
