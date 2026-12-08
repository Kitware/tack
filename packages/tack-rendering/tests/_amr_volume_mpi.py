# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_volume``'s check under MPI: ``mpiexec -n 3 python _amr_volume_mpi.py
[device]`` (``cpu`` by default; ``metal``, ``cuda``, ...: every rank on that device).
Each rank holds a share of each level's boxes (cut smaller, dealt in turn); the ranks
render and composite, and rank 0 compares the picture with one process's of the whole
hierarchy, from views on several sides, and prints ``ok`` for each or fails; then
again with the regions balanced for the table (``balance=`` and ``rebalance``), which
must move them."""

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


def hierarchy(world, field):
    levels = []
    for level, boxes in enumerate(case.BOXES):
        cut = [b for lo, hi in boxes for b in _cut(lo, hi, 8)]
        mine = cut[world.rank::world.size]
        levels.append([case._box(lo, hi, 1.0 / (16 * 2 ** level), field) for lo, hi in mine])
    return td.AMRDataSet(levels, ratios=[2, 2], world=world)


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


if __name__ == "__main__":
    main()
