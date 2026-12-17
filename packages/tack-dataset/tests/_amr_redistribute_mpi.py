# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_redistribute``'s AMR checks over MPI ranks: ``mpiexec -n 3 python
_amr_redistribute_mpi.py``. A hierarchy dealt round-robin, and with the last rank
holding none, is redistributed into its kd cuts: every box once, on the rank of the
region its centre is in, its fields and refined marks as one process's; again into
the same cuts, nothing moves; into a mesh's cuts, and a mesh into the hierarchy's.
Rank 0 prints ``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_box_set as case
from mpi4py import MPI
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack import communication as tc


def boxes(world, deal):
    levels = []
    for level, h in zip(case.SPECS[3], (1.0, 0.5, 0.25)):
        made = [case._with_vectors(image(lo, cells, h)) for lo, cells in level]
        if deal == "cards":
            mine = made[world.rank::world.size]
        else:                                   # the last rank holds none
            mine = [made[i] for i in np.array_split(np.arange(len(made)), world.size - 1)
                    [world.rank]] if world.rank < world.size - 1 else []
        levels.append(mine)
    return amr_of(levels, [2, 2], world=world)


def facts(amr):
    """This rank's boxes: ``(level, lo, hi) -> (fields, cell marks)``."""
    out = {}
    for level, box in amr:
        key = (level, tuple(box.topology.offset), tuple(box.topology.point_dims))
        fields = {name: np.asarray(box.fields[name].values.numpy()).tolist()
                  for name in sorted(box.fields.keys())}
        marks = box.ghosts.cells.numpy().tolist() if box.ghosts is not None else None
        out[key] = (fields, marks)
    return out


def centre_region(cuts, box):
    lo = np.asarray(box.positions()).reshape(-1, 3).min(axis=0)
    hi = np.asarray(box.positions()).reshape(-1, 3).max(axis=0)
    return int(cuts.region_of(((lo + hi) / 2)[None])[0])


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    whole = facts(amr_of([[case._with_vectors(image(lo, cells, h)) for lo, cells in level]
                          for level, h in zip(case.SPECS[3], (1.0, 0.5, 0.25))], [2, 2]))
    for deal in ("cards", "idle"):
        amr = boxes(world, deal)
        out = td.redistribute(amr)
        assert out.cuts is not None and len(out.cuts.regions) == world.size
        # Moved boxes keep their geometry's element type (f32 here, as on Metal).
        assert all(box.geometry.values.dtype == tack.f32 for _, box in out)
        for _, box in out:
            assert centre_region(out.cuts, box) == world.rank, deal
        every = {}
        for part in comm.allgather(facts(out)):
            for key, value in part.items():
                assert key not in every, ("a box on two ranks", key)
                every[key] = value
        assert every == whole, deal
        # Into the cuts it is in already: nothing moves.
        again = td.redistribute(out, out.cuts)
        assert facts(again) == facts(out)
    # A mesh's cuts into the hierarchy, and the hierarchy's into a mesh.
    mesh = td.tetrahedralize(td.uniform_grid((9, 5, 5), spacing=(1.0, 1.0, 1.0)))
    share = td.PartitionedDataSet([mesh] if world.rank == 0 else [], world)
    mesh_cuts = td.kd_cuts(share)
    out = td.redistribute(boxes(world, "cards"), mesh_cuts)
    assert out.cuts is mesh_cuts
    for _, box in out:
        assert centre_region(mesh_cuts, box) == world.rank
    moved = td.redistribute(share, out.cuts)
    assert moved.cuts is out.cuts
    for piece in moved:
        assert piece.num_cells > 0
    if comm.rank == 0:
        print(f"ok on {comm.size} ranks", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
