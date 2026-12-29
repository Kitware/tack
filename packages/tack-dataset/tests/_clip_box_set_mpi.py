# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_clip_box_set``'s check under MPI: ``mpiexec -n 3 python _clip_box_set_mpi.py
[device]``. Each rank holds a share of each level's boxes (dealt in turn, or to every
rank but the last); every cut of the hierarchy gives on each rank, bit for bit, what
the structured clip of stored cases and the two whole clips give. Rank 0 prints
``ok`` for each dimension or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_clip_box_set as case
from _box_set_mpi import shared
from mpi4py import MPI

import tack
from tack import communication as tc


def main():
    if len(sys.argv) > 1:
        tack.set_default_device(sys.argv[1])
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    for d in (2, 3):
        for deal in ("cards", "idle"):
            amr = shared(world, d, deal)
            for name, cut in case.CUTS.items():
                for kw in ({}, {"level_field": True, "fields": ["c"]}):
                    ours = cut(amr, **kw)
                    theirs = case._before(cut, amr, **kw)
                    case.assert_same(ours, theirs)
        comm.Barrier()
        if comm.rank == 0:
            print(f"ok: {d}D", flush=True)


if __name__ == "__main__":
    main()
