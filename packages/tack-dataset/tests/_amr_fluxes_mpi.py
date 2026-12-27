# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_fluxes``' check under MPI: ``mpiexec -n 2 python _amr_fluxes_mpi.py``.
Each rank holds a share of each level's boxes and computes their faces' upwind fluxes;
rank 0 compares every box's with one process's over the same boxes in the same order,
checks every rank refused the reflux, and prints ``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_amr_fluxes as case
from mpi4py import MPI

from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    gathered = comm.gather(case.upwind_across(tc.World(comm)), root=0)
    if comm.rank == 0:
        expected = case.upwind_whole(comm.size)
        got = {}
        for part, refused in gathered:
            got.update(part)
            assert refused, "a rank took the reflux over ranks"
        assert got.keys() == expected.keys(), sorted(set(got) ^ set(expected))
        for key in expected:
            assert got[key] == expected[key], key
        print(f"ok: {len(case.CASES)} cases, {len(got)} boxes, {comm.size} ranks",
              flush=True)


if __name__ == "__main__":
    main()
