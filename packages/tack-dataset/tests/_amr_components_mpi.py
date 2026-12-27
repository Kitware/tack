# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_components``' check under MPI: ``mpiexec -n 2 python
_amr_components_mpi.py``. Each rank holds a share of each level's boxes and labels the
hierarchy's regions, its contacts made unique by keys and again by rows; rank 0
compares every box's regions with one process's over the same boxes in the same order,
and prints ``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_amr_components as case
from mpi4py import MPI

from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    gathered = [comm.gather(case.regions_across(world, by_rows), root=0)
                for by_rows in (False, True)]
    if comm.rank == 0:
        expected = case.regions_whole(comm.size)
        for parts in gathered:
            got = {}
            for part in parts:
                got.update(part)
            assert got.keys() == expected.keys(), sorted(set(got) ^ set(expected))
            for key in expected:
                assert got[key] == expected[key], (key, got[key], expected[key])
        print(f"ok: {len(case.MPI_CASES)} cases, {len(got)} boxes, {comm.size} ranks, "
              "by keys and by rows", flush=True)


if __name__ == "__main__":
    main()
