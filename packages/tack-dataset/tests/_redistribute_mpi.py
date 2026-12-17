# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_redistribute``'s check across MPI ranks: ``mpiexec -n 3 python
_redistribute_mpi.py``. Every rank holds its share of six interleaved pieces and
redistributes them into one region a rank; rank 0 compares each region with what
one process makes of all six, and prints ``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_redistribute as case
from mpi4py import MPI

import tack.dataset as td
from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    _, pieces = case.interleaved(6)
    share = [p for k, p in enumerate(pieces) if k % comm.size == comm.rank]
    mine = td.PartitionedDataSet(share, tc.World(comm))
    cuts = td.kd_cuts(mine)
    out = td.redistribute(mine, cuts)
    assert len(out) == 1
    gathered = comm.gather(case.described(out, cuts)[0], root=0)
    split = td.redistribute(mine, cuts, boundary="split", fields=["f"])
    measures = comm.gather(case._measure(next(iter(split))), root=0)
    if comm.rank == 0:
        alone = td.PartitionedDataSet(pieces)
        cuts_alone = td.kd_cuts(alone, parts=comm.size)
        assert cuts_alone.tree == cuts.tree, (cuts_alone, cuts)
        want = case.described(td.redistribute(alone, cuts_alone), cuts_alone)
        assert gathered == want, (gathered, want)
        split_alone = td.redistribute(alone, cuts_alone, boundary="split", fields=["f"])
        want = [case._measure(p) for p in split_alone]
        assert all(abs(a - b) <= 1e-6 for a, b in zip(measures, want)), (measures, want)
        print(f"ok: 6 interleaved pieces on {comm.size} ranks, duplicated and split",
              flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # A rank that fails leaves the others in a collective: end them all.
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
