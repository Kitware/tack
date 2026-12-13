# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_trajectories``' check under MPI: ``mpiexec -n 3 python _trajectories_mpi.py``.
Each step's particles are dealt anew over the ranks' pieces (a rank holding none
at some steps), so particles move between ranks; every particle's trajectory
must end whole on one rank, the ranks' together the NumPy reference's; rank 0
prints ``ok``."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_trajectories as case
from mpi4py import MPI

import tack
from tack import communication as tc


def main():
    tack.set_default_device("cpu")
    comm = MPI.COMM_WORLD
    steps = case.simulation(n=80, steps=9, seed=11)
    mine = case.trajectories_across(tc.World(comm), steps)
    every = comm.gather(mine, root=0)
    if comm.rank == 0:
        got = sorted((line for lines in every for line in lines), key=lambda l: l[0])
        want = case.reference(steps)
        assert [p for p, *_ in got] == [p for p, _ in want], "a particle's lines differ"
        for (p, st, x, e), (q, line) in zip(got, want):
            assert st == [s for s, _, _ in line], (p, st)
            np.testing.assert_allclose(x, [xs for _, xs, _ in line], atol=1e-12)
            np.testing.assert_allclose(e, [en for _, _, en in line])
        assert all(len(lines) for lines in every), "a rank got no trajectory"
        print(f"ok: {comm.size} ranks, {len(got)} trajectories", flush=True)


if __name__ == "__main__":
    main()
