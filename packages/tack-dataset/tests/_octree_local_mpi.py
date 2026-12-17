# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_octree_local``'s check under MPI: ``mpiexec -n 3 python _octree_local_mpi.py``.
Each rank makes its part of an octree's leaves (cut along the curve, through trees)
a local forest; the statistics over every rank are the whole's, every rank's
points probed over the ranks take the whole's values, and rank 0 prints ``ok``."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_octree_local as case
import test_octrees
from mpi4py import MPI

import tack.dataset as td
from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    roots, levels, centres, rho, temperature = test_octrees.ramses_like(3, trees=(3, 2, 2))
    whole = td.OctreeDataSet.from_cells(roots, levels, centres, fields={"T": temperature})
    part = case.parts(whole, "along the curve", world.size)[world.rank]
    octree = case.local(whole, part, world)
    assert case._remote(octree).any() or world.rank == 0
    mine, expected = (td.statistics(o, "T", weights="volume") for o in (octree, whole))
    assert mine.n == expected.n
    np.testing.assert_allclose([mine.mean, mine.weight], [expected.mean, expected.weight],
                               rtol=1e-6)
    x = np.random.default_rng(world.rank).uniform(0.05, 2.95, (80 + 23 * world.rank, 3))
    x[:, 1:] *= 2.0 / 3.0
    probed, want = td.probe(octree, x), td.probe(whole, x)
    for name in ("valid", "T"):
        np.testing.assert_array_equal(probed.fields[name].values.numpy(),
                                      want.fields[name].values.numpy())
    done = comm.gather(True, root=0)
    if comm.rank == 0 and all(done):
        print(f"ok: {expected.n} leaves, {comm.size} ranks", flush=True)


if __name__ == "__main__":
    main()
