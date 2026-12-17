# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_octree_ghosts``' check under MPI: ``mpiexec -n 3 python _octree_ghosts_mpi.py``.
Each rank makes its part of a balanced octree (cut along the curve) a local forest
and grows its ghost ring: the ghosts are exactly the leaves touching its own, with
their owners' values, the statistics over the ranks are the whole's, and rank 0
prints ``ok``."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_octree_ghosts as case
from mpi4py import MPI
from test_octree_local import local, parts

import tack.dataset as td
from tack import communication as tc
from tack.dataset.ghosts import Ghosts


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    for d in (2, 3):
        whole = case._balanced(d)
        part = parts(whole, "along the curve", world.size)[world.rank]
        grown = td.ghost_cells(local(whole, part, world))
        ghost = (grown.marks.numpy() & Ghosts.DUPLICATECELL) != 0
        assert case._keys(grown, ghost) == case._touching(whole, part)
        values = dict(zip(zip(whole._tree, whole._level, whole._key), whole.fields["s"].numpy()))
        got = dict(zip(zip(grown._tree, grown._level, grown._key), grown.fields["s"].numpy()))
        for k in case._keys(grown, ghost):
            assert got[k] == values[k]
        assert td.statistics(grown, "s").n == td.statistics(whole, "s").n
        np.testing.assert_allclose(td.statistics(grown, "s").mean,
                                   td.statistics(whole, "s").mean, rtol=1e-6)
    done = comm.gather(True, root=0)
    if comm.rank == 0 and all(done):
        print(f"ok: {comm.size} ranks", flush=True)


if __name__ == "__main__":
    main()
