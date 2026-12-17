# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_octree_redistribute``'s check under MPI: ``mpiexec -n 3 python
_octree_redistribute_mpi.py``. Each rank redistributes its part of a RAMSES-like
octree (cut along the curve) into kd regions; rank 0 checks every rank got the same
cuts and that the ranks' own leaves are the whole's, once each, and prints ``ok``."""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from mpi4py import MPI
from test_octree_local import _with_field, local, parts
from test_octree_topology import CASES

import tack.dataset as td
from tack import communication as tc
from tack.dataset.ghosts import Ghosts


def main():
    world = tc.World(MPI.COMM_WORLD)
    whole = _with_field(CASES[1][1]())                     # ramses 3D
    part = local(whole, parts(whole, "along the curve", world.size)[world.rank], world)
    cuts = td.kd_cuts(part)
    moved = td.redistribute(part, cuts)
    marks = moved.marks.numpy()
    own = moved.is_leaf & ((marks & (Ghosts.REMOTECELL | Ghosts.DUPLICATECELL)) == 0)
    rows = sorted(zip(moved._tree[own].tolist(), moved._level[own].tolist(),
                      moved._key[own].tolist()))
    gathered = world._allgather((cuts, rows, moved._kd[1]))
    if world.rank == 0:
        assert all(c == cuts for c, _, _ in gathered)
        every = [row for _, mine, _ in gathered for row in mine]
        leaf = whole.is_leaf
        expected = sorted(zip(whole._tree[leaf].tolist(), whole._level[leaf].tolist(),
                              whole._key[leaf].tolist()))
        assert sorted(every) == expected, (len(every), len(expected))
        assert [k for _, _, k in gathered] == [[r] for r in range(world.size)]
        print(f"ok: {world.size} ranks", flush=True)


if __name__ == "__main__":
    main()
