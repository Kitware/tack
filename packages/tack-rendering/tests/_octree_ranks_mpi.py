# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_octree_ranks``' check under MPI: ``mpiexec -n 3 python _octree_ranks_mpi.py``.
Each rank renders its part of an octree (cut along the curve, grown by its ghost ring)
with corners; rank 0 compares the composited picture with one process's and prints
``ok``."""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "..", "tack-dataset", "tests"))

import numpy as np
from mpi4py import MPI
from test_octree_local import local, parts
from test_octree_volume import SIZE, VIEW, _ramp_table, octree

import tack.dataset as td
import tack.rendering as tr
from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    whole = octree()
    part = td.ghost_cells(local(whole, parts(whole, "along the curve", world.size)[world.rank],
                                world))
    picture = tr.OctreeRenderer(part, "f").render(VIEW, SIZE, _ramp_table(),
                                                  sample_distance=0.1)
    if comm.rank == 0:
        one = tr.OctreeRenderer(whole, "f")
        lo, hi = one.range
        expected = one.render(VIEW, SIZE, _ramp_table(), lo, hi, sample_distance=0.1)
        assert np.abs(picture - expected).max() < 0.02, np.abs(picture - expected).max()
    else:
        assert picture is None
    # A moving frame (#711): rank 0's proxy, one process's bit for bit.
    lo, hi = tr.OctreeRenderer(whole, "f").range
    moving = tr.OctreeRenderer(part, "f").render(VIEW, SIZE, _ramp_table(), lo, hi,
                                                  moving=True)
    if comm.rank == 0:
        want = tr.OctreeRenderer(whole, "f").render(VIEW, SIZE, _ramp_table(), lo, hi,
                                                    moving=True)
        np.testing.assert_array_equal(moving, want)
        print(f"ok: {comm.size} ranks", flush=True)
    else:
        assert moving is None


if __name__ == "__main__":
    main()
