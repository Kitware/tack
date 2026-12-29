# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A refined openPMD series read over ranks (``mpiexec -n 3 python
_openpmd_mesh_mpi.py SERIES``): every chunk on one rank, and each rank's, at every
level, whose centres lie in its region of the kd-tree the volume renderer cuts from
the hierarchy's boxes (``tack.dataset._kd``), so the renderer finds its data there."""

import sys

import numpy as np
from mpi4py import MPI

from tack.communication import World
from tack.dataset._kd import kd_regions, level0_extents, scales
from tack.io.openpmd import read_series

comm = MPI.COMM_WORLD
data = read_series(sys.argv[1], world=World(comm))
every = [data.boxes(level) for level in range(data.num_levels)]
extents = level0_extents(every, data.ratios)
cells = np.concatenate([np.prod(b[:, 1] - b[:, 0], axis=1) for b in every])
regions, _ = kd_regions(*data.domain, extents, cells, comm.size, whole=True)
lo, hi = regions[comm.rank]
scale = scales(data.ratios, data.num_levels)
mine = 0
for level, box in data:
    start = np.zeros(3)
    start[:len(box.topology.offset)] = box.topology.offset
    size = np.ones(3)
    size[:len(box.topology.point_dims)] = np.array(box.topology.point_dims) - 1
    centre = (start + size / 2) * scale[level]
    assert np.all((centre >= lo) & (centre < hi)), (comm.rank, level, centre, lo, hi)
    mine += 1
assert comm.allreduce(mine) == len(extents)
assert all(comm.allgather(mine > 0))
# It carries the cuts it was dealt by, and read into them it is the same (#707).
assert data.cuts is not None and len(data.cuts.regions) == comm.size
again = read_series(sys.argv[1], world=World(comm), partition=data.cuts)
assert again.cuts is data.cuts
assert ([(level, tuple(box.topology.offset)) for level, box in again]
        == [(level, tuple(box.topology.offset)) for level, box in data])
if comm.rank == 0:
    print("ok", flush=True)
