# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

import sys

import numpy as np
from mpi4py import MPI

from tack.communication import World
from tack.io.amrex import read_plotfile
from tack.io.openpmd import read_series

comm = MPI.COMM_WORLD
world = World(comm)
for reader, path, expected in ((read_plotfile, sys.argv[1], np.arange(5, 12)),
                               (read_series, sys.argv[2], 2**54 + np.arange(2, dtype="u8"))):
    local = reader(path, fields="id", mode="particles", species="ions", world=world)["ions"]
    ids = [v for cloud in local for v in cloud.fields["id"].values.numpy()]
    np.testing.assert_array_equal([i for rank in comm.allgather(ids) for i in rank], expected)
amr = read_series(sys.argv[2], world=world)
assert comm.allreduce(sum(box.num_cells for _, box in amr)) == 6
