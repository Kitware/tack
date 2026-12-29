# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_vtk_nonoverlapping``' cases over MPI ranks, run under ``mpiexec``. A rank that fails
ends the run, or the others would wait for it."""

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mpi4py import MPI
from test_vtk_nonoverlapping import check_ranks

import tack
from tack import communication as tc

if __name__ == "__main__":
    try:
        tack.set_default_device("cpu")
        check_ranks(tc.World(MPI.COMM_WORLD))
        print("ok", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        time.sleep(1.0)             # Abort drops what mpiexec has not yet forwarded
        MPI.COMM_WORLD.Abort(1)
