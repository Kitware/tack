# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_leaves``' cases over MPI ranks, run under ``mpiexec``: hierarchies
completed from leaves dealt to the ranks, held to one process's. A rank that fails
ends the run, or the others would wait for it."""

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mpi4py import MPI
from test_amr_leaves import check_across, completed_across, refused_across

import tack
from tack import communication as tc


def main(comm):
    tack.set_default_device("cpu")
    world = tc.World(comm)
    parts = comm.gather(completed_across(world), root=0)
    refused_across(world)
    if comm.rank == 0:
        check_across(parts)
        print("ok", flush=True)


if __name__ == "__main__":
    try:
        main(MPI.COMM_WORLD)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        time.sleep(1.0)             # Abort drops what mpiexec has not yet forwarded
        MPI.COMM_WORLD.Abort(1)
