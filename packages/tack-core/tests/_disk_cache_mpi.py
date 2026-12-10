# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Under ``mpiexec -n 2`` (``test_disk_cache.py``): each rank makes its kernel cache
with ``TACK_CACHE=off``, the variable then changes to ``write``, and the ranks load a
bundle collectively. Each must use its active cache, and neither may wait for the
other: a watchdog fails the run after 30 s."""

import os
import sys
import threading

from mpi4py import MPI


def hung():
    print(f"rank {MPI.COMM_WORLD.Get_rank()}: hung in load_bundle", flush=True)
    os._exit(3)


watchdog = threading.Timer(30.0, hung)
watchdog.daemon = True
watchdog.start()

os.environ["TACK_CACHE_DIR"] = sys.argv[1]
os.environ["TACK_CACHE"] = "off"
from tack.runtime import disk_cache

comm = MPI.COMM_WORLD
assert disk_cache.load_bundle() == 0            # makes the cache: off
os.environ["TACK_CACHE"] = "write"
count = disk_cache.load_bundle(comm=comm)
mode = disk_cache.settings()[1]
watchdog.cancel()
print(f"rank {comm.Get_rank()}: {mode}, {count} entries", flush=True)
