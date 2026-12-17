# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The ordered compositor over MPI ranks: ``mpiexec -n N python _compositor_mpi.py``.

Pieces are dealt to the ranks round-robin, so a rank's places are apart (each a
participant of its own) and the last rank has none; blend on rank 0, z-buffer to
every rank, against the serial composite. Rank 0 prints ``ok`` and exits 0.
"""

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _compositing_cases as cases
import numpy as np
from mpi4py import MPI

import tack
from tack import communication as tc
from tack.rendering._compositor import composite_ordered


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    tack.set_default_device("cpu")
    device = tack.device("cpu")
    w, h = 131, 77
    holders = max(world.size - 1, 1)
    for count in (1, 2, 3, 5, 7, 12, 13):
        every = cases.pieces(count, w, h, seed=count)
        mine = [piece for piece in every if piece[0] % holders == world.rank]
        for interlace in (True, False):
            got = composite_ordered(world, [p[:3] for p in mine], (w, h), device,
                                    interlace=interlace, tile=16)
            if world.rank == 0:
                error = np.abs(got - cases.blended(every)).max()
                assert error < 1e-6, (count, interlace, error)
            else:
                assert got is None
        # Merged where a rank's places are consecutive: the same picture.
        block = [piece for piece in every
                 if piece[0] * world.size // count == world.rank]
        got = composite_ordered(world, [p[:3] for p in block], (w, h), device)
        if world.rank == 0:
            assert np.abs(got - cases.blended(every)).max() < 1e-6, count
        colour, depth = composite_ordered(world, mine, (w, h), device, mode="zbuffer",
                                          to="all")
        expected, z = cases.nearest(every)
        assert np.abs(colour - expected).max() < 1e-6, count
        assert np.abs(depth - z).max() < 1e-6, count


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        MPI.COMM_WORLD.Abort(1)
    if MPI.COMM_WORLD.rank == 0:
        print("ok", flush=True)
