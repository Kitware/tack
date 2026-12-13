# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_advection``'s check under MPI: ``mpiexec -n 2 python
_amr_advection_mpi.py [device]`` (``cpu`` by default; ``metal``, ``cuda``, ...: every
rank on that device, in f64 where it has it, else f32). Each rank holds a share of each level's boxes and of the
seeds; rank 0 compares the paths (the ranks' stretches joined) and where advect
leaves each particle with one process given the whole hierarchy and every seed, bit
for bit, and prints ``ok`` for each case or fails. Cell data with the boxes dealt in
turn is the exception: a point on a face between sibling boxes takes the lower box's
cell, and over ranks boxes are numbered rank by rank, so there each particle is
checked to end on one rank only."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_amr_advection as case
from mpi4py import MPI

import tack
from tack import communication as tc
from tack.lang.types import set_default_float


def main():
    comm = MPI.COMM_WORLD
    device = tack.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    tack.set_default_device(device)
    # One process's paths are compared on the same device and in the same precision.
    set_default_float(tack.f64 if device._backend.supports_f64 else tack.f32)
    cases = [(on, deal, None) for on in ("points", "cells")
             for deal in ("blocks", "cards", "idle", "wide")]
    # Steps past a one-cell halo: RK45's default max_step, and steps backward.
    cases += [(on, case.FAR_STEPS[far][0], far) for on in ("points", "cells")
              for far in case.FAR_STEPS]
    for on, deal, far in cases:
        options = case.FAR_STEPS[far][1] if far else {}
        stretches, ends = case.amr_across(tc.World(comm), on, deal, **options)
        gathered = comm.gather((stretches, ends), root=0)
        if comm.rank == 0:
            alone_stretches, alone_ends = case.amr_across(tc.World(), on, deal, **options)
            every, finished = {}, {}
            for s, e in gathered:
                for seed, parts in s.items():
                    every.setdefault(seed, []).extend(parts)
                assert not set(e) & set(finished), "a particle on two ranks"
                finished.update(e)
            got, expected = case.joined(every), case.joined(alone_stretches)
            assert sorted(got) == sorted(expected), (sorted(got), sorted(expected))
            assert finished.keys() == alone_ends.keys()
            segments = sum(len(v) for v in every.values())
            if on == "cells" and deal == "cards":
                # A stage on a face between siblings takes the lower box's cell, and
                # boxes are numbered rank by rank: dealt in turn, that is another
                # box than one process's, whose cell velocity differs.
                print(f"ok: {on}, {deal}, {comm.size} ranks, {len(got)} paths in "
                      f"{segments} stretches (ties by the ranks' box order)", flush=True)
                continue
            assert all(got[s] == expected[s] for s in got), (on, deal)
            assert finished == alone_ends, (on, deal)
            print(f"ok: {on}, {deal}{', ' + far if far else ''}, {comm.size} ranks on "
                  f"{device}, {len(got)} paths in "
                  f"{segments} stretches, bit for bit", flush=True)


if __name__ == "__main__":
    main()
