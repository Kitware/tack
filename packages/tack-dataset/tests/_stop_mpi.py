# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_stop``'s check under MPI: ``mpiexec -n 2 python _stop_mpi.py``. One rank's
caller saying stop stops every rank at the same round; callers are asked only at the
rounds, not between a rank's launches, where a rank would stop alone and leave the
others waiting; the same run afterwards finishes. Rank 0 checks what every rank saw,
after the last collective, and prints ``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import test_stop as case
from mpi4py import MPI

import tack.dataset as td
from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    with pytest.MonkeyPatch.context() as patch:
        case.launch_in_steps(patch)
        # The last rank alone says stop: every rank stops with it.
        alone = comm.gather(case.stop_on_ranks(world, {comm.size - 1}), root=0)
        # Every rank says stop at its second question: the second round's, every
        # rank's, not a launch's on a rank with particles.
        every = comm.gather(case.stop_on_ranks(world, set(range(comm.size))), root=0)
    def fail_on_last_rank():
        if world.rank == world.size - 1:
            raise ValueError("stop callback failed")
        return True  # the error must reach even a rank that requested a stop

    data = td.PartitionedDataSet([case.helix()], world)
    with td.stop_when(fail_on_last_rank), pytest.raises(ValueError, match="stop callback failed"):
        td.advect(data, "v", case.SEEDS, 0.02, 2)
    if comm.rank == 0:
        for seen in (alone, every):
            for rank, (raised, _, kept) in enumerate(seen):
                assert raised, f"rank {rank} went on after another rank stopped"
            kept = sum(kept for _, _, kept in seen)
            assert kept == len(case.SEEDS), kept
        asked = [asked for _, asked, _ in every]
        assert asked == [2] * comm.size, f"asked {asked} times, not at two rounds alone"
        print(f"ok: {comm.size} ranks stopped together", flush=True)


if __name__ == "__main__":
    main()
