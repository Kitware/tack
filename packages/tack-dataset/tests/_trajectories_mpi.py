# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_trajectories``' check under MPI: ``mpiexec -n 3 python _trajectories_mpi.py``.
Each step's particles are dealt anew over the ranks' pieces (a rank holding none
at some steps), so particles move between ranks; every particle's trajectory
must end whole on one rank, the ranks' together the NumPy reference's; rank 0
prints ``ok``."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_trajectories as case
from mpi4py import MPI

import tack
import tack.dataset as td
from tack import communication as tc


def check_empty_ranks_and_retry(world):
    t = td.Trajectories()
    t.update(td.PartitionedDataSet([], world=world))
    assert t.result()[0].num_points == 0
    for step in range(2):
        p = td.point_cloud([(step, 0, 0)], fields={"id": np.array([2**63 + 1], np.uint64),
                                                   "v": np.array([step], np.int16)}, unit="m")
        p.fields["v"] = td.Field(td.Values(p, "points"), p.fields["v"].values, "K")
        pieces = [p] if world.rank == step else []
        if step:
            del p.fields["id"]
            with pytest.raises(KeyError, match="id"):
                t.update(td.PartitionedDataSet(pieces, world=world))
            assert t.steps == 2
            p.fields["id"] = td.Field(td.Values(p, "points"),
                                      tack.array(np.array([2**63 + 1], np.uint64)))
        t.update(td.PartitionedDataSet(pieces, world=world))
    # Two populated ranks disagree on a carried field's unit. The rejected
    # step must leave both pieces and a third, permanently idle rank in sync.
    p.fields["v"] = td.Field(td.Values(p, "points"), p.fields["v"].values,
                             "m" if world.rank == 1 else "K")
    with pytest.raises(ValueError, match="point fields.*v"):
        t.update(td.PartitionedDataSet([p] if world.rank < 2 else [], world=world))
    assert t.steps == 3
    paths = t.result()[0]
    assert paths.fields["v"].unit == "K" and paths.fields["v"].values.dtype == tack.i16
    assert sum(world._allgather(paths.num_cells)) == 1
    if paths.num_cells:
        np.testing.assert_array_equal(paths.fields["step"].values.numpy(), [1, 2])
        np.testing.assert_array_equal(paths.fields["v"].values.numpy(), [0, 1])
    assert paths.unit == "m"


def main():
    tack.set_default_device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    comm = MPI.COMM_WORLD
    steps = case.simulation(n=80, steps=9, seed=11)
    world = tc.World(comm)
    check_empty_ranks_and_retry(world)
    mine = case.trajectories_across(world, steps)
    every = comm.gather(mine, root=0)
    if comm.rank == 0:
        got = sorted((line for lines in every for line in lines), key=lambda l: l[0])
        want = case.reference(steps)
        assert [p for p, *_ in got] == [p for p, _ in want], "a particle's lines differ"
        for (p, st, x, e), (q, line) in zip(got, want):
            assert st == [s for s, _, _ in line], (p, st)
            np.testing.assert_allclose(x, [xs for _, xs, _ in line],
                                       atol=1e-6 if case.float_type() == tack.f32 else 1e-12)
            np.testing.assert_allclose(e, [en for _, _, en in line])
        assert all(len(lines) for lines in every), "a rank got no trajectory"
        print(f"ok: {comm.size} ranks, {len(got)} trajectories", flush=True)


if __name__ == "__main__":
    main()
