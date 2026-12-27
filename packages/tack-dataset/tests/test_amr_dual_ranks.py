# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``dual_grid`` and ``contour`` of a hierarchy's cell field over MPI ranks (#557,
step 2): on 2 and 3 ranks, the ranks' surfaces and dual cells together are one
process's, under four ways of dealing the boxes (``_amr_dual_mpi.py``). Not in the
quick tier: it starts MPI jobs."""

import os

import pytest


@pytest.mark.parametrize("ranks", [2, 3])
def test_the_ranks_dual_mesh_and_contour_are_one_process(mpiexec, ranks):
    """Every rank on this test's device; 16 cases a run (four hierarchies, four
    deals: in turn, in blocks, none on the last rank, levels on different ranks),
    each with its carried fields' values; an unexpected error on one rank raised on
    every rank; and the carried fields' halos fetched for the points used alone."""
    from tack.runtime.dispatch import get_backend

    script = os.path.join(os.path.dirname(__file__), "_amr_dual_mpi.py")
    run = mpiexec(ranks, script, get_backend().name)
    assert run.returncode == 0 and run.stdout.count("ok:") == 18, run.stdout + run.stderr
