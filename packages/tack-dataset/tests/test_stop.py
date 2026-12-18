# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Stopping a running algorithm from outside (``stop_when``): where streamlines and
advection look, over pieces in one process and on MPI ranks (``_stop_mpi.py``), the
temporal tracer that does not stop part way, and VTK's abort flag in Tack's VTK
algorithms."""

import os
import sys
import threading

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import Stopped, check_stop, stop_when, stopping

# The quick tier takes all but the MPI case (two runs of mpiexec, 10 s).

SEEDS = np.array([[1.5, 1.0, 0.2], [0.4, 1.2, 0.5], [1.0, 0.3, 0.1]], np.float32)


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


def helix():
    """A velocity turning about (1, 1) and rising, as ``test_particles_across_pieces``'."""
    grid = td.uniform_grid((21, 21, 21), spacing=(0.1, 0.1, 0.1))
    x = grid.positions()
    v = np.stack([-(x[:, 1] - 1), x[:, 0] - 1, np.full(len(x), 0.3)], 1).astype(np.float32)
    grid.fields["v"] = td.Field(td.H1(grid), tack.array(v, tack.vec3()))
    return grid


class Countdown:
    """Says stop once it has been asked ``n`` times; counts every question."""

    def __init__(self, n):
        self.n = n
        self.asked = 0

    def __call__(self):
        self.asked += 1
        return self.asked > self.n


def launch_in_steps(monkeypatch, steps=4):
    """Advection in launches of ``steps`` steps on the CPU too, as on a GPU."""
    from tack.dataset.algorithms import _advection

    monkeypatch.setattr(_advection, "_CHUNKED_ON_CPU", True)
    monkeypatch.setattr(_advection, "_FIRST_STEPS", steps)
    monkeypatch.setattr(_advection, "_GROWTH", 1)
    monkeypatch.setattr(_advection, "_LAUNCH_SECONDS", 0.0)


@pytest.fixture
def launches(monkeypatch):
    launch_in_steps(monkeypatch)


@pytest.mark.quick
def test_streamlines_stop_between_launches(launches):
    grid = helix()
    whole = td.streamlines(grid, "v", SEEDS, 0.02, 200)
    ask = Countdown(3)
    with stop_when(ask), pytest.raises(Stopped):
        td.streamlines(grid, "v", SEEDS, 0.02, 200)
    assert ask.asked == 4  # three launches, then stopped
    # Nothing is left set: the same call runs to the end afterwards.
    again = td.streamlines(grid, "v", SEEDS, 0.02, 200)
    np.testing.assert_array_equal(again.positions(), whole.positions())


@pytest.mark.quick
def test_stop_before_single_cpu_launch():
    with stop_when(lambda: True), pytest.raises(Stopped):
        td.advect(helix(), "v", SEEDS, 0.02, 200)


@pytest.mark.quick
def test_advect_stops_between_launches(launches):
    grid = helix()
    ask = Countdown(2)
    with stop_when(ask), pytest.raises(Stopped):
        td.advect(grid, "v", SEEDS, 0.02, 200)
    assert ask.asked == 3


@pytest.mark.quick
def test_a_function_that_never_says_stop_changes_nothing(launches):
    grid = helix()
    whole = td.streamlines(grid, "v", SEEDS, 0.02, 200)
    ask = Countdown(10**9)
    with stop_when(ask):
        watched = td.streamlines(grid, "v", SEEDS, 0.02, 200)
    np.testing.assert_array_equal(watched.positions(), whole.positions())
    assert ask.asked > 10


@pytest.mark.quick
def test_streamlines_over_pieces_stop_between_rounds():
    pieces = td.split(helix(), (2, 2, 2), ghost_layers=1)
    ask = Countdown(0)
    with stop_when(ask), pytest.raises(Stopped):
        td.streamlines(pieces, "v", SEEDS, 0.02, 200)
    assert ask.asked == 1  # stopped at the first round
    assert len(td.streamlines(pieces, "v", SEEDS, 0.02, 200)) == 8


@pytest.mark.quick
def test_pieces_in_one_process_stop_between_launches(launches):
    pieces = td.split(helix(), (2, 2, 2), ghost_layers=1)
    ask = Countdown(2)
    with stop_when(ask), pytest.raises(Stopped):
        td.advect(pieces, "v", SEEDS, 0.02, 200)
    assert ask.asked == 3  # the first round's question, a launch, then a stop


@pytest.mark.quick
def test_a_tracers_update_is_not_stopped_part_way():
    grid = helix()
    tracer, watched = td.Advection("v", SEEDS), td.Advection("v", SEEDS)
    for t in (0.0, 0.5):
        grid.time = t
        alone = tracer.update(grid)
        with stop_when(lambda: True):
            seen = watched.update(grid)
    np.testing.assert_array_equal(seen.positions(), alone.positions())


@pytest.mark.quick
def test_stop_when_is_per_thread_and_nests():
    seen = []
    with stop_when(lambda: True):
        assert stopping()
        with pytest.raises(Stopped):
            check_stop()
        with stop_when(None):
            assert not stopping()
            check_stop()
        assert stopping()
        thread = threading.Thread(target=lambda: seen.append(stopping()))
        thread.start()
        thread.join()
    # Python 3.14 can copy the parent context into newly started threads.
    inherits = bool(getattr(sys.flags, "thread_inherit_context", False))
    assert not stopping() and seen == [inherits]


def test_mpi_ranks_stop_together(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_stop_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and run.stdout.count("ok:") == 1, run.stdout + run.stderr


def stop_on_ranks(world, stoppers):
    """Advection over this rank's share of eight pieces, launches of a few steps, the
    callers on the ranks ``stoppers`` saying stop at their second question: what this
    rank saw, ``(raised, questions asked)``, then how many particles the same run,
    unwatched, leaves on this rank afterwards. A rank asked between its launches
    would stop there alone, at the first launch after the first round."""
    every = list(td.split(helix(), (2, 2, 2), ghost_layers=1))
    mine = np.array_split(np.arange(len(every)), world.size)[world.rank]
    pieces = td.PartitionedDataSet([every[i] for i in mine], world)
    seeds = np.array_split(SEEDS, world.size)[world.rank]
    ask = Countdown(1 if world.rank in stoppers else 10**9)
    try:
        with stop_when(ask):
            td.advect(pieces, "v", seeds, 0.02, 200)
        raised = False
    except Stopped:
        raised = True
    after = td.advect(pieces, "v", seeds, 0.02, 200)
    return raised, ask.asked, sum(piece.num_points for piece in after)


@pytest.mark.quick
def test_vtks_abort_stops_a_tack_algorithm(launches):
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm

    from tack.interop.vtk import algorithms as ta
    from tack.interop.vtk import dataset_to_vtk

    image = dataset_to_vtk(helix())
    lines = ta.Streamlines(field="v", seeds=SEEDS, step_size=0.02, steps=200)
    lines.SetInputDataObject(0, image)
    lines.SetAbortExecute(1)
    lines.Update()
    out = lines.GetOutputDataObject(0)
    assert lines.error is None  # a stop is not an error
    assert out.GetNumberOfPoints() == 0
    assert lines.GetOutputInformation(0).Get(vtkAlgorithm.ABORTED()) == 1
    # Cleared, it runs again (VTK reruns an aborted output) and completely.
    lines.SetAbortExecute(0)
    lines.Update()
    assert lines.GetOutputDataObject(0).GetNumberOfPoints() > 100
    assert lines.GetOutputInformation(0).Get(vtkAlgorithm.ABORTED()) == 0


@pytest.mark.quick
def test_an_abort_upstream_reaches_a_tack_algorithm(launches):
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from vtkmodules.vtkFiltersCore import vtkPassThrough

    from tack.interop.vtk import algorithms as ta
    from tack.interop.vtk import dataset_to_vtk

    source = vtkPassThrough(input_data=dataset_to_vtk(helix()))
    lines = ta.Streamlines(field="v", seeds=SEEDS, step_size=0.02, steps=200)
    lines.SetInputConnection(source.GetOutputPort())
    source.Update()
    source.SetAbortExecuteAndUpdateTime()
    lines.Modified()
    lines.Update()
    assert lines.GetOutputDataObject(0).GetNumberOfPoints() == 0
    source.SetAbortExecute(0)
    lines.Update()
    assert lines.GetOutputDataObject(0).GetNumberOfPoints() > 100


@pytest.mark.quick
def test_a_callers_stop_reaches_a_tack_algorithm(launches):
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm

    from tack.interop.vtk import algorithms as ta
    from tack.interop.vtk import dataset_to_vtk

    lines = ta.Streamlines(field="v", seeds=SEEDS, step_size=0.02, steps=200)
    lines.SetInputDataObject(0, dataset_to_vtk(helix()))
    ask = Countdown(2)
    with stop_when(ask):  # the caller's, around the pipeline's update
        lines.Update()
    assert ask.asked == 3 and lines.error is None
    assert lines.GetOutputDataObject(0).GetNumberOfPoints() == 0
    assert lines.GetOutputInformation(0).Get(vtkAlgorithm.ABORTED()) == 1
    lines.Update()        # VTK runs an aborted output again
    assert lines.GetOutputDataObject(0).GetNumberOfPoints() > 100
    assert lines.GetOutputInformation(0).Get(vtkAlgorithm.ABORTED()) == 0


@pytest.mark.quick
def test_a_tack_algorithm_stops_between_pieces():
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from tack.interop.vtk import algorithms as ta

    pieces = td.split(helix(), (2, 1, 1))
    shrink = ta.Shrink()
    ask = Countdown(1)
    with stop_when(ask), pytest.raises(Stopped):
        shrink.execute(pieces)
    assert ask.asked == 2  # the first piece computed, then stopped before the second
    assert len(shrink.execute(pieces)) == 2


@pytest.mark.quick
def test_distributed_piece_computation_defers_local_stop_checks():
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from vtkmodules.vtkCommonDataModel import vtkMultiBlockDataSet

    from tack.interop.vtk import algorithms as ta
    from tack.interop.vtk import dataset_to_vtk

    class CheckInside(ta.TackAlgorithm):
        def compute(self, data):
            check_stop()
            return data

    pieces = td.PartitionedDataSet([helix()])
    pieces.world.size = 2
    tree = vtkMultiBlockDataSet()
    tree.SetBlock(0, dataset_to_vtk(pieces[0]))
    algorithm = CheckInside(world=pieces.world)
    with stop_when(lambda: True):
        assert algorithm.execute(pieces)[0] is pieces[0]
        assert algorithm(tree).GetBlock(0).GetNumberOfPoints() == pieces[0].num_points
        assert algorithm.error is None
        assert stopping()
