# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``streamlines``: the paths of ``advect``'s particles, as Viskores' Streamline: one polyline per seed."""

import tack
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids
from tack.dataset.algorithms._advection import _parameters, _run
from tack.dataset.algorithms._common import _time_unit
from tack.dataset.dataset import DataSet, Field
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['streamlines']


@tack.kernel
def _paths(trace, trace_times, lengths, starts, capacity, points, times):
    # Each path's points in order.
    for q in range(lengths.shape[0]):
        first = starts[q]
        for k in range(lengths[q]):
            points[first + k] = trace[q * capacity + k]
            times[first + k] = trace_times[q * capacity + k]


@tack.kernel
def _moved(lengths, flags):
    # A path of two points or more is a line.
    for q in range(lengths.shape[0]):
        flags[q] = 1 if lengths[q] > 1 else 0


@tack.kernel
def _moved_paths(flags, slots, lengths, kept, seed_of, line_lengths):
    for q in range(flags.shape[0]):
        if flags[q] == 1:
            kept[slots[q]] = q
            seed_of[slots[q]] = q
            line_lengths[slots[q]] = lengths[q]


@tack.kernel
def _chains(kept, starts, lengths, line_offsets, line_points):
    # A polyline per path that moved, through its points in order.
    for i in range(kept.shape[0]):
        q = kept[i]
        for k in range(lengths[q]):
            line_points[line_offsets[i] + k] = starts[q] + k


@on_inputs_device
def streamlines(data, field, seeds, step_size, steps, integrator="rk4", locator=None,
                step_unit="time", tolerance=None, min_step=None, max_step=None,
                max_length=None, neighbors=False, terminal_speed=None):
    """Traces the paths of ``advect``'s particles, as Viskores' Streamline.

    Each seed's positions after every step, the seed first, make one
    polyline per seed. Over a ``PartitionedDataSet``, paths cross from piece
    to piece, each piece holding the stretches it traced.

    Of an ``AMRDataSet`` (image boxes, no ghost layers), the particles go
    through every level at once, each step's velocity the finest box's at
    that point, as VTK's ``vtkAMRInterpolatedVelocityField`` takes it: one
    launch, with no handoff from box to box. Over MPI ranks each rank
    advects through its own boxes and a halo of the others' (received once,
    while their values are unchanged), and a particle goes to the rank of
    the finest box holding it, the path one process's wherever a step stays
    within the halo. With ghost layers, advect ``amr._as_pieces()``.

    Parameters
    ----------
    data : DataSet, PartitionedDataSet or AMRDataSet
        The dataset.
    field : Field or str or tuple
        The velocity, a 3-vector field or its key, as ``advect`` takes it.
    seeds : numpy.ndarray or tack.Array
        The starting positions: an ``(n, 3)`` array, or a Tack array of
        3-vectors.
    step_size : float or quantity
        The step, in ``step_unit``; RK45's first step.
    steps : int
        The most steps a path takes, at least 1.
    integrator : str, optional
        ``"rk4"`` (default), ``"euler"`` or ``"rk45"``, which adapts the step,
        as VTK's ``vtkStreamTracer`` with its RK45 (Cash-Karp,
        ``vtkRungeKutta45``).
    locator : CellLocator, optional
        A locator of ``data`` to reuse; not with an ``AMRDataSet``.
    step_unit : str, optional
        What ``step_size`` measures: ``"time"`` (default, as Viskores steps),
        or ``"length"``, an arc length along the path: the particle follows
        the velocity's direction, as VTK's ``vtkStreamTracer`` does by
        default, so slow flow takes as long steps as fast, and
        ``steps * step_size`` is the longest path. ``time`` is the time the
        particle takes either way.
    tolerance : float or quantity, optional
        RK45's largest error estimate of a step, a distance in the spatial
        unit (default 1e-6); a step above it is tried again smaller.
    min_step : float or quantity, optional
        RK45's shortest step, in ``step_unit``, taken whatever its error; by
        default a fiftieth of ``step_size`` (VTK's ratio).
    max_step : float or quantity, optional
        RK45's longest step, in ``step_unit``; by default twice
        ``step_size``. Each accepted step proposes the next, between the two.
    max_length : float or quantity, optional
        The length after which a path stops (any integrator), its last step
        landing on it in the length unit.
    neighbors : bool, optional
        Whether to walk from the cell a particle was last found in, across
        the faces it lies beyond, before searching the locator's bins
        (default false), as ``advect`` does.
    terminal_speed : float or quantity, optional
        The speed, in the velocity's unit (as ``vtkStreamTracer``'s), at or
        below which a path ends at its first point there, so a path stops
        where the flow does instead of wandering through near-still fluid.

    Returns
    -------
    DataSet or PartitionedDataSet
        The paths, a ``PolylineTopology``, with ``seed`` (which seed's path) on
        the cells and ``time`` on the points. A seed that takes no step has a
        point and no line. Over pieces, or an ``AMRDataSet`` over ranks, each
        rank's stretches, as a ``PartitionedDataSet``.

    Raises
    ------
    ValueError
        If ``integrator`` or ``step_unit`` is none of its values; the RK45
        parameters are given to another integrator or are out of order; or
        ``steps``, ``max_length`` or ``terminal_speed`` is out of range; or
        ``locator`` is given with an ``AMRDataSet`` or was built for another
        topology or geometry.
    TypeError
        If the velocity is not a field of 3-vectors that advection reads, the
        geometry is not ``H1``, or an ``AMRDataSet``'s velocity is not given
        by name.
    NotImplementedError
        If the topology is of polylines or lines, or an ``AMRDataSet`` has
        ghost layers, boxes other than axis-aligned images on one device (a
        rank), or a velocity other than on points (linear) or cells, or (over
        ranks) boxes of more than one element type, origin or unit.
    """
    # A step as a time ("0.5 s") is in the spatial unit over the velocity's; as
    # a length ("1 mm"), in the spatial unit.
    if step_unit not in ("time", "length"):
        raise ValueError(f"step_unit is 'time' or 'length', not {step_unit!r}")
    from tack.dataset.partitioned import PartitionedDataSet

    if isinstance(data, PartitionedDataSet):
        from tack.dataset.algorithms._particles import streamlines_pieces
        return streamlines_pieces(data, field, seeds, step_size, steps, integrator, step_unit,
                                  neighbors, tolerance=tolerance, min_step=min_step,
                                  max_step=max_step, max_length=max_length,
                                  terminal_speed=terminal_speed)

    mesh = by_id = None
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet) and data.world.size > 1:
        # Over ranks, each rank through its boxes and a halo of the others', particles
        # routed to the rank of the finest leaf holding them (_amr_advection).
        from tack.dataset.algorithms._amr_advection import across_ranks
        from tack.dataset.algorithms._particles import streamlines_pieces

        # The rounds check the velocity and resolve the step on one box a rank; the
        # hierarchy's boxes are checked alike by across_ranks.
        first = next(iter(data), None)
        one = PartitionedDataSet([] if first is None else [first[1]], data.world)
        return streamlines_pieces(
            one, field, seeds, step_size, steps, integrator, step_unit, neighbors,
            through=across_ranks(data, field, locator), tolerance=tolerance,
            min_step=min_step, max_step=max_step, max_length=max_length,
            terminal_speed=terminal_speed)
    if isinstance(data, AMRDataSet):
        # Through every level at once (_amr_advection): the hierarchy's search finds
        # the finest leaf holding each point, the velocity read from the joined
        # arrays; a box stands for the frame, the element type and the units.
        from tack.dataset.algorithms._amr_advection import hierarchy_mesh

        data, mesh, by_id = hierarchy_mesh(data, field, locator)
    step_size, tolerance, min_step, max_step, max_length, terminal_speed = _parameters(
        data, field, step_unit, "streamlines", step_size, tolerance, min_step, max_step,
        max_length, terminal_speed)
    adaptive = {"tolerance": tolerance, "min_step": min_step, "max_step": max_step,
                "max_length": max_length, "terminal_speed": terminal_speed}
    # Hidden and refined cells are left out by the search (_run, masked_marks).
    from tack.dataset.polyhedra import PolylineTopology

    _, _, _, _, (trace, trace_times), lengths, capacity, _ = _run(
        data, field, seeds, step_size, steps, integrator, locator, record=True, unit=step_unit,
        neighbors=neighbors, mesh=mesh, by_id=by_id, **adaptive)
    # Everything is chosen and numbered on the device; only counts come back.
    m = int(lengths.shape[0])
    idt = ids.for_output(data, m * capacity)
    starts = tack.empty((m,), idt)
    total = exclusive_scan(lengths, starts, m) if m else 0
    points = tack.empty((total,), tack.vec(3, data.dtype))
    point_times = tack.empty((total,), data.dtype)
    if m:
        _paths(trace, trace_times, lengths, starts, capacity, points, point_times)
    # The paths that moved, their points numbered as they are, make the chains.
    flags = tack.empty((m,), tack.i32)
    slots = tack.empty((m,), idt)
    if m:
        _moved(lengths, flags)
    lines = exclusive_scan(flags, slots, m) if m else 0
    kept = tack.empty((lines,), idt)
    seed_of = tack.empty((lines,), tack.i32)
    line_lengths = tack.empty((lines,), idt)
    if lines:
        _moved_paths(flags, slots, lengths, kept, seed_of, line_lengths)
    line_offsets = tack.empty((lines + 1,), idt)
    length = exclusive_scan(line_lengths, line_offsets, lines, close=True)
    line_points = tack.empty((length,), idt)
    if lines:
        _chains(kept, starts, lengths, line_offsets, line_points)
    topology = PolylineTopology(line_offsets, line_points, num_points=total, id_dtype=idt)
    out = DataSet(topology, points, **data._frame())
    out.fields["seed"] = Field(Values(out, "cells"), seed_of)
    out.fields["time"] = Field(Values(out, "points"), point_times, _time_unit(data, field))
    return out
