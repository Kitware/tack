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
    """The paths of ``advect``'s particles, as Viskores' Streamline: each seed's
    positions after every step, the seed first, as one polyline per seed
    (a ``PolylineTopology``), with ``seed`` (which seed's path) on the cells and
    ``time`` on the points. A seed that takes no step has a point and no line.
    The arguments are ``advect``'s.

    ``step_unit`` is what ``step_size`` measures (``advect``'s too): ``"time"``
    (the default, as Viskores steps), or ``"length"``, an arc length along the
    path: the particle follows the velocity's direction, as VTK's
    ``vtkStreamTracer`` does by default, so slow flow takes as long steps as
    fast, and ``steps * step_size`` is the longest path. ``time`` is the time
    the particle takes either way.

    ``integrator="rk45"`` adapts the step, as VTK's ``vtkStreamTracer`` with its
    RK45 (Cash-Karp, ``vtkRungeKutta45``): ``step_size`` is the first step, a
    step whose error estimate exceeds ``tolerance`` (a distance, in the spatial
    unit; 1e-6 by default) is tried again smaller, and each accepted step
    proposes the next, between ``min_step`` and ``max_step`` (by default a
    fiftieth of ``step_size`` and twice it, VTK's ratios), in ``step_unit``. A
    step at ``min_step`` is taken whatever its error. ``max_length`` (any
    integrator) stops a path that has gone that far, its last step landing on
    it in the length unit; ``terminal_speed`` (in the velocity's unit, as
    ``vtkStreamTracer``'s) ends a path at its first point where the speed is at
    or below it, so a path stops where the flow does instead of wandering
    through near-still fluid.

    Over a ``PartitionedDataSet`` (``field`` by name, or an object whose
    ``on(piece)`` gives each piece's field, as a field expression does), paths cross from piece to
    piece, each piece holding the stretches it traced.

    Of an ``AMRDataSet`` (``field`` by name; image boxes, no ghost layers), the
    particles go through every level at once, each step's velocity the finest box's at
    that point, as VTK's ``vtkAMRInterpolatedVelocityField`` takes it: one launch, with
    no handoff from box to box. Over MPI ranks each rank advects through its own boxes
    and a halo of the others' (received once, while their values are unchanged), and
    a particle goes to the rank of the finest box holding it, the path one process's
    wherever a step stays within the halo; the result is each rank's stretches, as over pieces. (With
    ghost layers, advect ``amr._as_pieces()``.) ``locator`` does not apply."""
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
        return streamlines_pieces(one, field, seeds, step_size, steps, integrator, step_unit, neighbors,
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
