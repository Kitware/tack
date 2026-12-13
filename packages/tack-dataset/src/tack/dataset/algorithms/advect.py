# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``advect``: seeds moved through the velocity ``field`` (a 3-vector field or its name: point data, or cell data) by up to ``steps`` fixed steps of ``step_size``, as Viskores' ParticleAdvection: a dataset of the particles where they stopped, one vertex cell each, with ``steps`` (taken), ``time`` and ``status`` (the bits ``SUCCESS``, ``TERMINATE``, ``SPATIAL_BOUNDS``, ``TOOK_ANY_STEPS``, ``ZERO_VELOCITY``). ``seeds`` is an ``(n, 3)`` array or a field of 3-vectors; ``integrator`` ``"rk4"`` or ``"euler"``; ``locator`` reuses a ``CellLocator`` of ``data``."""

import numpy as np

from tack.dataset.algorithms._advection import ParticleStatus, _parameters, _run
from tack.dataset.algorithms._common import _time_unit
from tack.dataset.algorithms._extract import _vertices
from tack.dataset.dataset import DataSet, Field
from tack.dataset.partitioned import PartitionedDataSet
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['ParticleStatus', 'advect']


@on_inputs_device
def advect(data, field, seeds, step_size, steps, integrator="rk4", locator=None,
           step_unit="time", tolerance=None, min_step=None, max_step=None, max_length=None,
           neighbors=False, terminal_speed=None):
    """Moves seeds through a velocity field, as Viskores' ParticleAdvection.

    Over a ``PartitionedDataSet`` particles cross from piece to piece, in
    rounds: each goes to the lowest piece one of whose own cells (not a
    ghost) holds it, steps until it leaves that piece, and is handed on,
    until none is in flight on any rank.

    Of an ``AMRDataSet`` (image boxes, no ghost layers), the particles go
    through every level at once, each step's velocity the finest box's at
    that point, as VTK's ``vtkAMRInterpolatedVelocityField`` takes it: one
    launch, with no handoff from box to box. Over MPI ranks each rank
    advects through its own boxes and a halo of the others' (received once,
    while their values are unchanged), and a particle goes to the rank of
    the finest leaf holding it. With ghost layers, advect
    ``amr._as_pieces()``.

    Parameters
    ----------
    data : DataSet, PartitionedDataSet or AMRDataSet
        The dataset.
    field : Field or str or tuple
        The velocity, a 3-vector field or its key: point data, cell data, or
        a field of any order or ``L2``, on a straight or curved geometry. Over
        a ``PartitionedDataSet`` or an ``AMRDataSet`` by name, or (over
        pieces) an object whose ``on(piece)`` gives each piece's field, as a
        field expression does.
    seeds : numpy.ndarray, tack.Array or DataSet
        The starting positions: an ``(n, 3)`` array, or a Tack array of
        3-vectors; or, but over a ``PartitionedDataSet`` or an ``AMRDataSet``
        over ranks, what ``advect`` returned, whose particles go on from
        where they stopped.
    step_size : float or quantity
        The step, in ``step_unit``; RK45's first step.
    steps : int
        The most steps a particle takes, at least 1.
    integrator : str, optional
        ``"rk4"`` (default), ``"euler"`` or ``"rk45"`` (adaptive steps, as
        VTK's ``vtkStreamTracer`` with its RK45, Cash-Karp).
    locator : CellLocator, optional
        A locator of ``data`` to reuse; not with an ``AMRDataSet``.
    step_unit : str, optional
        What ``step_size`` measures: ``"time"`` (default, as Viskores steps),
        or ``"length"``, an arc length along the path: the particle follows
        the velocity's direction, as VTK's ``vtkStreamTracer`` does by
        default, so slow flow takes as long steps as fast, and
        ``steps * step_size`` is the longest path.
    tolerance : float or quantity, optional
        RK45's largest error estimate of a step, a distance in the spatial
        unit (default 1e-6); a step above it is tried again smaller.
    min_step : float or quantity, optional
        RK45's shortest step, in ``step_unit``, taken whatever its error;
        by default a fiftieth of ``step_size`` (VTK's ratio).
    max_step : float or quantity, optional
        RK45's longest step, in ``step_unit``; by default twice
        ``step_size``.
    max_length : float or quantity, optional
        The length after which a path stops, its last step landing on it in
        the length unit.
    neighbors : bool, optional
        Whether to try the face neighbours of the cell a particle was last
        found in before searching the locator's bins (default false): the
        same particles, bit for bit, in about half the time on large meshes,
        for a table of six ids a cell kept with the locator
        (``CellLocator.cell_neighbors``). On an image or a rectilinear grid it
        changes nothing.
    terminal_speed : float or quantity, optional
        The speed, in the velocity's unit, at or below which a particle stops
        before another step, the seed included (``SLOW_SPEED``; VTK's
        ``vtkStreamTracer``'s).

    Returns
    -------
    DataSet or PartitionedDataSet
        The particles where they stopped, one vertex cell each, with
        ``steps`` (taken, the earlier calls' too for seeds ``advect``
        returned), ``time`` and ``status`` (``ParticleStatus`` bits). A
        ``seed`` point field on the seeds comes along. Of an ``AMRDataSet``
        over ranks, each rank's holds the endpoints its leaves own and the
        particles that left the domain from that rank.

    Raises
    ------
    ValueError
        If ``integrator`` or ``step_unit`` is none of its values; the RK45
        parameters are given to another integrator or are out of order; or
        ``steps``, ``max_length`` or ``terminal_speed`` is out of range;
        seeds given as a dataset lack ``steps``, ``time`` or ``status``; or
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

    Notes
    -----
    A particle that stopped -- its steps done, at zero velocity, or outside --
    stays as it is when given again. Each particle is one thread that takes
    all its steps, so on a GPU a few seeds use a few threads of a device
    built for thousands, each slower than a CPU core: below a few thousand
    seeds a CPU copy of the mesh is faster (the Visualization Guide's
    "Integrate a steady velocity field").
    """
    # A step as a time ("0.5 s") is in the spatial unit over the velocity's; as a
    # length ("1 mm"), in the spatial unit.
    if step_unit not in ("time", "length"):
        raise ValueError(f"step_unit is 'time' or 'length', not {step_unit!r}")
    if isinstance(data, PartitionedDataSet):
        from tack.dataset.algorithms._particles import advect_pieces
        return advect_pieces(data, field, seeds, step_size, steps, integrator, step_unit,
                             neighbors, tolerance=tolerance, min_step=min_step,
                             max_step=max_step, max_length=max_length,
                             terminal_speed=terminal_speed)

    mesh = by_id = None
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet) and data.world.size > 1:
        # Over ranks, each rank through its boxes and a halo of the others', particles
        # routed to the rank of the finest leaf holding them (_amr_advection).
        from tack.dataset.algorithms._amr_advection import across_ranks
        from tack.dataset.algorithms._particles import advect_pieces

        # The rounds check the velocity and resolve the step on one box a rank; the
        # hierarchy's boxes are checked alike by across_ranks.
        first = next(iter(data), None)
        one = PartitionedDataSet([] if first is None else [first[1]], data.world)
        return advect_pieces(
            one, field, seeds, step_size, steps, integrator, step_unit, neighbors,
            through=across_ranks(data, field, locator), tolerance=tolerance,
            min_step=min_step, max_step=max_step, max_length=max_length,
            terminal_speed=terminal_speed)
    if isinstance(data, AMRDataSet):
        # Through every level at once, as streamlines goes: a box stands for the
        # frame, the element type and the units.
        from tack.dataset.algorithms._amr_advection import hierarchy_mesh

        data, mesh, by_id = hierarchy_mesh(data, field, locator)
    step_size, tolerance, min_step, max_step, max_length, terminal_speed = _parameters(
        data, field, step_unit, "advect", step_size, tolerance, min_step, max_step, max_length,
        terminal_speed)
    adaptive = {"tolerance": tolerance, "min_step": min_step, "max_step": max_step,
                "max_length": max_length, "terminal_speed": terminal_speed}
    # Hidden and refined cells are left out by the search (_run, masked_marks).
    seeds, resume, seed_ids = _resumed(seeds, data)
    xs, times, taken, status, _, _, _, _ = _run(data, field, seeds, step_size, steps,
                                                integrator, locator, record=False,
                                                resume=resume, unit=step_unit,
                                                neighbors=neighbors, mesh=mesh, by_id=by_id,
                                                **adaptive)
    out = _vertices(xs, data)                  # the particles stay on the device
    points = Values(out, "points")
    for name, values, unit in (("steps", taken, None), ("time", times, _time_unit(data, field)),
                               ("status", status, None)):
        out.fields[name] = Field(points, values, unit)
    if seed_ids is not None:
        out.fields["seed"] = Field(points, seed_ids.to_device(out.device))
    return out


def _resumed(seeds, data):
    """``seeds`` as positions, and the state to go on from when they are what
    ``advect`` returned: ``(positions, (times, steps, status) or None, seed ids
    or None)``."""
    if not isinstance(seeds, DataSet):
        return seeds, None, None
    missing = [n for n in ("steps", "time", "status") if n not in seeds.fields]
    if missing:
        raise ValueError(f"seeds given as a dataset go on from what advect returned, "
                         f"which has steps, time and status; these have no "
                         f"{', '.join(missing)}")
    resume = tuple(seeds.fields[n].values for n in ("time", "steps", "status"))
    ids = seeds.fields["seed"].values if "seed" in seeds.fields else None
    values = seeds.geometry.values
    if seeds.origin != data.origin:              # positions relative to data's origin
        from tack.dataset.algorithms._moving import _shifted_values

        values = _shifted_values(values, seeds.dtype,
                                 np.asarray(seeds.origin) - np.asarray(data.origin))
    return values, resume, ids
