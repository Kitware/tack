# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``upwind_flux``: the flux of ``field`` carried by a constant ``velocity`` through each face, out of side 0: ``(v . n) * area * u``, ``u`` taken from the upwind side at the face's center -- the side the flow leaves -- as a DG advection scheme does. A boundary face takes its one side's value whichever way the flow goes. ``divergence`` of the result is each cell's net outflow."""

import tack
from tack.arrays import materialize
from tack.dataset import units
from tack.dataset.algorithms._common import _field
from tack.dataset.algorithms._faces import _on_cells
from tack.dataset.algorithms.face_geometry import face_geometry
from tack.dataset.algorithms.traces import traces
from tack.dataset.carry import _like
from tack.dataset.dataset import Field, for_each
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['upwind_flux']


@tack.kernel
def _upwind(faces, t, normals, areas, vx, vy, vz, out):
    for f in faces:
        e = faces.entity_id(f)
        pc = faces.parametric_center()
        vn = normals[e].dot(tack.vec3(vx, vy, vz))
        upwind = t.value(f, 0, pc)
        if vn < 0.0 and faces.num_sides(f) == 2:
            upwind = t.value(f, 1, pc)
        out[e] = vn * areas[e] * upwind


@tack.kernel
def _cell_upwind(faces, values, normals, areas, vx, vy, vz, out):
    for f in faces:
        e = faces.entity_id(f)
        vn = normals[e].dot(tack.vec3(vx, vy, vz))
        cell = faces.side_cell(f, 0)
        if vn < 0.0 and faces.num_sides(f) == 2:
            cell = faces.side_cell(f, 1)
        out[e] = vn * areas[e] * values[cell]


@tack.kernel
def _mean_upwind(faces, values, normals, areas, vx, vy, vz, out):
    for f in faces:
        e = faces.entity_id(f)
        n = faces.num_points(f)
        u = values[faces.point_id(f, 0)]
        for j in range(1, n):
            u += values[faces.point_id(f, j)]
        out[e] = normals[e].dot(tack.vec3(vx, vy, vz)) * areas[e] * (u / n)


@on_inputs_device
def upwind_flux(data, field, velocity):
    """Computes the flux of a field a constant velocity carries through each face.

    It is ``(v . n) * area * u``, ``u`` taken from the upwind side at the
    face's center -- the side the flow leaves -- as a DG advection scheme
    does. A boundary face takes its one side's value whichever way the flow
    goes. ``divergence`` of the result is each cell's net outflow.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset. Of an ``AMRDataSet``, the fluxes are on its box set's
        faces (``amr.box_set()``), each face's two cells read in the box set
        grown by one ghost layer, a sibling's value or the coarser level's
        cell's, so the two copies of a face two sibling boxes share agree.
    field : Field or str or tuple
        The field carried, or its key; of an ``AMRDataSet``, the name of a cell
        field of its boxes.
    velocity : sequence of float or quantity
        The constant velocity, three numbers (with a unit, or unknown).

    Returns
    -------
    Field
        The fluxes out of each face's side 0, a field on faces.

    Raises
    ------
    TypeError
        Of an ``AMRDataSet``, if ``field`` is not the name of a field on its
        boxes' cells.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        return _hierarchy_flux(data, field, velocity)
    field = _field(data, field)
    normals, areas = face_geometry(data)
    out = _like(field.values, data.topology.faces().num_faces)
    velocity, speed = units.number_and_unit(velocity)
    vx, vy, vz = (float(v) for v in velocity)
    if _on_cells(data, field):
        for_each(_cell_upwind, data, "faces", materialize(field.values), normals.values,
                 areas.values, vx, vy, vz, out)
    elif data.topology.mixed:
        # Point data beside polyhedra is order-1 H1, continuous: the upwind side's
        # value at a face's center is either side's, the mean of the face's points
        # (a polygon's fan meets there), so no traces, which hold no polygons.
        for_each(_mean_upwind, data, "faces", materialize(field.values), normals.values,
                 areas.values, vx, vy, vz, out)
    else:
        for_each(_upwind, data, "faces", traces(data, field), normals.values, areas.values,
                 vx, vy, vz, out)
    # (v . n) area u: a velocity given as a bare number leaves it unknown.
    area = units.derived((data.unit, data.topology.dimension - 1))
    return Field(Values(data, "faces", oriented=True), out,
                 units.named(units.derived(field.unit, speed, area)))


def _hierarchy_flux(amr, name, velocity):
    """``upwind_flux`` of an ``AMRDataSet``: on its box set's faces, each face's cells
    read across box faces (``_amr_fluxes.hierarchy_upwind``)."""
    from tack.dataset.algorithms._amr_fluxes import hierarchy_upwind
    from tack.dataset.box_set import box_set

    if not isinstance(name, str):
        raise TypeError(f"upwind_flux of an AMRDataSet takes the name of a cell field of "
                        f"its boxes, not {name!r}")
    data = box_set(amr, [name], _collective=True)
    field = _field(data, name)
    if not _on_cells(data, field):
        raise TypeError(f"upwind_flux of an AMRDataSet carries a cell field; {name!r} is "
                        f"on {field.space!r}")
    velocity, speed = units.number_and_unit(velocity)
    out = hierarchy_upwind(amr, data, name, [float(v) for v in velocity])
    area = units.derived((data.unit, data.topology.dimension - 1))
    return Field(Values(data, "faces", oriented=True), out,
                 units.named(units.derived(field.unit, speed, area)))
