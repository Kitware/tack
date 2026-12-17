# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``threshold``: the cells whose ``field`` lies in ``[lower, upper]``, with only the points they use."""

import tack
from tack import arrays
from tack.dataset.algorithms._common import _field, _in_unit_of, _inward, _with_basis
from tack.dataset.algorithms._extract import _keep_cells
from tack.dataset.spaces import H1, L2, Constant
from tack.runtime.dispatch import on_inputs_device

__all__ = ['threshold']


@tack.kernel
def _keep_by_corners(cells, u, lower, upper, all_points, keep):
    for c in cells:
        inside = 0
        for j in range(cells.NUM_POINTS):
            v = u.corner_value(c, j)
            if lower <= v and v <= upper:
                inside += 1
        ok = 0
        if all_points == 1:
            if inside == cells.NUM_POINTS:
                ok = 1
        elif inside > 0:
            ok = 1
        keep[cells.entity_id(c)] = ok


@on_inputs_device
def threshold(data, field, lower, upper, all_points=True, fields=None, subdivision=None,
              tolerance=None, level=None, level_field=False):
    """Keeps the cells whose field lies in ``[lower, upper]``, with only the points they use.

    A cell field (``Constant``, values on cells) keeps a cell by its value; a
    field with a basis (``H1``, ``L2``) or values on points by its values at
    the cell's corners. The result's cells keep their shapes and order; its
    points are the used ones, renumbered in order. Every field it can carry
    comes along: point fields gathered to the kept points, cell fields to the
    kept cells, ``L2`` fields (and an ``L2`` geometry) block by block, keeping
    each cell's order. Fields on faces and edges, which the new topology
    derives afresh, are left behind.

    On a polyhedral topology the kept cells keep their faces, stored once and
    numbered in their old order, so values on faces come along. A face whose
    side-0 cell is dropped is turned around for its remaining cell, and its
    oriented values (``Values(..., "faces", oriented=True)``) are negated. A
    polygonal topology's kept polygons keep their loops, and a polyline
    topology's polylines their chains; their facets' values, whose numbering
    is derived afresh, are left behind.

    A curved geometry or a field above order 1 (or ``subdivision`` above 1, or
    a ``tolerance``) is thresholded through subdivision: the cells whose
    field's Bernstein bound lies in the range stay as they are (curved, their
    fields of any order), and the sub-cells of the others whose bound meets
    it are thresholded, each cut into ``subdivision`` lattice steps.

    Of an ``AMRDataSet`` (``field`` by name), it runs over the box set: every
    box at once, refined cells left out.

    Of an ``OctreeDataSet`` (``field`` by name), the trees are kept and the
    leaves whose value is not in the range (NaN included) are hidden
    (``HIDDENCELL``), as ``vtkHyperTreeGridThreshold`` masks them: an octree, not
    a mesh of the kept leaves.

    Parameters
    ----------
    data : DataSet, AMRDataSet or OctreeDataSet
        The dataset.
    field : Field or str or tuple
        A scalar field on the points or cells, or its key.
    lower : float
        The range's lower end, itself in the range.
    upper : float
        The range's upper end, itself in the range.
    all_points : bool, optional
        Whether all of a cell's corner values must be in range (default
        true), or any (VTK's ``AllScalars`` off).
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.
    subdivision : int, optional
        The lattice steps a cell is cut into along each axis; by default the
        largest order of the field and the geometry.
    tolerance : float or quantity, optional
        In the field's unit: the fewest steps whose estimated error is within
        it, in place of ``subdivision``.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.
    level_field : bool, optional
        Of an ``AMRDataSet``, whether to give each kept cell its level, a cell
        field ``level`` (default false).

    Returns
    -------
    DataSet, PartitionedDataSet or OctreeDataSet
        The cells kept. Through subdivision,
        ``PartitionedDataSet([whole, part])``: the cells kept whole and the
        threshold of the sub-cells. Of an ``AMRDataSet``, one dataset; over MPI
        ranks a ``PartitionedDataSet`` of one a rank. Of an ``OctreeDataSet``,
        the octree with leaves hidden.

    Raises
    ------
    ValueError
        If ``level`` or ``level_field`` is given for a dataset that is not an
        ``AMRDataSet``, or ``subdivision`` and ``tolerance`` are both given.
    TypeError
        If the field is not scalar, or not on the points or cells.
    """
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.octree import OctreeDataSet

    if isinstance(data, OctreeDataSet):
        if not all_points or subdivision is not None or tolerance is not None or \
                level is not None or level_field:
            raise ValueError("an octree's threshold takes the field, its range and fields= "
                             "alone: its values are on its nodes")
        from tack.dataset.algorithms.octrees import _threshold
        return _threshold(data, field, lower, upper, fields)
    if isinstance(data, AMRDataSet):
        from tack.dataset.box_set import box_set, field_keys
        from tack.dataset.partitioned import PartitionedDataSet

        fields = field_keys(fields)             # one name is a field, not its letters
        if level_field and fields is not None and "level" not in fields:
            fields = [*fields, "level"]
        out = threshold(box_set(data, None, level, level_field, _collective=True), field,
                        lower, upper, all_points, fields, subdivision, tolerance)
        return PartitionedDataSet([out], data.world) if data.world.size > 1 else out
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    lower, upper = (_in_unit_of(_field(data, field), v, "threshold's bounds")
                    for v in (lower, upper))
    field = _field(data, field)
    if arrays.width_of(field.values):
        raise TypeError("threshold needs a scalar field")
    lower, upper = _inward(lower, upper, field)
    field = _with_basis(data, field)
    space = field.space
    if not space.interpolated or space.on not in ("cells", "points"):
        raise TypeError(f"threshold needs a field on the points or cells, not {space!r}")
    from tack.dataset.algorithms.subdivide import split_by_range, subdivides

    by_cells = isinstance(space, Constant) or (space.on == "cells" and not space.evaluated
                                               and not isinstance(space, (H1, L2)))
    if not by_cells and getattr(data.topology, "reference_cells", True) and (
            subdivides(data, field) or tolerance is not None
            or (subdivision is not None and subdivision > 1)):
        from tack.dataset.ghosts import visible

        data, field = visible(data, field)
        if tolerance is not None:
            tolerance = _in_unit_of(field, tolerance, "threshold's tolerance")
        return split_by_range(
            data, field, lower, upper, subdivision, tolerance, fields,
            lambda refined, name, carried: threshold(refined, name, lower, upper, all_points,
                                                      carried))
    return _keep_cells(data, _threshold_flags(data, field, lower, upper, all_points), fields)


def _threshold_flags(data, field, lower, upper, all_points):
    """Each cell's 1 or 0: whether ``threshold`` keeps it."""
    field = _field(data, field)
    if not getattr(data.topology, "reference_cells", True) and not data.topology.mixed:
        return _polyhedral_flags(data, field, lower, upper, all_points)
    keep = tack.empty((data.num_cells,), tack.i32)
    values = None
    for group in data.launch_groups("cells", [field]):
        if not group.count:
            continue
        if group.shape.REFERENCE:
            _keep_by_corners(data.domain_view("cells", group), field.view(group), lower,
                             upper, 1 if all_points else 0, keep)
        else:
            # Polyhedra beside shaped cells: whole cells, by their points or values.
            if values is None:
                values = arrays.materialize(field.values)
            _polyhedral_keep(data.domain_view("cells", group), values, lower, upper,
                             1 if isinstance(field.space, Constant) else 0,
                             1 if all_points else 0, keep)
    return keep


@tack.kernel
def _polyhedral_keep(cells, values, lower, upper, by_cells, all_points, keep):
    for c in cells:
        e = cells.entity_id(c)
        ok = 0
        if by_cells == 1:
            v = values[e]
            if lower <= v and v <= upper:
                ok = 1
        else:
            inside = 0
            n = cells.num_points(c)
            for j in range(n):
                v = values[cells.point_id(c, j)]
                if lower <= v and v <= upper:
                    inside += 1
            if all_points == 1:
                if inside == n:
                    ok = 1
            elif inside > 0:
                ok = 1
        keep[e] = ok


def _polyhedral_flags(data, field, lower, upper, all_points):
    """``threshold``'s cells of a polyhedral or polygonal topology (whole cells; their
    faces are kept once and numbered in their old order, points compacted)."""

    by_cells = isinstance(field.space, Constant)
    values = arrays.materialize(field.values)
    n = data.num_cells
    keep = tack.empty((n,), tack.i32)
    for group in data.launch_groups("cells", []):
        if group.count:
            _polyhedral_keep(data.domain_view("cells", group), values, lower, upper,
                             1 if by_cells else 0, 1 if all_points else 0, keep)
    return keep
