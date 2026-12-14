# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``slice``: where ``function`` (``tack.dataset.implicit``) is zero: a contour of its values on the geometry, carrying fields as ``contour`` does. ``slice_plane`` is this with a ``Plane``."""

from tack.dataset import units
from tack.dataset.algorithms._common import _length
from tack.dataset.algorithms.contour import contour
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.algorithms.project import project
from tack.dataset.implicit import Plane, _value_unit
from tack.dataset.spaces import H1
from tack.runtime.dispatch import on_inputs_device

__all__ = ['slice', 'slice_plane']


@on_inputs_device
def slice(data, function, merge_points=True, fields=None, value=0.0, subdivision=None,
          tolerance=None, exact=True, level=None, level_field=False):
    """Cuts a dataset where an implicit function takes a value.

    It is a contour of the function's values on the geometry, carrying fields
    as ``contour`` does. ``slice_plane`` is this with a ``Plane``. On a curved
    geometry (``H1`` above order 1) of segments, quads, pixels, hexahedra or
    voxels the cells are cut on linear sub-cells, as ``contour`` cuts them; on
    other cells, linearized at their corners.

    A ``Plane`` through an image or a rectilinear grid of solid cells is cut
    by flying edges over the stretch of each row near the plane, its distance
    computed where it is read, as VTK's ``vtkFlyingEdgesPlaneCutter``: only
    the cells near the plane are visited, and nothing is stored for the
    others. A curvilinear grid's rows are all visited, its points lying
    anywhere, the distance still computed where read. Hidden and refined
    cells are left out in place. The triangles, points and values are the
    general path's, up to their order.

    Of an ``AMRDataSet``, it runs over the box set: each group of same-shaped
    boxes stacked into one structured grid, the boxes a ``Plane`` cannot cut
    left out; each box's cut as box by box gives it.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    function : implicit function
        ``tack.dataset.implicit``'s.
    merge_points : bool, optional
        Whether triangles share their points, as ``contour`` takes it (default
        true).
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.
    value : float or sequence of float, optional
        The value (default 0), or values: every level in one pass, each output
        cell's in ``contour_value``.
    subdivision : int, optional
        The lattice steps a curved cell is cut into, as ``contour`` takes it.
    tolerance : float or quantity, optional
        The error within which to choose the steps, as ``contour`` takes it.
    exact : bool, optional
        Whether crossings on sub-cells' edges are exact, as ``contour`` takes
        it (default true).
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.
    level_field : bool, optional
        Of an ``AMRDataSet``, whether to give each triangle its level, a cell
        field ``level`` (default false).

    Returns
    -------
    DataSet or PartitionedDataSet
        The cut. Of an ``AMRDataSet``, one dataset; over MPI ranks a
        ``PartitionedDataSet`` of one a rank.

    Raises
    ------
    ValueError
        If ``level`` or ``level_field`` is given for a dataset that is not an
        ``AMRDataSet``.

    Notes
    -----
    ``exact`` does not keep a plane from the cutter: it matters only when
    cells are subdivided, and the cutter's cells are linear.
    """
    from tack.dataset.algorithms import _flying_edges
    from tack.dataset.algorithms.contour import _of_hierarchy
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.box_set import BoxSetTopology

    if isinstance(data, AMRDataSet):
        return _of_hierarchy(
            lambda d, fields: slice(d, function, merge_points, fields, value, subdivision,
                                    tolerance, exact),
            data, None, (), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    if isinstance(data.unit, tuple):
        unit = _value_unit(function, data.unit)
        value = units.magnitude(value, unit, "slice value")
    if (isinstance(data.topology, BoxSetTopology) and subdivision is None
            and tolerance is None):
        # A box set: each group stacked into one structured grid, so the plane cutter
        # runs on it, a plane's uncut boxes left out (box_set.by_groups).
        from tack.dataset.box_set import by_groups, plane_boxes

        keep = plane_boxes(data, function, value) if isinstance(function, Plane) else None
        return by_groups(slice, data, function, merge_points=merge_points, fields=fields,
                         value=value, exact=exact, keep=keep, stack=fields)

    if (merge_points and subdivision is None and tolerance is None
            and _flying_edges.cuts(data, function)):
        from tack.dataset.algorithms.contour import plane_cut

        return plane_cut(data, function, value, fields)
    values = implicit_values(data, function)
    from tack.dataset.algorithms.subdivide import subdivides

    if (isinstance(values.space, H1) and values.space.order != 1
            and not subdivides(data, values)):
        # The function's values at the points: projected into order-1 H1, a
        # continuous field keeps them. contour refuses order 2, so slicing a
        # curved dataset raised.
        values = project(data, values, H1(data))
    return contour(data, values, value, merge_points=merge_points, fields=fields,
                   subdivision=subdivision, tolerance=tolerance, exact=exact)


@on_inputs_device
def slice_plane(data, origin, normal, merge_points=True, fields=None, value=0.0,
                subdivision=None, tolerance=None, exact=True, level=None, level_field=False):
    """Cuts the 3D cells by a plane, as triangles.

    It is ``contour`` at zero of each position's signed distance to the
    plane along ``normal``, ``slice`` with a ``Plane``. The distance is
    computed in the geometry's own space -- per point, or per cell corner for
    an ``L2`` geometry -- so the cut is the cells' own. Of an ``AMRDataSet``,
    it is ``slice`` of one.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    origin : sequence of float
        A point of the plane.
    normal : sequence of float
        The plane's normal, of any length.
    merge_points : bool, optional
        Whether triangles share their points, as ``contour`` takes it (default
        true).
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.
    value : float or sequence of float, optional
        A signed distance along the unit normal (default 0), or a sequence of
        them: parallel planes, all in one pass.
    subdivision : int, optional
        The lattice steps a curved cell is cut into, as ``contour`` takes it.
    tolerance : float or quantity, optional
        The distance within which to choose the steps, as ``contour`` takes
        it.
    exact : bool, optional
        Whether crossings on sub-cells' edges are exact, as ``contour`` takes
        it (default true).
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.
    level_field : bool, optional
        Of an ``AMRDataSet``, whether to give each triangle its level, a cell
        field ``level`` (default false).

    Returns
    -------
    DataSet or PartitionedDataSet
        The cut, as ``slice`` gives it.

    Raises
    ------
    ValueError
        If ``level`` or ``level_field`` is given for a dataset that is not an
        ``AMRDataSet``.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(
            lambda d, fields: slice_plane(d, origin, normal, merge_points, fields, value,
                                          subdivision, tolerance, exact),
            data, None, (), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    origin = _length(data, origin, "slice_plane's origin")
    plane = Plane(origin, normal)
    distance_unit = _value_unit(plane, data.unit)
    value = units.magnitude(value, distance_unit, "slice_plane's distance")
    if tolerance is not None:
        tolerance = units.magnitude(tolerance, distance_unit, "slice_plane's tolerance")
    return slice(data, plane, merge_points=merge_points, fields=fields,
                 value=value, subdivision=subdivision, tolerance=tolerance, exact=exact)
