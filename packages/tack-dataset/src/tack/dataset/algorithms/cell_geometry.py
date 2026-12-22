# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``cell_geometry``: a ``CellGeometry(measure, centroid)`` of each cell: fields on cells. A 3D cell's volume, by the divergence theorem over its faces -- polyhedral or of a shape -- with faces taken as fans from their points' means, so a cell with non-planar faces is measured as that polyhedron (a hexahedron with warped faces is not quite its trilinear volume); its faces must be wound out of it. A quad's area, its bilinear patch's by Gauss quadrature; any other 2D cell's, the fan of triangles from its points' mean (each signed by the cell's Newell normal)."""

from typing import NamedTuple

import tack
from tack.dataset import shapes
from tack.dataset.algorithms._common import _measure_unit, _table, _vectors
from tack.dataset.dataset import Field
from tack.dataset.spaces import H1, L2, Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['CellGeometry', 'cell_geometry']


@tack.func
def _divergence_geometry(cells, c):
    """Cell ``c``'s volume and centroid by the divergence theorem over its faces,
    each walked outward and fanned from its points' mean, taken from the cell's
    first point so cells far from the origin keep their precision."""
    origin = cells.side_position(c, 0, 0)
    six = 0.0
    weighted = tack.vec3(0.0, 0.0, 0.0)
    apexes = tack.vec3(0.0, 0.0, 0.0)
    for k in range(cells.num_faces(c)):
        size = cells.side_num_points(c, k)
        apex = tack.vec3(0.0, 0.0, 0.0)
        for j in range(size):
            apex += cells.side_position(c, k, j) - origin
        apex = apex / size
        apexes += apex
        for j in range(size):
            a = cells.side_position(c, k, j) - origin
            b = cells.side_position(c, k, j + 1 if j + 1 < size else 0) - origin
            t = a.dot(b.cross(apex))
            six += t
            weighted += t * (a + b + apex)
    centroid = origin + apexes / cells.num_faces(c)
    if six != 0.0:
        centroid = origin + weighted / (4.0 * six)
    # (With no volume to weight by: the mean of its faces' centers of points.)
    return six / 6.0, centroid


# ── How each group's cells are measured ─────────────────────────────
#
# One device class a way of measuring, ``geometry(cells, c)`` giving a cell's
# ``(measure, centroid)``: ``_measured`` writes both for ``cell_geometry``, and
# ``integrate`` computes the measure where it sums it (``_group_geometry``
# chooses one for a group), so the two take the same bits.

@tack.device_class
class _ByFaces:
    """A 3D cell's volume by the divergence theorem over its faces."""

    @tack.func
    def geometry(self, cells, c):
        return _divergence_geometry(cells, c)


@tack.func
def axis_box(cells, c):
    """Whether hexahedron ``c`` is a box along the axes: its corners' coordinates
    equal, exactly, along each axis where a box's are (VTK's corner order) -- what a
    cell of an image, a rectilinear grid or a box set is, wherever it is held."""
    p0 = cells.corner_position(c, 0)
    p1 = cells.corner_position(c, 1)
    p2 = cells.corner_position(c, 2)
    p3 = cells.corner_position(c, 3)
    p4 = cells.corner_position(c, 4)
    p5 = cells.corner_position(c, 5)
    p6 = cells.corner_position(c, 6)
    p7 = cells.corner_position(c, 7)
    return (p0[0] == p3[0] and p0[0] == p4[0] and p0[0] == p7[0]
            and p1[0] == p2[0] and p1[0] == p5[0] and p1[0] == p6[0]
            and p0[1] == p1[1] and p0[1] == p4[1] and p0[1] == p5[1]
            and p3[1] == p2[1] and p3[1] == p6[1] and p3[1] == p7[1]
            and p0[2] == p1[2] and p0[2] == p2[2] and p0[2] == p3[2]
            and p4[2] == p5[2] and p4[2] == p6[2] and p4[2] == p7[2])


@tack.func
def _signed_twice_area(a, b, unit):
    """Twice the area of the triangle on ``a`` and ``b`` (from a polygon's fan
    center), negative where it winds against ``unit``, the polygon's normal."""
    cross = a.cross(b)
    twice = cross.norm()
    return twice if cross.dot(unit) >= 0.0 else -twice


@tack.device_class
class _Fan:
    """A polygon's area: the fan of triangles from its points' mean."""

    @tack.func
    def geometry(self, cells, c):
        # The fan of triangles from its points' mean, as Tack interpolates and
        # locates in a polygon: each triangle's own area, signed by the polygon's
        # normal (Newell's, over its edges walked its way), so a non-planar polygon
        # measures as that fan, not its projection onto the normal.
        origin = cells.side_position(c, 0, 0)
        n = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            n += (cells.side_position(c, k, 0) - origin).cross(
                cells.side_position(c, k, 1) - origin)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        xc = tack.vec3(0.0, 0.0, 0.0)          # its points' mean: each edge's first
        for k in range(cells.num_faces(c)):
            xc += cells.side_position(c, k, 0) - origin
        xc = xc / cells.num_faces(c)
        twice = 0.0
        weighted = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            a = cells.side_position(c, k, 0) - origin - xc
            b = cells.side_position(c, k, 1) - origin - xc
            t = _signed_twice_area(a, b, unit)
            twice += t
            weighted += t * (a + b)
        # With no area to weight by: the mean of its points.
        centroid = origin + xc
        if twice != 0.0:
            centroid = origin + xc + weighted / (3.0 * twice)
        return 0.5 * twice, centroid


#: A 2D shape's corners in order round it.
_ROUND = {shapes.Triangle: (0, 1, 2), shapes.Quad: (0, 1, 2, 3), shapes.Pixel: (0, 1, 3, 2)}


@tack.device_class
class _Round:
    """As ``_Fan``, round the shape's corners in ``order``: a triangle, quad or pixel
    among cells of a higher dimension, whose views have no sides of it."""

    def __init__(self, order):
        self.order = order

    @tack.func
    def geometry(self, cells, c):
        size = self.order.shape[0]
        origin = cells.corner_position(c, self.order[0])
        n = tack.vec3(0.0, 0.0, 0.0)
        for k in range(size):
            n += (cells.corner_position(c, self.order[k]) - origin).cross(
                cells.corner_position(c, self.order[k + 1 if k + 1 < size else 0]) - origin)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        xc = tack.vec3(0.0, 0.0, 0.0)
        for k in range(size):
            xc += cells.corner_position(c, self.order[k]) - origin
        xc = xc / size
        twice = 0.0
        weighted = tack.vec3(0.0, 0.0, 0.0)
        for k in range(size):
            a = cells.corner_position(c, self.order[k]) - origin - xc
            b = cells.corner_position(c, self.order[k + 1 if k + 1 < size else 0]) - origin - xc
            t = _signed_twice_area(a, b, unit)
            twice += t
            weighted += t * (a + b)
        centroid = origin + xc
        if twice != 0.0:
            centroid = origin + xc + weighted / (3.0 * twice)
        return 0.5 * twice, centroid


@tack.device_class
class _Patch:
    """A quad's area: its bilinear patch's, by the Gauss rule ``points``, ``weights``."""

    def __init__(self, points, weights):
        self.points = points
        self.weights = weights

    @tack.func
    def geometry(self, cells, c):
        # The area element |Xu x Xv| summed at Gauss points (a square root, exact
        # in no rule, but within rounding of the patch's area at four points an
        # axis unless the quad is twisted far out of plane), signed by the quad's
        # Newell normal, so a planar quad that is not convex measures its own
        # area. Positions from its first corner.
        origin = cells.corner_position(c, 0)
        b = cells.corner_position(c, 1) - origin
        e = cells.corner_position(c, 2) - origin
        d = cells.corner_position(c, 3) - origin
        n = e.cross(d - b)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        area = self.weights[0] * 0.0
        weighted = b * 0.0
        for q in range(self.weights.shape[0]):
            u = self.points[q][0]
            v = self.points[q][1]
            xu = (1.0 - v) * b + v * (e - d)
            xv = (1.0 - u) * d + u * (e - b)
            t = self.weights[q] * _signed_twice_area(xu, xv, unit)
            area += t
            weighted += t * (u * (1.0 - v) * b + u * v * e + (1.0 - u) * v * d)
        # No area to weight by: the mean of its corners.
        centroid = origin + 0.25 * (b + e + d)
        if area != 0.0:
            centroid = origin + weighted / area
        return area, centroid


@tack.device_class
class _Chain:
    """A polyline's length: its segments'."""

    @tack.func
    def geometry(self, cells, c):
        # Each segment's length, and its midpoint weighted by it, from the chain's
        # first point.
        origin = cells.point_position(cells.line_point_id(c, 0))
        total = 0.0
        weighted = origin - origin
        points = origin - origin
        for j in range(cells.line_num_points(c) - 1):
            a = cells.point_position(cells.line_point_id(c, j)) - origin
            b = cells.point_position(cells.line_point_id(c, j + 1)) - origin
            length = (b - a).norm()
            total += length
            weighted += length * (a + b)
            points += b
        # No length to weight by: the mean of its points.
        centroid = origin + points / cells.line_num_points(c)
        if total != 0.0:
            centroid = origin + weighted / (2.0 * total)
        return total, centroid


@tack.device_class
class _Ends:
    """A line's length and midpoint; a vertex's point, measuring nothing."""

    @tack.func
    def geometry(self, cells, c):
        a = cells.corner_position(c, 0)
        b = cells.corner_position(c, cells.NUM_POINTS - 1)
        return (b - a).norm(), 0.5 * (a + b)


class CellGeometry(NamedTuple):
    """Holds ``cell_geometry``'s fields, on the cells.

    Parameters
    ----------
    measure : Field
        Each cell's volume, area or length.
    centroid : Field
        Each cell's centroid.
    """

    measure: Field
    centroid: Field


@on_inputs_device
def cell_geometry(data, level=None):
    """Computes each cell's measure and centroid.

    A 3D cell's volume is by the divergence theorem over its faces --
    polyhedral or of a shape -- with faces taken as fans from their points'
    means, so a cell with non-planar faces is measured as that polyhedron (a
    hexahedron with warped faces is not quite its trilinear volume); its
    faces must be wound out of it. A quad's area is its bilinear patch's, by
    4 x 4 Gauss points, as ``integrate`` integrates over it. A triangle's,
    pixel's or polygon's is the fan of triangles from its points' mean,
    Tack's model of a polygon. Both are signed by the cell's Newell normal,
    so a planar cell that is not convex measures its own area, and a
    non-planar one is not measured as its projection onto that normal. A
    line's or a polyline's measure is its length, with the centroid of its
    segments; a vertex's is 0, at its point. On a curved geometry (``H1``
    above order 1, or an ``L2`` one of order 2 or more) each cell is measured
    as it is, by quadrature through its own map (``integrate.cell_measures``).

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset; of an ``AMRDataSet``, its box set (``amr.box_set()``):
        every box at once, each box's own, bit for bit.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    CellGeometry
        ``(measure, centroid)``, fields on cells (on the box set's cells for
        an ``AMRDataSet``, which ``amr.with_field`` puts on the boxes).

    Raises
    ------
    ValueError
        If ``level`` is given for a dataset that is not an ``AMRDataSet``.

    Notes
    -----
    The fields are kept with the mesh (``mesh_kept``): computed once a mesh,
    and again when its geometry changes. A quad's area by Gauss points is
    within rounding unless it is twisted far out of plane. Measuring a
    non-planar polygon by its projection measured a contour's wrinkled free
    surface 1% small; VTK measures a quad so.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [], level)
    from tack.dataset.algorithms._common import mesh_kept

    return mesh_kept(data, "cell_geometry", lambda: _cell_geometry_of(data))


@tack.func
def _box_volume(extent):
    # Multiply the shortest and longest edges first to keep intermediate products
    # in range whenever the signed volume fits.
    x, y, z = extent[0], extent[1], extent[2]
    if abs(x) > abs(y):
        x, y = y, x
    if abs(y) > abs(z):
        y, z = z, y
    if abs(x) > abs(y):
        x, y = y, x
    return (x * z) * y


@tack.device_class
class _Box:
    """A hexahedron: a box along the axes by the product of its extents, any
    other by its faces (``_ByFaces``)."""

    @tack.func
    def geometry(self, cells, c):
        # The product of a box's extents and the midpoint of its opposite corners
        # also give the measure and centroid when an extent is zero.
        low = cells.corner_position(c, 0)
        high = cells.corner_position(c, 6)
        if axis_box(cells, c):
            return _box_volume(high - low), low * 0.5 + high * 0.5
        return _divergence_geometry(cells, c)


@tack.kernel
def _measured(cells, how, volumes, centroids):
    # Each cell's measure and centroid, as ``how`` gives them.
    for c in cells:
        volume, centroid = how.geometry(cells, c)
        volumes[cells.entity_id(c)] = volume
        centroids[cells.entity_id(c)] = centroid


def curved(data):
    """Whether ``data``'s cells are measured through their own maps, by quadrature
    (``integrate.cell_measures``): a curved geometry, ``H1`` above order 1 or a
    tensor ``L2``, on cells with reference elements."""
    space = data.geometry.space
    return getattr(data.topology, "reference_cells", True) and (
        (isinstance(space, H1) and space.order > 1) or (isinstance(space, L2) and space.tensor))


def _group_geometry(data, group):
    """How ``group``'s cells are measured (a device class with ``geometry(cells,
    c)``, giving ``(measure, centroid)``), on a geometry that is not ``curved``:
    boxes along the axes as boxes (AMR-Wind's box set: 3.0 s to 0.04), other solids
    by their faces, quads as bilinear patches, other polygons as fans."""
    shape = group.shape
    if shape is shapes.Hexahedron:
        return _Box()
    if shape.DIMENSION == 3:
        return _ByFaces()
    if shape is shapes.Quad:
        from tack.dataset.algorithms.integrate import _QUAD_POINTS, _tables

        return _Patch(*_tables(data, shapes.Quad, _QUAD_POINTS))
    if shape.DIMENSION < data.topology.dimension and shape in _ROUND:
        return _Round(_table(("round", shape), _ROUND[shape]))
    if shape.DIMENSION == 2:
        return _Fan()
    if shape is shapes.PolyLine:
        return _Chain()
    return _Ends()


def _cell_geometry_of(data):
    if curved(data):
        from tack.dataset.algorithms.integrate import cell_measures

        volumes, centroids = cell_measures(data)
        return CellGeometry(Field(Values(data, "cells"), volumes, _measure_unit(data)),
                            Field(Values(data, "cells"), centroids, data.unit))
    n = data.num_cells
    volumes = tack.empty((n,), data.dtype)
    centroids = _vectors(n, data.dtype)
    for group in data.launch_groups("cells", []):
        if group.count:
            _measured(data.domain_view("cells", group), _group_geometry(data, group), volumes,
                      centroids)
    return CellGeometry(Field(Values(data, "cells"), volumes, _measure_unit(data)),
                        Field(Values(data, "cells"), centroids, data.unit))
