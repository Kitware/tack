# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Cells and fields reached by cell id, for work that runs from the points.

The cell-side search (``CellLocator``'s, through each group's view) cannot
look a cell up by id: a view addresses its cells its own way. Work that runs
from the points -- a particle asking for its cell, a probe point -- needs the
opposite, and this module gives it: the topology's cells by id (``_FlatCells``,
``_GridCells``, ``_PolyhedralMesh``), a search over a locator's cell bins that
ranks its candidates as the locator does (``_MeshSearch.find``: holding the
point ahead of coming within the tolerance, then the smaller id), and fields
evaluated by cell id (``_PointValues``, ``_CellValues``: ``value(mesh, e, kind,
pc, tet)``). Each shape's code is compiled in only when the mesh has that
shape (``_kinds``).

A cell class's ``NO_REFERENCE`` says how its cells are located: 0, every cell
by its shape's parametric coordinates; 1, every cell in a piece of its fan
(polyhedra, polygons, polylines); 2, a mixed mesh's, each cell by its type
(``fanned``), the shapes by their coordinates and the polyhedra or polygons in
their fans (``_MixedPolyhedralMesh``, ``_MixedPolygonMesh``). The per-cell
choice is compiled in only for 2.

What it serves: an ``H1`` geometry over unstructured cells of the shapes in
``_SHAPES``, 2D and 3D structured grids, and polyhedra and polygons, alone or
beside shapes (order 1 there); point
data (``H1`` order 1, values on points), cell data (``Constant``, values on
cells), and any other interpolated space of one layout per shape. A curved
geometry (``H1`` above order 1) and the fields of other spaces are read
through each shape group's own view (``_ByShape``: a cell's place in its group,
``local``), so curved cells are inverted (``curved_to_parametric``) and
high-order fields evaluated as the cell-side path does it. Anything else keeps
the cell-side path.
"""

import copy

import tack
from tack import arrays
from tack.dataset import shapes, views
from tack.dataset.spaces import H1, Constant, Values

__all__ = []

_SHAPES = (shapes.Tetra, shapes.Hexahedron, shapes.Wedge, shapes.Pyramid, shapes.Voxel,
           shapes.Triangle, shapes.Quad, shapes.Pixel)

# The kinds bit for polyhedra, past the shapes'.
_POLYHEDRA = 256

# Cells that hold no points where a search has marks: hidden or refined
# (``Ghosts.MASKED_CELLS``).
_MASKED = tack.constant(40, tack.i32)


@tack.func
def _bin(x, origin, inverse, n, slack):
    """The bin along one axis of coordinate ``x``, the grid widened by ``slack``
    on both sides (its edge bins take the margin); -1 outside that."""
    f = (x - origin) * inverse
    reach = slack * inverse
    i = tack.i64(-1)
    if f >= -reach and f <= n + reach:
        i = min(max(tack.i64(floor(f)), 0), n - 1)
    return i


@tack.func
def _span(low, high, origin, inverse, n):
    """``(f0, f1, i0, i1)``: an interval's ends in grid units along one axis, and
    the bins it overlaps (clamped to the grid; empty, ``i1 < i0``, past it)."""
    f0 = (low - origin) * inverse
    f1 = (high - origin) * inverse
    return f0, f1, max(tack.i64(floor(f0)), 0), min(tack.i64(floor(f1)), n - 1)


@tack.func
def _leaf(f, i, m):
    """The leaf along one axis, of ``m`` in coarse bin ``i``, of a coordinate at
    ``f`` in coarse grid units, clamped to the bin's leaves. The build and the
    search both place by this from the same ``f`` (``(x - origin) * inverse``):
    rounding and ``floor`` keep order, so a point inside a cell's widened box
    lands in one of the leaves the cell was entered in."""
    return min(max(tack.i64(floor((f - i) * m)), 0), m - 1)


# ── Cells by id ─────────────────────────────────────────────────────

class _NoPolyhedra:
    """For meshes of shapes: the methods the search names for cells with no
    reference element, never called (their branch is compiled out)."""

    NO_REFERENCE = 0

    @tack.func
    def fanned(self, e):
        return 0

    @tack.func
    def locate(self, e, p, slack):
        return -1, p - p, 0

    @tack.func
    def locate_held(self, e, p, slack, near):
        return -1, p - p, 0

    @tack.func
    def tet_value_of(self, field, e, t, pc):
        return field.values[0]


class _FannedCells:
    """A polyhedral or polygonal topology's cells by id, with the positions they
    read: located by their views' code, point data evaluated in a fan's piece."""

    NO_REFERENCE = 1

    def __init__(self, topology, positions):
        point_offsets, point_ids = topology.cell_points()
        super().__init__(*topology._cell_walk(), point_offsets, point_ids, topology.num_cells)
        self.positions = positions

    @tack.func
    def fanned(self, e):
        return 1

    @tack.func
    def locate_held(self, c, x, slack, near):
        """``locate``, where the nearest piece is wanted only if ``near`` is 1: a
        polygon or polyline seeks both at once, so it gives both always."""
        t, pc, inside = self.locate(c, x, slack)
        return t, pc, inside

    @tack.func
    def point_position(self, p):
        return self.positions[p]

    @tack.func
    def tet_value_of(self, field, e, t, pc):
        """Point data at ``pc`` in sub-tetrahedron ``t``: linear there, the cell and
        face points taking the means of their points' values."""
        k, j = self.tet_face(e, t)
        n = self.side_num_points(e, k)
        nxt = j + 1 if j + 1 < n else 0
        count = self.num_points(e)
        v0 = field.values[self.point_id(e, 0)]
        for i in range(1, count):
            v0 += field.values[self.point_id(e, i)]
        v0 = v0 / count
        vf = field.values[self.side_point_id(e, k, 0)]
        for i in range(1, n):
            vf += field.values[self.side_point_id(e, k, i)]
        vf = vf / n
        return (v0 + pc[0] * (vf - v0)
                + pc[1] * (field.values[self.side_point_id(e, k, j)] - v0)
                + pc[2] * (field.values[self.side_point_id(e, k, nxt)] - v0))


@tack.device_class
class _PolyhedralMesh(_FannedCells, views._PolyhedralLocation, views._PolyhedralWalk,
                      views._PolyhedralCells):
    """A polyhedral topology's cells by id, located in their sub-tetrahedra
    (``views._PolyhedralLocation``), fanned from the cell points its locator chose
    (``moved``: ``CellLocator.moved_cell_points``)."""

    #: 1 once ``moved`` gives it cell points a locator moved (compiled in).
    MOVED = 0

    def __init__(self, topology, positions):
        super().__init__(topology, positions)
        device = topology.device
        self.moved_starts = tack.full((1,), -1, topology.id_dtype, device=device)
        self.moved_weights = tack.zeros((1,), arrays.dtype_of(positions), device=device)

    def moved(self, starts, weights):
        """The cell points a ``CellLocator`` moved into their cells' kernels."""
        self.moved_starts, self.moved_weights = starts, weights
        self.MOVED = 1
        return self

    @tack.func
    def cell_type(self, e):
        return shapes.POLYHEDRON

    @tack.func
    def locate(self, c, x, slack):
        """``_PolyhedralLocation.locate`` from its cell point; in a cell the locator
        found no kernel for (``moved_cell_points``' -2), by its winding number
        (``locate_by_winding``); a cell with no volume (-3) holds nothing."""
        t, pc, inside = self.locate_held(c, x, slack, 1)
        return t, pc, inside

    @tack.func
    def locate_held(self, c, x, slack, near):
        """``locate``, seeking the nearest sub-tetrahedron only where ``near`` is 1
        (``_PolyhedralLocation.locate_held_from``); in a cell with no kernel, one
        within the slack only where ``near`` is 1; in one with no volume, none."""
        p = self.cell_point(c)
        skipped = self.moved_starts[c] if self.MOVED == 1 else -1
        t = -1
        pc = x - x
        inside = 0
        if skipped == -2:
            t, pc, inside = self.locate_by_winding(c, p, x, slack)
            if inside == 0 and near == 0:
                t = -1
        elif skipped != -3:                      # -3: no volume, so t stays -1
            t, pc, inside = self.locate_held_from(c, p, x, slack, near)
        return t, pc, inside

    @tack.func
    def cell_point(self, c):
        """The mean of the cell's points, or the sum of them by the weights its
        locator gave it."""
        s = self.moved_starts[c] if self.MOVED == 1 else -1
        n = self.num_points(c)
        x = self.point_position(self.point_id(c, 0))
        if s >= 0:
            # From the first point by the others' differences, as _cell_point.
            first = x
            for j in range(1, n):
                x += (self.point_position(self.point_id(c, j)) - first) * self.moved_weights[s + j]
        else:
            for j in range(1, n):
                x += self.point_position(self.point_id(c, j))
            x = x / n
        return x

    @tack.func
    def tet_value_of(self, field, e, t, pc):
        """Point data at ``pc`` in sub-tetrahedron ``t``: linear there, the cell point
        taking its points' values as its position takes their positions. In a cell
        with no kernel (``views.NO_KERNEL_TET``), ``pc`` is the point less the cell
        point, and the value its mean value coordinates' sum (``mvc_value``)."""
        result = field.values[self.point_id(e, 0)]
        # MOVED is compiled in: a mesh whose cells all have kernels (most) compiles
        # the mean value coordinates out.
        if self.MOVED == 1 and t == views.NO_KERNEL_TET:
            result = self.mvc_value(e, self.cell_point(e) + pc, field)
        else:
            k, j = self.tet_face(e, t)
            n = self.side_num_points(e, k)
            nxt = j + 1 if j + 1 < n else 0
            count = self.num_points(e)
            s = self.moved_starts[e] if self.MOVED == 1 else -1
            v0 = field.values[self.point_id(e, 0)]
            if s >= 0:
                first = v0
                for i in range(1, count):
                    v0 += (field.values[self.point_id(e, i)] - first) * self.moved_weights[s + i]
            else:
                for i in range(1, count):
                    v0 += field.values[self.point_id(e, i)]
                v0 = v0 / count
            vf = field.values[self.side_point_id(e, k, 0)]
            for i in range(1, n):
                vf += field.values[self.side_point_id(e, k, i)]
            vf = vf / n
            result = (v0 + pc[0] * (vf - v0)
                      + pc[1] * (field.values[self.side_point_id(e, k, j)] - v0)
                      + pc[2] * (field.values[self.side_point_id(e, k, nxt)] - v0))
        return result


@tack.device_class
class _PolygonMesh(_FannedCells, views._PolygonLocation, views._PolyhedralWalk,
                   views._PolyhedralCells):
    """A polygonal topology's cells by id, located in the triangles fanning them
    (``views._PolygonLocation``)."""

    @tack.func
    def cell_type(self, e):
        return shapes.POLYGON


class _MixedFans:
    """For a mixed topology's cells by id (polyhedra or polygons beside shapes): each
    cell's type from the topology's, and whether it is located in its fan
    (``fanned``) or by its shape. Its arrays are the topology's, by cell id: a
    polyhedron's or polygon's points its run of the connectivity, its facets
    the face arrays (``cell_face_offsets`` an entry a cell, a shape's empty)."""

    NO_REFERENCE = 2

    def _mixed(self, topology, positions):
        views._PolyhedralCells.__init__(
            self, topology.cell_face_offsets, topology.cell_faces, topology.cell_face_sides,
            topology.face_offsets, topology.face_points, topology.offsets,
            topology.connectivity, topology.num_cells)
        self.types = topology.types
        self.positions = positions

    @tack.func
    def cell_type(self, e):
        return tack.i32(self.types[e])

    @tack.func
    def fanned(self, e):
        t = tack.i32(self.types[e])
        return 1 if t == shapes.POLYHEDRON or t == shapes.POLYGON else 0


@tack.device_class
class _MixedPolyhedralMesh(_MixedFans, _PolyhedralMesh):
    """A mixed 3D topology's cells by id: its polyhedra as ``_PolyhedralMesh``'s, cell
    points moved as the locator moved them, beside its shapes."""

    def __init__(self, topology, positions):
        self._mixed(topology, positions)
        device = topology.device
        self.moved_starts = tack.full((1,), -1, topology.id_dtype, device=device)
        self.moved_weights = tack.zeros((1,), arrays.dtype_of(positions), device=device)


@tack.device_class
class _MixedPolygonMesh(_MixedFans, _PolygonMesh):
    """A mixed 2D topology's cells by id: its polygons as ``_PolygonMesh``'s, beside
    its triangles and quads."""

    def __init__(self, topology, positions):
        self._mixed(topology, positions)


@tack.device_class
class _PolylineMesh(views._PolylineLocation, views._PolyhedralWalk, views._PolylineCells):
    """A polyline topology's cells by id, located on their segments
    (``views._PolylineLocation``), with the positions they read."""

    NO_REFERENCE = 1

    def __init__(self, topology, positions):
        point_offsets, point_ids = topology.cell_points()
        super().__init__(topology.line_offsets, topology.line_points, point_offsets,
                         point_ids, topology.num_cells)
        self.positions = positions

    @tack.func
    def fanned(self, e):
        return 1

    @tack.func
    def locate_held(self, c, x, slack, near):
        """``locate``, as ``_FannedCells.locate_held``."""
        t, pc, inside = self.locate(c, x, slack)
        return t, pc, inside

    @tack.func
    def point_position(self, p):
        return self.positions[p]

    @tack.func
    def cell_type(self, e):
        return shapes.POLY_LINE

    @tack.func
    def tet_value_of(self, field, e, t, pc):
        """Point data at ``pc`` on segment ``t``: linear along it."""
        return (pc[1] * field.values[self.line_point_id(e, t)]
                + pc[2] * field.values[self.line_point_id(e, t + 1)])


@tack.device_class
class _FlatCells(_NoPolyhedra):
    """An unstructured topology's cells by id: type and points from its arrays."""

    def __init__(self, types, offsets, connectivity):
        self.types = types
        self.offsets = offsets
        self.connectivity = connectivity

    @tack.func
    def cell_type(self, e):
        return tack.i32(self.types[e])

    @tack.func
    def num_points(self, e):
        return self.offsets[e + 1] - self.offsets[e]

    @tack.func
    def point_id(self, e, j):
        return self.connectivity[self.offsets[e] + j]


@tack.device_class
class _GridCells(_NoPolyhedra):
    """A structured grid's cells by id: hexahedra (quads in 2D), x fastest, corners
    in VTK's order."""

    def __init__(self, point_dims):
        dims = tuple(point_dims) + (1,) * (3 - len(point_dims))
        self.nx, self.ny = dims[0], dims[1]
        self.cx, self.cy = dims[0] - 1, max(dims[1] - 1, 1)
        self.dimension = len(point_dims)

    @tack.func
    def cell_type(self, e):
        return shapes.HEXAHEDRON if self.dimension == 3 else shapes.QUAD

    @tack.func
    def num_points(self, e):
        return 8 if self.dimension == 3 else 4

    @tack.func
    def point_id(self, e, j):
        i = e % self.cx
        rest = e // self.cx
        k = rest // self.cy
        return (i + ((j ^ (j >> 1)) & 1)) + ((rest - k * self.cy + ((j >> 1) & 1))
                                             + (k + (j >> 2)) * self.ny) * self.nx


_kinds_classes = {}


def _kinds(present):
    """A template whose class constant ``PRESENT`` has a bit for each of ``_SHAPES``
    the mesh has (and ``_POLYHEDRA``), so a kernel compiles only those shapes' code."""
    if present not in _kinds_classes:
        _kinds_classes[present] = tack.device_class(
            type(f"_Kinds{present}", (), {"PRESENT": present}))
    return _kinds_classes[present]()


def _as_vectors(values, dtype):
    """``values`` (3-vectors) as an array of the dataset's precision: themselves if
    they are of it, implicit ones (an image's positions) included."""
    if arrays.dtype_of(values) == dtype:
        return values
    out = tack.empty((arrays.size_of(values),), tack.vec(3, dtype))
    if arrays.size_of(values):
        tack.copyto(out, values.numpy().astype(dtype.numpy_dtype))
    return out


def cells_by_id(data, positions, strict=True):
    """``(cells, present)``: ``data``'s cells by id and the bits of the shapes it
    has, or ``None`` if this module cannot serve its topology. Unless
    ``strict``, unstructured cells of other shapes are allowed and never found
    (as advection has always taken them)."""
    from tack.dataset.polyhedra import PolygonalTopology, PolyhedralTopology, PolylineTopology
    from tack.dataset.topology import StructuredTopology, UnstructuredTopology

    t = data.topology
    mixed = isinstance(t, UnstructuredTopology) and t.mixed
    present = 0
    for group in t.groups() if hasattr(t, "groups") else ():
        if not group.count:
            continue
        if group.shape in _SHAPES:
            present |= 1 << _SHAPES.index(group.shape)
        elif mixed and not group.shape.REFERENCE:
            present |= _POLYHEDRA
        elif strict and isinstance(t, UnstructuredTopology):
            return None
    if mixed:
        mesh = _MixedPolyhedralMesh if t.has_polyhedra else _MixedPolygonMesh
        return mesh(t, positions), present
    if isinstance(t, UnstructuredTopology):
        return _FlatCells(t.types, t.offsets, t.connectivity), present
    if isinstance(t, StructuredTopology) and len(t.point_dims) >= 2:
        return _GridCells(t.point_dims), present
    if isinstance(t, PolygonalTopology):
        return _PolygonMesh(t, positions), _POLYHEDRA if t.num_cells else 0
    if isinstance(t, PolyhedralTopology):
        return _PolyhedralMesh(t, positions), _POLYHEDRA if t.num_cells else 0
    if isinstance(t, PolylineTopology):
        return _PolylineMesh(t, positions), _POLYHEDRA if t.num_cells else 0
    return None


# ── Cells and fields through each shape group's view ─────────────────

@tack.kernel
def _group_places(cells, local):
    # Each cell's index in its group (a structured grid's (i, j, k)), by cell id.
    for c in cells:
        local[cells.entity_id(c)] = c


def _by_shape(data, groups, view_of):
    """``(views, local, present)``: a view for each of ``_SHAPES`` (``view_of(group)``,
    the first group's standing in for a shape the mesh lacks, which a kernel never
    compiles), each cell's index in its group by id, and the shapes' bits; or
    ``None`` where a shape has two groups (an order per cell) or is not one of
    ``_SHAPES``, or there are no cells."""
    groups = [g for g in groups if g.count]
    kinds = [g.shape for g in groups]
    if not groups or len(set(kinds)) != len(kinds) or any(k not in _SHAPES for k in kinds):
        return None
    from tack.dataset.topology import StructuredTopology

    t = data.topology
    # A structured grid's views take a cell as its index vector.
    local = tack.empty((data.num_cells,), tack.vec(len(t.point_dims), tack.i64)
                       if isinstance(t, StructuredTopology) else tack.i64)
    views = [None] * len(_SHAPES)
    present = 0
    for group in groups:
        _group_places(group.view(), local)
        i = _SHAPES.index(group.shape)
        views[i] = view_of(group)
        present |= 1 << i
    first = next(v for v in views if v is not None)
    return [v if v is not None else first for v in views], local, present


class _ByShape:
    """A view per shape (``_SHAPES``' order), and each cell's index in its group, so a
    method of the view a cell's group has can be called by cell id."""

    def __init__(self, views, local, present):
        (self.tetra, self.hexa, self.wedge, self.pyramid, self.voxel, self.triangle,
         self.quad, self.pixel) = views
        self.local = local
        self.kinds = _kinds(present)


@tack.func
def _locate_curved(view, c, p, tolerance):
    # A curved cell inverted as it is (Newton on its own map), whether
    # it holds the point within ``tolerance``, and its nearest point there.
    pc, ok = view.curved_to_parametric(c, p)
    inside = 0
    near = p
    if ok == 1:
        inside = view.is_inside(pc, tolerance)
        near = view.position(c, view._clamp(pc))
    return pc, ok, inside, near


@tack.device_class
class _CurvedCells(_ByShape):
    """A curved geometry's cells by id, through their groups' domain views."""

    @tack.func
    def locate(self, e, kind, p, tolerance):
        """``(pc, converged, inside, near)`` of ``p`` in cell ``e`` of type ``kind``."""
        c = self.local[e]
        pc = p - p
        ok = 0
        inside = 0
        near = p
        if (self.kinds.PRESENT & 1) != 0 and kind == shapes.TETRA:
            pc, ok, inside, near = _locate_curved(self.tetra, c, p, tolerance)
        elif (self.kinds.PRESENT & 2) != 0 and kind == shapes.HEXAHEDRON:
            pc, ok, inside, near = _locate_curved(self.hexa, c, p, tolerance)
        elif (self.kinds.PRESENT & 4) != 0 and kind == shapes.WEDGE:
            pc, ok, inside, near = _locate_curved(self.wedge, c, p, tolerance)
        elif (self.kinds.PRESENT & 8) != 0 and kind == shapes.PYRAMID:
            pc, ok, inside, near = _locate_curved(self.pyramid, c, p, tolerance)
        elif (self.kinds.PRESENT & 16) != 0 and kind == shapes.VOXEL:
            pc, ok, inside, near = _locate_curved(self.voxel, c, p, tolerance)
        elif (self.kinds.PRESENT & 32) != 0 and kind == shapes.TRIANGLE:
            pc, ok, inside, near = _locate_curved(self.triangle, c, p, tolerance)
        elif (self.kinds.PRESENT & 64) != 0 and kind == shapes.QUAD:
            pc, ok, inside, near = _locate_curved(self.quad, c, p, tolerance)
        elif (self.kinds.PRESENT & 128) != 0 and kind == shapes.PIXEL:
            pc, ok, inside, near = _locate_curved(self.pixel, c, p, tolerance)
        return pc, ok, inside, near


@tack.device_class
class _OneCurvedShape:
    """``_CurvedCells`` for a mesh of one shape (most are), its one view called
    directly: the eight-way dispatch, every branch a curved cell's Newton and
    basis, took minutes to compile even with all but one never reached."""

    def __init__(self, view, local):
        self.view = view
        self.local = local

    @tack.func
    def locate(self, e, kind, p, tolerance):
        return _locate_curved(self.view, self.local[e], p, tolerance)


@tack.device_class
class _NoCurves:
    """A straight geometry: ``_MeshSearch`` never calls this (``CURVED`` 0)."""

    @tack.func
    def locate(self, e, kind, p, tolerance):
        return p - p, 0, 0, p


def curved_cells(data):
    """A curved geometry's ``_CurvedCells``, or ``None`` where ``_by_shape`` cannot
    serve the topology."""
    found = _by_shape(data, data.launch_groups("cells", []),
                      lambda group: data.domain_view("cells", group))
    if found is None:
        return None
    return _OneCurvedShape(*_one_shape(found)) if _single(found) else _CurvedCells(*found)


def _single(found):
    """Whether ``_by_shape``'s mesh has one shape."""
    return bin(found[2]).count("1") == 1


def _one_shape(found):
    """``(view, local)`` of a one-shape mesh's ``_by_shape``."""
    views, local, present = found
    return views[present.bit_length() - 1], local


# ── The search ──────────────────────────────────────────────────────

@tack.func
def _beyond(kind, pc):
    """The local face (the shapes' order, ``shapes._HEXAHEDRON_FACES`` and the
    rest, which ``CellLocator.cell_neighbors`` numbers) that coordinates ``pc``
    lie farthest beyond, in a tetrahedron, hexahedron, voxel or wedge; -1 for
    another shape."""
    face = -1
    if kind == shapes.HEXAHEDRON or kind == shapes.VOXEL:
        # 0 and 1 are r = 0 and r = 1, 2 and 3 s, 4 and 5 t.
        worst = -pc[0]
        face = 0
        for axis in range(3):
            if -pc[axis] > worst:
                worst = -pc[axis]
                face = 2 * axis
            if pc[axis] - 1.0 > worst:
                worst = pc[axis] - 1.0
                face = 2 * axis + 1
    elif kind == shapes.TETRA:
        # s = 0, r + s + t = 1, r = 0, t = 0.
        worst = -pc[1]
        face = 0
        if pc[0] + pc[1] + pc[2] - 1.0 > worst:
            worst = pc[0] + pc[1] + pc[2] - 1.0
            face = 1
        if -pc[0] > worst:
            worst = -pc[0]
            face = 2
        if -pc[2] > worst:
            worst = -pc[2]
            face = 3
    elif kind == shapes.WEDGE:
        # t = 0, t = 1, s = 0, r + s = 1, r = 0.
        worst = -pc[2]
        face = 0
        if pc[2] - 1.0 > worst:
            worst = pc[2] - 1.0
            face = 1
        if -pc[1] > worst:
            worst = -pc[1]
            face = 2
        if pc[0] + pc[1] - 1.0 > worst:
            worst = pc[0] + pc[1] - 1.0
            face = 3
        if -pc[0] > worst:
            worst = -pc[0]
            face = 4
    return face


@tack.device_class
class _MeshSearch:
    """A point's cell by the locator's cell bins (``CellLocator.cell_bins``, of one
    level or two), ranked as the locator ranks them, and the shapes' functions
    by cell id."""

    #: ``find_from`` tries the cell it is given before the bins; 0 searches every
    #: time (the tests compare the two, bit for bit).
    PREVIOUS_CELL = 1

    #: 1 (an instance's, compiled in): ``find_from`` walks from the given cell
    #: across its faces (``neighbors``, ``CellLocator.cell_neighbors``) before the
    #: bins.
    NEIGHBORS = 0
    MAX_FACES = 6
    #: The most cells ``find_from``'s walk tries past the given one.
    WALK = 8

    #: 1 (an instance's, compiled in): a curved geometry, whose cells ``curved``
    #: locates through their groups' views (``_CurvedCells``).
    CURVED = 0

    #: 1 (an instance's, compiled in): polyhedra (``_PolyhedralMesh``, alone or
    #: beside shapes), which ``find_from`` tries in their sub-tetrahedra
    #: (``_well_inside_fan``).
    FANNED = 0

    #: 1 (an instance's, compiled in, ``with_masks``): cells whose mark in
    #: ``marks`` is hidden or refined (``Ghosts.MASKED_CELLS``) hold no points.
    HIDDEN = 0

    #: 1 (an instance's, compiled in): each cell's box read from the locator's
    #: (``CellLocator.lo``, ``hi``), which it keeps for a curved geometry, whose
    #: boxes hold control points; 0: its points' least and greatest, as the
    #: locator makes them, read where the cell is tried (``_box``).
    BOXES = 0

    def __init__(self, cells, present, positions, locator, tolerance, neighbors=None,
                 curved=None):
        self._hold_cells(cells, present, positions, locator, tolerance, neighbors, curved)
        self.bin_offsets, self.bin_cells = locator.cell_bins()
        if locator.lo is not None:
            self.lo = locator.lo
            self.hi = locator.hi
            self.BOXES = 1
        else:
            # The element type of the corners' local array; never read.
            self.lo = tack.zeros((1,), tack.vec(3, locator.data.dtype), device=locator._device)
            self.hi = self.lo
        self.leaf_dims, self.leaf_starts = locator.leaves()
        (self.ox, self.oy, self.oz, self.ix, self.iy, self.iz,
         self.nx, self.ny, self.nz) = locator._coarse_grid()
        self.slack = float(locator.slack)
        if isinstance(cells, _PolyhedralMesh):
            self.FANNED = 1

    def _hold_cells(self, cells, present, positions, locator, tolerance, neighbors,
                    curved=None):
        """What every search holds however it finds its candidates: the cells,
        their kinds, the shapes' functions, the positions, the tolerance and the
        face neighbours. A new shape goes here, for both searches."""
        self.cells = cells
        self.curved = curved if curved is not None else _NoCurves()
        if curved is not None:
            self.CURVED = 1
        self.kinds = _kinds(present)
        self.tetra = shapes.Tetra()
        self.hexa = shapes.Hexahedron()
        self.wedge = shapes.Wedge()
        self.pyramid = shapes.Pyramid()
        self.voxel = shapes.Voxel()
        self.triangle = shapes.Triangle()
        self.quad = shapes.Quad()
        self.pixel = shapes.Pixel()
        self.positions = positions
        self.marks = tack.zeros((1,), tack.u8, device=locator._device)
        self.tolerance = float(tolerance)
        self.ncells = locator.data.num_cells
        self.neighbors = neighbors if neighbors is not None else tack.zeros((1,), tack.i32)
        if neighbors is not None:
            self.NEIGHBORS = 1

    @tack.func
    def find(self, p):
        """``(e, kind, pc, tet)``: the cell holding ``p`` -- the smallest id among
        those holding it, else among those within their tolerance -- its type,
        and ``p``'s coordinates there (in a polyhedron, its sub-tetrahedron and
        the coordinates in that); ``e`` is ``ncells`` for none."""
        e, kind, pc, tet, held = self.find_ranked(p)
        return e, kind, pc, tet

    @tack.func
    def find_from(self, p, hint):
        """``find``, trying cell ``hint`` first (``ncells`` for none): a particle's
        next location is mostly in the cell it was last found in. The hint is
        taken only where it holds ``p`` by ``WELL_INSIDE``, far more than
        ``HOLD_TOLERANCE``: no other cell of a mesh whose cells do not overlap
        holds ``p`` then, so the search would give the same cell, and the same
        coordinates, computed alike. A polyhedron is tried in its sub-tetrahedra
        (``_well_inside_fan``) by the same rule, in a mixed mesh too, where a
        hint's type says which test it takes. Elsewhere, and for pyramids
        (whose coordinates collapse at the apex), surfaces, polygons and
        polylines, the bins are searched.

        With ``NEIGHBORS``, a walk from the hint goes on, by the same rule: from a
        cell that does not hold ``p``, across the face ``p``'s coordinates there
        lie farthest beyond (``_beyond``), at most ``WALK`` cells, stopping at
        the boundary, a hidden cell, a pyramid or a point Newton's method does
        not place. A point that left its cell is mostly in one across a face
        (78% of the misses on the ONERA M6, 43-49% on the aneurysm), which the
        walk reaches in one cell's test where the bins test 50-100, and one
        across an edge or a corner, or a few cells on, in a few more. Trying the
        six neighbours in turn instead cost a curved cell's Newton each: on a
        curved disk of order-4 fields a volume's samples took three times the
        walk's."""
        e = self.ncells
        kind = 0
        pc = p - p
        tet = -1
        if hint < self.ncells and self._left_out(hint):
            hint = self.ncells
        if self.PREVIOUS_CELL == 1 and self.FANNED == 1 and hint < self.ncells:
            if self.cells.NO_REFERENCE == 1 or self.cells.fanned(hint) == 1:
                e, kind, pc, tet = self._well_inside_fan(p, hint)
        if (self.PREVIOUS_CELL == 1 and self.cells.NO_REFERENCE != 1 and hint < self.ncells
                and (self.cells.NO_REFERENCE == 0 or self.cells.fanned(hint) == 0)):
            c = hint
            hops = 0
            walking = 1
            while walking == 1:
                walking = 0
                ckind, cpc, converged, inside = self._located(p, c)
                if converged == 1 and inside == 1:
                    e = c
                    kind = ckind
                    pc = cpc
                elif self.NEIGHBORS == 1 and converged == 1 and hops < self.WALK:
                    face = _beyond(ckind, cpc)
                    if face >= 0:
                        f = self.neighbors[self.MAX_FACES * c + face]
                        if f >= 0 and not self._left_out(f):
                            c = f
                            hops += 1
                            walking = 1
        if e == self.ncells:
            e, kind, pc, tet = self.find(p)
        return e, kind, pc, tet

    def with_masks(self, marks):
        """This search with the cells ``marks`` masks (a dataset's ghost marks:
        hidden or refined) left out: they hold no points, so a point in one is
        found in a neighbour within its tolerance, or nowhere, as in the dataset
        with them extracted (``ghosts.visible``), without extracting them. A copy,
        so a locator's search is shared by datasets of other marks."""
        out = copy.copy(self)
        out.marks = marks
        out.HIDDEN = 1
        return out

    @tack.func
    def _left_out(self, e):
        return self.HIDDEN == 1 and (tack.i32(self.marks[e]) & _MASKED) != 0

    @tack.func
    def _well_inside_fan(self, p, e):
        """``(e, kind, pc, tet)`` if polyhedron ``e`` holds ``p`` in one of its
        sub-tetrahedra by ``WELL_INSIDE`` (each of the four weights at least
        that), else ``(ncells, 0, 0, -1)``. The sub-tetrahedra tile the cell, so
        ``p`` is that far inside it and in no other cell; the location is the
        search's own call (``locate``, with the search's slack), so its first
        sub-tetrahedron holding ``p`` and the coordinates there are the
        search's."""
        pts = tack.local_array_like(self.lo, 24)
        a, c, loaded = self._box(e, pts)
        s = self.tolerance * (c - a).norm()
        tet, tpc, held = self.cells.locate_held(e, p, s, 0)
        found = self.ncells
        kind = 0
        pc = p - p
        t = -1
        # A cell with no kernel (views.NO_KERNEL_TET) may overlap its neighbours, so
        # holding p is not enough to stop the search there.
        if (held == 1 and tet >= 0 and tet != views.NO_KERNEL_TET
                and min(tpc[0], tpc[1], tpc[2]) >= shapes.WELL_INSIDE
                and tpc[0] + tpc[1] + tpc[2] <= 1.0 - shapes.WELL_INSIDE):
            found = e
            kind = self.cells.cell_type(e)
            pc = tpc
            t = tet
        return found, kind, pc, t

    @tack.func
    def _located(self, p, e):
        """``(kind, pc, converged, inside)``: solid cell ``e``'s type, ``p``'s
        coordinates there, whether Newton's method placed it, and whether it lies
        inside by ``WELL_INSIDE``."""
        pts = tack.local_array_like(self.lo, 24)
        kind = self.cells.cell_type(e)
        pc = p - p
        converged = 0
        inside = 0
        if self.CURVED == 1:
            if (kind == shapes.TETRA or kind == shapes.HEXAHEDRON or kind == shapes.WEDGE
                    or kind == shapes.VOXEL):
                pc, converged, inside, near = self.curved.locate(e, kind, p,
                                                                 -shapes.WELL_INSIDE)
        else:
            for j in range(self.cells.num_points(e)):
                y = self.positions[self.cells.point_id(e, j)]
                pts[3 * j] = y[0]
                pts[3 * j + 1] = y[1]
                pts[3 * j + 2] = y[2]
        if self.CURVED == 1:
            pass
        elif (self.kinds.PRESENT & 1) != 0 and kind == shapes.TETRA:
            pc, converged = self.tetra.world_to_parametric(pts, p)
            inside = self.tetra.is_inside(pc, -shapes.WELL_INSIDE)
        elif (self.kinds.PRESENT & 2) != 0 and kind == shapes.HEXAHEDRON:
            pc, converged = self.hexa.world_to_parametric(pts, p)
            inside = self.hexa.is_inside(pc, -shapes.WELL_INSIDE)
        elif (self.kinds.PRESENT & 4) != 0 and kind == shapes.WEDGE:
            pc, converged = self.wedge.world_to_parametric(pts, p)
            inside = self.wedge.is_inside(pc, -shapes.WELL_INSIDE)
        elif (self.kinds.PRESENT & 16) != 0 and kind == shapes.VOXEL:
            pc, converged = self.voxel.world_to_parametric(pts, p)
            inside = self.voxel.is_inside(pc, -shapes.WELL_INSIDE)
        return kind, pc, converged, inside

    @tack.func
    def _well_inside(self, p, e):
        """``(e, kind, pc)`` if solid cell ``e`` holds ``p`` by ``WELL_INSIDE``,
        else ``(ncells, 0, 0)``."""
        kind, pc, converged, inside = self._located(p, e)
        found = self.ncells
        if converged == 1 and inside == 1:
            found = e
        else:
            kind = 0
            pc = p - p
        return found, kind, pc

    @tack.func
    def _box(self, e, pts):
        """``(lo, hi, loaded)``: cell ``e``'s box, its points' least and greatest
        (``CellLocator``'s, bit for bit: min and max are exact, in any order); a
        cell with a reference element has its corners written to ``pts`` on the
        way (``loaded`` 1), for its test. With ``BOXES``, the locator's (``loaded``
        0)."""
        a = self.lo[0]
        c = a
        loaded = 0
        if self.BOXES == 1:
            a = self.lo[e]
            c = self.hi[e]
        else:
            if self.cells.NO_REFERENCE == 0:
                loaded = 1
            elif self.cells.NO_REFERENCE == 2:
                loaded = 1 - self.cells.fanned(e)
            a = self.positions[self.cells.point_id(e, 0)]
            c = a
            for j in range(self.cells.num_points(e)):
                y = self.positions[self.cells.point_id(e, j)]
                if loaded == 1:
                    pts[3 * j] = y[0]
                    pts[3 * j + 1] = y[1]
                    pts[3 * j + 2] = y[2]
                a = min(a, y)
                c = max(c, y)
        return a, c, loaded

    @tack.func
    def find_ranked(self, p):
        """``find``'s ``(e, kind, pc, tet)`` and ``held``: 1 if the cell holds ``p``,
        0 if it only comes within its tolerance (or there is none). A leaf's cells
        are in increasing id (``CellLocator.cell_bins``), so its reading stops at
        the first that could not rank ahead of the best found: a cell holding
        ``p`` ends it."""
        best = self.ncells
        best_rank = 2 * self.ncells
        best_type = 0
        best_pc = p - p
        best_tet = -1
        pts = tack.local_array_like(self.lo, 24)
        bi = _bin(p[0], self.ox, self.ix, self.nx, self.slack)
        bj = _bin(p[1], self.oy, self.iy, self.ny, self.slack)
        bk = _bin(p[2], self.oz, self.iz, self.nz, self.slack)
        if bi >= 0 and bj >= 0 and bk >= 0:
            # The coarse bin, then the leaf in it (CellLocator.cell_bins).
            c = bi + self.nx * (bj + self.ny * bk)
            lx = self.leaf_dims[3 * c]
            ly = self.leaf_dims[3 * c + 1]
            li = _leaf((p[0] - self.ox) * self.ix, bi, lx)
            lj = _leaf((p[1] - self.oy) * self.iy, bj, ly)
            lk = _leaf((p[2] - self.oz) * self.iz, bk, self.leaf_dims[3 * c + 2])
            b = self.leaf_starts[c] + li + lx * (lj + ly * lk)
            for m in range(self.bin_offsets[b], self.bin_offsets[b + 1]):
                e = self.bin_cells[m]
                if e >= best_rank:
                    break                        # neither it nor any after can rank
                if self._left_out(e):
                    continue
                a, c, loaded = self._box(e, pts)
                s = self.tolerance * (c - a).norm()
                if (p[0] >= a[0] - s and p[0] <= c[0] + s
                        and p[1] >= a[1] - s and p[1] <= c[1] + s
                        and p[2] >= a[2] - s and p[2] <= c[2] + s):
                    kind = self.cells.cell_type(e)
                    if self.cells.NO_REFERENCE == 1 or (self.cells.NO_REFERENCE == 2
                                                        and self.cells.fanned(e) == 1):
                        # No parametric coordinates: a piece of the cell's fan (a
                        # polyline's segment) and the point's place in it, within
                        # the cell's tolerance.
                        # The nearest piece only where it could rank: not
                        # once a cell holding p is found.
                        near = 1 if e + self.ncells < best_rank else 0
                        tet, tpc, held = self.cells.locate_held(e, p, s, near)
                        if tet >= 0:
                            rank = e if held == 1 else e + self.ncells
                            if rank < best_rank:
                                best_rank = rank
                                best = e
                                best_type = kind
                                best_tet = tet
                                best_pc = tpc
                        continue
                    if self.CURVED == 0 and loaded == 0:
                        for j in range(self.cells.num_points(e)):
                            y = self.positions[self.cells.point_id(e, j)]
                            pts[3 * j] = y[0]
                            pts[3 * j + 1] = y[1]
                            pts[3 * j + 2] = y[2]
                    rank, pc = self._ranked_in(p, e, kind, s, pts)
                    if rank < best_rank:
                        best_rank = rank
                        best = e
                        best_type = kind
                        best_pc = pc
        return best, best_type, best_pc, best_tet, 1 if best_rank < self.ncells else 0

    @tack.func
    def _ranked_in(self, p, e, kind, s, pts):
        """``(rank, pc)`` of solid or surface cell ``e`` (of type ``kind``, its
        corners in ``pts`` unless the geometry is curved) for ``p``: ``e`` if it
        holds ``p``, ``e + ncells`` if it only comes within its tolerance ``s``,
        ``2 * ncells`` if neither; and ``p``'s coordinates there. Every search
        ranks a candidate by this, so they agree bit for bit."""
        pc = p - p
        converged = 0
        inside = 0
        near = p - p
        surface = 0
        if self.CURVED == 1:
            # As the cell-side search inverts a curved cell.
            pc, converged, inside, near = self.curved.locate(
                e, kind, p, shapes.HOLD_TOLERANCE)
            if kind == shapes.TRIANGLE or kind == shapes.QUAD or kind == shapes.PIXEL:
                surface = 1
        elif (self.kinds.PRESENT & 1) != 0 and kind == shapes.TETRA:
            pc, converged = self.tetra.world_to_parametric(pts, p)
            inside = self.tetra.is_inside(pc, shapes.HOLD_TOLERANCE)
            near = self.tetra.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 2) != 0 and kind == shapes.HEXAHEDRON:
            pc, converged = self.hexa.world_to_parametric(pts, p)
            inside = self.hexa.is_inside(pc, shapes.HOLD_TOLERANCE)
            near = self.hexa.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 4) != 0 and kind == shapes.WEDGE:
            pc, converged = self.wedge.world_to_parametric(pts, p)
            inside = self.wedge.is_inside(pc, shapes.HOLD_TOLERANCE)
            near = self.wedge.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 8) != 0 and kind == shapes.PYRAMID:
            pc, converged = self.pyramid.world_to_parametric(pts, p)
            inside = self.pyramid.is_inside(pc, shapes.HOLD_TOLERANCE)
            near = self.pyramid.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 16) != 0 and kind == shapes.VOXEL:
            pc, converged = self.voxel.world_to_parametric(pts, p)
            inside = self.voxel.is_inside(pc, shapes.HOLD_TOLERANCE)
            near = self.voxel.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 32) != 0 and kind == shapes.TRIANGLE:
            pc, converged = self.triangle.world_to_parametric(pts, p)
            inside = self.triangle.is_inside(pc, shapes.HOLD_TOLERANCE)
            surface = 1
            near = self.triangle.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 64) != 0 and kind == shapes.QUAD:
            pc, converged = self.quad.world_to_parametric(pts, p)
            inside = self.quad.is_inside(pc, shapes.HOLD_TOLERANCE)
            surface = 1
            near = self.quad.nearest_point(pts, p, pc)
        elif (self.kinds.PRESENT & 128) != 0 and kind == shapes.PIXEL:
            pc, converged = self.pixel.world_to_parametric(pts, p)
            inside = self.pixel.is_inside(pc, shapes.HOLD_TOLERANCE)
            surface = 1
            near = self.pixel.nearest_point(pts, p, pc)
        # As the locator: inside a solid, or within the tolerance of
        # the cell's nearest point; holding it (a surface: over it)
        # ranks first.
        d = near - p
        rank = 2 * self.ncells
        if converged == 1 and ((inside == 1 and surface == 0)
                               or d.dot(d) <= s * s):
            rank = e if inside == 1 else e + self.ncells
        return rank, pc

    @tack.func
    def weight(self, kind, j, pc):
        """Shape function ``j`` of a cell of type ``kind`` at ``pc``."""
        w = 0.0
        if (self.kinds.PRESENT & 1) != 0 and kind == shapes.TETRA:
            w = self.tetra.shape_function(j, pc)
        elif (self.kinds.PRESENT & 2) != 0 and kind == shapes.HEXAHEDRON:
            w = self.hexa.shape_function(j, pc)
        elif (self.kinds.PRESENT & 4) != 0 and kind == shapes.WEDGE:
            w = self.wedge.shape_function(j, pc)
        elif (self.kinds.PRESENT & 8) != 0 and kind == shapes.PYRAMID:
            w = self.pyramid.shape_function(j, pc)
        elif (self.kinds.PRESENT & 16) != 0 and kind == shapes.VOXEL:
            w = self.voxel.shape_function(j, pc)
        elif (self.kinds.PRESENT & 32) != 0 and kind == shapes.TRIANGLE:
            w = self.triangle.shape_function(j, pc)
        elif (self.kinds.PRESENT & 64) != 0 and kind == shapes.QUAD:
            w = self.quad.shape_function(j, pc)
        elif (self.kinds.PRESENT & 128) != 0 and kind == shapes.PIXEL:
            w = self.pixel.shape_function(j, pc)
        return w


@tack.func
def _index_span(u, margin, n):
    """The cells ``(i0, i1)`` along one axis of an image, of ``n``, within
    ``margin`` of index coordinate ``u`` (clamped to the grid; ``i1 < i0`` past
    it)."""
    f0 = min(max(u - margin, -1.0), n + 1.0)
    f1 = min(max(u + margin, -1.0), n + 1.0)
    return max(tack.i64(floor(f0)), 0), min(tack.i64(floor(f1)), n - 1)


@tack.func
def _last_at_most(axis, x, n):
    """The last of ``n`` increasing coordinates ``axis`` at most ``x``; -1 if none."""
    low = tack.i64(-1)
    high = tack.i64(n)
    while high - low > 1:
        mid = (low + high) // 2
        if axis[mid] <= x:
            low = mid
        else:
            high = mid
    return low


@tack.func
def _axis_span(axis, x, reach, n):
    """The cells ``(i0, i1)`` along one axis of a rectilinear grid, of ``n``
    (``n + 1`` coordinates in ``axis``), within ``reach`` of ``x``."""
    return (max(_last_at_most(axis, x - reach, n + 1), 0),
            min(_last_at_most(axis, x + reach, n + 1), n - 1))


@tack.device_class
class _GridSearch(_MeshSearch):
    """A point's cell in an image or a rectilinear grid (``CellLocator``'s
    ``structured``), its candidates found by arithmetic rather than bins: along
    each axis, the cells within the reach of the point that a cell holding it
    or within its tolerance can have -- an image's by its index coordinates, a
    rectilinear grid's by a binary search of each axis, as VTK's and Viskores'
    locators for them. Each candidate's box and tolerance are its corners', as
    ``CellLocator`` makes them, and it is ranked by ``_ranked_in``, as the bins'
    are: the same cell and coordinates, bit for bit, with nothing built."""

    #: 1 (an instance's, compiled in): a rectilinear grid; 0: an image.
    RECTILINEAR = 0
    #: 3: a solid grid; 2: a sheet, whose cells have one layer along z.
    DIMENSION = 3

    def __init__(self, cells, present, positions, locator, tolerance, neighbors=None):
        grid = locator.structured
        self._hold_cells(cells, present, positions, locator, tolerance, neighbors)
        # The element type of the corners' local array (and _MeshSearch's boxes).
        self.lo = tack.zeros((1,), tack.vec(3, locator.data.dtype))
        self.hi = self.lo
        self.cx, self.cy, self.cz = grid.cells
        if len(locator.data.topology.point_dims) == 2:
            self.DIMENSION = 2
        if grid.axes is not None:
            self.RECTILINEAR = 1
            self.xs, self.ys, self.zs = grid.axes
            self.rx, self.ry, self.rz = grid.reach
            self.ox = self.oy = self.oz = 0.0
            self.a00 = self.a01 = self.a02 = self.a10 = self.a11 = self.a12 = 0.0
            self.a20 = self.a21 = self.a22 = 0.0
        else:
            # Never read (RECTILINEAR is 0), but typed as axes are.
            self.xs = self.ys = self.zs = tack.zeros((1,), locator.data.dtype)
            self.rx, self.ry, self.rz = grid.reach
            self.ox, self.oy, self.oz = grid.origin
            ((self.a00, self.a01, self.a02), (self.a10, self.a11, self.a12),
             (self.a20, self.a21, self.a22)) = grid.to_index

    @tack.func
    def _candidates(self, p):
        """``(i0, i1, j0, j1, k0, k1)``: the cells along each axis to try for ``p``."""
        i0 = tack.i64(0)
        i1 = tack.i64(-1)
        j0 = tack.i64(0)
        j1 = tack.i64(-1)
        k0 = tack.i64(0)
        k1 = tack.i64(0)
        if self.RECTILINEAR == 1:
            i0, i1 = _axis_span(self.xs, p[0], self.rx, self.cx)
            j0, j1 = _axis_span(self.ys, p[1], self.ry, self.cy)
            if self.DIMENSION == 3:
                k0, k1 = _axis_span(self.zs, p[2], self.rz, self.cz)
        else:
            dx = p[0] - self.ox
            dy = p[1] - self.oy
            dz = p[2] - self.oz
            i0, i1 = _index_span(self.a00 * dx + self.a01 * dy + self.a02 * dz, self.rx,
                                 self.cx)
            j0, j1 = _index_span(self.a10 * dx + self.a11 * dy + self.a12 * dz, self.ry,
                                 self.cy)
            if self.DIMENSION == 3:
                k0, k1 = _index_span(self.a20 * dx + self.a21 * dy + self.a22 * dz, self.rz,
                                     self.cz)
        return i0, i1, j0, j1, k0, k1

    @tack.func
    def find_ranked(self, p):
        """``find``'s ``(e, kind, pc, tet)`` and ``held``, as ``_MeshSearch``'s."""
        best = self.ncells
        best_rank = 2 * self.ncells
        best_type = 0
        best_pc = p - p
        pts = tack.local_array_like(self.lo, 24)
        i0, i1, j0, j1, k0, k1 = self._candidates(p)
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    e = i + self.cx * (j + self.cy * k)
                    if e < best_rank and not self._left_out(e):
                        # The cell's box, as CellLocator's (its corners' least and
                        # greatest), from the corners the test reads.
                        a = self.positions[self.cells.point_id(e, 0)]
                        c = a
                        for m in range(self.cells.num_points(e)):
                            y = self.positions[self.cells.point_id(e, m)]
                            pts[3 * m] = y[0]
                            pts[3 * m + 1] = y[1]
                            pts[3 * m + 2] = y[2]
                            a = min(a, y)
                            c = max(c, y)
                        s = self.tolerance * (c - a).norm()
                        if (p[0] >= a[0] - s and p[0] <= c[0] + s
                                and p[1] >= a[1] - s and p[1] <= c[1] + s
                                and p[2] >= a[2] - s and p[2] <= c[2] + s):
                            kind = self.cells.cell_type(e)
                            rank, pc = self._ranked_in(p, e, kind, s, pts)
                            if rank < best_rank:
                                best_rank = rank
                                best = e
                                best_type = kind
                                best_pc = pc
        return best, best_type, best_pc, -1, 1 if best_rank < self.ncells else 0


def mesh_search(data, locator, positions=None, strict=True, neighbors=False, marks=None):
    """A ``_MeshSearch`` over ``data`` with ``locator``'s bins, or ``None`` where
    this module cannot serve the dataset (see the module's docstring); with
    ``neighbors``, walking to a hint's face neighbours too (where the locator
    has them, ``CellLocator.cell_neighbors``), except on an image or a
    rectilinear grid, whose search by arithmetic is as cheap (``_GridSearch``).
    ``marks`` (cell ghost marks) leaves hidden and refined cells out
    (``_MeshSearch.with_masks``)."""
    search = _search_of(data, locator, positions, strict, neighbors)
    return search.with_masks(marks) if search is not None and marks is not None else search


def _search_of(data, locator, positions, strict, neighbors):
    from tack.dataset.locator import _TOLERANCE

    geometry = data.geometry
    # No cells is served too: every point is outside.
    if not isinstance(geometry.space, H1):
        return None
    curved = None
    if geometry.space.order != 1 and data.num_cells:
        curved = curved_cells(data)
        if curved is None:
            return None
    if positions is None:
        # A curved geometry's points come first among its values: the corners.
        positions = _as_vectors(geometry.values, data.dtype)
    found = cells_by_id(data, positions, strict=strict)
    if found is None or (curved is not None and not isinstance(found[0], (_FlatCells,
                                                                          _GridCells))):
        return None
    cells, present = found
    if getattr(locator, "structured", None) is not None and isinstance(cells, _GridCells):
        # No walk to the neighbours: finding a cell by arithmetic costs about
        # what trying six neighbours does, and needs no table.
        return _GridSearch(cells, present, positions, locator, _TOLERANCE)
    if isinstance(cells, _PolyhedralMesh) and locator.moved_cell_points is not None:
        cells.moved(*locator.moved_cell_points)
    return _MeshSearch(cells, present, positions, locator, _TOLERANCE,
                       locator.cell_neighbors() if neighbors else None, curved)


# ── Fields by cell id ───────────────────────────────────────────────

@tack.device_class
class _PointValues:
    """Point data by cell id: interpolated by the cell's shape functions, or in a
    polyhedron linear on its sub-tetrahedron (a polygon, its triangle)."""

    def __init__(self, values):
        self.values = values

    @tack.func
    def get(self, p):
        """Point ``p``'s value (as a field view's ``get``, for ``mvc_value``)."""
        return self.values[p]

    @tack.func
    def value(self, mesh, e, kind, pc, tet):
        v = self.values[mesh.cells.point_id(e, 0)]
        if mesh.cells.NO_REFERENCE == 1 or (mesh.cells.NO_REFERENCE == 2
                                            and mesh.cells.fanned(e) == 1):
            v = mesh.cells.tet_value_of(self, e, tet, pc)
        else:
            v = v * mesh.weight(kind, 0, pc)
            for j in range(1, mesh.cells.num_points(e)):
                v += self.values[mesh.cells.point_id(e, j)] * mesh.weight(kind, j, pc)
        return v


@tack.device_class
class _CellValues:
    """Cell data by cell id: constant in each cell."""

    def __init__(self, values):
        self.values = values

    @tack.func
    def value(self, mesh, e, kind, pc, tet):
        return self.values[e]


@tack.device_class
class _OneShapeValues:
    """``_ViewValues`` for a mesh of one shape: its one field view, called directly."""

    def __init__(self, view, local):
        self.view = view
        self.local = local

    @tack.func
    def value(self, mesh, e, kind, pc, tet):
        return self.view.value(self.local[e], pc)


@tack.device_class
class _ViewValues(_ByShape):
    """A field of any interpolated space by cell id, through its groups' field views:
    ``value`` as the cell-side path evaluates it."""

    @tack.func
    def value(self, mesh, e, kind, pc, tet):
        c = self.local[e]
        # The first value, which types v, from the tetrahedra's view: at the cell's
        # own index only for a tetrahedron. A view stands in for the shapes the
        # mesh lacks, and another shape's cell's index in its own group ran past
        # the end of that one (9 hexahedra read at index 32), however the value
        # was then discarded; index 0 is in every view's group.
        first = c - c
        if (self.kinds.PRESENT & 1) != 0 and kind == shapes.TETRA:
            first = c
        v = self.tetra.value(first, pc)
        if (self.kinds.PRESENT & 2) != 0 and kind == shapes.HEXAHEDRON:
            v = self.hexa.value(c, pc)
        elif (self.kinds.PRESENT & 4) != 0 and kind == shapes.WEDGE:
            v = self.wedge.value(c, pc)
        elif (self.kinds.PRESENT & 8) != 0 and kind == shapes.PYRAMID:
            v = self.pyramid.value(c, pc)
        elif (self.kinds.PRESENT & 16) != 0 and kind == shapes.VOXEL:
            v = self.voxel.value(c, pc)
        elif (self.kinds.PRESENT & 32) != 0 and kind == shapes.TRIANGLE:
            v = self.triangle.value(c, pc)
        elif (self.kinds.PRESENT & 64) != 0 and kind == shapes.QUAD:
            v = self.quad.value(c, pc)
        elif (self.kinds.PRESENT & 128) != 0 and kind == shapes.PIXEL:
            v = self.pixel.value(c, pc)
        return v


def field_by_id(data, field):
    """``field`` read by cell id (``_PointValues`` or ``_CellValues`` over its
    materialized values; ``_ViewValues`` for another interpolated space of one
    layout per shape), or ``None`` for a space this module does not serve."""
    space = field.space
    if (isinstance(space, H1) and space.order == 1) or space is Values(data, "points"):
        return _PointValues(arrays.materialize(field.values))
    if isinstance(space, Constant) or space is Values(data, "cells"):
        return _CellValues(arrays.materialize(field.values))
    if getattr(space, "interpolated", False) and not space.varies and data.num_cells:
        from tack.dataset.topology import StructuredTopology, UnstructuredTopology

        if isinstance(data.topology, (UnstructuredTopology, StructuredTopology)):
            found = _by_shape(data, data.launch_groups("cells", [field]), field.view)
            if found is not None:
                return (_OneShapeValues(*_one_shape(found)) if _single(found)
                        else _ViewValues(*found))
    return None

