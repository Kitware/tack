# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's faces as a side map, as VTK's ``vtkUnstructuredGridSideMap`` stores them
(``docs/design/plans/filters-memory.md``, D3b): the mapping between the cells' sides and
the faces, stored, and everything else about a face computed from it.

- **A half-side** is a (cell, local face) pair, addressed by arithmetic in the
  topology's group layout: group ``g``'s cell ``c`` (its index in the group) and local
  face ``f`` are half-side ``group_starts[g] + c * NUM_FACES + f``, as VTK's are
  ``CellSideOffsets[cell] + localSide``. Tack's groups need no offset a cell: a
  group's cells are all of one shape, so a half-side's group is found among a few
  ranges, its cell and face by one division by a constant, and its cell's points and
  id are the group's view's (``point_id``, ``entity_id``), which the topology keeps.
- **Stored:** ``side_face``, each half-side's face (VTK's ``HalfSideToSide``), and
  ``half_sides``, each face's two half-sides, the first its side 0, -1 where the face
  has no such side (VTK's inverse, its first half-side the representative).
- **Computed** (``tack.arrays`` implicit arrays over a ``_SideMap``): a face's ``rows``
  from its side 0's cell, as that cell walks the face (``topology._face_row``: outward,
  a collapsed face as the polygon of its distinct corners); ``kinds`` from the face's
  shape in that cell (a quadrilateral's row may be a collapsed triangle's); ``sides``
  from the two half-sides; a half-side's ``side_slot`` by whether it is its face's
  first; ``side_orientation`` 0 for side 0 (``_COLLAPSED_SIDE`` where its face is
  collapsed), and for side 1 where its cell's walk starts in side 0's row and which
  way it goes (``topology._orientation``).

**Polyhedra** keep what they store: their faces' points are the topology's
``face_points``, under their own ids (the first ``polyhedral`` face ids), and a
polyhedral face's sides ``[cell0, local0, cell1, local1]`` are stored
(``polyhedral_sides``), since a polyhedron's (cell, local face) is a position in the
topology's ``cell_faces``, not a half-side of the group layout. A shaped cell beside a
polyhedral face is a half-side of it as well, in ``half_sides``, at the side it takes.

The numbering, rows, sides, slots and orientations are the explicit tables' as the
derivations made them (``test_side_map.py``)."""

import tack
from tack.arrays import _Implicit, _metadata
from tack.dataset import shapes
from tack.dataset.topology import (
    _NO_POINT,
    _face_row,
    _orientation,
    _row_kind,
    _row_points,
    _stored_row,
)
from tack.dataset.views import _COLLAPSED_SIDE, _FaceIncidence

__all__ = []

#: The shapes whose groups a half-side can be in, in the order of a map's views
#: (``by_id._SHAPES``'): the solids, then the 2D cells, whose faces are edges.
_SHAPES = (shapes.Tetra, shapes.Hexahedron, shapes.Wedge, shapes.Pyramid, shapes.Voxel,
           shapes.Triangle, shapes.Quad, shapes.Pixel)
_NAMES = ("tetra", "hexa", "wedge", "pyramid", "voxel", "triangle", "quad", "pixel")


# ── A half-side in a group's view ───────────────────────────────────

@tack.func
def _in_group(view, start, h):
    """Half-side ``h`` of the group from ``start``: its cell's index in the group and
    its local face."""
    c = (h - start) // view.NUM_FACES
    return c, h - start - c * view.NUM_FACES


@tack.func
def _walk(view, start, h):
    """Half-side ``h``'s face as its cell walks it (``_face_row``), and the number of
    corners of the cell's own face, more than the row's where the face collapses."""
    c, f = _in_group(view, start, h)
    return _face_row(view, c, f), view.face_num_points(f)


@tack.func
def _owner(view, start, h):
    """Half-side ``h``'s cell id and local face."""
    c, f = _in_group(view, start, h)
    return view.entity_id(c), f


@tack.func
def _kind(view, start, h):
    """The shape of half-side ``h``'s face: its cell's face's, but where a
    quadrilateral names a corner twice, the triangle it is (``_row_kind``). A triangle
    or a line keeps its shape whatever its points."""
    c, f = _in_group(view, start, h)
    shape = view.face_shape(f)
    kind = shape
    if shape == shapes.QUAD:
        kind = _row_kind(_face_row(view, c, f))
    return kind


# ── What a map stores of polyhedral faces ───────────────────────────

class _NoStoredFaces:
    """A map of shaped cells alone: no face is a polyhedron's."""

    @tack.func
    def stored(self, f):
        return 0

    @tack.func
    def stored_row(self, f):
        return [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]

    @tack.func
    def stored_kind(self, f):
        return 0

    @tack.func
    def stored_sides(self, f):
        return [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]


class _StoredFaces:
    """A mixed topology's polyhedral faces, the first ``polyhedral`` face ids: their
    points in the topology's ``face_offsets``/``face_points``, their sides stored
    (``polyhedral_sides``)."""

    @tack.func
    def stored(self, f):
        return 1 if f < self.polyhedral else 0

    @tack.func
    def stored_row(self, f):
        """Three or four points, a polygon's edge two (padded with -1); none (-1s) for
        a polygon of more, whose points stay in ``face_points`` (``_stored_row``)."""
        return _stored_row(self.face_offsets, self.face_points, f)

    @tack.func
    def stored_kind(self, f):
        n = self.face_offsets[f + 1] - self.face_offsets[f]
        return (shapes.LINE if n == 2 else (shapes.TRIANGLE if n == 3 else
                                            (shapes.QUAD if n == 4 else shapes.POLYGON)))

    @tack.func
    def stored_sides(self, f):
        return self.polyhedral_sides[f]


class _Ids32:
    @tack.func
    def ids(self, x):
        return tack.i32(x)


class _Ids64:
    @tack.func
    def ids(self, x):
        return tack.i64(x)


# ── The map ─────────────────────────────────────────────────────────

class _SideMap:
    """The faces' stored mapping and the groups' views a half-side is read through
    (the module's docstring). One view a shape of ``_SHAPES`` (``tetra``, ``hexa``,
    ...), with its half-sides ``[start_<name>, end_<name>)``; a shape the mesh lacks
    holds the first present one's view and an empty range, and its code is compiled
    in only where ``PRESENT``, a class constant, has its bit. ``ids`` casts to the
    topology's ``id_dtype``."""

    PRESENT = 0

    @property
    def _device(self):
        return self.side_face._device

    @tack.func
    def walk(self, h):
        """Half-side ``h``'s face as its cell walks it, and the corners of the cell's
        face (``_walk``); -1s and 0 for no half-side."""
        row = [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]
        n = 0
        if (self.PRESENT & 1) != 0 and h >= self.start_tetra and h < self.end_tetra:
            row, n = _walk(self.tetra, self.start_tetra, h)
        elif (self.PRESENT & 2) != 0 and h >= self.start_hexa and h < self.end_hexa:
            row, n = _walk(self.hexa, self.start_hexa, h)
        elif (self.PRESENT & 4) != 0 and h >= self.start_wedge and h < self.end_wedge:
            row, n = _walk(self.wedge, self.start_wedge, h)
        elif (self.PRESENT & 8) != 0 and h >= self.start_pyramid and h < self.end_pyramid:
            row, n = _walk(self.pyramid, self.start_pyramid, h)
        elif (self.PRESENT & 16) != 0 and h >= self.start_voxel and h < self.end_voxel:
            row, n = _walk(self.voxel, self.start_voxel, h)
        elif (self.PRESENT & 32) != 0 and h >= self.start_triangle and h < self.end_triangle:
            row, n = _walk(self.triangle, self.start_triangle, h)
        elif (self.PRESENT & 64) != 0 and h >= self.start_quad and h < self.end_quad:
            row, n = _walk(self.quad, self.start_quad, h)
        elif (self.PRESENT & 128) != 0 and h >= self.start_pixel and h < self.end_pixel:
            row, n = _walk(self.pixel, self.start_pixel, h)
        return row, n

    @tack.func
    def owner(self, h):
        """Half-side ``h``'s cell id and local face; -1, -1 for no half-side."""
        cell = _NO_POINT
        f = _NO_POINT
        if (self.PRESENT & 1) != 0 and h >= self.start_tetra and h < self.end_tetra:
            cell, f = _owner(self.tetra, self.start_tetra, h)
        elif (self.PRESENT & 2) != 0 and h >= self.start_hexa and h < self.end_hexa:
            cell, f = _owner(self.hexa, self.start_hexa, h)
        elif (self.PRESENT & 4) != 0 and h >= self.start_wedge and h < self.end_wedge:
            cell, f = _owner(self.wedge, self.start_wedge, h)
        elif (self.PRESENT & 8) != 0 and h >= self.start_pyramid and h < self.end_pyramid:
            cell, f = _owner(self.pyramid, self.start_pyramid, h)
        elif (self.PRESENT & 16) != 0 and h >= self.start_voxel and h < self.end_voxel:
            cell, f = _owner(self.voxel, self.start_voxel, h)
        elif (self.PRESENT & 32) != 0 and h >= self.start_triangle and h < self.end_triangle:
            cell, f = _owner(self.triangle, self.start_triangle, h)
        elif (self.PRESENT & 64) != 0 and h >= self.start_quad and h < self.end_quad:
            cell, f = _owner(self.quad, self.start_quad, h)
        elif (self.PRESENT & 128) != 0 and h >= self.start_pixel and h < self.end_pixel:
            cell, f = _owner(self.pixel, self.start_pixel, h)
        return cell, f

    @tack.func
    def kind(self, h):
        """The shape of half-side ``h``'s face (``_kind``)."""
        k = 0
        if (self.PRESENT & 1) != 0 and h >= self.start_tetra and h < self.end_tetra:
            k = _kind(self.tetra, self.start_tetra, h)
        elif (self.PRESENT & 2) != 0 and h >= self.start_hexa and h < self.end_hexa:
            k = _kind(self.hexa, self.start_hexa, h)
        elif (self.PRESENT & 4) != 0 and h >= self.start_wedge and h < self.end_wedge:
            k = _kind(self.wedge, self.start_wedge, h)
        elif (self.PRESENT & 8) != 0 and h >= self.start_pyramid and h < self.end_pyramid:
            k = _kind(self.pyramid, self.start_pyramid, h)
        elif (self.PRESENT & 16) != 0 and h >= self.start_voxel and h < self.end_voxel:
            k = _kind(self.voxel, self.start_voxel, h)
        elif (self.PRESENT & 32) != 0 and h >= self.start_triangle and h < self.end_triangle:
            k = _kind(self.triangle, self.start_triangle, h)
        elif (self.PRESENT & 64) != 0 and h >= self.start_quad and h < self.end_quad:
            k = _kind(self.quad, self.start_quad, h)
        elif (self.PRESENT & 128) != 0 and h >= self.start_pixel and h < self.end_pixel:
            k = _kind(self.pixel, self.start_pixel, h)
        return k

    # ── Per face ──

    @tack.func
    def face_row(self, f):
        """Face ``f``'s points in side 0's outward order, padded with -1."""
        row = [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]
        n = 0
        if self.stored(f) == 1:
            row = self.stored_row(f)
        else:
            row, n = self.walk(self.half_sides[f][0])
        return row

    @tack.func
    def face_kind(self, f):
        k = 0
        if self.stored(f) == 1:
            k = self.stored_kind(f)
        else:
            k = self.kind(self.half_sides[f][0])
        return k

    @tack.func
    def face_sides(self, f):
        """``[cell0, local0, cell1, local1]``, the second pair -1 on the boundary."""
        sides = [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]
        if self.stored(f) == 1:
            sides = self.stored_sides(f)
        else:
            pair = self.half_sides[f]
            c0, f0 = self.owner(pair[0])
            c1, f1 = self.owner(pair[1])
            sides = [c0, f0, c1, f1]
        return sides

    # ── Per half-side ──

    @tack.func
    def slot(self, h):
        """0 if half-side ``h`` is its face's side 0, else 1."""
        return 0 if self.half_sides[self.side_face[h]][0] == h else 1

    @tack.func
    def orientation(self, h):
        """``Faces.side_orientation`` of half-side ``h``: 0 on side 0 of a face of
        shaped cells (``_COLLAPSED_SIDE`` where the cell's face collapses), else where
        the cell's walk starts in the face's row and which way it goes
        (``_orientation``); -1 where it goes round neither way."""
        mine, n = self.walk(h)
        return self.orientation_from(h, mine, n)

    @tack.func
    def orientation_from(self, h, mine, n):
        """``orientation(h)`` given the half-side's own walk of its face, ``mine``, and
        its cell's face's corners, ``n``: what a cell's view has at hand."""
        face = self.side_face[h]
        o = 0
        if self.stored(face) == 1:
            o = _orientation(mine, self.stored_row(face), n)
        elif self.half_sides[face][0] == h:
            o = _COLLAPSED_SIDE if n > _row_points(mine) else 0
        else:
            first, m = self.walk(self.half_sides[face][0])
            o = _orientation(mine, first, n)
        return o


_MAPS = {}


def map_class(present, mixed, wide):
    """The ``_SideMap`` class of a mesh with the shapes of ``present`` (bits in
    ``_SHAPES``' order), polyhedral faces or not (``mixed``), and i64 ids or i32."""
    key = (present, mixed, wide)
    if key not in _MAPS:
        bases = (_SideMap, _StoredFaces if mixed else _NoStoredFaces,
                 _Ids64 if wide else _Ids32)
        _MAPS[key] = tack.device_class(type(f"_SideMap{present}{'M' if mixed else ''}"
                                            f"{64 if wide else 32}", bases,
                                            {"PRESENT": present}))
    return _MAPS[key]


def side_map(topology, cell_groups, group_starts, side_face, half_sides, polyhedral=0,
             polyhedral_sides=None):
    """The ``_SideMap`` of these faces: the groups' views (``cell_groups``, at
    ``group_starts``), the stored ``side_face`` and ``half_sides``, and for a mixed
    topology its first ``polyhedral`` faces' points and stored sides."""
    present = 0
    found = {}
    for group in cell_groups:
        if group.count:
            i = _SHAPES.index(group.shape)
            present |= 1 << i
            found[i] = group
    mixed = polyhedral_sides is not None
    at = map_class(present, mixed, topology.id_dtype == tack.i64)()
    first = next(iter(found.values()), None)
    for i, name in enumerate(_NAMES):
        group = found.get(i, first)
        if group is None:
            # No half-side at all (a mesh of polyhedra): no view is read, but the
            # attributes are a shape's view; an empty group of tetrahedra.
            group = _empty_group(topology)
        setattr(at, name, group.view())
        start = group_starts[group] if i in found else 0
        setattr(at, "start_" + name, start)
        setattr(at, "end_" + name, start + group.count * group.shape.NUM_FACES
                if i in found else 0)
    at.side_face = side_face
    at.half_sides = half_sides
    if mixed:
        at.polyhedral = polyhedral
        at.face_offsets = topology.face_offsets
        at.face_points = topology.face_points
        at.polyhedral_sides = polyhedral_sides
    return at


def _empty_group(topology):
    """A group of no tetrahedra, on the topology's device."""
    from tack.dataset.views import DomainGroup, _Cells

    with topology.device:
        rows = tack.empty((0, shapes.Tetra.NUM_POINTS), topology.id_dtype)
        cell_ids = tack.empty((0,), topology.id_dtype)
    return DomainGroup(_Cells, shapes.Tetra, (rows, cell_ids, 0), 0, 0)


# ── The computed tables ─────────────────────────────────────────────

class _Computed(_Implicit):
    """A face table computed from a ``_SideMap`` (``at``), on its device."""

    def __init__(self, at, count, width, dtype):
        self.at = at
        _metadata(self, count, width, dtype)


@tack.device_class
class FaceRows(_Computed):
    """Each face's points in side 0's outward order, padded with -1: ``Faces.rows``."""

    def __init__(self, at, count, dtype):
        super().__init__(at, count, 4, dtype)

    @tack.func
    def get(self, f):
        r = self.at.face_row(f)
        return [self.at.ids(r[0]), self.at.ids(r[1]), self.at.ids(r[2]), self.at.ids(r[3])]


@tack.device_class
class FaceKinds(_Computed):
    """Each face's shape id, ``i8``: ``Faces.kinds``."""

    def __init__(self, at, count):
        super().__init__(at, count, None, tack.i8)

    @tack.func
    def get(self, f):
        return tack.i8(self.at.face_kind(f))


@tack.device_class
class FaceSides(_Computed):
    """Each face's ``[cell0, local0, cell1, local1]``: ``Faces.sides``."""

    def __init__(self, at, count, dtype):
        super().__init__(at, count, 4, dtype)

    @tack.func
    def get(self, f):
        s = self.at.face_sides(f)
        return [self.at.ids(s[0]), self.at.ids(s[1]), self.at.ids(s[2]), self.at.ids(s[3])]


@tack.device_class
class SideSlots(_Computed):
    """Each half-side's side of its face, 0 or 1, ``i8``: ``Faces.side_slot``."""

    def __init__(self, at, count):
        super().__init__(at, count, None, tack.i8)

    @tack.func
    def get(self, h):
        return tack.i8(self.at.slot(h))


@tack.device_class
class SideOrientations(_Computed):
    """Each half-side's orientation on its face, ``i8``: ``Faces.side_orientation``."""

    def __init__(self, at, count):
        super().__init__(at, count, None, tack.i8)

    @tack.func
    def get(self, h):
        return tack.i8(max(self.at.orientation(h), 0))


# ── A cell's faces, through the map ──────────────────────────────────

class SideMapIncidence(_FaceIncidence):
    """``views._FaceIncidence`` of a mesh whose faces are a side map (``face_map``):
    a cell's side and orientation on each of its faces from the map, its own walk of
    the face read from the cell itself rather than found again from the half-side."""

    @tack.func
    def face_side(self, c, f):
        return tack.i8(self.face_map.slot(self.face_start + self.index(c) * self.NUM_FACES
                                          + f))

    @tack.func
    def face_orientation(self, c, f):
        h = self.face_start + self.index(c) * self.NUM_FACES + f
        return tack.i8(max(self.face_map.orientation_from(h, _face_row(self, c, f),
                                                          self.face_num_points(f)), 0))


# ── Checks made once, as the map is built ───────────────────────────

@tack.kernel
def side_one_problems(at, half_sides, first, bad):
    # [0]: faces of shaped cells (from ``first``) whose side 1 goes round side 0's
    # row neither way.
    for f in range(first, half_sides.shape[0]):
        h = half_sides[f][1]
        if h >= 0:
            if at.orientation(h) < 0:
                tack.atomic_add(bad, 0, 1)
