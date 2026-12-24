# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's faces as a side map, as VTK's ``vtkUnstructuredGridSideMap`` stores them
(``docs/design/plans/filters-memory.md``, D3b): the mapping between the cells' sides and
the faces, stored, and everything else about a face computed from it.

- **A half-side** is a (cell, local face) pair. Its id is ``cell * 8 + local face``:
  VTK's ``CellSideOffsets[cell] + localSide`` at a fixed stride, more than any shape's
  faces, so no offset a cell is stored. Its cell's points are the topology's own
  (``types``, ``offsets``, ``connectivity``) and its face's corners its type's
  (``_face_tables``), so a half-side is read with no branch on its cell's shape: on
  the M6 wing's tetrahedra and wedges, finding a half-side's group among the groups'
  ranges (the per-(cell, local face) layout, its first form) mispredicted a branch a
  face, and ``face_centers`` took 2.6 times as long as on stored rows.
- **Stored:** ``side_face``, each (cell, local face)'s face in the topology's group
  layout (VTK's ``HalfSideToSide``), and ``half_sides``, each face's two half-sides,
  the first its side 0, -1 where the face has no such side (VTK's inverse, its first
  half-side the representative).
- **Computed** (``tack.arrays`` implicit arrays over a ``_SideMap``): a face's ``rows``
  from its side 0's cell, as that cell walks the face (``topology._walked``: outward,
  a collapsed face as the polygon of its distinct corners); ``sides`` from the two
  half-sides.
- **Made once, a byte a face:** ``kinds``, the face's shape in its side 0's cell (a
  quadrilateral's row may be a collapsed triangle's), computed by ``FaceKinds`` and
  stored: ``Faces.groups()`` and every kernel over the faces by shape read it, and
  computed it walked side 0's face again on each read.
- **Made once, a byte a (cell, local face)** (``side_info``, read by ``side_slot`` and
  ``side_orientation``): its slot, whether it is its face's first, and its
  orientation, 0 for side 0 (``_COLLAPSED_SIDE`` where its face is collapsed), and
  for side 1 where its cell's walk starts in side 0's row and which way it goes
  (``topology._orientation``). Side 1's needs side 0's row, another cell's: computed
  on every read of a cell's faces, it made traces (and so jump) twice as slow.

**Read by cells:** a filter that reads every face's corners (``face_geometry``,
``face_centers``) walks the cells instead (``side_zero_views``): each writes the faces
it is side 0 of, from its own corners (``side_zero_corners``), so the points are read
in the cells' order, not through each face's cell out of order (#780).

**Polyhedra** keep what they store: their faces' points are the topology's
``face_points``, under their own ids (the first ``polyhedral`` face ids), and a
polyhedral face's sides ``[cell0, local0, cell1, local1]`` are stored
(``polyhedral_sides``), since a polyhedron's faces are a list of its own
(``cell_faces``), not a shape's. A shaped cell beside a polyhedral face is a half-side
of it as well, in ``half_sides``, at the side it takes.

The numbering, rows, sides, slots and orientations are the explicit tables' as the
derivations made them (``test_side_map.py``)."""

import numpy as np

import tack
from tack.arrays import _Implicit, _metadata, size_of
from tack.dataset import shapes
from tack.dataset.topology import (
    _NO_POINT,
    _SIDE_BITS,
    _face_row,
    _orientation,
    _row_kind,
    _row_points,
    _stored_row,
    _walked,
)
from tack.dataset.views import _COLLAPSED_SIDE

__all__ = []

#: A half-side's id is its cell's shifted by this, plus its local face: bits for
#: more than any shape's six faces.
SIDE_BITS = _SIDE_BITS

#: The shapes whose faces a half-side can be, by VTK type: ``_face_tables`` holds
#: ``_FACES`` entries a type, up to ``_TYPES`` types.
_SHAPES = (shapes.Tetra, shapes.Hexahedron, shapes.Wedge, shapes.Pyramid, shapes.Voxel,
           shapes.Triangle, shapes.Quad, shapes.Pixel)
_FACES = tack.constant(6)
_TYPES = 1 + max(int(s.ID) for s in _SHAPES)


# ── The shapes' faces, by type ──────────────────────────────────────

@tack.kernel
def _shape_faces(cells, at, counts, kinds, corners):
    # One cell's faces' corner counts, shapes and corners, at ``at`` (its type's).
    for c in cells:
        for f in range(cells.NUM_FACES):
            n = cells.face_num_points(f)
            counts[at + f] = n
            kinds[at + f] = cells.face_shape(f)
            for k in range(4):
                corners[4 * (at + f) + k] = cells.face_corner(f, k) if k < n else -1


_TABLES = []


def _face_tables():
    """``(counts, kinds, corners)``, host arrays: per VTK type ``t`` and local face
    ``f`` (entry ``t * _FACES + f``) its number of corners, its shape and its corners
    (four an entry, -1 past its count), read from the shapes themselves on the CPU, so
    the two cannot disagree; 0s for a type that is no shape."""
    if not _TABLES:
        from tack.dataset.views import DomainGroup, _Cells

        counts = np.zeros(_TYPES * _FACES, np.int32)
        kinds = np.zeros(_TYPES * _FACES, np.int32)
        corners = np.full(4 * _TYPES * _FACES, -1, np.int32)
        with tack.device("cpu"):
            c = tack.zeros((_TYPES * _FACES,), tack.i32)
            k = tack.zeros((_TYPES * _FACES,), tack.i32)
            p = tack.full((4 * _TYPES * _FACES,), -1, tack.i32)
            for shape in _SHAPES:
                rows = tack.zeros((1, shape.NUM_POINTS), tack.i32)
                group = DomainGroup(_Cells, shape, (rows, tack.zeros((1,), tack.i32), 1), 1, 0)
                _shape_faces(group.view(), int(shape.ID) * _FACES, c, k, p)
            counts[:], kinds[:], corners[:] = c.numpy(), k.numpy(), p.numpy()
        _TABLES.extend((counts, kinds, corners))
    return tuple(_TABLES)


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
    """The faces' stored half-sides (``half_sides``) and what a half-side is read
    through: the topology's ``types``, ``offsets`` and ``connectivity``, and the
    shapes' face tables by type (``counts``, ``kinds``, ``corners``,
    ``_face_tables``). ``ids`` casts to the topology's ``id_dtype``."""

    @property
    def _device(self):
        return self.half_sides._device

    @tack.func
    def entry(self, v):
        """Half-side ``v``'s cell, and its face's entry in the face tables."""
        e = v >> SIDE_BITS
        return e, tack.i32(self.types[e]) * _FACES + tack.i32(v - (e << SIDE_BITS))

    @tack.func
    def walk(self, v):
        """Half-side ``v``'s face as its cell walks it (``topology._face_row``), and
        the corners of the cell's face, more than the row's where it collapses."""
        e, k = self.entry(v)
        n = self.counts[k]
        base = self.offsets[e]
        # Every corner read, the third and fourth of a face that has none at the
        # cell's first point (whose -1 is chosen after): no branch on the face's
        # shape, so the copies of a row a kernel reads point by point are one.
        p0 = self.connectivity[base + self.corners[4 * k]]
        p1 = self.connectivity[base + self.corners[4 * k + 1]]
        # A missing corner is -1 by arithmetic, not a choice, which the compiler
        # would make a branch about the load, once a copy.
        q2 = self.connectivity[base + max(self.corners[4 * k + 2], 0)]
        q3 = self.connectivity[base + max(self.corners[4 * k + 3], 0)]
        has2 = tack.i32(n >= 3)
        has3 = tack.i32(n == 4)
        return _walked(n, p0, p1, q2 * has2 + (has2 - 1), q3 * has3 + (has3 - 1)), n

    @tack.func
    def kind(self, v):
        """The shape of half-side ``v``'s face: its cell's face's, but where a
        quadrilateral names a corner twice, the triangle it is (``_row_kind``). A
        triangle or a line keeps its shape whatever its points."""
        e, k = self.entry(v)
        kind = self.kinds[k]
        if kind == shapes.QUAD:
            row, n = self.walk(v)
            kind = _row_kind(row)
        return kind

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
            v0 = pair[0]
            v1 = pair[1]
            c1 = v1 >> SIDE_BITS
            sides = [v0 >> SIDE_BITS, v0 - ((v0 >> SIDE_BITS) << SIDE_BITS),
                     c1 if v1 >= 0 else v1, v1 - (c1 << SIDE_BITS) if v1 >= 0 else v1]
        return sides

    # ── Per (cell, local face) ──

    @tack.func
    def orientation(self, face, slot, mine, n):
        """``Faces.side_orientation`` of a cell's face on ``face``, at ``slot``, that
        it walks ``mine`` with ``n`` corners of its own: 0 on side 0 of a face of
        shaped cells (``_COLLAPSED_SIDE`` where the cell's face collapses), else where
        the cell's walk starts in the face's row and which way it goes
        (``_orientation``); -1 where it goes round neither way."""
        o = 0
        if self.stored(face) == 1:
            o = _orientation(mine, self.stored_row(face), n)
        elif slot == 0:
            o = _COLLAPSED_SIDE if n > _row_points(mine) else 0
        else:
            first, m = self.walk(self.half_sides[face][0])
            o = _orientation(mine, first, n)
        return o


_MAPS = {}


def map_class(mixed, wide):
    """The ``_SideMap`` class of a topology with polyhedral faces or not
    (``mixed``), and i64 ids or i32."""
    key = (mixed, wide)
    if key not in _MAPS:
        bases = (_SideMap, _StoredFaces if mixed else _NoStoredFaces,
                 _Ids64 if wide else _Ids32)
        _MAPS[key] = tack.device_class(type(f"_SideMap{'M' if mixed else ''}"
                                            f"{64 if wide else 32}", bases, {}))
    return _MAPS[key]


def side_map(topology, half_sides, polyhedral=0, polyhedral_sides=None):
    """The ``_SideMap`` of these faces: their stored ``half_sides``, the topology's
    cells, and for a mixed topology its first ``polyhedral`` faces' points and stored
    sides."""
    mixed = polyhedral_sides is not None
    at = map_class(mixed, topology.id_dtype == tack.i64)()
    at.half_sides = half_sides
    at.types = topology.types
    at.offsets = topology.offsets
    at.connectivity = topology.connectivity
    with topology.device:
        at.counts, at.kinds, at.corners = (tack.array(t, tack.i32) for t in _face_tables())
    if mixed:
        at.polyhedral = polyhedral
        at.face_offsets = topology.face_offsets
        at.face_points = topology.face_points
        at.polyhedral_sides = polyhedral_sides
    return at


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


#: Where a (cell, local face)'s slot is in its byte (``side_info``): above its
#: orientation, which takes four bits (``2 * r + reflected``, ``_COLLAPSED_SIDE`` more).
_SLOT_SHIFT = tack.constant(4)


class _Info(_Implicit):
    """A per-(cell, local face) table read from its byte, ``side_info``."""

    def __init__(self, info):
        self.info = info
        _metadata(self, size_of(info), None, tack.i8)


@tack.device_class
class SideSlots(_Info):
    """Each (cell, local face)'s side of its face, 0 or 1, ``i8``: ``Faces.side_slot``."""

    @tack.func
    def get(self, h):
        return tack.i8(self.info[h] >> _SLOT_SHIFT)


@tack.device_class
class SideOrientations(_Info):
    """Each (cell, local face)'s orientation on its face, ``i8``:
    ``Faces.side_orientation``."""

    @tack.func
    def get(self, h):
        return tack.i8(self.info[h] & ((1 << _SLOT_SHIFT) - 1))


# ── Made once, as the map is built ──────────────────────────────────

@tack.kernel
def half_sides_of(cells, start, side_face, side_slot, half_sides):
    # Each face's half-sides from its cells' entries: the one in slot 0, then slot
    # 1. A face of one side keeps -1 in slot 1; a slot past 1 (refused) or a shaped
    # cell waiting for a polyhedral face's free side (_MATCHED) is not written.
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        e = cells.entity_id(c)
        for f in range(cells.NUM_FACES):
            s = side_slot[first + f]
            if s == 0 or s == 1:
                # In the topology's id type: i32 only while 12 ids a cell fit it
                # (UnstructuredTopology), so the 8 a cell of a half-side do.
                half_sides[side_face[first + f]][s] = (e << SIDE_BITS) + f


@tack.kernel
def side_info(cells, start, at, side_face, info, bad):
    # Each (cell, local face)'s byte: its orientation, its slot above it
    # (_SLOT_SHIFT). bad[0]: a side of a face of shaped cells that goes round side
    # 0's row neither way (a shaped cell beside a polyhedral face is checked as it
    # takes its side).
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        e = cells.entity_id(c)
        for f in range(cells.NUM_FACES):
            face = side_face[first + f]
            slot = 0 if at.half_sides[face][0] == (e << SIDE_BITS) + f else 1
            o = at.orientation(face, slot, _face_row(cells, c, f), cells.face_num_points(f))
            if o < 0:
                if at.stored(face) == 0:
                    tack.atomic_add(bad, 0, 1)
                o = 0
            info[first + f] = o | (slot << _SLOT_SHIFT)


# ── Faces read through their side 0's cells ─────────────────────────

@tack.func
def side_zero_corners(cells, c, k):
    """Cell ``c``'s local face ``k`` as the face's row reads it, where the cell is its
    side 0: the row's number of points (2, 3 or 4, as its kind's ``NUM_POINTS``)
    and the positions of its four slots, read through the cell's corners
    (``cells``, a domain view of a shaped group), the last ones repeated past the
    row. A collapsed face's row (``_walked``) is a choice among the walk's points,
    so each slot takes the position of the corner whose point it names: the same
    point, the same value as the face's own view reads, bit for bit."""
    n = cells.face_num_points(k)
    p0 = cells.point_id(c, cells.face_corner(k, 0))
    p1 = cells.point_id(c, cells.face_corner(k, 1))
    p2 = cells.point_id(c, cells.face_corner(k, 2)) if n >= 3 else _NO_POINT
    p3 = cells.point_id(c, cells.face_corner(k, 3)) if n == 4 else _NO_POINT
    row = _walked(n, p0, p1, p2, p3)
    x0 = cells.corner_position(c, cells.face_corner(k, 0))
    x1 = cells.corner_position(c, cells.face_corner(k, 1))
    x2 = cells.corner_position(c, cells.face_corner(k, 2)) if n >= 3 else x1
    x3 = cells.corner_position(c, cells.face_corner(k, 3)) if n == 4 else x2
    # The row's slot 1 is p1, p2 or p3; slot 2 p2 or p3; slot 3 p3 (or past the row).
    y1 = x1 if row[1] == p1 else (x2 if row[1] == p2 else x3)
    y2 = x2 if row[2] == p2 else x3
    return _row_points(row), x0, y1, y2, x3


def side_zero_views(data):
    """What a kernel over ``data``'s faces that reads their corners' positions can
    read them through instead, where the faces are a side map and the geometry is
    the points' (H1 of order 1): ``(cells, stored)``, the domain views of the
    shaped cell groups with their face incidence, each to write the faces it is
    side 0 of (``side_zero_corners``), and the number of faces it must leave to
    the face groups, ``stored`` (a mixed topology's polyhedral faces, the first
    ids, whose points are ``face_points``). ``None`` elsewhere.

    The faces' own groups read each face's points through its side 0's cell (its
    half-side, the cell's type and offset, the face table, the connectivity),
    scattered across the cells; a cell's walk reads them in order, its faces'
    results scattered instead, and the faces need no groups by kind. On the M6
    wing (#780; 47M cells, 105M faces) ``face_geometry`` 0.71 s to 0.41 and
    ``face_centers`` 0.87 s to 0.54 on 32 CPU threads, 46 ms to 30 and 42 ms to 24
    on CUDA; with the rows stored (#748) they took 0.48 s each."""
    from tack.dataset.spaces import H1

    topology = data.topology
    faces = topology.faces()
    if getattr(faces, "_map", None) is None:
        return None
    space = data.geometry.space
    if not isinstance(space, H1) or space.order != 1 or topology.dimension < 2:
        return None
    views = [data.domain_view("cells", group, incidence="faces")
             for group in data.launch_groups("cells", [])
             if group.count and group.root in faces.group_starts]
    stored = faces._map.polyhedral if hasattr(faces._map, "polyhedral") else 0
    return views, stored


def stored_face_groups(data, stored):
    """The face groups of ``data``'s first ``stored`` faces (a mixed topology's
    polyhedral faces), which no shaped cell reads as its side 0."""
    if not stored:
        return []
    faces = data.topology.faces()
    return [g for g in faces.groups(tack.arange(stored, dtype=faces.id_dtype)) if g.count]
