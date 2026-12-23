# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A structured grid's derived topology, computed from indices and stored nowhere
(``docs/design/plans/filters-memory.md``, D2): its faces, its edges, its point links,
its cells' point lists and their neighbours, as implicit arrays (``tack.arrays``) that
filters read as they read a mesh's stored tables. On a 320³ image the faces alone
were 5.9 GB, kept on the topology.

The numbering is the general derivation's, unchanged (``Faces._derive_sorted``,
``Edges._derive_sorted``, which the tests hold these to):

- **Faces** by their smallest point, x fastest, and at a point the z-normal face,
  then the y-normal, then the x-normal (in 2D, the edge along x, then the edge along
  y). Side 0 is the cell below the face along its normal, or its one cell on the
  grid's lower boundary; its row goes round outward from side 0.
- **Edges** by their low point, then along x, y, z.
- **Point links** CSR by point, each point's (cell, corner) entries in increasing
  order: the cells around it by id, at most two along each axis.

A face's or an edge's number is decoded in closed form (``_Grid.face``,
``_Grid.edge``): the faces of a row of points and of a plane of them are constants of
the grid (in 3D a full row's points before the last have three faces each, its last
one), so a face's plane, row and point are two divisions and one by a constant. The
decoding has no branches, so the copies a kernel inlines (a face's four points, read
one at a time) are one computation. A cell's faces and edges come from its (i, j, k)
(``views._GridFaceIncidence``, ``views._GridEdgeIncidence``, which a structured
group's cell views and field views read, ``dataset._grid_incidence``), with the
view's own sizes and no table, and a point's cells from its (i, j, k)
(``reduce_links``), with no entry decoded. Nothing is stored per face, edge, cell or
point; a grid's few tables (a cell's local faces' axes and corners, read from the
shapes) are a handful of i32s."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.arrays import ConstantArray, CountingArray, Permutation, _Implicit, _metadata
from tack.dataset import ids, shapes, views
from tack.runtime.dispatch import on_inputs_device

__all__ = ["StructuredEdges", "StructuredFaces", "cell_neighbors", "cell_points",
           "point_links"]


def _dims(topology):
    """``(nx, ny, nz)``: points along each axis, 1 along an axis the grid lacks."""
    return tuple(topology.point_dims) + (1,) * (3 - len(topology.point_dims))


class _Computed(_Implicit):
    """An implicit array computed from a structured grid's indices: on the topology's
    device, the ``_backend`` its grid records (an underscored attribute, which a
    kernel does not receive), though it may hold no array."""

    @property
    def _device(self):
        found = self.__dict__.get("_backend")
        for value in vars(self).values():
            found = found or getattr(value, "_backend", None)
        return found or super()._device


@tack.device_class
class _Grid:
    """A structured grid of hexahedra: its points along each axis (``nx``, ``ny``,
    ``nz``) and its cells (``cx``, ``cy``, ``cz``); ``_Grid2`` for quads, whose
    ``nz`` is 1 and ``cz`` 0. Everything is computed in i64 (a 320³ grid's (cell,
    local face) entries are 196M, a 1024³ one's past 2**31) and without branches:
    each comparison picks between values already computed, so the copies of a
    decoding that a kernel inlines (a face's four points read one at a time) are
    the same expressions, computed once."""

    SOLID = 1

    def __init__(self, topology):
        nx, ny, nz = _dims(topology)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.cx, self.cy, self.cz = nx - 1, ny - 1, nz - 1
        self._backend = topology._device

    @tack.func
    def cell(self, e):
        """Cell ``e``'s index ``(i, j, k)``, x fastest."""
        cx = tack.i64(self.cx)
        cy = tack.i64(max(self.cy, 1))
        e64 = tack.i64(e)
        rest = e64 // cx
        k = rest // cy
        return e64 - rest * cx, rest - k * cy, k

    @tack.func
    def cell_id(self, i, j, k):
        return i + tack.i64(self.cx) * (j + tack.i64(max(self.cy, 1)) * k)

    @tack.func
    def point_id(self, i, j, k):
        return i + tack.i64(self.nx) * (j + tack.i64(self.ny) * k)

    @tack.func
    def face_id(self, i, j, k, axis):
        """The face at point ``(i, j, k)`` normal to ``axis``, in closed form (``face``'s
        inverse): the faces of the planes and rows of points before it, then of the
        points before it in its row, then those before it at its own point."""
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        cz = tack.i64(self.cz)
        row = 3 * cx + 1                           # a row's faces, j < cy and k < cz
        plane = cy * row + cx                      # a plane's, k < cz
        # A full row's points have their z, y and x faces, its last its x face alone;
        # the last row of a plane has y faces alone, the last plane z faces.
        return (k * plane + j * row + 3 * i + ((2 - axis) if i < cx else 0 * i)
                if k < cz and j < cy else
                (k * plane + cy * row + i if k < cz else cz * plane + j * cx + i))

    @tack.func
    def face(self, f):
        """``(i, j, k, axis)``: face ``f``'s smallest point and the axis of its normal,
        the inverse of ``face_id`` in closed form: its plane, row and point by three
        divisions, by the faces a plane, a row and a point have."""
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        cz = tack.i64(self.cz)
        g = tack.i64(f)
        row = 3 * cx + 1                           # a row's faces, j < cy and k < cz
        k = min(g // (cy * row + cx), cz)          # a plane's, k < cz; the last, cy * cx
        r = g - k * (cy * row + cx)
        inner = k < cz
        # The last plane's rows are its z faces alone, cx a row.
        j = min(r // (row if inner else cx), cy)
        q = r - j * (row if inner else cx)
        full = inner and j < cy
        # A full row's points have three faces each (z, y, x), its last one, x; the
        # last row of a plane has y faces alone, the last plane z faces.
        i = q // 3 if full else q                  # by a constant: no division
        t = q - 3 * i if full else 0 * q
        axis = (2 - t) if full and i < cx else (0 * g if full else (1 + 0 * g if inner
                                                                     else 2 + 0 * g))
        return i, j, k, axis

    @tack.func
    def edge_id(self, i, j, k, axis):
        """The edge from point ``(i, j, k)`` along ``axis``, in closed form (``edge``'s
        inverse): the edges of the planes, rows and points before it, then those
        before it at its own point (along x, y, z, those the point has)."""
        nx = tack.i64(self.nx)
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        cz = tack.i64(self.cz)
        x = 1 if i < cx else 0
        y = 1 if j < cy else 0
        z = 1 if k < cz else 0
        plane = cy * (cx + 2 * nx) + cx + nx       # a plane's edges, k < cz
        return (k * plane + j * (cx + nx * (1 + z)) + i * (1 + y + z)
                + (x if axis == 1 else (x + y if axis == 2 else 0)))

    @tack.func
    def edge(self, e):
        """``(i, j, k, axis)``: edge ``e``'s low point and its axis, the inverse of
        ``edge_id``."""
        nx = tack.i64(self.nx)
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        cz = tack.i64(self.cz)
        g = tack.i64(e)
        plane = cy * (cx + 2 * nx) + cx + nx       # a plane's edges, k < cz
        k = min(g // plane, cz)
        r = g - k * plane
        z = 1 if k < cz else 0
        row = cx + nx * (1 + z)                    # a row's edges, j < cy
        j = min(r // row, cy)
        q = r - j * row
        y = 1 if j < cy else 0
        # A point's edges are x (i < cx), y (j < cy) and z (k < cz), in that order:
        # the last point of a row has no x edge.
        per = 1 + y + z
        i = min(q if per == 1 else (q >> 1 if per == 2 else q // 3), cx)
        t = q - per * i + (1 if i == cx else 0)
        axis = 0 * g if t == 0 else (1 + 0 * g if t == 1 and y == 1 else 2 + 0 * g)
        return i, j, k, axis

    @tack.func
    def along(self, i, j, k, axis):
        """The index along ``axis``."""
        return i if axis == 0 else (j if axis == 1 else k)

    @tack.func
    def cells_along(self, axis):
        return tack.i64(self.cx if axis == 0 else (self.cy if axis == 1 else self.cz))

    @tack.func
    def stride(self, axis):
        """The step in point ids along ``axis``."""
        return tack.i64(1 if axis == 0 else (self.nx if axis == 1 else self.nx * self.ny))

    @tack.func
    def cell_stride(self, axis):
        """The step in cell ids along ``axis``."""
        return tack.i64(1 if axis == 0 else (self.cx if axis == 1
                                              else self.cx * max(self.cy, 1)))


@tack.device_class
class _Grid2(_Grid):
    """``_Grid`` of quads, whose faces are edges: their own ``face_id`` and ``face``,
    so a kernel inlines one grid's numbering, not both under a constant test."""

    SOLID = 0

    @tack.func
    def face_id(self, i, j, k, axis):
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        row = 2 * cx + 1                           # a row's edges, j < cy
        # A full row's points have the edge along x (y-normal), then the edge along
        # y, its last the edge along y alone; the last row edges along x.
        return j * row + 2 * i + ((1 - axis) if i < cx else 0 * i) if j < cy else cy * row + i

    @tack.func
    def face(self, f):
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        g = tack.i64(f)
        row = 2 * cx + 1                           # a row's edges, j < cy
        j = min(g // row, cy)
        q = g - j * row
        full = j < cy
        # A full row's points have two edges (along x, y), its last one; the last
        # row edges along x alone.
        i = q >> 1 if full else q
        t = q - 2 * i if full else 0 * q
        axis = (1 - t) if full and i < cx else (0 * g if full else 1 + 0 * g)
        return i, j, 0 * g, axis


def _grid(topology):
    return (_Grid if len(topology.point_dims) == 3 else _Grid2)(topology)


# ── Faces ───────────────────────────────────────────────────────────

_FACE_TABLES = {}


def _face_tables(shape):
    """A structured cell's local faces, from the shape's tables and the general
    derivation's orientations (``topology._structured_face_tables``): per local face
    its axis, whether it is the cell's high face on it, the orientation its cell has
    as the face's side 1 and its corners (4 a face, an edge's 2 then -1, -1); per
    (axis, high) the local face, ``2 * axis + high``; and per (axis, side 0 below)
    the face's row from its smallest point, ``4 (2 axis + below) + m``: side 0's
    corner ``m`` less the face's smallest point, ``dx + 2 dy + 4 dz`` (-1 for none),
    where ``below`` is 1 if side 0 is the cell below the face, 0 on the grid's lower
    boundary, where it is the cell above."""
    if shape not in _FACE_TABLES:
        from tack.dataset.topology import (
            _HEXAHEDRON_FACE_CORNERS,
            _QUAD_EDGE_CORNERS,
            _structured_face_tables,
        )

        axis, high, turned = _structured_face_tables(shape)
        solid = shape.DIMENSION == 3
        corners = []
        for lf in range(shape.NUM_FACES):
            if solid:
                corners += [int(_HEXAHEDRON_FACE_CORNERS[4 * lf + m]) for m in range(4)]
            else:
                corners += [int(_QUAD_EDGE_CORNERS[2 * lf + m]) for m in range(2)] + [-1, -1]
        local = [0] * 6
        for lf in range(shape.NUM_FACES):
            local[2 * int(axis[lf]) + int(high[lf])] = lf
        rows = []
        for a in range(3):
            for below in range(2):
                lf = local[2 * a + below]
                for m in range(4):
                    c = corners[4 * lf + m]
                    step = [(c ^ (c >> 1)) & 1, (c >> 1) & 1, c >> 2]
                    step[a] -= below            # side 0's cell is below the face
                    rows.append(-1 if c < 0 else step[0] + 2 * step[1] + 4 * step[2])
        _FACE_TABLES[shape] = (axis, high, turned, np.array(corners, np.int32),
                               np.array(local, np.int32), np.array(rows, np.int32))
    return _FACE_TABLES[shape]


@tack.device_class
class _FaceIndex:
    """A structured grid (``grid``, a ``_Grid``) with its cells' local face tables
    (``_face_tables``), on the topology's device."""

    def __init__(self, topology):
        (group,) = topology.groups()
        self.grid = _grid(topology)
        self._backend = topology._device
        tables = _face_tables(group.shape)
        with topology.device:
            (self.axis, self.high, self.turned, self.corners, self.local,
             self.rows) = (tack.array(t, tack.i32) for t in tables)

    @tack.func
    def faces_a_cell(self):
        """A cell's faces, a constant: a hexahedron's 6, a quad's 4 edges."""
        return 6 if self.grid.SOLID == 1 else 4

    @tack.func
    def face_of(self, i, j, k, lf):
        """The face id of cell ``(i, j, k)``'s local face ``lf``."""
        a = self.axis[lf]
        up = tack.i64(self.high[lf])
        return self.grid.face_id(i + (up if a == 0 else 0), j + (up if a == 1 else 0),
                                 k + (up if a == 2 else 0), a)

    @tack.func
    def slot_of(self, i, j, k, lf):
        """0 if cell ``(i, j, k)`` is its local face ``lf``'s side 0 (the cell below
        the face, or its one cell), else 1: its low face, but not on the boundary."""
        a = self.axis[lf]
        return (1 if self.high[lf] == 0 and (i if a == 0 else (j if a == 1 else k)) > 0
                else 0)

    @tack.func
    def orientation_of(self, i, j, k, lf):
        """``Faces.side_orientation`` of the cell's local face: 0 on side 0, the
        shape's on side 1 (``slot_of``, written out: a kernel inlines it at every
        face it reads)."""
        a = self.axis[lf]
        turned = self.turned[lf]
        return (turned if self.high[lf] == 0 and (i if a == 0 else (j if a == 1 else k)) > 0
                else 0 * turned)

    @tack.func
    def entry(self, s):
        """(Cell, local face) entry ``s``'s cell ``(i, j, k)`` and local face."""
        e = tack.i64(s) // self.faces_a_cell()
        i, j, k = self.grid.cell(e)
        return i, j, k, tack.i64(s) - e * self.faces_a_cell()

    @tack.func
    def side_zero(self, f):
        """``(i, j, k, lf)`` of face ``f``'s side 0: its cell's index and local face,
        the cell below the face, or on the grid's lower boundary its one cell, above."""
        i, j, k, a = self.grid.face(f)
        below = 1 if self.grid.along(i, j, k, a) > 0 else 0
        return (i - (below if a == 0 else 0), j - (below if a == 1 else 0),
                k - (below if a == 2 else 0), self.local[2 * a + below])


@tack.device_class
class _SideFaces(_Computed):
    """Each (cell, local face) entry's face id: ``Faces.side_face``."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, s):
        i, j, k, lf = self.at.entry(s)
        return self.at.face_of(i, j, k, lf)


@tack.device_class
class _SideSlots(_Computed):
    """Each (cell, local face) entry's side, 0 or 1: ``Faces.side_slot``."""

    def __init__(self, at, count):
        self.at = at
        _metadata(self, count, None, tack.i32)

    @tack.func
    def get(self, s):
        i, j, k, lf = self.at.entry(s)
        return tack.i32(self.at.slot_of(i, j, k, lf))


@tack.device_class
class _SideOrientations(_Computed):
    """Each (cell, local face) entry's orientation: 0 for side 0, the shape's own for
    side 1 (``_structured_face_tables``). ``Faces.side_orientation``."""

    def __init__(self, at, count):
        self.at = at
        _metadata(self, count, None, tack.i32)

    @tack.func
    def get(self, s):
        i, j, k, lf = self.at.entry(s)
        return self.at.orientation_of(i, j, k, lf)


@tack.device_class
class _FaceRows(_Computed):
    """Each face's points, a 4-vector (an edge's 2, then -1, -1), going round outward
    from its side 0: that cell's local face's corners."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, 4, dtype)

    @tack.func
    def corner(self, i, j, k, lf, m):
        c = self.at.corners[4 * lf + m]
        p = self.at.grid.point_id(i + ((c ^ (c >> 1)) & 1), j + ((c >> 1) & 1), k + (c >> 2))
        return p if c >= 0 else -1 + 0 * p

    @tack.func
    def face(self, f):
        """Row ``f``'s face: ``f`` itself (``_SubsetFaceRows``, a subset's)."""
        return f

    @tack.func
    def get(self, f):
        i, j, k, lf = self.at.side_zero(self.face(f))
        return [self.corner(i, j, k, lf, 0), self.corner(i, j, k, lf, 1),
                self.corner(i, j, k, lf, 2), self.corner(i, j, k, lf, 3)]

    @tack.func
    def point(self, f, m):
        """``get(f)[m]`` alone, from the face's smallest point (``_face_tables``' rows):
        a face view reads its points one at a time (``views._GridFaces``), and
        computing the others to select one made a kernel's every read of a point
        four."""
        i, j, k, a = self.at.grid.face(self.face(f))
        below = 1 if (i if a == 0 else (j if a == 1 else k)) > 0 else 0
        o = self.at.rows[4 * (2 * a + below) + m]
        p = self.at.grid.point_id(i + (o & 1), j + ((o >> 1) & 1), k + (o >> 2))
        return p if o >= 0 else -1 + 0 * p

    @tack.func
    def point_ijk(self, f, m):
        """``point(f, m)``'s (i, j, k), for storage read by (i, j, k)
        (``views._StructuredPointAddress``); ``m`` one of the face's points."""
        i, j, k, a = self.at.grid.face(self.face(f))
        below = 1 if (i if a == 0 else (j if a == 1 else k)) > 0 else 0
        o = self.at.rows[4 * (2 * a + below) + m]
        return [i + (o & 1), j + ((o >> 1) & 1), k + (o >> 2)]


@tack.device_class
class _SubsetFaceRows(_FaceRows):
    """``_FaceRows`` of the faces ``ids``, in their order: ``Permutation(ids, rows)``,
    with ``point`` (``StructuredFaces.groups``)."""

    def __init__(self, at, ids, dtype):
        self.at = at
        self.ids = ids
        _metadata(self, len(ids), 4, dtype)

    @tack.func
    def face(self, f):
        return tack.i64(self.ids[f])


@tack.device_class
class _FaceSides(_Computed):
    """Each face's ``[cell0, local0, cell1, local1]``: the cell below it and its high
    face, then the cell above and its low face; on the boundary its one cell, then
    -1, -1."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, 4, dtype)

    @tack.func
    def get(self, f):
        i, j, k, a = self.at.grid.face(f)
        here = self.at.grid.cell_id(i, j, k)
        along = self.at.grid.along(i, j, k, a)
        below = here - self.at.grid.cell_stride(a)
        low = tack.i64(self.at.local[2 * a])
        high = tack.i64(self.at.local[2 * a + 1])
        none = -1 + 0 * here
        inside = along < self.at.grid.cells_along(a)
        # The cell below and its high face, then the cell above and its low face; on
        # the lower boundary the cell above alone, on the upper the cell below.
        return [here if along == 0 else below, low if along == 0 else high,
                here if along > 0 and inside else none,
                low if along > 0 and inside else none]


@tack.device_class
class _CellNeighbors(_Computed):
    """Each cell's neighbour across each local face, -1 on the boundary
    (``CellLocator.cell_neighbors``' layout, a hexahedron's six a cell): the next
    cell along the face's axis."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, s):
        i, j, k, lf = self.at.entry(s)
        a = self.at.axis[lf]
        along = self.at.grid.along(i, j, k, a)
        e = self.at.grid.cell_id(i, j, k)
        step = self.at.grid.cell_stride(a)
        up = self.at.high[lf] == 1
        return (e + step if up and along + 1 < self.at.grid.cells_along(a)
                else (e - step if not up and along > 0 else -1 + 0 * e))


def cell_neighbors(topology):
    """A 3D structured topology's ``CellLocator.cell_neighbors``, implicit."""
    at = _FaceIndex(topology)
    (group,) = topology.groups()
    return _CellNeighbors(at, topology.num_cells * group.shape.NUM_FACES, topology.id_dtype)


@tack.kernel
def _boundary_rows(grid, starts, out, write):
    # Each row of points' boundary faces (j, k a row), in id order: counted
    # (write 0, into starts), then written from where the scan of the counts
    # puts them. A face is on the boundary where its index along its normal is
    # 0 or the cells along it.
    for r in range(grid.ny * grid.nz):
        j = tack.i64(r % grid.ny)
        k = tack.i64(r // grid.ny)
        i0 = 0 * j
        f = grid.face_id(i0, j, k, 2 if grid.SOLID == 1 else 1)
        n = 0 * j
        at = 0 * j
        if write == 1:
            at = tack.i64(starts[r])
        cx = tack.i64(grid.cx)
        cy = tack.i64(grid.cy)
        cz = tack.i64(grid.cz)
        for i in range(grid.nx):
            if grid.SOLID == 1:
                if i < cx and j < cy:              # z face
                    if k == 0 or k == cz:
                        if write == 1:
                            out[at + n] = f
                        n += 1
                    f += 1
                if i < cx and k < cz:              # y face
                    if j == 0 or j == cy:
                        if write == 1:
                            out[at + n] = f
                        n += 1
                    f += 1
                if j < cy and k < cz:              # x face
                    if i == 0 or i == cx:
                        if write == 1:
                            out[at + n] = f
                        n += 1
                    f += 1
            else:
                if i < cx:                         # the edge along x
                    if j == 0 or j == cy:
                        if write == 1:
                            out[at + n] = f
                        n += 1
                    f += 1
                if j < cy:                         # the edge along y
                    if i == 0 or i == cx:
                        if write == 1:
                            out[at + n] = f
                        n += 1
                    f += 1
        if write == 0:
            starts[r] = n


class StructuredFaces:
    """A structured grid's faces (``Faces``' tables), every one an implicit array
    computed from an index (the module's docstring): ``num_faces``, per face
    ``rows``, ``kinds`` and ``sides``; per (cell, local face) ``side_face``,
    ``side_slot`` and ``side_orientation``, at ``group_starts``; ``groups()`` and
    ``boundary()``. No face is collapsed."""

    #: No cell face names a corner twice (``spaces.refuse_collapsed_faces``).
    has_collapsed = False

    def __init__(self, topology):
        (group,) = topology.groups()
        nx, ny, nz = _dims(topology)
        cx, cy, cz = nx - 1, ny - 1, nz - 1
        solid = topology.dimension == 3
        self.topology_dims = (nx, ny, nz)
        self.id_dtype = idt = topology.id_dtype
        self.num_faces = (nx * cy * cz + cx * ny * cz + cx * cy * nz) if solid \
            else (nx * cy + cx * ny)
        self.group_starts = {group: 0}
        self._shape = shapes.Quad if solid else shapes.Line
        #: What a structured cell view's faces are computed by (``views._GridFaceIncidence``).
        self.face_grid = at = _FaceIndex(topology)
        entries = group.count * group.shape.NUM_FACES
        self.side_face = _SideFaces(at, entries, idt)
        self.side_slot = _SideSlots(at, entries)
        self.side_orientation = _SideOrientations(at, entries)
        self.rows = _FaceRows(at, self.num_faces, idt)
        self.sides = _FaceSides(at, self.num_faces, idt)
        with topology.device:
            self.kinds = ConstantArray(int(self._shape.ID), self.num_faces, tack.i32)
        self._groups = None

    @property
    def _device(self):
        # What on_inputs_device reads: the device of the grid's few tables.
        return self.face_grid.axis._device

    @on_inputs_device
    def groups(self, subset=None):
        """Gives the faces (or those in ``subset``, a field of face ids) by shape.

        Parameters
        ----------
        subset : tack.Array, optional
            Face ids.

        Returns
        -------
        list of DomainGroup
            One group a face shape, lines, triangles and quads, as the derived
            faces': the quads (edges in 2D) read the rows and sides above
            (``views._Faces``), through the subset's ids when there is one; the
            others are empty.
        """
        if subset is None and self._groups is not None:
            return self._groups
        if subset is None:
            face_ids = CountingArray(self.num_faces, dtype=self.id_dtype)
            rows, sides = self.rows, self.sides
        else:
            face_ids = ids.as_ids(subset, self.id_dtype)
            rows = _SubsetFaceRows(self.face_grid, face_ids, self.id_dtype)
            sides = Permutation(face_ids, self.sides)
        count = len(face_ids)
        # One group a face shape, as the derived faces' (the others empty), whose
        # view computes a face's points one at a time (views._GridFaces).
        none = tack.empty((0,), self.id_dtype)
        groups = [views.DomainGroup(views._GridFaces, shape, (rows, face_ids, sides, count),
                                    count, 0)
                  if shape is self._shape else
                  views.DomainGroup(views._Faces, shape,
                                    (Permutation(none, self.rows), none,
                                     Permutation(none, self.sides), 0), 0, 0)
                  for shape in (shapes.Line, shapes.Triangle, shapes.Quad)]
        if subset is None:
            self._groups = groups
        return groups

    @on_inputs_device
    def boundary(self):
        """Gives the faces with one side, sorted: those on the grid's sides.

        Returns
        -------
        tack.Array
            The face ids, of the topology's ``id_dtype``: the boundary side set,
            output-sized, made on each call.
        """
        grid = self.face_grid.grid
        rows = grid.ny * grid.nz
        counts = tack.empty((rows,), self.id_dtype)
        _boundary_rows(grid, counts, counts, 0)
        starts = tack.empty((rows,), self.id_dtype)
        count = exclusive_scan(counts, starts, rows)
        out = tack.empty((max(count, 1),), self.id_dtype)
        if count:
            _boundary_rows(grid, starts, out, 1)
        return out if count else out[:0]


# ── Edges ───────────────────────────────────────────────────────────

@tack.device_class
class _EdgeIndex:
    """A structured grid with its cells' local edge tables."""

    def __init__(self, topology):
        (group,) = topology.groups()
        from tack.dataset.topology import _structured_edge_tables

        self.grid = _grid(topology)
        self._backend = topology._device
        with topology.device:
            self.axis, self.low, self.sign = (tack.array(t, tack.i32)
                                              for t in _structured_edge_tables(group.shape))

    @tack.func
    def edges_a_cell(self):
        """A cell's edges, a constant: a hexahedron's 12, a quad's 4."""
        return 12 if self.grid.SOLID == 1 else 4

    @tack.func
    def edge_of(self, i, j, k, le):
        """The edge id of cell ``(i, j, k)``'s local edge ``le``."""
        low = self.low[le]
        return self.grid.edge_id(i + ((low ^ (low >> 1)) & 1), j + ((low >> 1) & 1),
                                 k + (low >> 2), self.axis[le])

    @tack.func
    def side_edge(self, s):
        e = tack.i64(s) // self.edges_a_cell()
        i, j, k = self.grid.cell(e)
        return self.edge_of(i, j, k, tack.i64(s) - e * self.edges_a_cell())


@tack.device_class
class _SideEdges(_Computed):
    """Each (cell, local edge) entry's edge id: ``Edges.side_edge``."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, s):
        return self.at.side_edge(s)


@tack.device_class
class _SideSigns(_Computed):
    """Each (cell, local edge) entry's sign, the shape's: ``Edges.side_sign``."""

    def __init__(self, at, count):
        self.at = at
        _metadata(self, count, None, tack.i32)

    @tack.func
    def get(self, s):
        return self.at.sign[tack.i64(s) % self.at.edges_a_cell()]


@tack.device_class
class _EdgeRows(_Computed):
    """Each edge's (low, high) point ids."""

    def __init__(self, grid, count, dtype):
        self.grid = grid
        _metadata(self, count, 2, dtype)

    @tack.func
    def edge(self, e):
        """Row ``e``'s edge: ``e`` itself (``_SubsetEdgeRows``, a subset's)."""
        return e

    @tack.func
    def get(self, e):
        i, j, k, axis = self.grid.edge(self.edge(e))
        p = self.grid.point_id(i, j, k)
        return [p, p + self.grid.stride(axis)]

    @tack.func
    def point(self, e, m):
        """``get(e)[m]`` alone (``views._GridEdges``)."""
        i, j, k, axis = self.grid.edge(self.edge(e))
        p = self.grid.point_id(i, j, k)
        return p if m == 0 else p + self.grid.stride(axis)

    @tack.func
    def point_ijk(self, e, m):
        """``point(e, m)``'s (i, j, k) (``views._StructuredPointAddress``)."""
        i, j, k, axis = self.grid.edge(self.edge(e))
        return [i + (m if axis == 0 else 0), j + (m if axis == 1 else 0),
                k + (m if axis == 2 else 0)]


@tack.device_class
class _SubsetEdgeRows(_EdgeRows):
    """``_EdgeRows`` of the edges ``ids``, in their order (``StructuredEdges.groups``)."""

    def __init__(self, grid, ids, dtype):
        self.grid = grid
        self.ids = ids
        _metadata(self, len(ids), 2, dtype)

    @tack.func
    def edge(self, e):
        return tack.i64(self.ids[e])


class StructuredEdges:
    """A structured grid's edges (``Edges``' tables), computed from an index:
    ``num_edges``, ``rows``, and per (cell, local edge) ``side_edge`` and
    ``side_sign``, at ``group_starts``."""

    def __init__(self, topology):
        (group,) = topology.groups()
        nx, ny, nz = _dims(topology)
        cx, cy, cz = nx - 1, ny - 1, nz - 1
        self.id_dtype = idt = topology.id_dtype
        self.num_edges = cx * ny * nz + nx * cy * nz + nx * ny * cz
        self.group_starts = {group: 0}
        #: What a structured cell view's edges are computed by (``views._GridEdgeIncidence``).
        self.edge_grid = at = _EdgeIndex(topology)
        entries = group.count * group.shape.NUM_EDGES
        self.side_edge = _SideEdges(at, entries, idt)
        self.side_sign = _SideSigns(at, entries)
        self.rows = _EdgeRows(at.grid, self.num_edges, idt)

    @property
    def _device(self):
        return self.edge_grid.axis._device

    @on_inputs_device
    def groups(self, subset=None):
        """``topology.edge_groups``: the edges (or those in ``subset``, a field of edge
        ids) as one ``Line`` group, whose view computes an edge's points one at a
        time (``views._GridEdges``)."""
        if subset is None:
            edge_ids = CountingArray(self.num_edges, dtype=self.id_dtype)
            rows = self.rows
        else:
            edge_ids = ids.as_ids(subset, self.id_dtype)
            rows = _SubsetEdgeRows(self.edge_grid.grid, edge_ids, self.id_dtype)
        n = len(edge_ids)
        return [views.DomainGroup(views._GridEdges, shapes.Line, (rows, edge_ids, n), n, 0)]


# ── Point links and cells' points ───────────────────────────────────

@tack.device_class
class _Links:
    """A point's cells on a structured grid: at most two along each axis (one at either
    end, one along an axis the grid lacks), the count a product of the axes'.
    ``corners`` is a cell's points (2, 4 or 8)."""

    def __init__(self, topology):
        nx, ny, nz = _dims(topology)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.corners = 2 ** len(topology.point_dims)
        self._backend = topology._device

    @tack.func
    def count(self, i, n):
        """The cells along an axis of ``n`` points at index ``i``."""
        return 1 + 0 * i if n == 1 else (1 if i > 0 else 0) + (1 if i < n - 1 else 0)

    @tack.func
    def before(self, i, n):
        """The cells along such an axis at the indices before ``i``: 0, 1, 3, 5, ...
        (the first index one, the others two), all ``2 (n - 1)`` past the last; ``i``
        along an axis the grid lacks (one cell an index)."""
        return i if n == 1 else (0 * i if i == 0 else min(2 * i - 1, 2 * (n - 1)))

    @tack.func
    def at(self, u, n):
        """The index whose run of cells along such an axis holds entry ``u`` of it:
        the inverse of ``before``."""
        return u if n == 1 else (u + 1) // 2

    @tack.func
    def offset(self, p):
        """Point ``p``'s first entry (``p`` the number of points: the count)."""
        nx = tack.i64(self.nx)
        ny = tack.i64(self.ny)
        nz = tack.i64(self.nz)
        q = tack.i64(p)
        i = q % nx
        rest = q // nx
        j = rest % ny
        k = rest // ny
        sx = self.before(nx, nx)
        sy = self.before(ny, ny)
        az = self.count(k, nz)
        return (sx * sy * self.before(k, nz)
                + az * (sx * self.before(j, ny) + self.count(j, ny) * self.before(i, nx)))

    @tack.func
    def entry(self, q):
        """Entry ``q``'s cell and corner: decoded to its point and its place among the
        point's cells (x fastest, as their ids are), as ``offset`` lays them out."""
        nx = tack.i64(self.nx)
        ny = tack.i64(self.ny)
        nz = tack.i64(self.nz)
        r = tack.i64(q)
        sx = self.before(nx, nx)
        sy = self.before(ny, ny)
        k = self.at(r // (sx * sy), nz)
        r -= sx * sy * self.before(k, nz)
        az = self.count(k, nz)
        j = self.at((r >> (az - 1)) // sx, ny)
        r -= sx * az * self.before(j, ny)
        ay = self.count(j, ny)
        i = self.at(r >> (ay - 1 + az - 1), nx)
        r -= ay * az * self.before(i, nx)
        ax = self.count(i, nx)
        # Counts of 1 or 2 along an axis: the divisions by them are shifts.
        mx = r & (ax - 1)
        my = (r >> (ax - 1)) & (ay - 1)
        mz = r >> (ax - 1 + ay - 1)
        # The cells along each axis from the one below the point (where there is one).
        ci = (i - 1 if i > 0 else i) + mx
        cj = (j - 1 if j > 0 else j) + my
        ck = (k - 1 if k > 0 else k) + mz
        di = i - ci
        dj = j - cj
        dk = k - ck
        cx = nx - 1
        cy = 1 + 0 * ny if ny == 1 else ny - 1
        cell = ci + cx * (cj + cy * ck)
        # The corner's number in VTK's order (``_corner``'s inverse).
        return cell, 4 * dk + 2 * dj + (di ^ dj)

    @tack.func
    def at_cell(self, i, j, k, ci, cj, ck, cx, cy):
        """Point ``(i, j, k)``'s entry in cell ``(ci, cj, ck)``: the cell's id times
        its corners, plus the point's corner in VTK's order."""
        di = i - ci
        dj = j - cj
        return ((ci + cx * (cj + cy * ck)) * self.corners + 4 * (k - ck) + 2 * dj
                + (di ^ dj))


@tack.device_class
class _LinkOffsets(_Computed):
    """``point_links()``'s offsets: each point's first entry, then the count."""

    def __init__(self, links, count, dtype):
        self.links = links
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, p):
        return self.links.offset(p)


@tack.device_class
class _LinkEntries(_Computed):
    """``point_links()``' entries: each a (cell, corner) entry, ``cell * corners +
    corner``, a point's in increasing order."""

    def __init__(self, links, count, dtype):
        self.links = links
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, q):
        cell, corner = self.links.entry(q)
        return cell * self.links.corners + corner


@tack.kernel
def _reduce_links(links, values, mean, out):
    # Each point's mean (or sum) of its entries' values, in the entries' order --
    # segment_reduce's of a short segment, the same bits -- the point's cells
    # found from its (i, j, k), with no entry decoded.
    for p in range(len(out)):
        nx = tack.i64(links.nx)
        ny = tack.i64(links.ny)
        nz = tack.i64(links.nz)
        q = tack.i64(p)
        rest = q // nx
        i = q - rest * nx
        k = rest // ny
        j = rest - k * ny
        ax = links.count(i, nx)
        ay = links.count(j, ny)
        az = links.count(k, nz)
        # The cell below the point along each axis, where there is one.
        ci = i - (1 if i > 0 else 0)
        cj = j - (1 if j > 0 else 0)
        ck = k - (1 if k > 0 else 0)
        cy = 1 + 0 * ny if ny == 1 else ny - 1
        acc = values[links.at_cell(i, j, k, ci, cj, ck, nx - 1, cy)]
        for m in range(1, ax * ay * az):
            mx = m & (ax - 1)
            my = (m >> (ax - 1)) & (ay - 1)
            mz = m >> (ax - 1 + ay - 1)
            acc = acc + values[links.at_cell(i, j, k, ci + mx, cj + my, ck + mz, nx - 1, cy)]
        if mean == 1:
            out[p] = acc / (ax * ay * az)
        else:
            out[p] = acc


def reduce_links(entries, values, op, out):
    """``segment_reduce(Permutation(entries, values), offsets, op, out, empty="keep")``
    over a structured grid's point links (``entries``, ``_LinkEntries``), ``op``
    ``"sum"`` or ``"mean"``: one thread a point, its cells' values read where they
    are, in the entries' order, so the same bits. Every point has a cell."""
    if arrays.size_of(out):
        _reduce_links(entries.links, values, 1 if op == "mean" else 0, out)
    return out


def point_links(topology):
    """A structured topology's ``point_links()``: ``(offsets, entries)``, implicit."""
    links = _Links(topology)
    total = topology.num_cells * links.corners
    idt = topology.id_dtype
    return (_LinkOffsets(links, topology.num_points + 1, idt),
            _LinkEntries(links, total, idt))


@tack.device_class
class _CellOfEntry(_Computed):
    """Entry ``e``'s cell, ``e // corners``: each cell's corners together."""

    def __init__(self, corners, count, dtype, backend):
        self.corners = corners
        self._backend = backend
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, e):
        return tack.i64(e) // self.corners


@tack.device_class
class _CornerPoints(_Computed):
    """Entry ``e``'s point: corner ``e % corners`` of cell ``e // corners``, x fastest
    (bit 0 the x step, 1 the y step, 2 the z step)."""

    def __init__(self, grid, corners, count, dtype):
        self.grid = grid
        self.corners = corners
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, e):
        c = tack.i64(e) // self.corners
        t = tack.i64(e) - c * self.corners
        i, j, k = self.grid.cell(c)
        return self.grid.point_id(i + (t & 1), j + ((t >> 1) & 1), k + ((t >> 2) & 1))


def cell_points(topology):
    """``(cell of each entry, point ids)``: every cell's corners, a cell's together, in
    implicit arrays (``connected_components``' entries)."""
    corners = 2 ** len(topology.point_dims)
    total = topology.num_cells * corners
    idt = topology.id_dtype
    return (_CellOfEntry(corners, total, idt, topology._device),
            _CornerPoints(_Grid(topology), corners, total, idt))
