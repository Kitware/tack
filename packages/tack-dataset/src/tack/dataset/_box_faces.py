# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A box set's faces, numbered by index (``docs/design/plans/amr-neighbour-filters.md``,
D5, #580 step 3): each box's own faces, its x faces, then its y faces, then (3D) its z
faces, each axis's x fastest, the boxes end to end in the set's order. A face two
sibling boxes share is in both, each box's own, as AMReX keeps fluxes per box.

- **Every face's normal is along its axis, +x, +y or +z**, so a face's side 0 is the
  cell below it and side 1 the cell above. A face on a box's lower boundary has only
  its side-1 cell in the box, one on its upper boundary only its side-0 cell.
- **Nothing is derived.** A cell's faces come from its index (``_HexahedronFaces``,
  ``_QuadFaces``, mixins of the box set's cell views), and the faces' normals, areas
  and centres from the boxes' spacing and origins (``_FaceNormals``, ``_FaceAreas``,
  ``_FaceCenters``, implicit arrays): AMR-Wind's 183M cells have about 550M faces,
  whose centres alone would take 6.6 GB.

A face's box is found as a point's is (``box_set._BoxSetPoints``): a table of buckets
of faces, each holding the first box that starts in it."""

import numpy as np

import tack
from tack.arrays import _Implicit, _metadata

__all__ = ["BoxSetFaces", "face_centers", "face_geometry"]


class NoFaceTable(AttributeError, NotImplementedError):
    """A table of a mesh's derived faces that a box set's faces, numbered by index,
    do not have: an ``AttributeError`` too, so ``hasattr`` probes answer False."""


class BoxSetFaces:
    """A box set's faces (the module's docstring): ``num_faces``, and each box's first
    face (``face_start``, the count after the last). The cells' face incidence is
    computed from their index; the derived tables of a mesh's ``Faces`` do not exist.
    """

    def __init__(self, topology):
        from tack.dataset.box_set import _bucket_shift, _buckets

        cells = np.asarray(topology.box_cells, np.int64).reshape(-1, 3)
        d = topology.dimension
        cx, cy, cz = cells[:, 0], cells[:, 1], cells[:, 2]
        if d == 3:
            counts = (cx + 1) * cy * cz + cx * (cy + 1) * cz + cx * cy * (cz + 1)
        else:
            counts = (cx + 1) * cy + cx * (cy + 1)
        starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        #: The faces' count.
        self.num_faces = int(starts[-1])
        self.dimension = d
        shift = _bucket_shift(starts)
        with topology.device:
            #: Each box's first face, then the count.
            self.face_start = tack.array(starts, tack.i64)
            self._cells = tack.array(cells.reshape(-1), tack.i64)
            self._first = tack.array(_buckets(starts, shift), tack.i64)
        self._shift = shift
        #: The cell views' incidence mixin.
        self.incidence_mixin = _HexahedronFaces if d == 3 else _QuadFaces

    def __getattr__(self, name):
        # Only the attributes above exist: the tables of a mesh's derived faces
        # (side_face, face_points, ...) do not, and a filter that reads them does not
        # yet take a box set.
        if name.startswith("__"):
            raise AttributeError(name)
        raise NoFaceTable(
            f"a box set's faces are numbered by index, with no derived tables ({name!r}): "
            "boundary_faces, net_flux, divergence, perot, face_geometry and face_centers "
            "take them; a kernel over them (launch_groups('faces')) does not yet")

    def boundary(self):
        """Gives the faces with one side in their box, sorted: each box's faces on its
        lower and upper planes along each axis. A box's points are its own, so a face
        two sibling boxes share is each one's boundary, as the box set's derived faces
        made it before they were numbered by index.

        Returns
        -------
        tack.Array
            The face ids, ``i64``.
        """
        cells = self._cells.numpy().reshape(-1, 3)
        cx, cy, cz = cells[:, 0], cells[:, 1], cells[:, 2]
        if self.dimension == 3:
            counts = 2 * (cy * cz + cx * cz + cx * cy)
        else:
            counts = 2 * (cy + cx)
        starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        with self.face_start.device:
            out = tack.empty((max(int(starts[-1]), 1),), tack.i64)
            if len(cells):
                _box_boundaries(self._cells, self.face_start, tack.array(starts, tack.i64),
                                self.dimension, out)
        return out if starts[-1] else out[:0]

    def locator(self, positions):
        """``_FaceLocator`` of these faces over the box set's ``positions``."""
        return _FaceLocator(self.face_start, self._cells, self._first, self._shift,
                            positions.origin, positions.spacing, self.dimension)


@tack.kernel
def _box_boundaries(cells, face_start, starts, d, out):
    # Box b's boundary faces, in index order: its x faces at i = 0 and cx by (k, j),
    # then its y faces at j = 0 and cy by (k, i), then (3D) its z faces at k = 0 and cz.
    for b in range(starts.shape[0] - 1):
        cx = cells[3 * b]
        cy = cells[3 * b + 1]
        cz = cells[3 * b + 2]
        if d == 2:
            cz = 1
        at = starts[b]
        first = face_start[b]
        for k in range(cz):
            for j in range(cy):
                base = first + (cx + 1) * (j + cy * k)
                out[at] = base
                out[at + 1] = base + cx
                at += 2
        first += (cx + 1) * cy * cz
        for k in range(cz):
            for side in range(2):
                j = side * cy
                for i in range(cx):
                    out[at] = first + i + cx * (j + (cy + 1) * k)
                    at += 1
        if d == 3:
            first += cx * (cy + 1) * cz
            for side in range(2):
                k = side * cz
                for j in range(cy):
                    for i in range(cx):
                        out[at] = first + i + cx * (j + cy * k)
                        at += 1


class _HexahedronFaces:
    """A 3D box set's cell's faces (mixed into ``box_set._BoxSetHexahedra``): local
    face ``f`` (-x, +x, -y, +y, -z, +z, the hexahedron's order) is on axis ``f // 2``,
    the cell's upper face along it if ``f`` is odd, which makes the cell its side 0."""

    @tack.func
    def face_id(self, c, f):
        box = self.boxes[c[2] // self.cz]
        k = c[2] % self.cz
        i = c[0]
        j = c[1]
        up = f % 2
        axis = f // 2
        cx = self.cx
        cy = self.cy
        out = self.face_start[box]
        if axis == 0:
            out += (i + up) + (cx + 1) * (j + cy * k)
        elif axis == 1:
            out += (cx + 1) * cy * self.cz + i + cx * ((j + up) + (cy + 1) * k)
        else:
            out += ((cx + 1) * cy * self.cz + cx * (cy + 1) * self.cz
                    + i + cx * (j + cy * (k + up)))
        return out

    @tack.func
    def face_side(self, c, f):
        """0 if this cell is the face's side 0 (the face's normal, +axis, points out of
        it: the cell's upper face), else 1."""
        return 1 - f % 2

    @tack.func
    def face_axis(self, c, f):
        """The axis of local face ``f``'s normal: 0, 1 or 2."""
        return f // 2

    @tack.func
    def box_cell(self, c):
        """The cell's box (the box set's) and its index ``(i, j, k)`` in the box."""
        return self.boxes[c[2] // self.cz], c[0], c[1], c[2] % self.cz

    @tack.func
    def local_face(self, a, up):
        """The cell's local face on axis ``a``: its upper one if ``up`` is 1."""
        return 2 * a + up

    @tack.func
    def cells_along(self, a):
        """The boxes' cells along axis ``a`` (a group's boxes are all one shape)."""
        return self.cx if a == 0 else (self.cy if a == 1 else self.cz)


class _QuadFaces:
    """A 2D box set's cell's faces, its edges (mixed into ``box_set._BoxSetQuads``):
    local face ``f`` is the quad's edge -y, +x, +y, -x; on axis 1, 0, 1, 0, the cell's
    upper one for ``f`` 1 and 2, which makes the cell its side 0."""

    @tack.func
    def face_id(self, c, f):
        box = self.boxes[c[1] // self.cy]
        j = c[1] % self.cy
        i = c[0]
        up = 1 if f == 1 or f == 2 else 0
        cx = self.cx
        out = self.face_start[box]
        if f % 2 == 1:                                  # x faces
            out += (i + up) + (cx + 1) * j
        else:                                           # y faces
            out += (cx + 1) * self.cy + i + cx * (j + up)
        return out

    @tack.func
    def face_side(self, c, f):
        return 0 if f == 1 or f == 2 else 1

    @tack.func
    def face_axis(self, c, f):
        return 1 - f % 2

    @tack.func
    def box_cell(self, c):
        return self.boxes[c[1] // self.cy], c[0], c[1] % self.cy, 0 * c[0]

    @tack.func
    def local_face(self, a, up):
        out = 2 if up == 1 else 0                       # y faces: +y, -y
        if a == 0:
            out = 1 if up == 1 else 3                   # x faces: +x, -x
        return out

    @tack.func
    def cells_along(self, a):
        return self.cx if a == 0 else (self.cy if a == 1 else 1 + 0 * self.cx)


@tack.device_class
class _FaceLocator:
    """A face's box, axis and index from its number, and the box's origin and spacing
    to place it (``box_set._BoxSetPoints``' ``origin`` and ``spacing``)."""

    def __init__(self, face_start, cells, first, shift, origin, spacing, d):
        self.face_start = face_start
        self.cells = cells
        self.first = first
        self.shift = shift
        self.origin = origin
        self.spacing = spacing
        self.d = int(d)

    @tack.func
    def box_of(self, f):
        b = self.first[f >> self.shift]
        while self.face_start[b + 1] <= f:
            b += 1
        return b

    @tack.func
    def where(self, f):
        """``(box, axis, i, j, k)``: face ``f``'s box, its normal's axis, and its index,
        the lower corner of the face on its box's point lattice."""
        b = self.box_of(f)
        local = f - self.face_start[b]
        cx = self.cells[3 * b]
        cy = self.cells[3 * b + 1]
        cz = self.cells[3 * b + 2]
        axis = 0 * f
        nx = cx + 1
        ny = cy
        if self.d == 3:
            x_faces = (cx + 1) * cy * cz
            y_faces = cx * (cy + 1) * cz
            if local >= x_faces + y_faces:
                axis = 2 + 0 * f
                local -= x_faces + y_faces
                nx = cx
                ny = cy
            elif local >= x_faces:
                axis = 1 + 0 * f
                local -= x_faces
                nx = cx
                ny = cy + 1
        else:
            x_faces = (cx + 1) * cy
            if local >= x_faces:
                axis = 1 + 0 * f
                local -= x_faces
                nx = cx
                ny = cy + 1
        i = local % nx
        j = (local // nx) % ny
        k = local // (nx * ny)
        return b, axis, i, j, k

    @tack.func
    def number(self, b, axis, i, j, k):
        """The face of box ``b`` on ``axis`` at index ``(i, j, k)`` (``where``'s
        inverse)."""
        cx = self.cells[3 * b]
        cy = self.cells[3 * b + 1]
        cz = self.cells[3 * b + 2]
        out = self.face_start[b]
        if axis == 0:
            out += i + (cx + 1) * (j + cy * k)
        elif axis == 1:
            out += (cx + 1) * cy * cz + i + cx * (j + (cy + 1) * k)
        else:
            out += (cx + 1) * cy * cz + cx * (cy + 1) * cz + i + cx * (j + cy * k)
        return out

    @tack.func
    def axis(self, f):
        b, axis, i, j, k = self.where(f)
        return axis

    @tack.func
    def area(self, f):
        """The face's area, its edge's length in 2D: the box's spacings across it."""
        b, axis, i, j, k = self.where(f)
        sx = self.spacing[3 * b]
        sy = self.spacing[3 * b + 1]
        sz = self.spacing[3 * b + 2]
        out = sx
        if self.d == 3:
            out = sy * sz if axis == 0 else (sx * sz if axis == 1 else sx * sy)
        elif axis == 0:
            out = sy
        return out

    @tack.func
    def center(self, f):
        """The face's centre: its lower corner, plus half a cell along the axes it
        spans."""
        b, axis, i, j, k = self.where(f)
        hx = 0.0 if axis == 0 else 0.5
        hy = 0.0 if axis == 1 else 0.5
        hz = 0.0 if axis == 2 or self.d == 2 else 0.5
        sx = self.spacing[3 * b]
        sy = self.spacing[3 * b + 1]
        sz = self.spacing[3 * b + 2]
        return [self.origin[3 * b] + i * sx + hx * sx,
                self.origin[3 * b + 1] + j * sy + hy * sy,
                self.origin[3 * b + 2] + k * sz + hz * sz]


@tack.device_class
class _FaceNormals(_Implicit):
    """Each face's unit normal, +x, +y or +z, computed from its number: row ``axis`` of
    ``axes``, the identity in the element type."""

    def __init__(self, at, count, dtype):
        self.at = at
        self.axes = tack.array(np.eye(3).reshape(-1).astype(dtype.numpy_dtype), dtype,
                               device=at.face_start.device)
        _metadata(self, count, 3, dtype)

    @tack.func
    def get(self, f):
        a = self.at.axis(f)
        return [self.axes[3 * a], self.axes[3 * a + 1], self.axes[3 * a + 2]]


@tack.device_class
class _FaceAreas(_Implicit):
    """Each face's area (an edge's length in 2D), computed from its box's spacing."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, None, dtype)

    @tack.func
    def get(self, f):
        return self.at.area(f)


@tack.device_class
class _FaceCenters(_Implicit):
    """Each face's centre, computed from its box's origin and spacing."""

    def __init__(self, at, count, dtype):
        self.at = at
        _metadata(self, count, 3, dtype)

    @tack.func
    def get(self, f):
        return self.at.center(f)


def _locator(data):
    return data.topology.faces().locator(data.geometry.values)


def face_geometry(data):
    """``(normals, areas)`` of a box set's faces, implicit arrays."""
    faces = data.topology.faces()
    at = _locator(data)
    return (_FaceNormals(at, faces.num_faces, data.dtype),
            _FaceAreas(at, faces.num_faces, data.dtype))


def face_centers(data):
    """A box set's faces' centres, an implicit array."""
    return _FaceCenters(_locator(data), data.topology.faces().num_faces, data.dtype)
