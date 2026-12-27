# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Keeping cells or points: the compaction behind ``threshold``,
``extract_cells``, ``extract_geometry``, ``mask`` and the point extractions,
which keeps the used points, renumbers them and carries fields -- and on a
polyhedral topology keeps the kept cells' faces once.

Kept cells are counted first (``docs/design/plans/filters-memory.md``, D6):

- **Flags read where they are.** A cell's flag is any 0/1 array or implicit
  array (``tack.arrays``), stored or computed; hidden and refined cells are
  folded in as it is read (``_Unmasked``), never copied.
- **Counted by chunks, then written.** One thread counts a chunk of ``_CHUNK``
  cells' kept cells and their points (``_count_kept``); the chunk counts are
  scanned, and each chunk then writes its kept cells in order at its offset
  (``_write_cells``). Only a count per chunk is stored, not a slot per cell. The
  cells are read by id (``_by_id``), so the output is in cell order on every
  topology.
- **Points by a byte a point.** The points used are flagged as ``u8``, and their
  ids gathered by chunks the same way (``_flagged``). A kept point's new id is
  its place among them, searched within its chunk's stretch of at most
  ``_CHUNK`` (``_rank``), so no new id is stored per point -- unless an array of
  new ids is no larger than the output's ids and positions, when a lookup, ten
  times quicker than a search, is taken.

A polyhedral topology's faces, and a mixed one's, go the same way: flagged as
bytes, counted and written by chunks, renumbered by ``_rank``."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.arrays import ConstantArray, CountingArray, _Implicit, _metadata, size_of
from tack.dataset import ids, shapes
from tack.dataset.algorithms._common import _close
from tack.dataset.carry import Take, carry
from tack.dataset.dataset import DataSet, Field
from tack.dataset.topology import StructuredTopology, UnstructuredTopology, uniform_cells

#: Entities (cells, faces, points) one thread counts, then writes, in order: a chunk.
_CHUNK = tack.constant(256)


# -- Flags ---------------------------------------------------------------------

@tack.device_class
class _Unmasked(_Implicit):
    """A cell's flag read where it is, 0 for a hidden or refined cell (one whose
    ``marks`` have ``bits``): what clearing them in a copy gave, stored nowhere."""

    def __init__(self, flags, marks, bits):
        self.flags = flags
        self.marks = marks
        self.bits = bits
        _metadata(self, size_of(flags), None, tack.i32)

    @tack.func
    def get(self, e):
        return tack.i32(self.flags[e]) if (tack.i32(self.marks[e]) & self.bits) == 0 else 0


@tack.device_class
class _Every(_Implicit):
    """1 at every ``stride``-th index (0, ``stride``, ...), else 0: ``mask``'s and
    ``mask_points``' flags, stored nowhere."""

    def __init__(self, stride, size):
        self.stride = stride
        _metadata(self, size, None, tack.i32)

    @tack.func
    def get(self, i):
        return 1 if i % self.stride == 0 else 0


def _visible(data, keep):
    """``keep`` with ``data``'s hidden and refined cells (``MASKED_CELLS``) read as
    0: ``keep`` itself when it has none."""
    from tack.dataset.ghosts import Ghosts, _has

    ghosts = data.ghosts
    if ghosts is None or not _has(ghosts.cells, Ghosts.MASKED_CELLS):
        return keep
    return _Unmasked(keep, ghosts.cells, int(Ghosts.MASKED_CELLS))


def _all_cells(data):
    """A flag of 1 for every cell of ``data``, stored nowhere."""
    return ConstantArray(1, data.num_cells, dtype=tack.u8, device=data.device)


# -- Cells by id ---------------------------------------------------------------

@tack.device_class
class _Rows:
    """Rows of a CSR pair by id: row ``e`` is ``entries[offsets[e]:offsets[e + 1]]``
    (a polygon's loop, a polyline's chain, a polyhedron's faces, a face's points)."""

    def __init__(self, offsets, entries):
        self.offsets = offsets
        self.entries = entries

    @tack.func
    def start(self, e):
        return self.offsets[e]

    @tack.func
    def num_points(self, e):
        return self.offsets[e + 1] - self.offsets[e]

    @tack.func
    def point_id(self, e, j):
        return self.entries[self.offsets[e] + j]

    @tack.func
    def cell_type(self, e):
        return 0


@tack.device_class
class _Listed(_Rows):
    """An unstructured topology's cells by id: their types, offsets and
    connectivity, each stored or implicit."""

    def __init__(self, types, offsets, connectivity):
        super().__init__(offsets, connectivity)
        self.types = types

    @tack.func
    def cell_type(self, e):
        return tack.i32(self.types[e])


@tack.device_class
class _GridLines:
    """A one-dimensional structured grid's cells by id: cell ``e`` is points ``e``
    and ``e + 1``."""

    ID = int(shapes.LINE)

    def __init__(self, nx):
        self.nx = nx

    @tack.func
    def num_points(self, e):
        return 2

    @tack.func
    def point_id(self, e, j):
        return e + j

    @tack.func
    def cell_type(self, e):
        return self.ID


@tack.device_class
class _GridQuads:
    """A two-dimensional structured grid's cells by id, x fastest, corners in
    VTK's order (``Quad``'s)."""

    ID = int(shapes.QUAD)

    def __init__(self, nx):
        self.nx = nx
        self.cx = nx - 1

    @tack.func
    def num_points(self, e):
        return 4

    @tack.func
    def point_id(self, e, j):
        i = e % self.cx
        row = e // self.cx
        return (i + ((j ^ (j >> 1)) & 1)) + (row + ((j >> 1) & 1)) * self.nx

    @tack.func
    def cell_type(self, e):
        return self.ID


@tack.device_class
class _GridHexahedra:
    """A three-dimensional structured grid's cells by id, x fastest, corners in
    VTK's order (``Hexahedron``'s)."""

    ID = int(shapes.HEXAHEDRON)

    def __init__(self, nx, ny):
        self.nx = nx
        self.ny = ny
        self.cx = nx - 1
        self.cy = ny - 1

    @tack.func
    def num_points(self, e):
        return 8

    @tack.func
    def point_id(self, e, j):
        i = e % self.cx
        rest = e // self.cx
        k = rest // self.cy
        return (i + ((j ^ (j >> 1)) & 1)) + ((rest - k * self.cy + ((j >> 1) & 1))
                                             + (k + ((j >> 2) & 1)) * self.ny) * self.nx

    @tack.func
    def cell_type(self, e):
        return self.ID


@tack.device_class
class _BoxCells:
    """A box set's cells by id: box ``b``'s from ``starts[b]``, x fastest, its points
    from ``points[b]``; ``cells`` holds each box's cells along each axis. A cell's box
    comes from a table of each bucket of ``2**shift`` cells' first box, then at most a
    step (as ``box_set._BoxValues`` finds it)."""

    def __init__(self, starts, points, cells, first, shift):
        self.starts = starts
        self.points = points
        self.cells = cells
        self.first = first
        self.shift = shift

    @tack.func
    def box_of(self, e):
        b = self.first[e >> self.shift]
        while self.starts[b + 1] <= e:
            b += 1
        return b

    @tack.func
    def num_points(self, e):
        return self.NUM_POINTS

    @tack.func
    def cell_type(self, e):
        return self.ID


@tack.device_class
class _BoxQuads(_BoxCells):
    ID = int(shapes.QUAD)
    NUM_POINTS = 4

    @tack.func
    def point_id(self, e, j):
        b = self.box_of(e)
        local = e - self.starts[b]
        cx = self.cells[3 * b]
        i = local % cx
        row = local // cx
        return self.points[b] + (i + ((j ^ (j >> 1)) & 1)) + (row + ((j >> 1) & 1)) * (cx + 1)


@tack.device_class
class _BoxHexahedra(_BoxCells):
    ID = int(shapes.HEXAHEDRON)
    NUM_POINTS = 8

    @tack.func
    def point_id(self, e, j):
        b = self.box_of(e)
        local = e - self.starts[b]
        cx = self.cells[3 * b]
        cy = self.cells[3 * b + 1]
        i = local % cx
        rest = local // cx
        k = rest // cy
        return self.points[b] + (i + ((j ^ (j >> 1)) & 1)) + (
            (rest - k * cy + ((j >> 1) & 1)) + (k + ((j >> 2) & 1)) * (cy + 1)) * (cx + 1)


def _box_cells(topology, device):
    """``topology``'s (a box set's) cells by id: a few numbers a box, none a cell."""
    from tack.dataset.box_set import _bucket_shift, _buckets

    cells = np.asarray(topology.box_cells, np.int64).reshape(-1, 3)
    live = np.arange(3) < topology.dimension
    starts = np.concatenate([[0], np.cumsum(np.prod(cells, axis=1))]).astype(np.int64)
    points = np.concatenate(
        [[0], np.cumsum(np.prod(np.where(live, cells + 1, 1), axis=1))[:-1]]).astype(np.int64)
    shift = _bucket_shift(starts)
    kind = _BoxHexahedra if topology.dimension == 3 else _BoxQuads
    return kind(*(tack.array(a, tack.i64, device=device) for a in (
        starts, points, cells.reshape(-1), _buckets(starts, shift))), shift)


def _by_id(data):
    """``data``'s cells by id (``num_points(e)``, ``point_id(e, j)``,
    ``cell_type(e)``), read where they are."""
    from tack.dataset.box_set import BoxSetTopology

    t = data.topology
    if isinstance(t, UnstructuredTopology):
        return _Listed(t.types, t.offsets, t.connectivity)
    if isinstance(t, StructuredTopology):
        dims = t.point_dims
        if len(dims) == 1:
            return _GridLines(dims[0])
        return _GridQuads(dims[0]) if len(dims) == 2 else _GridHexahedra(dims[0], dims[1])
    if isinstance(t, BoxSetTopology):
        return _box_cells(t, data.device)
    raise NotImplementedError(f"keeping cells of a {type(t).__name__}")


# -- Counted by chunks, then written --------------------------------------------

@tack.kernel
def _count_kept(flags, rows, counts, lengths, n, nchunks):
    # Each chunk's kept rows and their entries.
    for k in range(nchunks):
        start = k * _CHUNK
        kept = 0
        length = tack.i64(0)
        for e in range(start, min(start + _CHUNK, n)):
            if flags[e] == 1:
                kept += 1
                length += rows.num_points(e)
        counts[k] = kept
        lengths[k] = length


def _count(flags, rows, n, idt):
    """``(at, entries_at, count, length, nchunks)`` of the rows below ``n`` whose
    flag is 1: where each chunk of ``_CHUNK`` rows' kept rows, and their entries,
    start in the output, each closed with its total (``count``, ``length``)."""
    nchunks = -(-n // int(_CHUNK))
    at = tack.empty((nchunks + 1,), idt)
    entries_at = tack.empty((nchunks + 1,), idt)
    if nchunks:
        _count_kept(flags, rows, at, entries_at, n, nchunks)
    count = exclusive_scan(at, at, nchunks, close=True)
    length = exclusive_scan(entries_at, entries_at, nchunks, close=True)
    return at, entries_at, int(count), int(length), nchunks


@tack.kernel
def _write_cells(flags, cells, at, entries_at, n, nchunks, typed, listed, types, offsets,
                 connectivity, sources, used):
    # Each chunk's kept cells in order from its offsets: their ids, types (``typed``),
    # offsets (``listed``) and points, the points flagged in ``used``.
    for k in range(nchunks):
        slot = at[k]
        to = entries_at[k]
        start = k * _CHUNK
        for e in range(start, min(start + _CHUNK, n)):
            if flags[e] == 1:
                sources[slot] = e
                if typed == 1:
                    types[slot] = tack.u8(cells.cell_type(e))
                if listed == 1:
                    offsets[slot] = to
                m = cells.num_points(e)
                for j in range(m):
                    p = cells.point_id(e, j)
                    connectivity[to + j] = p
                    used[p] = 1
                slot += 1
                to += m


@tack.kernel
def _count_flagged(flags, at, n, nchunks):
    for k in range(nchunks):
        start = k * _CHUNK
        kept = 0
        for i in range(start, min(start + _CHUNK, n)):
            if flags[i] == 1:
                kept += 1
        at[k] = kept


@tack.kernel
def _write_flagged(flags, at, out, n, nchunks):
    for k in range(nchunks):
        slot = at[k]
        start = k * _CHUNK
        for i in range(start, min(start + _CHUNK, n)):
            if flags[i] == 1:
                out[slot] = i
                slot += 1


def _count_flags(flags, n, idt):
    """``(at, count)``: where each chunk of ``_CHUNK`` indices below ``n`` starts
    among those whose flag is 1, closed with their count. Only a count a chunk is
    stored."""
    nchunks = -(-n // int(_CHUNK))
    at = tack.empty((nchunks + 1,), idt)
    if nchunks:
        _count_flagged(flags, at, n, nchunks)
    return at, int(exclusive_scan(at, at, nchunks, close=True))


def _write_flags(flags, n, at, count, idt):
    """The ``count`` indices below ``n`` whose flag is 1, in order (``idt``), each
    chunk's written from its start in ``at`` (`_count_flags`)."""
    out = tack.empty((count,), idt)
    if count:
        _write_flagged(flags, at, out, n, -(-n // int(_CHUNK)))
    return out


def _flagged(flags, n, idt):
    """``(ids, at, count)``: the indices below ``n`` whose flag is 1, in order
    (``idt``), and where each chunk of ``_CHUNK`` indices' start among them, closed
    with the count: what ``_rank`` searches by."""
    at, count = _count_flags(flags, n, idt)
    return _write_flags(flags, n, at, count, idt), at, count


@tack.func
def _rank(kept, at, x):
    """``x``'s place in ``kept`` (sorted, holding it): a search within its chunk's
    stretch, ``at[x // _CHUNK]`` to ``at[x // _CHUNK + 1]``, at most ``_CHUNK``."""
    k = x // _CHUNK
    lo = at[k]
    hi = at[k + 1]
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if kept[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@tack.kernel
def _renumber_kept(entries, kept, at):
    for i in range(entries.shape[0]):
        entries[i] = _rank(kept, at, entries[i])


@tack.kernel
def _renumber(connectivity, new_ids):
    for k in range(connectivity.shape[0]):
        connectivity[k] = new_ids[connectivity[k]]


@tack.kernel
def _flip(flags):
    for i in range(flags.shape[0]):
        flags[i] = 1 - flags[i]


def _complement(flags):
    """Turn a 0/1 field's selection inside out, in place."""
    if flags.shape[0]:
        _flip(flags)


@tack.kernel
def _or_flags(extra, used):
    for i in range(used.shape[0]):
        if extra[i] == 1:
            used[i] = 1


def _points_kept(data, used, keep_points, idt, *entries):
    """``(point ids, count)``: the points ``used`` flags (``u8``, one a point), and
    those ``keep_points`` flags, in order; every array of ``entries`` (point ids)
    renumbered to them in place: through a new id a point where that array is no
    larger than the output's ids and positions (the entries, and the kept points
    four times), else by
    ``_rank``, which stores nothing a point."""
    if keep_points is not None and data.num_points:
        _or_flags(keep_points, used)
    point_ids, at, count = _flagged(used, data.num_points, idt)
    length = sum(size_of(points) for points in entries)
    if length and data.num_points <= length + 4 * count:
        # A new id a point is no larger than the output's ids of points and their
        # positions (its connectivity, the kept points' ids, three coordinates each):
        # looked up, which is ten times quicker than searching (an image's
        # threshold: 13 ms, not 110).
        new_ids = tack.empty((data.num_points,), idt)
        exclusive_scan(used, new_ids, data.num_points, total=False)
        for points in entries:
            if size_of(points):
                _renumber(points, new_ids)
        return point_ids, count
    for points in entries:
        if size_of(points):
            _renumber_kept(points, point_ids, at)
    return point_ids, count


def _keep_cells(data, keep, fields=None, keep_points=None, shapes_only=False):
    """The cells whose ``keep`` flag is 1, with only the points they use,
    renumbered in order -- and the points whose ``keep_points`` flag is 1, used
    or not; fields carried by ``carry``. A flag is any 0/1 value a cell, stored
    (``u8`` is enough) or an implicit array computing it where it is read. Polyhedral
    topologies keep their cells' faces too; polygonal and polyline ones their loops
    and chains. Hidden and refined cells (``HIDDENCELL``, ``REFINEDCELL``) are never
    kept. ``shapes_only`` says a mixed topology's polyhedra are not among those kept,
    so their faces are not walked."""
    keep = _visible(data, keep)
    if data.topology.mixed:
        return _mixed_keep_cells(data, keep, fields, keep_points, shapes_only)
    if not getattr(data.topology, "reference_cells", True):
        return _polyhedral_keep_cells(data, keep, fields, keep_points)
    n = data.num_cells
    idt = data.id_dtype
    cells = _by_id(data)
    at, entries_at, count, length, nchunks = _count(keep, cells, n, idt)
    shaped = {int(g.shape.ID) for g in data.topology.groups() if g.count}
    connectivity = tack.empty((length,), idt)
    sources = tack.empty((count,), idt)
    used = tack.zeros((data.num_points,), tack.u8)
    if len(shaped) == 1:
        # One shape in, one shape out: the output's types and offsets are implicit.
        types, offsets = uniform_cells(shaped.pop(), count, idt)
        if count:
            _write_cells(keep, cells, at, entries_at, n, nchunks, 0, 0,
                         tack.empty((1,), tack.u8), tack.empty((1,), idt), connectivity,
                         sources, used)
    else:
        types = tack.empty((count,), tack.u8)
        offsets = tack.empty((count + 1,), idt)
        if count:
            _write_cells(keep, cells, at, entries_at, n, nchunks, 1, 1, types, offsets,
                         connectivity, sources, used)
        _close(offsets, count, length)
    point_ids, kept_points = _points_kept(data, used, keep_points, idt, connectivity)
    kept = UnstructuredTopology(types, offsets, connectivity, num_points=kept_points)
    return carry(data, kept, points=Take(point_ids), cells=Take(sources), fields=fields)


# -- Polyhedra and their faces -------------------------------------------------

@tack.kernel
def _kept_faces(cell_offsets, cell_faces, cell_face_sides, keep, used, owned, n_cells):
    # The faces of kept cells (``used``), and those a kept cell is side 0 of (``owned``).
    for c in range(n_cells):
        if keep[c] == 1:
            for e in range(cell_offsets[c], cell_offsets[c + 1]):
                f = cell_faces[e]
                used[f] = 1
                if tack.i32(cell_face_sides[e]) == 0:
                    owned[f] = 1


@tack.kernel
def _write_faces(used, owned, faces, at, entries_at, n, nchunks, kept, offsets, points, flipped,
                 point_used):
    # Each chunk's kept faces in order. A kept face whose side-0 cell is gone is turned
    # around: its only cell is now its side 0, and its winding must point out of it.
    for k in range(nchunks):
        slot = at[k]
        to = entries_at[k]
        start = k * _CHUNK
        for f in range(start, min(start + _CHUNK, n)):
            if used[f] == 1:
                kept[slot] = f
                offsets[slot] = to
                m = faces.num_points(f)
                turn = 1 if owned[f] == 0 else 0
                flipped[slot] = turn
                for j in range(m):
                    p = faces.point_id(f, m - 1 - j if turn == 1 else j)
                    points[to + j] = p
                    point_used[p] = 1
                slot += 1
                to += m


def _keep_faces(face_offsets, face_points, used, owned, point_used, idt):
    """``(kept, at, offsets, points, flipped, count)`` of the faces ``used`` flags:
    their ids in order and where each chunk's start among them (for ``_rank``), their
    offsets and points (turned where no kept cell is their side 0, ``flipped``), the
    points flagged in ``point_used``."""
    nf = size_of(used)
    faces = _Rows(face_offsets, face_points)
    at, entries_at, count, total, nchunks = _count(used, faces, nf, idt)
    kept = tack.empty((count,), idt)
    offsets = tack.empty((count + 1,), idt)
    points = tack.empty((total,), idt)
    flipped = tack.empty((count,), tack.i32)
    if count:
        _write_faces(used, owned, faces, at, entries_at, nf, nchunks, kept, offsets, points,
                     flipped, point_used)
    _close(offsets, count, total)
    return kept, at, offsets, points, flipped, count


@tack.kernel
def _write_entries(flags, rows, sides, at, entries_at, n, nchunks, kept_faces, face_at, flipped,
                   with_ids, ids, offsets, out_faces, out_sides):
    # Each chunk's kept cells' faces, renumbered to the kept faces, and their sides (0
    # for a face turned around for its one remaining cell).
    for k in range(nchunks):
        slot = at[k]
        to = entries_at[k]
        start = k * _CHUNK
        for e in range(start, min(start + _CHUNK, n)):
            if flags[e] == 1:
                if with_ids == 1:
                    ids[slot] = e
                offsets[slot] = to
                first = rows.start(e)
                m = rows.num_points(e)
                for j in range(m):
                    g = _rank(kept_faces, face_at, rows.point_id(e, j))
                    out_faces[to + j] = g
                    out_sides[to + j] = tack.u8(0 if flipped[g] == 1 else
                                                tack.i32(sides[first + j]))
                slot += 1
                to += m


def _keep_entries(keep, cell_offsets, cell_faces, cell_face_sides, n, faces, idt, ids=None):
    """``(cell_offsets, cell_faces, cell_sides, count)`` of the cells ``keep`` flags,
    their faces renumbered to ``faces`` (``_keep_faces``' result); their ids written
    to ``ids`` when it is given, else returned."""
    rows = _Rows(cell_offsets, cell_faces)
    at, entries_at, count, entries, nchunks = _count(keep, rows, n, idt)
    kept_faces, face_at, flipped = faces[0], faces[1], faces[4]
    with_ids = ids is None
    if with_ids:
        ids = tack.empty((count,), idt)
    offsets = tack.empty((count + 1,), idt)
    out_faces = tack.empty((entries,), idt)
    out_sides = tack.empty((entries,), tack.u8)
    if count:
        _write_entries(keep, rows, cell_face_sides, at, entries_at, n, nchunks, kept_faces,
                       face_at, flipped, 1 if with_ids else 0,
                       ids if with_ids else tack.empty((1,), idt), offsets, out_faces,
                       out_sides)
    _close(offsets, count, entries)
    return offsets, out_faces, out_sides, ids, count


def _polyhedral_keep_cells(data, keep, fields=None, keep_points=None):
    """``_keep_cells`` of a polyhedral or polygonal topology: whole cells, their faces
    kept once and numbered in their old order, points compacted."""
    from tack.dataset.polyhedra import PolygonalTopology, PolyhedralTopology, PolylineTopology

    t = data.topology
    n = data.num_cells
    idt = data.id_dtype
    point_used = tack.zeros((data.num_points,), tack.u8)

    if t.dimension < 3:
        # Polygons' loops or polylines' chains, copied whole.
        loop_offsets, loop_points = t.loops() if t.dimension == 2 else t.lines()
        rows = _Rows(loop_offsets, loop_points)
        at, entries_at, count, total, nchunks = _count(keep, rows, n, idt)
        out_loops = tack.empty((total,), idt)
        offsets = tack.empty((count + 1,), idt)
        kept_cells = tack.empty((count,), idt)
        if count:
            _write_cells(keep, rows, at, entries_at, n, nchunks, 0, 1, tack.empty((1,), tack.u8),
                         offsets, out_loops, kept_cells, point_used)
        _close(offsets, count, total)
        kept_points, kept_np = _points_kept(data, point_used, keep_points, idt, out_loops)
        kind = PolygonalTopology if t.dimension == 2 else PolylineTopology
        out = kind(offsets, out_loops, num_points=kept_np)
        flipped = None
    else:
        nf = t.num_faces
        used = tack.zeros((nf,), tack.u8)
        owned = tack.zeros((nf,), tack.u8)
        if n:
            _kept_faces(t.cell_offsets, t.cell_faces, t.cell_face_sides, keep, used, owned, n)
        faces = _keep_faces(t.face_offsets, t.face_points, used, owned, point_used, idt)
        del used, owned
        kept_faces, face_offsets, face_points, flipped = faces[0], faces[2], faces[3], faces[4]
        cell_offsets, cell_faces, cell_sides, kept_cells, _ = _keep_entries(
            keep, t.cell_offsets, t.cell_faces, t.cell_face_sides, n, faces, idt)
        kept_points, kept_np = _points_kept(data, point_used, keep_points, idt, face_points)
        out = PolyhedralTopology(face_offsets, face_points, cell_offsets, cell_faces, cell_sides,
                                 num_points=kept_np)

    faces = Take(kept_faces, turned=flipped) if flipped is not None else None
    return carry(data, out, points=Take(kept_points), cells=Take(kept_cells), faces=faces,
                 fields=fields)


def _mixed_keep_cells(data, keep, fields=None, keep_points=None, shapes_only=False):
    """``_keep_cells`` of shaped cells beside polyhedra or polygons (a mixed
    `UnstructuredTopology`): each kept cell's run of the connectivity and its type,
    and the kept polyhedra's faces once, numbered in their old order. A kept face
    is turned around when the cell its winding points out of is gone and a kept
    polyhedron is now its only side 0 (``_polyhedral_keep_cells``); that cell may
    be a shaped one, which only ``faces()`` names. Without polyhedra kept, the
    result has none."""
    t = data.topology
    n = data.num_cells
    idt = data.id_dtype
    cells = _Listed(t.types, t.offsets, t.connectivity)
    at, entries_at, kept_n, length, nchunks = _count(keep, cells, n, idt)
    connectivity = tack.empty((length,), idt)
    types = tack.empty((kept_n,), tack.u8)
    offsets = tack.empty((kept_n + 1,), idt)
    kept_cells = tack.empty((kept_n,), idt)
    point_used = tack.zeros((data.num_points,), tack.u8)
    if kept_n:
        _write_cells(keep, cells, at, entries_at, n, nchunks, 1, 1, types, offsets, connectivity,
                     kept_cells, point_used)
    _close(offsets, kept_n, length)

    # Polyhedra's faces kept with them; polygons' edges are derived again.
    polyhedra = None
    if t.has_polyhedra and not shapes_only:
        nf = t.num_polyhedral_faces
        used = tack.zeros((nf,), tack.u8)
        owned = tack.zeros((nf,), tack.u8)
        if n:
            _kept_faces(t.cell_face_offsets, t.cell_faces, t.cell_face_sides, keep, used, owned, n)
        unowned = tack.zeros((1,), tack.i32)
        side_zero = tack.zeros((nf,), tack.u8)
        if n:
            _polyhedral_side_zero(t.cell_face_offsets, t.cell_faces, t.cell_face_sides, side_zero, n)
        if nf:
            _count_shaped_side_zero(used, owned, side_zero, unowned)
        del side_zero
        if unowned[0]:
            # Faces whose side 0 is a shaped cell: kept as they are wound where that
            # cell is kept too.
            _owned_by_kept_cells(t.faces().sides, keep, used, owned)
        faces = _keep_faces(t.face_offsets, t.face_points, used, owned, point_used, idt)
        del used, owned
        if faces[5]:
            cell_offsets, cell_faces, cell_sides, _, _ = _keep_entries(
                keep, t.cell_face_offsets, t.cell_faces, t.cell_face_sides, n, faces, idt,
                ids=kept_cells)
            polyhedra = [faces[2], faces[3], cell_offsets, cell_faces, cell_sides]
    entries = [connectivity] + ([polyhedra[1]] if polyhedra is not None else [])
    kept_points, kept_np = _points_kept(data, point_used, keep_points, idt, *entries)
    kept = UnstructuredTopology(types, offsets, connectivity, num_points=kept_np,
                                polyhedra=polyhedra)
    return carry(data, kept, points=Take(kept_points), cells=Take(kept_cells), fields=fields)


@tack.kernel
def _polyhedral_side_zero(cell_offsets, cell_faces, cell_face_sides, side_zero, n_cells):
    # Whether a polyhedron is a face's side 0.
    for c in range(n_cells):
        for e in range(cell_offsets[c], cell_offsets[c + 1]):
            if tack.i32(cell_face_sides[e]) == 0:
                side_zero[cell_faces[e]] = 1


@tack.kernel
def _count_shaped_side_zero(used, owned, side_zero, count):
    # Kept faces no kept polyhedron is side 0 of, whose side 0 is no polyhedron:
    # a shaped cell's, which may be kept.
    for f in range(used.shape[0]):
        if used[f] == 1 and owned[f] == 0 and side_zero[f] == 0:
            tack.atomic_add(count, 0, 1)


@tack.kernel
def _owned_by_kept_cells(sides, keep, used, owned):
    for f in range(used.shape[0]):
        if used[f] == 1 and owned[f] == 0:
            c = sides[f][0]
            if c >= 0:
                if keep[c] == 1:
                    owned[f] = 1


def _vertex_cells(count, id_dtype):
    """``count`` vertex cells, cell ``i`` at point ``i``: types, offsets and
    connectivity all implicit, nothing stored."""
    types, offsets = uniform_cells(shapes.VERTEX, count, id_dtype)
    return types, offsets, CountingArray(count, dtype=id_dtype)


def _select_points(data, flag_points, args, fields, level, level_field):
    """Select vertices on the input's device, using the local box set for a hierarchy."""
    from tack.dataset.box_set import over_box_set
    from tack.dataset.partitioned import PartitionedDataSet

    source = over_box_set(data, fields, level, level_field)
    hierarchy = source is not data
    with source.device:
        flags = flag_points(source, *args)
        # A box set already contains the selected fields, even for a single-pass iterator.
        out = _keep_points(source, flags, None if hierarchy else fields, level_field)
    if hierarchy and data.world.size > 1:
        return PartitionedDataSet([out], data.world)
    return out


def _keep_points(data, flags, fields, levels=False):
    """The points whose ``flags`` (one per point, stored or implicit) is 1, each a
    vertex cell. Point fields come along. With ``levels``, give each vertex its
    box's level."""
    kept, _, count = _flagged(flags, data.num_points, data.id_dtype)
    vertices = UnstructuredTopology(*_vertex_cells(count, data.id_dtype), num_points=count)
    out = carry(data, vertices, points=Take(kept), fields=fields)
    if levels:
        from tack.dataset.box_set import levels_at_points
        from tack.dataset.spaces import Constant

        out.fields["level"] = Field(Constant(out), levels_at_points(data, kept))
    return out


@tack.kernel
def _flag_range(values, lower, upper, flags):
    for i in range(flags.shape[0]):
        v = values[i]
        flags[i] = 1 if lower <= v and v <= upper else 0


def _point_flags(data, values, lower, upper):
    flags = tack.empty((data.num_points,), tack.u8)
    if data.num_points:
        _flag_range(arrays.materialize(values), lower, upper, flags)
    return flags


def _vertices(points, like=None, dtype=None, **frame):
    """Vertex cells at ``points`` (an ``(n, 3)`` host array or an array of 3-vectors),
    with ``like``'s id type (or wider if needed), origin, spatial unit and time;
    without ``like``, of ``dtype`` (f32 by default) in ``frame`` (``origin``,
    ``unit``, ...)."""
    from tack.dataset.topology import UnstructuredTopology

    n = int(points.shape[0])
    idt = ids.for_output(like, n) if like is not None else ids.choose(None, n)
    if dtype is None:
        dtype = like.dtype if like is not None else tack.f32
    return DataSet(UnstructuredTopology(*_vertex_cells(n, idt), num_points=n), points,
                   dtype=dtype, **{**(like._frame() if like is not None else {}), **frame})
