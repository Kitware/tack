# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Averaging over each point's cells, through the point links: ``to_points`` and
``surface_normals``; ``gradients(at="points")`` sums as these do in kernels of its own,
each corner's gradient computed where they read it (``gradients._mean_short``).

A point's links are a segment of the links' entries (``point_links``: CSR by
point), so a point's mean is a segmented mean, ``tack.algorithms.segment_reduce``
with ``op="mean"`` (and ``empty="keep"``: a point without cells keeps its
value). The values are read through the entries, as an
implicit array, never gathered: a point of up to 256 links sums them in the
links' order, one thread a point, as the loop this replaced did, so its mean
is the same bits; a point of more -- an apex or pole every cell of a fan or
graded mesh meets -- is summed by chunks over several threads, where one
thread walked them all."""

import tack
from tack.algorithms import segment_reduce
from tack.arrays import Permutation, _Implicit, _metadata, dtype_of, size_of


def _average_links(offsets, entries, contributions, out):
    """``out[p]``: the mean of ``contributions[entries[i]]`` over point ``p``'s links
    ``offsets[p]:offsets[p + 1]``; a point without links keeps its value."""
    if not size_of(out):
        return
    reduce_links(offsets, entries, contributions, "mean", out)


def reduce_links(offsets, entries, values, op, out):
    """``out[p]``: the ``op`` (``"sum"``, ``"mean"``) of ``values[entries[i]]`` over
    point ``p``'s links; a point without links keeps its value. A structured grid's
    links are computed (``_structured_incidence``): its points' cells are found
    from their indices, one thread a point, rather than each entry decoded."""
    from tack.dataset._structured_incidence import _LinkEntries
    from tack.dataset._structured_incidence import reduce_links as by_index

    if isinstance(entries, _LinkEntries):
        return by_index(entries, values, op, out)
    return segment_reduce(Permutation(entries, values), offsets, op=op, out=out,
                          empty="keep")


@tack.kernel
def _cell_values_at_corners(cells, values, start, offsets, out):
    # Each cell's value at each of its corners, in `corner_layout`'s order for
    # cells of any number of points (a mixed topology's polyhedra, at
    # `polyhedral_corners`' offsets).
    for c in cells:
        first = start + offsets[cells.index(c)]
        v = values[cells.entity_id(c)]
        for j in range(cells.num_points(c)):
            out[first + j] = v


@tack.device_class
class _EntryCells(_Implicit):
    """The cell of each link entry, an entry being a cell's index in ``cells`` (a group
    view of one shape) times its corners plus the corner."""

    def __init__(self, entries, cells):
        self.entries = entries
        self.cells = cells
        _metadata(self, size_of(entries), None, dtype_of(entries))

    @tack.func
    def get(self, k):
        return self.cells.entity_id(self.entries[k] // self.cells.NUM_POINTS)


def _average_cell_values(offsets, entries, cells, values, out):
    """``out[p]``: the mean of the values of the cells around point ``p`` (``cells`` a
    group view of one shape, ``values`` one a cell), read through the links
    without a value a corner (8 a hexahedron: 640 MB at 20M)."""
    if not size_of(out):
        return
    segment_reduce(Permutation(_EntryCells(entries, cells), values), offsets, op="mean",
                   out=out, empty="keep")


# ── Corners' values computed where the links read them ─────────────
#
# A point's mean over its cells is a mean of what each cell gives it at the corner
# the point is. Stored, that is a value a (cell, corner) entry (a vector's gradient's
# 9 values a corner: 9.3 GB on a 320^3 image), read once. Instead an implicit array
# by `corner_layout` entry, `_CornerValues`, computes each where the links read it:
# per shape group an object whose class combines a mode (what a corner's value is:
# a field's value there, its cell's value, the gradients' modes) and a handle (the
# cell's loop index from its index in the group), the groups chained by entry range
# (`_Either`), so one kernel reads every shape's in the links' order and the sums
# are the stored values' (plan `docs/design/plans/filters-memory.md`, D5).

@tack.func
def _owner(offsets, count, r):
    """The cell of entry ``r`` of CSR ``offsets`` over ``count`` cells: the last whose
    first entry is at most ``r`` (an empty cell's first is the next one's)."""
    lo = tack.i64(0)
    hi = tack.i64(count)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if offsets[mid] <= r:
            lo = mid
        else:
            hi = mid
    return lo


@tack.device_class
class _EntryOwners(_Implicit):
    """The cell of each entry of CSR ``offsets`` (a polyhedral or polygonal topology's
    ``cell_points()``), searched for rather than stored, an id a corner."""

    def __init__(self, offsets, size, dtype):
        self.offsets = offsets
        self.count = size_of(offsets) - 1
        _metadata(self, size, None, dtype)

    @tack.func
    def get(self, e):
        return _owner(self.offsets, self.count, tack.i64(e))


class _GroupCorners:
    """One shape group's corners, by their `corner_layout` entries from ``start``, each
    corner's value computed where it is read: the cells' view, what the values come
    from (``fields``: ``u``, and for a 3-vector's gradients its components' views,
    ``u0`` to ``u2``), and a byte a cell (``flags``, by cell id: `gradients._cell_flags`'),
    read where ``CHECK``, nonzero where a corner's value depends on its whole cell. A
    mode mixin gives ``corner(c, j, flags)``, the value and a code (`gradients`'
    singular code, else 0); a handle mixin ``handle(n)``, the loop index of the
    group's cell ``n`` (its ``index``). ``settled(e)``, ``flagged(e)`` and ``cell(e)``
    take an entry."""

    CHECK = 1
    EDGES = 0

    def __init__(self, cells, fields, flags, start, check, edges):
        self.cells = cells
        self.u = fields[0]
        if len(fields) == 4:
            self.u0, self.u1, self.u2 = fields[1:]
        self.flags = flags
        self.start = start
        self.CHECK = check
        self.EDGES = edges

    @tack.func
    def place(self, e):
        i = tack.i64(e) - self.start
        n = i // self.cells.NUM_POINTS
        return self.handle(n), i - n * self.cells.NUM_POINTS

    @tack.func
    def flag(self, c):
        f = 0
        if self.CHECK == 1:
            f = tack.i32(self.flags[self.cells.entity_id(c)])
        return f

    @tack.func
    def flagged(self, e):
        c, j = self.place(e)
        return 1 if self.flag(c) != 0 else 0

    @tack.func
    def cell(self, e):
        c, j = self.place(e)
        return self.cells.entity_id(c)

    @tack.func
    def settled(self, e):
        c, j = self.place(e)
        return self.corner(c, j, self.flag(c))


class _ValueCorners:
    """A field's value at the corner (``u.corner_value``): what ``project`` averages."""

    @tack.func
    def corner(self, c, j, flags):
        return self.u.corner_value(c, j), 0


class _CellValueCorners:
    """The cell's value, ``u`` by cell id: what ``surface_normals`` averages."""

    @tack.func
    def corner(self, c, j, flags):
        return self.u[self.cells.entity_id(c)], 0


class _ByIndex:
    @tack.func
    def handle(self, n):
        return n


class _ByIJ:
    @tack.func
    def handle(self, n):
        cx = tack.i64(self.cells.cx)
        return [n % cx, n // cx]


class _ByIJK:
    @tack.func
    def handle(self, n):
        cx = tack.i64(self.cells.cx)
        cy = tack.i64(self.cells.cy)
        r = n // cx
        return [n - r * cx, r % cy, r // cy]


_corner_classes = {}


def _corners_class(mode, handle):
    """The device class of a group's corners, made once a combination."""
    key = (mode, handle)
    if key not in _corner_classes:
        name = mode.__name__.strip("_") + handle.__name__.strip("_")
        _corner_classes[key] = tack.device_class(type(name, (mode, handle, _GroupCorners), {}))
    return _corner_classes[key]


@tack.device_class
class _CellCorners:
    """The corners of a mixed topology's polyhedra (or polygons), from ``start``: each
    its cell's value, ``values`` by cell id; ``offsets`` the group's
    `polyhedral_corners`, searched for an entry's cell."""

    def __init__(self, cells, values, offsets, count, start):
        self.cells = cells
        self.values = values
        self.offsets = offsets
        self.count = count
        self.start = start

    @tack.func
    def flagged(self, e):
        return 0

    @tack.func
    def cell(self, e):
        return self.cells.entity_id(_owner(self.offsets, self.count, tack.i64(e) - self.start))

    @tack.func
    def settled(self, e):
        return self.values[self.cell(e)], 0


@tack.device_class
class _Either:
    """Corners of several groups: entries before ``end`` are ``here``'s, the rest
    ``rest``'s (another `_Either`, or the last group's)."""

    def __init__(self, here, end, rest):
        self.here = here
        self.end = end
        self.rest = rest

    @tack.func
    def flagged(self, e):
        if e < self.end:
            return self.here.flagged(e)
        return self.rest.flagged(e)

    @tack.func
    def settled(self, e):
        if e < self.end:
            return self.here.settled(e)
        return self.rest.settled(e)

    @tack.func
    def cell(self, e):
        if e < self.end:
            return self.here.cell(e)
        return self.rest.cell(e)


class _CornerValues(_Implicit):
    """Every corner's value, by its `corner_layout` entry, computed when read (from
    ``corners``, a group's corners or an `_Either` of several), in the output's
    type (``cast``)."""

    def __init__(self, corners, size, width, dtype, device):
        self.corners = corners
        self._found = device
        _metadata(self, size, width, dtype)

    @property
    def _device(self):
        return self._found

    @tack.func
    def get(self, e):
        g, kind = self.corners.settled(e)
        return self.cast(g)

    @tack.func
    def settled(self, e):
        g, kind = self.corners.settled(e)
        return self.cast(g), kind

    @tack.func
    def flagged(self, e):
        return self.corners.flagged(e)


@tack.device_class
class _CornerValues32(_CornerValues):
    @tack.func
    def cast(self, g):
        return tack.f32(g)


@tack.device_class
class _CornerValues64(_CornerValues):
    @tack.func
    def cast(self, g):
        return tack.f64(g)


@tack.device_class
class _EntryCellsOf(_Implicit):
    """The cell of each `corner_layout` entry, from a chain of corners (``cell(e)``)."""

    def __init__(self, corners, size, dtype, device):
        self.corners = corners
        self._found = device
        _metadata(self, size, None, dtype)

    @property
    def _device(self):
        return self._found

    @tack.func
    def get(self, e):
        return self.corners.cell(e)


def chained(parts):
    """``parts``, ``(corners, end)`` a group's (its entries end at ``end``), as one
    chain by entry."""
    parts = sorted(parts, key=lambda part: part[1])
    chain = parts[-1][0]
    for part, end in reversed(parts[:-1]):
        chain = _Either(part, end, chain)
    return chain


def corner_values(data, chain, total, width, dtype):
    """`_CornerValues` over ``chain``, in ``dtype`` (f32 or f64)."""
    wrapper = _CornerValues64 if dtype == tack.f64 else _CornerValues32
    return wrapper(chain, total, width, dtype, data._device)


def _handle(group):
    """The mixin that gives a group's cell's loop index from its index in the group
    (`_GroupCorners`), or None for a view without one: a subgroup's, whose cells
    are some of its group's."""
    from tack.dataset import views
    from tack.dataset.box_set import _BoxSetHexahedra, _BoxSetQuads

    kind = group.kind
    if group.parent is not None or issubclass(kind, views._SelectedCells):
        return None
    if issubclass(kind, (views._StructuredHexahedra, _BoxSetHexahedra)):
        return _ByIJK
    if issubclass(kind, (views._StructuredQuads, _BoxSetQuads)):
        return _ByIJ
    if issubclass(kind, (views._Cells, views._StructuredLines)):
        return _ByIndex
    return None


def group_corners(mode, group, view, fields, flags=None, start=0, check=0, edges=0):
    """A shape group's corners in ``mode`` (``view`` its cells', from entry ``start``,
    values from ``fields``), or None for a group whose cells' loop index cannot be
    found from their index in it (a subgroup, which a field whose space varies
    makes). ``flags`` by cell id, read where ``check``; none by default."""
    handle = _handle(group)
    if handle is None:
        return None
    if flags is None:
        flags = tack.zeros((1,), tack.u8)
    return _corners_class(mode, handle)(view, fields, flags, start, check, edges)
