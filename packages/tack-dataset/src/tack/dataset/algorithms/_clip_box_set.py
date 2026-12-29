# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``clip`` of an AMR hierarchy's box set (``box_set.BoxSetTopology``): the structured
clip's output (``_clip_structured``), its cells, points, ends and weights in its
order, with working memory sized by the output rather than by every cell
(``docs/design/plans/amr-filters-memory.md``, D3).

- **The boxes read in place.** Each group of same-shaped boxes is walked by its
  view, a cell by its box and its (i, j, k) (``cell_of``), as the contour reads them;
  nothing about a cell is stored before its pieces are written.
- **Counted by batches, then written.** Each box's cells go in batches of ``batch``
  from its first (256 on the CPU, ``_GPU_BATCH`` where there are workgroups, so a
  GPU has a thread a batch to run), the batches in the boxes' order, which is the
  cells' ids. One thread counts a batch's outputs of each kind, a scan of the
  batches' totals gives each its start, and a second walk writes each cell's
  pieces from there, recomputing its case. So the output's cells are in id order,
  as the structured clip's, and nothing is kept per cell but, for the slot marks
  below, an i32.
- **Points numbered by their slots** (an input point ``p`` then its crossings along
  +x, +y and +z), as the structured clip numbers them. Where the output is large
  against the input (a half-space's clip), each cell's slot marks are kept (an i32)
  and each point gathers them (``_slot_counts``), a byte and an i32 a point. Where it
  is small (a ball's isovolume), the slots the output names are sorted and made
  unique instead, ``_SORT_CHUNK`` entries at a time and then what the chunks leave,
  and each entry found among them by a binary search: the same numbers, in memory of
  the output's size and none a cell or a point.
- **A range's lower clip** (``above``): ``isovolume`` clips at its lower end and
  then below its upper one. A cell the lower clip keeps whole and the upper drops
  whole adds nothing to the range, so it is dropped from the lower clip here: by the
  upper clip's own test of its corners (``clip._cell_case``), which reads the values
  the lower clip would carry to them unchanged. The cells and points left are a
  subsequence of the lower clip's, in its order, so the upper clip of them gives
  what it gives of the whole lower clip, cell for cell and point for point."""

import importlib

import numpy as np

import tack
from tack.algorithms import argsort, gather, unique
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids
from tack.dataset.algorithms._clip_structured import (
    _counts_of,
    _decode,
    _emit_case,
    _slot_counts,
    _slot_points,
)
from tack.dataset.algorithms._common import _close, _crossing, _first_end
from tack.dataset.algorithms.clip import _case, _cell_case
from tack.dataset.carry import Interpolate
from tack.dataset.topology import UnstructuredTopology
from tack.runtime.dispatch import get_backend

__all__ = ["applies", "box_set_parts"]

#: False sends a box set through the structured clip of every cell's case and counts
#: stored (``_clip_structured.structured_parts``; a test compares the two).
_BOX_SETS = True
#: Cells a batch, on a device without workgroups (the CPU) and with them (a GPU,
#: whose threads a batch each need to be many more). None: the device's.
_BATCH = None
_CPU_BATCH = 256
_GPU_BATCH = 64
#: Whether points are numbered by every point's slot marks (True), by sorting the
#: slots the output names (False), or by which needs less memory (None).
_BY_POINTS = None
#: Entries sorted at a time, where points are numbered by sorting.
_SORT_CHUNK = 1 << 20


def _general():
    return importlib.import_module("tack.dataset.algorithms.clip")


def applies(data):
    """Whether ``data``'s structured clip goes this way: a box set's."""
    from tack.dataset.box_set import BoxSetTopology

    return _BOX_SETS and isinstance(data.topology, BoxSetTopology)


@tack.func
def _box_case(cells, c, e, values, value, invert, cases, remap, marks, hidden, above,
              ranged):
    """The cell's case and record (``clip._case``), and 0; with ``ranged``, a cell
    kept whole whose corners the clip below ``above`` drops whole is dropped too, and
    1."""
    case, at = _case(cells, c, e, values, value, invert, cases, remap, marks, hidden)
    full = (1 << cells.NUM_POINTS) - 1
    lifted = 0
    if ranged == 1 and case == full:
        upper, _ = _cell_case(cells, c, values, above, 1, remap)
        if upper == full:
            case = 0
            at = cases[0]
            lifted = 1
    return case, at, lifted


@tack.kernel
def _box_totals(cells, values, value, invert, data, cases, remap, marks, hidden, above,
                ranged, size, per_box, batch, box_batches, totals, dropped, count):
    # A batch a thread: box ``q // per_box`` of the group, its cells from
    # ``(q % per_box) * batch``. With ``ranged``, the cells dropped for being above
    # the range counted too (``dropped``), whose pieces the lower clip alone has.
    for q in range(count):
        b = q // per_box
        part = q - b * per_box
        box = cells.boxes[b]
        first = part * batch
        total = [0, 0, 0, 0, 0]
        above_range = 0
        c = cells.cell_of(b, first)
        for l in range(first, min(size, first + batch)):
            e = cells.cell_start[box] + l
            case, at, lifted = _box_case(cells, c, e, values, value, invert, cases, remap,
                                         marks, hidden, above, ranged)
            total = total + _counts_of(cells, case, at, invert, data)
            above_range += lifted
            c = cells.next_cell(c)
        totals[box_batches[box] + part] = total
        if above_range > 0:
            tack.atomic_add(dropped, 0, above_range)


@tack.kernel
def _box_emit(cells, values, value, invert, data, cases, remap, marks, hidden, above, ranged,
              size, per_box, batch, box_batches, batch_starts, nb, n_cells, whole_type, types,
              offsets, connectivity, sources, centroid_offsets, centroid_cells, members, ncent,
              cell_marks, keep_marks, count):
    # Each batch's cells in order from its start, their cases found again; with
    # ``keep_marks``, each cell's slot marks kept for its points to gather. A batch
    # that makes no cells (nor anything else, then) is not walked again.
    for q in range(count):
        b = q // per_box
        part = q - b * per_box
        box = cells.boxes[b]
        first = part * batch
        at = box_batches[box] + part
        at_start = batch_starts[at]
        end = n_cells
        if at + 1 < nb:
            end = batch_starts[at + 1][0]
        walk = 1 if end > at_start[0] else 0
        c = cells.cell_of(b, first)
        for l in range(first, min(size, first + batch) if walk == 1 or keep_marks == 1
                       else first):
            e = cells.cell_start[box] + l
            used = 0
            if walk == 1:
                case, record, _ = _box_case(cells, c, e, values, value, invert, cases, remap,
                                            marks, hidden, above, ranged)
                used = _emit_case(cells, c, e, at_start, case, record, invert, data,
                                  whole_type, types, offsets, connectivity, sources,
                                  centroid_offsets, centroid_cells, members, ncent)
                at_start = at_start + _counts_of(cells, case, record, invert, data)
                c = cells.next_cell(c)
            if keep_marks == 1:
                cell_marks[e] = used


# ── Points numbered by sorting the slots the output names ─────────────

@tack.kernel
def _entry_slots(entries, start, ncent, keys):
    # Each entry's slot, of ``entries[start:]``: an input point p's is 4p, a
    # crossing's its own (as ``_decode`` reads them); a centroid's placeholder -1,
    # sorted before them.
    for i in range(keys.shape[0]):
        e = entries[start + i]
        slot = e * 0 - 1
        if e >= 0:
            slot = 4 * e
        elif e < -ncent:
            slot = -e - ncent
        keys[i] = slot


@tack.kernel
def _decode_sorted(entries, slots, first, count, ncent):
    # Input points and crossings to their output numbers, their slots' places among
    # the slots used (``slots[first:first + count]``, sorted); the centroids'
    # placeholders stay.
    for i in range(entries.shape[0]):
        e = entries[i]
        if e >= 0 or e < -ncent:
            slot = 4 * e if e >= 0 else -e - ncent
            lo = first
            hi = first + count
            while lo < hi:
                mid = (lo + hi) // 2
                if slots[mid] < slot:
                    lo = mid + 1
                else:
                    hi = mid
            entries[i] = lo - first


@tack.device_class
class _PointBoxes:
    """A box set's points by id: box ``b``'s from ``starts[b]``, ``nx * ny`` a layer
    (``dims``), found by a table of each bucket of ``2**shift`` points' first box, then
    at most a step (as ``box_set._BoxSetPoints`` finds a point's)."""

    def __init__(self, starts, dims, first, shift):
        self.starts = starts
        self.dims = dims
        self.first = first
        self.shift = shift

    @tack.func
    def box_of(self, p):
        b = self.first[p >> self.shift]
        while self.starts[b + 1] <= p:
            b += 1
        return b


def _point_boxes(topology, device):
    """``topology``'s (a box set's) points by id: a few numbers a box, none a point."""
    from tack.dataset.box_set import _bucket_shift, _buckets

    cells = np.asarray(topology.box_cells, np.int64).reshape(-1, 3)
    live = np.arange(3) < topology.dimension
    dims = np.where(live, cells + 1, 1)
    starts = np.concatenate([[0], np.cumsum(np.prod(dims, axis=1))]).astype(np.int64)
    shift = _bucket_shift(starts)
    return _PointBoxes(*(tack.array(a, tack.i64, device=device) for a in (
        starts, dims[:, :2].reshape(-1), _buckets(starts, shift))), shift)


@tack.kernel
def _sorted_slot_points(slots, first, boxes, where, values, value, ends, weights):
    # Each used slot's point, as ``_slot_points`` makes it: an input point itself, or
    # a crossing interpolated from its end first by position.
    for r in range(ends.shape[0]):
        s = slots[first + r]
        a = s // 4
        axis = s % 4 - 1
        if axis < 0:
            ends[r] = [a, a]
            weights[r] = 0.0
        else:
            g = boxes.box_of(a)
            nx = boxes.dims[2 * g]
            ny = boxes.dims[2 * g + 1]
            local = a - boxes.starts[g]
            i = local % nx
            j = (local // nx) % ny
            k = local // (nx * ny)
            di = 1 if axis == 0 else 0
            dj = 1 if axis == 1 else 0
            dk = 1 if axis == 2 else 0
            b = a + di + nx * (dj + ny * dk)
            xa = where.at(g, i, j, k, a)
            xb = where.at(g, i + di, j + dj, k + dk, b)
            lo = a
            hi = b
            if not _first_end(xa, xb, a, b):
                lo = b
                hi = a
            ends[r] = [lo, hi]
            weights[r] = _crossing(value, values[lo], values[hi])


def _widens(odt, cells):
    """Whether a clip of ``cells`` cells (the whole lower clip) has wider ids than
    ``odt``, which the upper clip of it would keep."""
    return odt == tack.i32 and _general()._MOST * cells > ids.LIMIT


def _batches(topology, groups, batch):
    """Each box's first batch (an i64 array over the boxes) and the number of
    batches: each box's cells in batches of ``batch`` from its first."""
    counts = np.prod(np.asarray(topology.box_cells, np.int64).reshape(-1, 3), axis=1)
    per_box = -(-counts // batch)
    starts = np.concatenate([[0], np.cumsum(per_box)]).astype(np.int64)
    return tack.array(starts[:-1], tack.i64), int(starts[-1])


def _group_walk(group, batch):
    """A group's ``(size, per_box, count)``: its boxes' cells, the batches a box, and
    the batches of the whole group."""
    cx, cy, cz, boxes = group.args[:4]
    size = int(cx) * int(cy) * int(cz)
    per_box = -(-size // batch)
    return size, per_box, int(boxes.shape[0]) * per_box


def _totals(data, groups, values, value, invert, marks, hidden, above, batch, box_batches,
            nb, odt):
    """The batches' starts (vectors of the five kinds, ``odt``), the totals of each kind
    and the cells dropped for being above the range."""
    general = _general()
    ranged = int(above is not None)
    totals = tack.empty((nb,), tack.vec(general._KINDS, tack.i32))
    dropped = tack.zeros((1,), tack.i32)
    for group, (table, cases, _, remap, _, _) in groups:
        size, per_box, count = _group_walk(group, batch)
        _box_totals(group.view(), values, float(value), invert, table, cases, remap, marks,
                    hidden, float(above or 0.0), ranged, size, per_box, batch, box_batches,
                    totals, dropped, count)
    batch_starts = tack.empty((nb,), tack.vec(general._KINDS, odt))
    if nb <= general._SERIAL_KINDS:
        sums = tack.empty((1,), tack.vec(general._KINDS, odt))
        general._scan_kinds(totals, batch_starts, sums, nb)
        sums = [int(v) for v in sums.numpy().reshape(-1)]
    else:
        sums = []
        scanned = tack.empty((nb,), odt)
        for kind in range(general._KINDS):
            general._split_counts(totals, kind, scanned)
            sums.append(exclusive_scan(scanned, scanned, nb))
            general._set_kind(scanned, kind, batch_starts)
        del scanned
    return batch_starts, sums, int(dropped[0]) if ranged else 0


def box_set_parts(data, groups, values, value, invert, marks, hidden, idt, odt, precision,
                  steps, above=None):
    """``_clip_structured.structured_parts``' output of a box set, ``(topology, points,
    sources)``, read in place and counted by batches (the module's docstring). With
    ``above``, the lower clip of a range below it: the cells it keeps whole that the
    clip below ``above`` drops left out."""
    general = _general()
    topology = data.topology
    n = data.num_cells
    num_points = data.num_points
    batch = _BATCH or (_GPU_BATCH if get_backend().supports_workgroups else _CPU_BATCH)
    box_batches, nb = _batches(topology, groups, batch)
    batch_starts, totals, dropped = _totals(data, groups, values, value, invert, marks, hidden,
                                            above, batch, box_batches, nb, odt)
    if dropped and _widens(odt, totals[0] + dropped):
        # The whole lower clip would have ids too many for i32, so the upper clip of it
        # would give i64 ids; it is made whole, as the two clips make it.
        del batch_starts
        above = None
        batch_starts, totals, dropped = _totals(data, groups, values, value, invert, marks,
                                                hidden, None, batch, box_batches, nb, odt)
    n_cells, n_conn, _, n_centroids, n_members = totals
    ranged = int(above is not None)

    types = tack.empty((n_cells,), tack.u8)
    offsets = tack.zeros((n_cells + 1,), odt)
    connectivity = tack.empty((n_conn,), odt)
    sources = tack.empty((n_cells,), idt)
    centroid_offsets = tack.empty((n_centroids + 1,), odt)
    centroid_cells = tack.empty((n_centroids,), idt)
    members = tack.empty((n_members,), odt)
    by_points = _BY_POINTS
    if by_points is None:
        # Sorting by chunks costs at most about 16 bytes an entry; the slot marks an
        # i32 a cell, and a byte and an i32 a point.
        by_points = 16 * (n_conn + n_members) > 4 * n + 5 * num_points
    cell_marks = tack.empty((n if by_points else 1,), tack.i32)
    for group, (table, cases, _, remap, whole_type, _) in groups:
        size, per_box, count = _group_walk(group, batch)
        _box_emit(group.view(), values, float(value), invert, table, cases, remap, marks,
                  hidden, float(above or 0.0), ranged, size, per_box, batch, box_batches,
                  batch_starts, nb, n_cells, whole_type, types, offsets, connectivity, sources,
                  centroid_offsets, centroid_cells, members, n_centroids, cell_marks,
                  int(by_points), count)
    del batch_starts
    _close(offsets, n_cells, n_conn)
    _close(centroid_offsets, n_centroids, n_members)
    if by_points:
        held = [cell_marks]                 # handed over, to be dropped once gathered
        del cell_marks
        ends, weights, count = _numbered_by_points(data, values, value, idt, precision, steps,
                                                   held, connectivity, members, n_conn,
                                                   n_members, n_centroids)
    else:
        del cell_marks
        ends, weights, count = _numbered_by_sorting(data, values, value, odt, idt, precision,
                                                    steps, connectivity, members, n_conn,
                                                    n_members, n_centroids)
    if n_conn:
        general._centroid_entries(connectivity, count)
    out = UnstructuredTopology(types, offsets, connectivity, num_points=count + n_centroids)
    points = Interpolate(ends, weights, averages=(centroid_offsets, members),
                         average_cells=centroid_cells)
    return out, points, sources


def _numbered_by_points(data, values, value, idt, precision, steps, held, connectivity,
                        members, n_conn, n_members, n_centroids):
    """The structured clip's numbering: each point gathers its cells' slot marks (the
    one array in ``held``, dropped once read), its slots are counted and scanned, and
    every entry decoded. ``(ends, weights, count)`` of the slots' points."""
    from tack.dataset.algorithms.project import _GridPoints

    num_points = data.num_points
    grids = [_GridPoints(*grid) for grid in data.topology.point_grids()]
    flags = tack.empty((num_points,), tack.u8)
    slots = tack.empty((num_points + 1,), tack.i32)
    cell_marks = held.pop()
    for grid in grids:
        _slot_counts(grid, cell_marks, flags, slots)
    del cell_marks
    # Scanned in place where i32 holds four slots a point, whatever the type of the ids
    # they become.
    starts = slots if 4 * (num_points + 1) <= ids.LIMIT else tack.empty((num_points + 1,),
                                                                         tack.i64)
    count = exclusive_scan(slots, starts, num_points, close=True)
    del slots
    if n_conn:
        _decode(connectivity, flags, starts, n_centroids)
    if n_members:
        _decode(members, flags, starts, n_centroids)
    ends = tack.empty((count,), tack.vec(2, idt))
    weights = tack.empty((count,), precision)
    if count:
        for grid in grids:
            _slot_points(grid, steps, flags, starts, values, float(value), ends, weights)
    return ends, weights, count


def _distinct(keys):
    """``keys``' distinct values, sorted (``keys`` dropped once read: hand it over)."""
    order = argsort(keys)
    ordered = gather(keys, order)
    del keys, order
    return unique(ordered)[0]


def _used_slots(connectivity, members, n_conn, n_members, ncent, dtype):
    """The slots the entries name, sorted, each once. A chunk of ``_SORT_CHUNK``
    entries at a time is sorted and made unique, then what they leave: a cell's
    neighbours are mostly in its chunk, so the second sort is of a few slots a point,
    and the sort's memory (about 30 bytes a key) is a chunk's."""
    parts = []
    for entries, count in ((connectivity, n_conn), (members, n_members)):
        for start in range(0, count, _SORT_CHUNK):
            keys = tack.empty((min(_SORT_CHUNK, count - start),), dtype)
            _entry_slots(entries, start, ncent, keys)
            parts.append(_distinct(keys))
            del keys
    if not parts:
        return tack.empty((0,), dtype)
    return parts[0] if len(parts) == 1 else _distinct(tack.concat(parts))


def _numbered_by_sorting(data, values, value, odt, idt, precision, steps, connectivity,
                         members, n_conn, n_members, n_centroids):
    """The same numbering from the slots the entries name, sorted and made unique:
    memory of the output's size, none a point. ``(ends, weights, count)``."""
    # Slots in i32 where it holds four a point (half a sort's memory), else the ids'.
    dtype = tack.i32 if 4 * (data.num_points + 1) <= ids.LIMIT else odt
    slots = _used_slots(connectivity, members, n_conn, n_members, n_centroids, dtype)
    found = int(slots.shape[0])
    first = 1 if found and int(slots[0]) < 0 else 0      # the centroids' placeholder
    count = found - first
    if n_conn:
        _decode_sorted(connectivity, slots, first, count, n_centroids)
    if n_members:
        _decode_sorted(members, slots, first, count, n_centroids)
    ends = tack.empty((count,), tack.vec(2, idt))
    weights = tack.empty((count,), precision)
    if count:
        boxes = _point_boxes(data.topology, connectivity.device)
        _sorted_slot_points(slots, first, boxes, steps, values, float(value), ends, weights)
    return ends, weights, count
