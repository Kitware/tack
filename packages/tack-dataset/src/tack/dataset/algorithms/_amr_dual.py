# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The dual mesh of an AMR hierarchy of image boxes, for contours that do not crack
between levels (``docs/design/plans/amr-crack-free-isosurfaces.md``, #557: step 1 in
one process, step 2 over MPI ranks). Wald's construction ("A Simple, General, and GPU Friendly Method for
Computing Dual Mesh and Iso-Surfaces of AMR Data", 2020, D1):

- The points are every cell's centre, carrying its values exactly: point ``g`` is
  the hierarchy's cell ``g`` (its boxes' cells end to end, in the hierarchy's
  order, as the box set numbers them).
- Every leaf (a cell neither refined nor hidden) makes the 8 dual cells around its
  corners, each a hexahedron of the cells around that corner on the leaf's level,
  each corner snapped to the centre of the finest leaf holding it. Snapping is
  exact, in integers: a position is counted in halves of the finest level's cells,
  a cell of level ``l`` along an axis ``2 * s_l`` of them wide.
- Wald's three rules keep each shape once: none if a corner snaps to no leaf (the
  domain's outside, a hole or a hidden cell); none if one snaps to a finer level
  (that level makes it); none if one snaps to a leaf of the same level lower than
  the one making it, by the cells' index on their level's lattice (that leaf makes
  it).

The result is an ``UnstructuredTopology`` of hexahedra, collapsed where corners
repeat, which ``contour`` takes as it is. Boxes are found through the hierarchy's
box table (``_box_table``, D5), copied into 32-bit indices where every index fits:
64-bit integer arithmetic is emulated on Apple's GPUs.

How the dual cells are made (D3): one kernel counts each leaf's dual cells (only
those a contour's values cross, with ``crossing``), a scan places them, and the
same kernel writes them. A corner in the leaf's own box is read there; only corners
outside it are snapped, from the leaf's own level, the last box found tried first,
then the coarser levels (finer boxes nest in their level's boxes, so none can hold
a corner its own level does not). A cell a cell or more inside its box makes only
its eighth dual cell, from 8 loads. The CPU takes a row of a box a thread; a GPU a
cell a thread, over rows as wide as the widest box.

Over ranks (D6), each rank makes the dual cells of its own leaves, snapping through
its own boxes and a halo: the boxes other ranks own that meet one of its boxes grown
by a cell of that box's level, whole, received in one ``tack.communication``
exchange. Every rank works out from the hierarchy's box lists alone what it sends
and receives (``_needs``: the pairs by ``_box_pairs``), so there is no round of
requests. Rule 3 makes a dual cell's lowest leaf of its finest level make it, so
across the ranks each dual cell comes out once. A rank's points are its own cells'
centres, then its halo's; the halo's emit nothing. A rank with no boxes takes part
in every exchange and makes an empty mesh."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan
from tack.algorithms.sort import gather

__all__ = ["dual_mesh"]

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)
#: ``Ghosts.REFINEDCELL``.
_REFINED = tack.constant(8, tack.i32)

#: How the dual cells are launched: by the device (None: a row of a box a thread on the
#: CPU, a cell a thread elsewhere), or always a cell a thread (True), for tests.
_CELL_LAUNCH = None


@tack.func
def _as_i32(x):
    return tack.i32(x)


@tack.func
def _as_i64(x):
    return tack.i64(x)


@tack.device_class
class _Snap:
    """The hierarchy's box table (``_box_table.BoxTable``) in ``idt``, each box's
    first cell in the joined arrays (``slot_start``), and each level's cell size in
    halves of the finest level's (``scale``, three a level), for snapping a position
    to the finest leaf holding it."""

    def __init__(self, table, slot_start, scale, nlevels, idt):
        def ints(array):
            return array if idt == tack.i64 else array.astype(idt)

        self.lo, self.hi = ints(table.lo), ints(table.hi)
        self.origin, self.size, self.dims = ints(table.origin), ints(table.size), \
            ints(table.dims)
        self.bin_start, self.offsets, self.ids = ints(table.bin_start), ints(table.offsets), \
            ints(table.ids)
        self.box_level = table.level.astype(tack.i32)
        self.slot_start = tack.array(np.asarray(slot_start).astype(idt.numpy_dtype), idt)
        self.scale = tack.array(np.asarray(scale).reshape(-1).astype(idt.numpy_dtype), idt)
        self.nlevels = int(nlevels)
        # A loop's index in idt: loop indices are 64-bit on GPUs, and arithmetic with
        # one is 64-bit too, which Apple's GPUs emulate (a call an add on Metal): the
        # dual cells took 2 s there with them, 0.4 s on CUDA.
        self.index = _as_i32 if idt == tack.i32 else _as_i64

    @tack.func
    def box_of(self, level, q0, q1, q2):
        """The box of ``level`` holding its cell ``q``, or -1 (``BoxTable.find``)."""
        found = 0 * q0 - 1
        a = 3 * level
        b0 = (q0 - self.origin[a]) // self.size[a]
        b1 = (q1 - self.origin[a + 1]) // self.size[a + 1]
        b2 = (q2 - self.origin[a + 2]) // self.size[a + 2]
        if (b0 >= 0 and b1 >= 0 and b2 >= 0 and b0 < self.dims[a]
                and b1 < self.dims[a + 1] and b2 < self.dims[a + 2]):
            b = self.bin_start[level] + b0 + self.dims[a] * (b1 + self.dims[a + 1] * b2)
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                j = self.ids[m]
                if (q0 >= self.lo[3 * j] and q0 < self.hi[3 * j]
                        and q1 >= self.lo[3 * j + 1] and q1 < self.hi[3 * j + 1]
                        and q2 >= self.lo[3 * j + 2] and q2 < self.hi[3 * j + 2]):
                    found = j
                m += 1
        return found

    @tack.func
    def held(self, b):
        """Whether this rank holds box ``b``'s cells (its own, or its halo's)."""
        return self.slot_start[b] >= 0

    @tack.func
    def cell(self, b, q0, q1, q2):
        """Box ``b``'s cell ``q`` (an index of its level) as a cell of the hierarchy."""
        nx = self.hi[3 * b] - self.lo[3 * b]
        ny = self.hi[3 * b + 1] - self.lo[3 * b + 1]
        return self.slot_start[b] + (q0 - self.lo[3 * b]) + nx * (
            (q1 - self.lo[3 * b + 1]) + ny * (q2 - self.lo[3 * b + 2]))


@tack.func
def _snap_from(snap, marks, level, c0, c1, c2, hint):
    """The leaf holding a corner of a dual of ``level``, its cell ``c`` on that level:
    its own level first, then the coarser ones. A box of ``level`` holding the corner
    decides (a leaf there is the finest, or the cell would be refined; a cell refined
    or hidden is no leaf of this dual's); none holding it, no finer box can (they
    nest in their level's boxes), so only coarser levels are searched. ``hint`` is a
    box of ``level`` to try before the bins (a level's boxes do not overlap, so one
    holding the cell is the one). Gives ``(g, at, box)``: the leaf's cell, or -1; its
    level, where ``at`` > ``level`` stands for "a finer level's"; the box of
    ``level`` found, or ``hint``."""
    g = 0 * c0 - 1
    at = tack.i32(-1)
    b = hint
    if not (b >= 0 and c0 >= snap.lo[3 * b] and c0 < snap.hi[3 * b]
            and c1 >= snap.lo[3 * b + 1] and c1 < snap.hi[3 * b + 1]
            and c2 >= snap.lo[3 * b + 2] and c2 < snap.hi[3 * b + 2]):
        b = snap.box_of(level, c0, c1, c2)
    found = hint
    if b >= 0:
        found = b
        c = snap.cell(b, c0, c1, c2)
        # A box this rank does not hold is no leaf of its duals: the halo holds every
        # box a corner of its own leaves' duals can snap to.
        mark = tack.i32(marks[c]) if snap.held(b) else _NOT_LEAF
        if not snap.held(b):
            g = 0 * c0 - 1
        elif (mark & _NOT_LEAF) == 0:
            g = c
            at = level
        elif (mark & _REFINED) != 0:
            g = c
            at = level + 1                   # refined: a finer level's shape
    else:
        x0 = (2 * c0 + 1) * snap.scale[3 * level]
        x1 = (2 * c1 + 1) * snap.scale[3 * level + 1]
        x2 = (2 * c2 + 1) * snap.scale[3 * level + 2]
        coarser = level - 1
        while coarser >= 0 and g < 0 and at < 0:
            q0 = x0 // (2 * snap.scale[3 * coarser])
            q1 = x1 // (2 * snap.scale[3 * coarser + 1])
            q2 = x2 // (2 * snap.scale[3 * coarser + 2])
            k = snap.box_of(coarser, q0, q1, q2)
            if k >= 0:
                c = snap.cell(k, q0, q1, q2)
                if snap.held(k) and (tack.i32(marks[c]) & _NOT_LEAF) == 0:
                    g = c
                at = coarser                 # found its level: a leaf there or none
            coarser -= 1
        if g < 0:
            at = tack.i32(-1)
    return g, at, found


@tack.func
def _crossed(u, corners, levels, nlevels):
    """Whether any of ``levels`` lies between the least and greatest of the corners'
    values (both ends included)."""
    low = u[corners[0]]
    high = low
    for m in range(1, 8):
        low = min(low, u[corners[m]])
        high = max(high, u[corners[m]])
    hit = 0
    for v in range(nlevels):
        if low <= levels[v] and levels[v] <= high:
            hit = 1
    return hit


@tack.func
def _leaf_duals(snap, marks, g, b, level, q0, q1, q2, write, starts, connectivity,
                crossing, u, levels, nlevels, corners):
    """How many of leaf ``g``'s (cell ``q`` of box ``b``) 8 dual cells Wald's rules
    keep, written with ``write`` at ``starts[g]`` (8 corners each, VTK's hexahedron
    order). A corner in the leaf's own box is read there: a leaf of this level, or a
    refined cell (snapping would find a finer level: not this dual's) or a hidden one
    (no leaf); only corners outside the box are snapped. Corner 0 is a dual's lowest,
    so inside a box 7 of the 8 duals stop at it (a lower leaf makes them). With
    ``crossing``, only duals whose corners' values ``u`` hold one of ``levels``."""
    lo0 = snap.lo[3 * b]
    lo1 = snap.lo[3 * b + 1]
    lo2 = snap.lo[3 * b + 2]
    nx = snap.hi[3 * b] - lo0
    ny = snap.hi[3 * b + 1] - lo1
    nz = snap.hi[3 * b + 2] - lo2
    kept = 0 * g
    if (q0 > lo0 and q0 < lo0 + nx - 1 and q1 > lo1 and q1 < lo1 + ny - 1
            and q2 > lo2 and q2 < lo2 + nz - 1):
        # A cell a cell or more inside its box: every corner of its 8 duals is in the
        # box. Seven have corner 0, their lowest, below this leaf: a lower leaf (rule
        # 3) or no leaf (rules 1, 2), so they are another's or none. The eighth's
        # corners are q + {0, 1}^3, read here, none lower than q. Whether the values
        # cross is asked first: most cells' do not, and their marks go unread.
        for c in range(8):
            corners[c] = g + ((c ^ (c >> 1)) & 1) + nx * (((c >> 1) & 1) + ny * (c >> 2))
        ok = 1
        if crossing == 1:
            ok = _crossed(u, corners, levels, nlevels)
        c = 0
        while c < 8 and ok == 1:
            if (tack.i32(marks[corners[c]]) & _NOT_LEAF) != 0:
                ok = 0
            c += 1
        if ok == 1:
            if write == 1:
                for m in range(8):
                    connectivity[starts[g] + m] = corners[m]
            kept = 1 + 0 * g
        return kept
    hint = 0 * g - 1
    for d0 in range(8):
        # The dual cell around corner (q + offset) of this cell: the cells
        # q + offset - 1 + c, c in {0, 1}^3.
        d = snap.index(d0)
        p0 = q0 + (d & 1)
        p1 = q1 + ((d >> 1) & 1)
        p2 = q2 + (d >> 2)
        ok = 1
        c = 0
        while c < 8 and ok == 1:
            c0 = p0 - 1 + ((c ^ (c >> 1)) & 1)
            c1 = p1 - 1 + ((c >> 1) & 1)
            c2 = p2 - 1 + (c >> 2)
            v = 0 * g - 1
            at = tack.i32(-1)
            if (c0 >= lo0 and c0 < lo0 + nx and c1 >= lo1 and c1 < lo1 + ny
                    and c2 >= lo2 and c2 < lo2 + nz):
                w = snap.slot_start[b] + (c0 - lo0) + nx * ((c1 - lo1) + ny * (c2 - lo2))
                if (tack.i32(marks[w]) & _NOT_LEAF) == 0:
                    v = w
                    at = level
            else:
                v, at, hint = _snap_from(snap, marks, level, c0, c1, c2, hint)
            if v < 0 or at > level:
                ok = 0                       # outside, a hole, or a finer level's
            elif at == level and (c2 < q2 or (c2 == q2 and (
                    c1 < q1 or (c1 == q1 and c0 < q0)))):
                ok = 0                       # a lower leaf of this level makes it
            else:
                corners[c] = v
            c += 1
        if ok == 1 and crossing == 1:
            ok = _crossed(u, corners, levels, nlevels)
        if ok == 1:
            if write == 1:
                for c in range(8):
                    connectivity[starts[g] + 8 * kept + c] = corners[c]
            kept += 1
    return kept


@tack.kernel
def _duals_by_row(snap, marks, row_box, row_local, nrows, write, starts, counts,
                  connectivity, crossing, u, levels, nlevels):
    # A thread a row of a box (``row_box`` its box, ``row_local`` the row in it), its
    # cells along x in turn, each leaf's dual cells by _leaf_duals.
    for t in range(nrows):
        b = row_box[t]
        level = snap.box_level[b]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
        row = row_local[t]
        q1 = snap.lo[3 * b + 1] + row % ny
        q2 = snap.lo[3 * b + 2] + row // ny
        first = snap.slot_start[b] + nx * row
        corners = tack.local_array_like(snap.slot_start, 8)
        for i0 in range(nx):
            i = snap.index(i0)
            g = first + i
            kept = 0 * g
            # The writing pass skips the cells the counting pass found nothing for:
            # most of them, when only crossed duals are kept.
            if (tack.i32(marks[g]) & _NOT_LEAF) == 0 and (write == 0 or counts[g] > 0):
                kept = _leaf_duals(snap, marks, g, b, level, snap.lo[3 * b] + i, q1, q2,
                                   write, starts, connectivity, crossing, u, levels, nlevels,
                                   corners)
            if write == 0:
                counts[g] = 8 * kept


@tack.kernel
def _duals_by_cell(snap, marks, row_box, row_local, nrows, width, write, starts, counts,
                   connectivity, crossing, u, levels, nlevels):
    # A thread a cell, launched over (row, cell in the row), the rows as wide as the
    # widest box, so neighbouring threads take neighbouring cells; threads past their
    # row's end do nothing.
    for t0, i0 in tack.ndindex(nrows, width):
        t = snap.index(t0)
        i = snap.index(i0)
        b = row_box[t]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        corners = tack.local_array_like(snap.slot_start, 8)
        if i < nx:
            level = snap.box_level[b]
            ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
            row = row_local[t]
            g = snap.slot_start[b] + nx * row + i
            kept = 0 * g
            if (tack.i32(marks[g]) & _NOT_LEAF) == 0 and (write == 0 or counts[g] > 0):
                kept = _leaf_duals(snap, marks, g, b, level, snap.lo[3 * b] + i,
                                   snap.lo[3 * b + 1] + row % ny,
                                   snap.lo[3 * b + 2] + row // ny, write, starts,
                                   connectivity, crossing, u, levels, nlevels, corners)
            if write == 0:
                counts[g] = 8 * kept


@tack.kernel
def _centres(snap, origin, spacing, row_box, row_local, nrows, out):
    # Each cell's centre, from its box's image, a thread a row of a box.
    for t in range(nrows):
        b = row_box[t]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
        row = row_local[t]
        j = row % ny
        k = row // ny
        first = snap.slot_start[b] + nx * row
        y = origin[3 * b + 1] + (j + 0.5) * spacing[3 * b + 1]
        z = origin[3 * b + 2] + (k + 0.5) * spacing[3 * b + 2]
        for i in range(nx):
            out[first + i] = [origin[3 * b] + (i + 0.5) * spacing[3 * b], y, z]


#: The most a 32-bit index, position or start may reach; past it they are 64-bit
#: (tests lower it to run those paths on small hierarchies).
_I32_MOST = 2**31 - 1

#: Rows a thread sums in ``_row_totals``.
_TOTAL_ROWS = 256


@tack.kernel
def _row_totals(snap, counts, row_box, row_local, nrows, block, partial):
    # The counts of each block of ``block`` rows, summed in 64 bits: the total is
    # known before the scan, on the device, from a few thousand partial sums.
    for t in range(partial.shape[0]):
        s = tack.i64(0)
        stop = min((t + 1) * block, nrows)
        for r in range(t * block, stop):
            b = row_box[r]
            nx = snap.hi[3 * b] - snap.lo[3 * b]
            first = snap.slot_start[b] + nx * row_local[r]
            for i in range(nx):
                s += tack.i64(counts[first + i])
        partial[t] = s


@tack.kernel
def _mark_used(connectivity, used):
    # 1 for every point a dual cell uses (the same value from every cell using it).
    for k in range(connectivity.shape[0]):
        tack.atomic_max(used, connectivity[k], 1)


@tack.kernel
def _kept_points(used, new_id, kept):
    # The used points in order: kept[new_id[g]] = g.
    for g in range(used.shape[0]):
        if used[g] != 0:
            kept[new_id[g]] = g


@tack.kernel
def _renumber(connectivity, new_id):
    for k in range(connectivity.shape[0]):
        connectivity[k] = new_id[connectivity[k]]


@tack.kernel
def _centres_at(snap, origin, spacing, firsts, boxes, nslots, kept, out):
    # The centre of each kept cell g: its box found by bisecting the boxes' first
    # cells (``firsts``, increasing, of boxes ``boxes`` in slot order), then its
    # place in the box.
    for p in range(kept.shape[0]):
        g = kept[p]
        lo = 0 * g
        hi = 0 * g + nslots - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if firsts[mid] <= g:
                lo = mid
            else:
                hi = mid - 1
        b = boxes[lo]
        nx = snap.hi[3 * b] - snap.lo[3 * b]
        ny = snap.hi[3 * b + 1] - snap.lo[3 * b + 1]
        local = g - firsts[lo]
        i = local % nx
        j = (local // nx) % ny
        k = local // (nx * ny)
        out[p] = [origin[3 * b] + (i + 0.5) * spacing[3 * b],
                  origin[3 * b + 1] + (j + 0.5) * spacing[3 * b + 1],
                  origin[3 * b + 2] + (k + 0.5) * spacing[3 * b + 2]]


def _agreed(amr, compute):
    """``compute(boxes)`` (this rank's ``(level, box)`` pairs) on each rank that has
    boxes, as every rank gets it (collective): the first such rank's answer. Any
    exception on any rank is raised on every rank (``partitioned.agree``: the rank
    that raised its own, the others one of its kind and message), so no rank leaves
    the others waiting in an exchange; in situ, a hang is worse than an error.
    ``ValueError`` where no rank has boxes."""
    from tack.dataset.partitioned import agree

    boxes = list(amr)
    answers = agree(amr.world, lambda: ("ok", compute(boxes)) if boxes else None)
    answer = next((a for a in answers if a is not None), None)
    if answer is None:
        raise ValueError("the hierarchy has no boxes")
    return answer[1]


def _described(names, rows):
    """What every rank needs of the boxes (``_agreed``'s ``compute``): their element
    type, frame (origin, unit, time) and device type, and each field ``(name, key)``'s
    element type and unit; refusing boxes other than images along the axes of one
    element type, origin and unit (``rows``, this rank's ``_image_rows``), or on more
    than one device (``_box_device``: a box's marks', 1 us; ``DataSet.device``
    searches every part, 27 us a box, 0.4 s on AMR-Wind)."""
    def compute(boxes):
        from tack.dataset.amr import _box_device

        first = boxes[0][1]
        if len({_box_device(box) for _, box in boxes}) > 1:
            raise NotImplementedError("the dual mesh of a hierarchy takes its boxes on one "
                                      "device")
        if rows is None:
            raise NotImplementedError("the dual mesh of a hierarchy takes image boxes "
                                      "along the axes, of one element type, origin and "
                                      "unit")
        return {"dtype": first.dtype, "frame": first._frame(),
                "fields": {name: (arrays.dtype_of(first.fields[key].values),
                                  first.fields[key].unit) for name, key in names}}

    return compute


def _rows(ids, extent, idt):
    """Each row of cells along x of boxes ``ids`` (global): its box and its row in
    the box, as ``idt`` arrays, and their number."""
    ids = np.asarray(ids, np.int64)
    per = (extent[ids, 1] * extent[ids, 2]).astype(np.int64)
    box = np.repeat(ids, per)
    local = np.arange(int(per.sum()), dtype=np.int64) - np.repeat(np.cumsum(per) - per, per)
    return (tack.array(box.astype(idt.numpy_dtype), idt),
            tack.array(local.astype(idt.numpy_dtype), idt), int(per.sum()))


def _needs(amr, owner, scale, device):
    """``{rank: global ids}``: the boxes each rank needs from the others, those another
    rank owns that meet one of its boxes grown by one cell of that box's level (on the
    finest level's lattice): every leaf a corner of the rank's own leaves' duals can
    snap to. Found by bins on ``device`` (``_box_pairs``); testing box against box on
    the host took 2.9 to 5.5 s on AMR-Wind's 15,598 boxes, this 30 ms."""
    from tack.dataset._box_pairs import pairs

    level_of = np.concatenate([np.full(len(amr._boxes[level]), level, np.int64)
                               for level in range(amr.num_levels)])
    every = np.concatenate([np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3)
                            for level in range(amr.num_levels)])
    s = scale[level_of]
    lo, hi = every[:, 0] * s, every[:, 1] * s
    with device:
        found = pairs(np.stack([lo - s, hi + s], axis=1), np.stack([lo, hi], axis=1),
                      amr.dimension, closed=False, distinct=True)
        first = found.first.numpy() if found.count else np.zeros(0, np.int64)
        second = found.second.numpy() if found.count else np.zeros(0, np.int64)
    across = owner[first] != owner[second]
    first, second = first[across], second[across]
    return {rank: np.unique(second[owner[first] == rank]) for rank in range(amr.world.size)}


def _halo(amr, owner, scale, boxes, names, device):
    """The halo this rank needs (``_needs``), received whole through
    ``tack.communication`` (one block a rank, one exchange): ``(ids, marks,
    {name: values})``, the boxes' global ids by source rank, and their cells' marks
    and values one box after another in that order. This rank's boxes go to the
    ranks that need them."""
    from tack import communication as tc

    world = amr.world
    needs = _needs(amr, owner, scale, device)
    mine = {int(g): box for g, (_, box) in zip(np.flatnonzero(owner == world.rank), boxes)}
    outgoing = {}
    for rank in range(world.size):
        send = [int(g) for g in needs[rank] if owner[g] == world.rank]
        if rank == world.rank or not send:
            continue
        with device:
            message = {"ids": tack.array(np.asarray(send, np.int64), tack.i64),
                       "marks": tack.concat([mine[g].ghosts.cells for g in send])}
            for name, key in names:
                message["field " + name] = tack.concat(
                    [arrays.materialize(mine[g].fields[key].values) for g in send])
        outgoing[rank] = message
    received = tc.Blocks([device], world).exchange({world.rank: outgoing})[world.rank]
    ids, marks, values = [], [], {name: [] for name, _ in names}
    for source in sorted(received):
        message = received[source]
        ids.append(message["ids"].numpy())
        marks.append(message["marks"])
        for name, _ in names:
            values[name].append(message["field " + name])
    return (np.concatenate(ids) if ids else np.zeros(0, np.int64), marks, values)


def dual_mesh(amr, names, crossing=None):
    """``amr``'s dual mesh (the module's docstring) as a ``DataSet``: the cells' centres
    as points, the cell fields ``names`` (``(name, key)`` pairs, each box's
    ``fields[key]`` the point field ``name``) as point fields, the dual cells as
    hexahedra. With ``crossing=(name, levels)``, only the dual cells whose values of
    field ``name`` hold one of ``levels``: what a contour at those values needs.
    Image boxes along the axes in 3D, on one device a rank. Over ranks (collective),
    this rank's own leaves' dual cells, its points its own cells' centres and then
    its halo's."""
    from tack.dataset import shapes
    from tack.dataset._box_table import box_table
    from tack.dataset.algorithms._amr_advection import _owners
    from tack.dataset.algorithms._amr_probe import _image_rows
    from tack.dataset.amr import _box_device
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1
    from tack.dataset.topology import UnstructuredTopology, uniform_cells
    from tack.runtime.dispatch import as_device, get_backend

    if amr.dimension != 3:
        raise NotImplementedError("the dual mesh of a hierarchy is 3D")
    world = amr.world
    boxes = list(amr)
    rows = _image_rows([box for _, box in boxes]) if boxes else np.zeros((0, 9))
    known = _agreed(amr, _described(names, rows))
    dtype = known["dtype"]
    if world.size > 1:
        frames = [f for f in world._allgather(
            (str(dtype), boxes[0][1].origin, boxes[0][1].unit) if boxes else None) if f]
        if any(f != frames[0] for f in frames):
            raise NotImplementedError("the dual mesh of a hierarchy takes boxes of one "
                                      "element type, origin and unit on every rank")
    device = _box_device(boxes[0][1]) if boxes else as_device(get_backend())
    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    # Every rank's boxes in the hierarchy's order (each level's, rank by rank): their
    # images, gathered, and ranks.
    level_of = np.asarray([level for level, _ in boxes], np.int64)
    parts = [[rows[level_of == level] for level in range(nlevels)]]
    if world.size > 1:
        parts = world._allgather(parts[0])
    images = np.concatenate([part[level] for level in range(nlevels) for part in parts]) \
        .reshape(-1, 9)
    owner, mine = _owners(amr)
    extent = np.concatenate([amr._boxes[level][:, 1] - amr._boxes[level][:, 0]
                             for level in range(nlevels)])
    cells_of = np.prod(np.maximum(extent, 1), axis=1).astype(np.int64)
    if world.size > 1:
        halo_ids, halo_marks, halo_values = _halo(amr, owner, scale, boxes, names, device)
    else:
        halo_ids, halo_marks, halo_values = np.zeros(0, np.int64), [], {}
    # Slots: this rank's boxes, then its halo's, each box's cells one after another.
    slots = np.concatenate([mine, halo_ids]).astype(np.int64)
    slot_start = np.full(len(owner), -1, np.int64)
    slot_start[slots] = np.concatenate([[0], np.cumsum(cells_of[slots])[:-1]])
    n = int(cells_of[slots].sum())
    reach = 2 * int(np.abs(np.concatenate([amr._boxes[level].reshape(-1, 3)
                                           for level in range(nlevels)])).max() + 1) \
        * int(scale[0].max()) + 2
    # 32-bit indices where every index and snapped position fits.
    idt = tack.i32 if max(n, reach) < _I32_MOST else tack.i64

    def joined(own, halo, element):
        own = [arrays._joined(own)] if own else []
        if not own and not halo:
            return tack.empty((0,), element)
        return own[0] if not halo else tack.concat([*own, *halo])

    with device:
        table = box_table(amr, device)
        snap = _Snap(table, slot_start, scale, nlevels, idt)
        marks = joined([box.ghosts.cells for _, box in boxes], halo_marks, tack.u8)
        values = {name: joined([arrays.materialize(box.fields[key].values)
                                for _, box in boxes], halo_values.get(name, []),
                               known["fields"][name][0]) for name, key in names}
        row_box, row_local, nrows = _rows(mine, extent, idt)
        width = int(extent[mine, 0].max()) if len(mine) else 1
        # At most 64 corners a cell: counts in 32 bits, their sums in 64.
        counts = tack.zeros((n,), tack.i32)        # the halo's cells make nothing
        one = tack.zeros((1,), tack.i64)
        if crossing is None:
            test = (0, tack.zeros((1,), dtype), tack.zeros((1,), dtype), 0)
        else:
            name, levels = crossing
            element = known["fields"][name][0]
            u = values[name]
            if element.numpy_dtype.kind in "iu":
                # An integer field (a mask, labels) crosses as values of the geometry's
                # type, as contour cuts it: read through a cast, not copied.
                element = dtype
                u = arrays.Cast(u, dtype)
            levels = tack.array(np.asarray(levels, element.numpy_dtype).reshape(-1), element)
            test = (1, u, levels, int(levels.shape[0]))
        by_cell = device.type != "cpu" if _CELL_LAUNCH is None else bool(_CELL_LAUNCH)

        def duals(*args):
            if not nrows:
                return
            if by_cell:
                _duals_by_cell(snap, marks, row_box, row_local, nrows, width, *args)
            else:
                _duals_by_row(snap, marks, row_box, row_local, nrows, *args)

        duals(0, one, counts, one, *test)
        # The starts and corners in 32 bits where they fit (the corners are cell
        # ids, as idt holds them): on AMR-Wind 1.1 GB less, with 105M corners.
        total = 0
        if nrows:
            partial = tack.empty(((nrows + _TOTAL_ROWS - 1) // _TOTAL_ROWS,), tack.i64)
            _row_totals(snap, counts, row_box, row_local, nrows, _TOTAL_ROWS, partial)
            total = int(partial.numpy().sum())
        wide = idt if total < _I32_MOST else tack.i64
        starts = tack.empty((n,), wide)
        if n:
            exclusive_scan(counts, starts, n)
        connectivity = tack.empty((max(total, 1),), idt)
        if total:
            duals(1, starts, counts, connectivity, *test)
        else:
            connectivity = tack.empty((0,), idt)
        del starts
        origin = tack.array(np.ascontiguousarray(images[:, 0:3], dtype.numpy_dtype)
                            .reshape(-1), dtype)
        spacing = tack.array(np.ascontiguousarray(images[:, 3:6], dtype.numpy_dtype)
                             .reshape(-1), dtype)
        if crossing is None:
            # Every cell's centre, this rank's and its halo's: point g is cell g.
            del counts
            positions = tack.empty((n,), tack.vec(3, dtype))
            all_box, all_local, all_rows = _rows(slots, extent, idt)
            if all_rows:
                _centres(snap, origin, spacing, all_box, all_local, all_rows, positions)
            m, kept = n, None
        else:
            # Only the points the dual cells use (D3; 13.6M of AMR-Wind's 183M cells):
            # marked, numbered by a scan, the corners renumbered, and their centres
            # and values found for them alone.
            used = counts                            # no longer needed: reused
            used.fill(0)
            if total:
                _mark_used(connectivity, used)
            new_id = tack.empty((n,), idt)
            m = exclusive_scan(used, new_id, n) if n else 0
            kept = tack.empty((max(m, 1),), idt)
            if m:
                _kept_points(used, new_id, kept)
                _renumber(connectivity, new_id)
            del used, counts, new_id
            positions = tack.empty((m,), tack.vec(3, dtype))
            firsts = tack.array(slot_start[slots].astype(idt.numpy_dtype), idt)
            boxes_of = tack.array(slots.astype(idt.numpy_dtype), idt)
            if m:
                _centres_at(snap, origin, spacing, firsts, boxes_of, len(slots), kept,
                            positions)
        types, offsets = uniform_cells(shapes.HEXAHEDRON, total // 8, tack.i64)
        topology = UnstructuredTopology(types, offsets, connectivity, num_points=m)
        data = DataSet(topology, positions, dtype=dtype, **known["frame"])
        for name, _ in names:
            field = values[name] if kept is None else gather(values[name], kept, m)
            data.fields[name] = Field(H1(data), field, known["fields"][name][1])
    return data
