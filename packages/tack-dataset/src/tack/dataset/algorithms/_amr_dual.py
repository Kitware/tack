# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The dual mesh of an AMR hierarchy of image boxes, for contours that do not crack
between levels (``docs/design/plans/amr-crack-free-isosurfaces.md``, #557, step 1:
one process). Wald's construction ("A Simple, General, and GPU Friendly Method for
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
cell a thread, over rows as wide as the widest box."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan

__all__ = ["dual_mesh"]

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)
#: ``Ghosts.REFINEDCELL``.
_REFINED = tack.constant(8, tack.i32)

#: How the dual cells are launched: by the device (None: a row of a box a thread on the
#: CPU, a cell a thread elsewhere), or always a cell a thread (True), for tests.
_CELL_LAUNCH = None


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
        mark = tack.i32(marks[c])
        if (mark & _NOT_LEAF) == 0:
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
                if (tack.i32(marks[c]) & _NOT_LEAF) == 0:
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
        # corners are q + {0, 1}^3, read here, none lower than q.
        ok = 1
        c = 0
        while c < 8 and ok == 1:
            w = g + ((c ^ (c >> 1)) & 1) + nx * (((c >> 1) & 1) + ny * (c >> 2))
            if (tack.i32(marks[w]) & _NOT_LEAF) != 0:
                ok = 0
            else:
                corners[c] = w
            c += 1
        if ok == 1 and crossing == 1:
            ok = _crossed(u, corners, levels, nlevels)
        if ok == 1:
            if write == 1:
                for m in range(8):
                    connectivity[starts[g] + m] = corners[m]
            kept = 1 + 0 * g
        return kept
    hint = 0 * g - 1
    for d in range(8):
        # The dual cell around corner (q + offset) of this cell: the cells
        # q + offset - 1 + c, c in {0, 1}^3.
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
        for i in range(nx):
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
    for t, i in tack.ndindex(nrows, width):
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


def _images(boxes):
    """Each box's image origin and spacing (``(n, 6)``), refusing other boxes."""
    from tack.arrays import UniformCoordinates

    rows = []
    for _, box in boxes:
        c = box.geometry.values
        if type(c) is not UniformCoordinates or c.ORIENTED:
            raise NotImplementedError("the dual mesh of a hierarchy takes image boxes "
                                      "along the axes")
        rows.append((c.ox, c.oy, c.oz, c.sx, c.sy, c.sz))
    return np.asarray(rows, np.float64).reshape(-1, 6)


def dual_mesh(amr, names, crossing=None):
    """``amr``'s dual mesh (the module's docstring) as a ``DataSet``: the cells' centres
    as points, the cell fields ``names`` (``(name, key)`` pairs, each box's
    ``fields[key]`` the point field ``name``) as point fields, the dual cells as
    hexahedra. With ``crossing=(name, levels)``, only the dual cells whose values of
    field ``name`` hold one of ``levels``: what a contour at those values needs. One
    process, image boxes along the axes in 3D, on one device."""
    from tack.dataset import shapes
    from tack.dataset._box_table import box_table
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1
    from tack.dataset.topology import UnstructuredTopology, uniform_cells

    if amr.world.size > 1:
        raise NotImplementedError("the dual mesh of a hierarchy over MPI ranks is not "
                                  "built yet (#557, step 2)")
    if amr.dimension != 3:
        raise NotImplementedError("the dual mesh of a hierarchy is 3D")
    boxes = list(amr)
    if not boxes:
        raise ValueError("the hierarchy has no boxes")
    first = boxes[0][1]
    device = first.device
    if any(box.device != device for _, box in boxes):
        raise NotImplementedError("the dual mesh of a hierarchy takes its boxes on one "
                                  "device")
    images = _images(boxes)
    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    extent = np.concatenate([amr._boxes[level][:, 1] - amr._boxes[level][:, 0]
                             for level in range(nlevels)])
    cells_of = np.prod(np.maximum(extent, 1), axis=1).astype(np.int64)
    slot_start = np.concatenate([[0], np.cumsum(cells_of)[:-1]]).astype(np.int64)
    total_cells = int(cells_of.sum())
    reach = 2 * int(np.abs(np.concatenate([amr._boxes[level].reshape(-1, 3)
                                           for level in range(nlevels)])).max() + 1) \
        * int(scale[0].max()) + 2
    # 32-bit indices where every index and snapped position fits.
    idt = tack.i32 if max(total_cells, reach) < 2**31 - 1 else tack.i64

    with device:
        table = box_table(amr, device)
        snap = _Snap(table, slot_start, scale, nlevels, idt)
        marks = arrays._joined([box.ghosts.cells for _, box in boxes])
        joined = {name: arrays._joined([arrays.materialize(box.fields[key].values)
                                        for _, box in boxes]) for name, key in names}
        units = {name: first.fields[key].unit for name, key in names}
        n = int(marks.shape[0])
        per = (extent[:, 1] * extent[:, 2]).astype(np.int64)
        row_box = tack.array(np.repeat(np.arange(len(extent)), per).astype(idt.numpy_dtype),
                             idt)
        row_local = tack.array((np.arange(int(per.sum()), dtype=np.int64)
                                - np.repeat(np.cumsum(per) - per, per))
                               .astype(idt.numpy_dtype), idt)
        nrows = int(per.sum())
        width = int(extent[:, 0].max())
        counts = tack.zeros((n,), tack.i64)
        one = tack.zeros((1,), tack.i64)
        if crossing is None:
            test = (0, tack.zeros((1,), first.dtype), tack.zeros((1,), first.dtype), 0)
        else:
            name, levels = crossing
            values = joined[name]
            levels = tack.array(np.asarray(levels, arrays.dtype_of(values).numpy_dtype)
                                .reshape(-1), arrays.dtype_of(values))
            test = (1, values, levels, int(levels.shape[0]))
        by_cell = device.type != "cpu" if _CELL_LAUNCH is None else bool(_CELL_LAUNCH)

        def duals(*args):
            if by_cell:
                _duals_by_cell(snap, marks, row_box, row_local, nrows, width, *args)
            else:
                _duals_by_row(snap, marks, row_box, row_local, nrows, *args)

        duals(0, one, counts, one, *test)
        starts = tack.empty((n,), tack.i64)
        total = exclusive_scan(counts, starts, n)
        connectivity = tack.empty((max(total, 1),), tack.i64)
        if total:
            duals(1, starts, counts, connectivity, *test)
        else:
            connectivity = tack.empty((0,), tack.i64)
        del counts, starts
        dtype = first.dtype
        origin = tack.array(np.ascontiguousarray(images[:, 0:3], dtype.numpy_dtype)
                            .reshape(-1), dtype)
        spacing = tack.array(np.ascontiguousarray(images[:, 3:6], dtype.numpy_dtype)
                             .reshape(-1), dtype)
        positions = tack.empty((n,), tack.vec(3, dtype))
        _centres(snap, origin, spacing, row_box, row_local, nrows, positions)
        types, offsets = uniform_cells(shapes.HEXAHEDRON, total // 8, tack.i64)
        topology = UnstructuredTopology(types, offsets, connectivity, num_points=n)
        data = DataSet(topology, positions, dtype=dtype, **first._frame())
        for name, _ in names:
            data.fields[name] = Field(H1(data), joined[name], units[name])
    return data
