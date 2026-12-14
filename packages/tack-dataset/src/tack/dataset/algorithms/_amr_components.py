# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``connected_components`` of an AMR hierarchy (``docs/design/plans/
amr-neighbour-filters.md``, #580, step 1: one rank).

Two visible cells are connected where they touch, at a face, an edge or a corner,
within a level or between levels, whatever the refinement ratio (D1): a box's cells
reach their siblings' through the box table (``_box_table``), and a level's cells reach
the coarser level's by index, not by shared points, which a fine cell against a coarse
face need not have at a ratio of 4. Refined and hidden cells take no part.

Each visible cell looks at its 26 neighbours on its own lattice (8 in 2D): in its
box, else in the box of its level holding the neighbour (``BoxTable.find``), else, the
spot no box of its level holds, in the cell of the finest coarser level whose box does,
found on the finest level's lattice (``scale``, a level's cell in the finest's). A fine
cell so finds every coarse cell it touches, and every coarse-fine contact is seen from
its fine side. Union-find runs as on one mesh (``connected_components._hook``'s
way): each contact hooks the larger root under the smaller with an atomic minimum,
then every cell jumps to its root, until nothing changes. A root is its region's
lowest cell in the hierarchy's global order, so regions are numbered by their lowest
cell (D3). A region's size counts finest-level cells (D2): a cell of level ``l``
weighs its volume in them, summed by sorting the cells by region, without atomics."""

import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan
from tack.algorithms.sort import reduce_by_key, sort_by_key
from tack.dataset import ids

__all__ = ["hierarchy_regions"]

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)


@tack.device_class
class _Cells:
    """A hierarchy's cells, the box set's numbering (each box's cells end to end, in
    the boxes' global order), for finding a cell's neighbours: the box ``table``, each
    box's first cell (``cell_start``, its count after the last) and each level's cell
    size on the finest lattice (``scale``, three a level)."""

    def __init__(self, table, cell_start, scale, d):
        self.table = table
        self.cell_start = cell_start
        self.scale = scale
        self.boxes = table.count
        self.d = int(d)

    @tack.func
    def box_of_cell(self, g):
        """The box holding cell ``g``: the last whose first cell is at most ``g``."""
        lo = 0 * g
        hi = 0 * g + self.boxes - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.cell_start[mid] <= g:
                lo = mid
            else:
                hi = mid - 1
        return lo

    @tack.func
    def at(self, b, q0, q1, q2):
        """Box ``b``'s cell ``q`` (an index of its level) as a cell of the hierarchy."""
        nx = self.table.hi[3 * b] - self.table.lo[3 * b]
        ny = self.table.hi[3 * b + 1] - self.table.lo[3 * b + 1]
        return self.cell_start[b] + (q0 - self.table.lo[3 * b]) + nx * (
            (q1 - self.table.lo[3 * b + 1]) + ny * (q2 - self.table.lo[3 * b + 2]))

    @tack.func
    def neighbour(self, level, b, n0, n1, n2):
        """The cell at index ``n`` of ``level``, from box ``b`` beside it: in ``b``,
        else in the box of ``level`` holding it, else in the finest coarser level
        with a box over that spot; -1 outside every box."""
        found = -1 + 0 * n0
        if self.table.holds(b, n0, n1, n2, 0) == 1:
            found = self.at(b, n0, n1, n2)
        else:
            j = self.table.find(level, n0, n1, n2, 0, -1, self.table.count)
            if j >= 0:
                found = self.at(j, n0, n1, n2)
            else:
                # Its lower corner on the finest lattice, then each coarser level's cell
                # there, the finest first: nesting puts no finer box over a spot its
                # coarser level leaves bare.
                p0 = n0 * self.scale[3 * level]
                p1 = n1 * self.scale[3 * level + 1]
                p2 = n2 * self.scale[3 * level + 2]
                k = level - 1
                while k >= 0 and found < 0:
                    c0 = p0 // self.scale[3 * k]
                    c1 = p1 // self.scale[3 * k + 1]
                    c2 = p2 // self.scale[3 * k + 2]
                    j = self.table.find(k, c0, c1, c2, 0, -1, self.table.count)
                    if j >= 0:
                        found = self.at(j, c0, c1, c2)
                    k -= 1
        return found


@tack.func
def _taken(marks, masked, values, lower, upper, g):
    """Whether cell ``g`` is in a region: a leaf, within ``[lower, upper]`` if
    ``masked``."""
    ok = (tack.i32(marks[g]) & _NOT_LEAF) == 0
    if ok and masked == 1:
        v = values[g]
        ok = v >= lower and v <= upper
    return ok


@tack.kernel
def _hook_hierarchy(cells, marks, masked, values, lower, upper, labels, changed):
    # Each taken cell joins each taken neighbour's tree: the larger root under the
    # smaller (an atomic minimum, so concurrent hooks agree).
    for g in range(labels.shape[0]):
        if _taken(marks, masked, values, lower, upper, g):
            b = cells.box_of_cell(g)
            level = cells.table.level[b]
            nx = cells.table.hi[3 * b] - cells.table.lo[3 * b]
            ny = cells.table.hi[3 * b + 1] - cells.table.lo[3 * b + 1]
            local = g - cells.cell_start[b]
            q0 = cells.table.lo[3 * b] + local % nx
            q1 = cells.table.lo[3 * b + 1] + (local // nx) % ny
            q2 = cells.table.lo[3 * b + 2] + local // (nx * ny)
            for o in range(27):
                o0 = o % 3 - 1
                o1 = (o // 3) % 3 - 1
                o2 = o // 9 - 1
                if (o0 != 0 or o1 != 0 or o2 != 0) and (cells.d == 3 or o2 == 0):
                    n = cells.neighbour(level, b, q0 + o0, q1 + o1, q2 + o2)
                    if n >= 0:
                        if _taken(marks, masked, values, lower, upper, n):
                            a = labels[g]
                            c = labels[n]
                            if a != c:
                                tack.atomic_min(labels, max(a, c), min(a, c))
                                if changed[0] == 0:
                                    tack.atomic_max(changed, 0, 1)


@tack.kernel
def _left_out(marks, masked, values, lower, upper, hidden):
    for g in range(hidden.shape[0]):
        hidden[g] = 0 if _taken(marks, masked, values, lower, upper, g) else 1


@tack.kernel
def _cell_regions(labels, hidden, index, region):
    for g in range(region.shape[0]):
        region[g] = index[labels[g]] if hidden[g] == 0 else -1


@tack.kernel
def _taken_flags(region, flags):
    for g in range(region.shape[0]):
        flags[g] = 1 if region[g] >= 0 else 0


@tack.kernel
def _taken_weights(cells, region, index, keys, weights):
    # The taken cells' regions and their weights, in order: a cell of level l weighs
    # its volume in finest-level cells, the product of its scale over the axes.
    for g in range(region.shape[0]):
        r = region[g]
        if r >= 0:
            b = cells.box_of_cell(g)
            level = cells.table.level[b]
            w = cells.scale[3 * level] * cells.scale[3 * level + 1]
            if cells.d == 3:
                w = w * cells.scale[3 * level + 2]
            keys[index[g]] = r
            weights[index[g]] = tack.i64(w)


@tack.kernel
def _point_regions(cells, point_start, cell_region, out):
    # A box's point takes the region of a taken cell of its box around it (they all
    # share it, so they are one region), else -1.
    for p in range(out.shape[0]):
        lo = 0 * p
        hi = 0 * p + cells.boxes - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if point_start[mid] <= p:
                lo = mid
            else:
                hi = mid - 1
        b = lo
        nx = cells.table.hi[3 * b] - cells.table.lo[3 * b]
        ny = cells.table.hi[3 * b + 1] - cells.table.lo[3 * b + 1]
        nz = cells.table.hi[3 * b + 2] - cells.table.lo[3 * b + 2]
        px = nx + 1
        py = ny + 1
        local = p - point_start[b]
        i = local % px
        j = (local // px) % py
        k = local // (px * py)
        r = -1 + 0 * cell_region[0]
        for c in range(8):
            ci = i - 1 + (c & 1)
            cj = j - 1 + ((c >> 1) & 1)
            ck = k - 1 + (c >> 2)
            if cells.d == 2:
                ck = 0 * k
            if (r < 0 and ci >= 0 and ci < nx and cj >= 0 and cj < ny and ck >= 0
                    and ck < nz):
                r = cell_region[cells.cell_start[b] + ci + nx * (cj + ny * ck)]
        out[p] = r


def hierarchy_regions(amr, data, min_size=None, within=None):
    """``(cell_region, point_region)`` of ``amr``'s cells and of its box set ``data``'s
    points (the module's docstring), regions numbered from 0 by their lowest cell, -1
    for a cell in none; with ``min_size``, regions under that many finest-level cells
    dropped and the rest numbered again in order; with ``within=(name, lower,
    upper)``, only the cells whose field ``name`` lies in ``[lower, upper]`` taken."""
    from tack.dataset._box_table import box_table
    from tack.dataset.box_set import BoxSetTopology
    from tack.runtime.dispatch import get_backend

    topology = data.topology
    if not isinstance(topology, BoxSetTopology):
        raise TypeError("hierarchy_regions takes a hierarchy's box set")
    d = amr.dimension
    ncells, npoints = data.num_cells, data.num_points
    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    dtype = ids.at_least(tack.i32, ncells + 1)
    if dtype not in get_backend().supported_atomic_dtypes:
        raise NotImplementedError(f"connected components of {ncells} cells need {dtype} "
                                  f"atomics, which the {get_backend().name} backend does "
                                  "not have")
    device = data.device
    with device:
        table = box_table(amr, device)
        starts = topology.cell_start.numpy().astype(np.int64)
        cell_start = tack.array(np.concatenate([starts, [ncells]]), tack.i64)
        cells = _Cells(table, cell_start, tack.array(scale.reshape(-1), tack.i64), d)
        marks = data.ghosts.cells
        if within is None:
            masked, values, lower, upper = 0, tack.zeros((1,), tack.f32), 0.0, 0.0
        else:
            name, lower, upper = within
            values, masked = data.fields[name].values, 1
            lower, upper = float(lower), float(upper)
        labels = tack.arange(max(ncells, 1), dtype=dtype)
        changed = tack.zeros((1,), tack.i32)
        from tack.dataset.algorithms.connected_components import (
            _big_enough,
            _jump,
            _renumbered,
            _roots,
        )

        while ncells:
            changed.fill(0)
            _hook_hierarchy(cells, marks, masked, values, lower, upper, labels, changed)
            _jump(labels)
            if not int(changed.numpy()[0]):
                break
        hidden = tack.empty((max(ncells, 1),), tack.u8)
        flags = tack.empty((max(ncells, 1),), dtype)
        index = tack.empty((max(ncells, 1),), dtype)
        cell_region = tack.empty((max(ncells, 1),), dtype)
        count = 0
        if ncells:
            _left_out(marks, masked, values, lower, upper, hidden)
            _roots(labels, hidden, flags)
            count = int(exclusive_scan(flags, index, ncells))
            _cell_regions(labels, hidden, index, cell_region)
        if min_size is not None and count:
            # Sizes without atomics: the taken cells' regions sorted, their weights
            # summed by region (an atomic a cell on a few large regions took 28 s on
            # CUDA, compare-and-swap under contention). Every region has a cell, so
            # the sums are the sizes, region by region.
            taken = tack.empty((ncells,), dtype)
            _taken_flags(cell_region, taken)
            at = tack.empty((ncells,), dtype)
            m = int(exclusive_scan(taken, at, ncells))
            del taken
            keys = tack.empty((m,), dtype)
            weights = tack.empty((m,), tack.i64)
            _taken_weights(cells, cell_region, at, keys, weights)
            del at
            keys, weights = sort_by_key(keys, weights)
            _, sizes = reduce_by_key(keys, weights)
            del keys, weights
            keep = tack.empty((count,), dtype)
            _big_enough(sizes, int(min_size), keep)
            renumber = tack.empty((count,), dtype)
            exclusive_scan(keep, renumber, count)
            _renumbered(cell_region, keep, renumber)
        point_region = tack.empty((max(npoints, 1),), dtype)
        if npoints:
            _point_regions(cells, topology.point_start, cell_region, point_region)
    if not ncells:
        cell_region = tack.empty((0,), dtype)
    if not npoints:
        point_region = tack.empty((0,), dtype)
    return cell_region, point_region
