# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``connected_components`` of an AMR hierarchy (``docs/design/plans/
amr-neighbour-filters.md``, #580: step 1, one rank, and step 2, over MPI ranks).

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
weighs its volume in them, summed by sorting the cells by region, without atomics.

Over MPI ranks (D4) the box table holds every rank's boxes, so a rank finds a
neighbour in another rank's box as in its own. Each rank labels its own cells, and
keeps each contact with another rank's cell: its region there, and that cell, by its
box's global id and its place in the box (``_contacts``). It sends each such cell to
the rank holding it, which answers it with its own region there, a pair of regions
that are one. The pairs, few, since only the boxes' faces between ranks make them,
are joined on every rank as pieces' are (``connected_components._joined_regions``):
a region takes its lowest cell's place in the hierarchy's order as its key and its
finest-level cells as its size, and the joined regions are numbered by key, as on
one rank. Every contact is seen from at least one side, the fine side across levels,
so one side's pairs are enough."""

import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan
from tack.algorithms.sort import reduce_by_key, sort_by_key, unique
from tack.dataset import ids

__all__ = ["hierarchy_regions"]

#: The largest value a key of two numbers may reach (``_joined``: a contact's region and
#: cell, a pair of regions); past it, rows are made unique instead (tests set it to 0).
_KEY_LIMIT = 2**62

#: ``Ghosts.REFINEDCELL | Ghosts.HIDDENCELL``: a cell that is not a leaf.
_NOT_LEAF = tack.constant(40, tack.i32)


@tack.device_class
class _Cells:
    """This rank's cells of a hierarchy, the box set's numbering (each of its boxes'
    cells end to end, in the boxes' global order), for finding a cell's neighbours:
    the box ``table`` (every rank's boxes), this rank's boxes' first cells
    (``cell_start``, their count after the last) and global ids (``box_ids``, at
    least one entry: a rank without boxes passes one it never reads), how many boxes
    it has (``boxes``), each global box's first cell here (``first_cell``, -1 for
    another rank's box) and each level's cell size on the finest lattice (``scale``,
    three a level)."""

    def __init__(self, table, cell_start, box_ids, boxes, first_cell, scale, d):
        self.table = table
        self.cell_start = cell_start
        self.box_ids = box_ids
        self.first_cell = first_cell
        self.scale = scale
        self.boxes = int(boxes)
        self.d = int(d)

    @tack.func
    def box_of_cell(self, g):
        """This rank's box holding cell ``g``: the last whose first cell is at most
        ``g``."""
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
    def offset(self, j, q0, q1, q2):
        """Global box ``j``'s cell ``q`` (an index of its level), its place in the box."""
        nx = self.table.hi[3 * j] - self.table.lo[3 * j]
        ny = self.table.hi[3 * j + 1] - self.table.lo[3 * j + 1]
        return (q0 - self.table.lo[3 * j]) + nx * (
            (q1 - self.table.lo[3 * j + 1]) + ny * (q2 - self.table.lo[3 * j + 2]))

    @tack.func
    def neighbour(self, level, j, n0, n1, n2):
        """The cell at index ``n`` of ``level``, from global box ``j`` beside it, as
        ``(box, place)``: in ``j``, else in the box of ``level`` holding it, else in
        the finest coarser level with a box over that spot; box -1 outside every box."""
        box = -1 + 0 * n0
        place = 0 * n0
        if self.table.holds(j, n0, n1, n2, 0) == 1:
            box = j + 0 * n0
            place = self.offset(j, n0, n1, n2)
        else:
            k = self.table.find(level, n0, n1, n2, 0, -1, self.table.count)
            if k >= 0:
                box = k
                place = self.offset(k, n0, n1, n2)
            else:
                # Its lower corner on the finest lattice, then each coarser level's cell
                # there, the finest first: nesting puts no finer box over a spot its
                # coarser level leaves bare.
                p0 = n0 * self.scale[3 * level]
                p1 = n1 * self.scale[3 * level + 1]
                p2 = n2 * self.scale[3 * level + 2]
                c = level - 1
                while c >= 0 and box < 0:
                    c0 = p0 // self.scale[3 * c]
                    c1 = p1 // self.scale[3 * c + 1]
                    c2 = p2 // self.scale[3 * c + 2]
                    k = self.table.find(c, c0, c1, c2, 0, -1, self.table.count)
                    if k >= 0:
                        box = k
                        place = self.offset(k, c0, c1, c2)
                    c -= 1
        return box, place

    @tack.func
    def index(self, g):
        """Cell ``g``'s box (here and global) and index ``q`` in its level."""
        b = self.box_of_cell(g)
        j = self.box_ids[b]
        nx = self.table.hi[3 * j] - self.table.lo[3 * j]
        ny = self.table.hi[3 * j + 1] - self.table.lo[3 * j + 1]
        local = g - self.cell_start[b]
        q0 = self.table.lo[3 * j] + local % nx
        q1 = self.table.lo[3 * j + 1] + (local // nx) % ny
        q2 = self.table.lo[3 * j + 2] + local // (nx * ny)
        return b, j, q0, q1, q2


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
    # Each taken cell joins each taken neighbour's tree on this rank: the larger root
    # under the smaller (an atomic minimum, so concurrent hooks agree).
    for g in range(labels.shape[0]):
        if _taken(marks, masked, values, lower, upper, g):
            b, j, q0, q1, q2 = cells.index(g)
            level = cells.table.level[j]
            for o in range(27):
                o0 = o % 3 - 1
                o1 = (o // 3) % 3 - 1
                o2 = o // 9 - 1
                if (o0 != 0 or o1 != 0 or o2 != 0) and (cells.d == 3 or o2 == 0):
                    k, place = cells.neighbour(level, j, q0 + o0, q1 + o1, q2 + o2)
                    if k >= 0 and cells.first_cell[k] >= 0:
                        n = cells.first_cell[k] + place
                        if _taken(marks, masked, values, lower, upper, n):
                            a = labels[g]
                            c = labels[n]
                            if a != c:
                                tack.atomic_min(labels, max(a, c), min(a, c))
                                if changed[0] == 0:
                                    tack.atomic_max(changed, 0, 1)


@tack.func
def _on_surface(cells, j, q0, q1, q2):
    """Whether cell ``q`` of global box ``j`` is on the box's surface: only such a cell
    has neighbours outside its box, in another rank's box among them."""
    out = (q0 == cells.table.lo[3 * j] or q0 == cells.table.hi[3 * j] - 1
           or q1 == cells.table.lo[3 * j + 1] or q1 == cells.table.hi[3 * j + 1] - 1)
    if cells.d == 3:
        out = out or q2 == cells.table.lo[3 * j + 2] or q2 == cells.table.hi[3 * j + 2] - 1
    return out


@tack.func
def _remote(cells, level, j, q0, q1, q2, o):
    """Neighbour ``o`` of cell ``q`` of global box ``j`` as ``(box, place)`` when
    another rank holds it, box -1 otherwise."""
    box = -1 + 0 * q0
    place = 0 * q0
    o0 = o % 3 - 1
    o1 = (o // 3) % 3 - 1
    o2 = o // 9 - 1
    if (o0 != 0 or o1 != 0 or o2 != 0) and (cells.d == 3 or o2 == 0):
        n0 = q0 + o0
        n1 = q1 + o1
        n2 = q2 + o2
        if cells.table.holds(j, n0, n1, n2, 0) == 0:
            k, at = cells.neighbour(level, j, n0, n1, n2)
            if k >= 0 and cells.first_cell[k] < 0:
                box = k
                place = at
    return box, place


@tack.kernel
def _remote_counts(cells, region, counts):
    # Each taken cell's contacts with other ranks' cells, from the boxes' surfaces.
    for g in range(region.shape[0]):
        m = 0 * g
        if region[g] >= 0:
            b, j, q0, q1, q2 = cells.index(g)
            if _on_surface(cells, j, q0, q1, q2):
                level = cells.table.level[j]
                for o in range(27):
                    k, place = _remote(cells, level, j, q0, q1, q2, o)
                    if k >= 0:
                        m += 1
        counts[g] = m


@tack.kernel
def _contacts(cells, region, counts, at, global_start, total, keys):
    # Each contact with another rank's cell, as one key: this cell's region times the
    # hierarchy's cells, plus that cell's place in the hierarchy's order.
    for g in range(region.shape[0]):
        if counts[g] > 0:
            e = at[g]
            b, j, q0, q1, q2 = cells.index(g)
            level = cells.table.level[j]
            for o in range(27):
                k, place = _remote(cells, level, j, q0, q1, q2, o)
                if k >= 0:
                    keys[e] = tack.i64(region[g]) * total + global_start[k] + place
                    e += 1


@tack.kernel
def _contact_regions(region, counts, at, out):
    # Each contact's region, in the contacts' order.
    for g in range(region.shape[0]):
        for e in range(at[g], at[g] + counts[g]):
            out[e] = region[g]


@tack.kernel
def _regions_at(region, cells, out):
    for e in range(out.shape[0]):
        out[e] = region[cells[e]]


@tack.kernel
def _root_keys(cells, labels, hidden, index, global_start, keys):
    # Each region's key: its root's (lowest cell's) place in the hierarchy's order.
    for g in range(labels.shape[0]):
        if hidden[g] == 0 and labels[g] == g:
            b = cells.box_of_cell(g)
            keys[index[g]] = global_start[cells.box_ids[b]] + (g - cells.cell_start[b])


@tack.kernel
def _mapped(region, mapping):
    for g in range(region.shape[0]):
        r = region[g]
        if r >= 0:
            region[g] = mapping[r]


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
            level = cells.table.level[cells.box_ids[b]]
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
        j = cells.box_ids[b]
        nx = cells.table.hi[3 * j] - cells.table.lo[3 * j]
        ny = cells.table.hi[3 * j + 1] - cells.table.lo[3 * j + 1]
        nz = cells.table.hi[3 * j + 2] - cells.table.lo[3 * j + 2]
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


def _boxes_here(amr, topology):
    """``(box_ids, first_cell, global_start, owner)``: this rank's boxes' global ids
    (the box set's boxes in order), each global box's first cell here (-1 for another
    rank's), each global box's first cell in the hierarchy's order (every rank's
    cells end to end, the count after the last), and each global box's rank."""
    d = amr.dimension
    every = [np.asarray(b, np.int64).reshape(-1, 2, 3) for b in amr._boxes]
    level_start = np.concatenate([[0], np.cumsum([len(b) for b in every])]).astype(np.int64)
    levels = np.asarray(topology.box_levels, np.int64)
    box_ids = np.zeros(len(levels), np.int64)
    for level in range(amr.num_levels):
        here = np.flatnonzero(levels == level)
        box_ids[here] = level_start[level] + amr._first[level] + np.arange(len(here))
    starts = topology.cell_start.numpy().astype(np.int64)
    first_cell = np.full(int(level_start[-1]), -1, np.int64)
    first_cell[box_ids] = starts[:len(box_ids)]
    flat = np.concatenate(every) if every else np.zeros((0, 2, 3), np.int64)
    sizes = np.prod(np.where(np.arange(3) < d, flat[:, 1] - flat[:, 0], 1), axis=1)
    global_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    # Each rank's boxes of a level follow the lower ranks' (``AMRDataSet._first``).
    counts = np.asarray(amr.world._allgather(
        np.bincount(levels, minlength=amr.num_levels).astype(np.int64)), np.int64)
    counts = counts.reshape(amr.world.size, amr.num_levels)
    owner = np.concatenate([np.repeat(np.arange(amr.world.size), counts[:, level])
                            for level in range(amr.num_levels)]).astype(np.int64)
    return box_ids, first_cell, global_start, owner


def hierarchy_regions(amr, data, min_size=None, within=None):
    """``(cell_region, point_region)`` of ``amr``'s cells and of its box set ``data``'s
    points (the module's docstring), regions numbered from 0 by their lowest cell, -1
    for a cell in none; with ``min_size``, regions under that many finest-level cells
    dropped and the rest numbered again in order; with ``within=(name, lower,
    upper)``, only the cells whose field ``name`` lies in ``[lower, upper]`` taken.
    Collective over the hierarchy's ranks."""
    from tack.dataset._box_table import box_table
    from tack.dataset.box_set import BoxSetTopology
    from tack.runtime.dispatch import get_backend

    topology = data.topology
    if not isinstance(topology, BoxSetTopology):
        raise TypeError("hierarchy_regions takes a hierarchy's box set")
    d = amr.dimension
    ncells, npoints = data.num_cells, data.num_points
    nlevels = amr.num_levels
    ranks = amr.world.size
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    box_ids, first_cell, global_start, owner = _boxes_here(amr, topology)
    # One type on every rank: the hierarchy's cells, not this rank's.
    dtype = ids.at_least(tack.i32, int(global_start[-1]) + 1)
    if dtype not in get_backend().supported_atomic_dtypes:
        raise NotImplementedError(f"connected components of {int(global_start[-1])} cells "
                                  f"need {dtype} atomics, which the {get_backend().name} "
                                  "backend does not have")
    device = data.device
    with device:
        table = box_table(amr, device)
        starts = topology.cell_start.numpy().astype(np.int64)
        cell_start = tack.array(np.concatenate([starts[:len(box_ids)], [ncells]]), tack.i64)
        cells = _Cells(table, cell_start,
                       tack.array(box_ids if len(box_ids) else np.zeros(1, np.int64), tack.i64),
                       len(box_ids),
                       tack.array(first_cell if len(first_cell) else np.zeros(1, np.int64),
                                  tack.i64),
                       tack.array(scale.reshape(-1), tack.i64), d)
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
        sizes = None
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
        if ranks == 1:
            if sizes is not None:
                keep = tack.empty((count,), dtype)
                _big_enough(sizes, int(min_size), keep)
                renumber = tack.empty((count,), dtype)
                exclusive_scan(keep, renumber, count)
                _renumbered(cell_region, keep, renumber)
        else:
            mapping = _joined(amr, cells, labels, hidden, index, cell_region, count, sizes,
                              min_size, global_start, first_cell, owner, device)
            if ncells:
                _mapped(cell_region, tack.array(mapping.astype(dtype.numpy_dtype)
                                                if len(mapping) else
                                                np.zeros(1, dtype.numpy_dtype), dtype))
        point_region = tack.empty((max(npoints, 1),), dtype)
        if npoints:
            _point_regions(cells, topology.point_start, cell_region, point_region)
    if not ncells:
        cell_region = tack.empty((0,), dtype, device=device)
    if not npoints:
        point_region = tack.empty((0,), dtype, device=device)
    return cell_region, point_region


def _joined(amr, cells, labels, hidden, index, cell_region, count, sizes, min_size,
            global_start, first_cell, owner, device):
    """Each of this rank's regions' number over every rank (-1 if dropped): the
    contacts with other ranks' cells sent to them, answered with their regions there,
    and the pairs joined (the module's docstring). Collective."""
    from tack import communication as tc
    from tack.dataset.algorithms.connected_components import _joined_regions

    ncells = cell_region.shape[0] if count else 0
    blocks = tc.Blocks([device], amr.world)
    g = blocks.local[0]
    rank_starts = np.concatenate([[0], np.cumsum(blocks.all_gather({g: count}))]).astype(
        np.int64)
    total = int(global_start[-1])
    pairs = np.zeros((0, 2), np.int64)              # (region here, cell there)
    if ncells:
        counts = tack.empty((ncells,), tack.i64)
        _remote_counts(cells, cell_region, counts)
        at = tack.empty((ncells,), tack.i64)
        m = int(exclusive_scan(counts, at, ncells))
        if m:
            # The contacts once each, sorted and made unique on the device: many cells
            # of a region touch one cell of another rank's box.
            keys = tack.empty((m,), tack.i64)
            starts = tack.array(global_start, tack.i64)
            if count * total < _KEY_LIMIT:
                _contacts(cells, cell_region, counts, at, starts, total, keys)
                keys = unique(sort_by_key(keys)[0])[0].numpy()
                pairs = np.stack([keys // total, keys % total], axis=1)
            else:                                   # a key would overflow: by rows
                regions = tack.empty((m,), tack.i64)
                _contacts(cells, tack.zeros_like(cell_region), counts, at, starts, total,
                          keys)
                _contact_regions(cell_region, counts, at, regions)
                pairs = np.unique(np.stack([regions.numpy(), keys.numpy()], axis=1), axis=0)
    # Each cell of another rank's box, to that rank, with this rank's region there.
    outgoing = {g: {}}
    box = np.searchsorted(global_start, pairs[:, 1], side="right") - 1
    to = owner[box] if len(pairs) else np.zeros(0, np.int64)
    for r in np.unique(to).tolist():
        rows = to == r
        outgoing[g][int(r)] = {
            "node": tack.array(rank_starts[g] + pairs[rows, 0], tack.i64, device=device),
            "box": tack.array(box[rows], tack.i64, device=device),
            "place": tack.array(pairs[rows, 1] - global_start[box[rows]], tack.i64,
                                device=device)}
    incoming = blocks.exchange(outgoing)
    edges = []
    for message in incoming[g].values():
        node = message["node"].numpy()
        here = first_cell[message["box"].numpy()] + message["place"].numpy()
        with device:
            theirs = tack.empty((len(here),), cell_region.dtype)
            if len(here):
                _regions_at(cell_region, tack.array(here, tack.i64), theirs)
        theirs = theirs.numpy().astype(np.int64)
        keep = theirs >= 0
        edges.append(np.stack([rank_starts[g] + theirs[keep], node[keep]], axis=1))
    edges = np.concatenate(edges) if edges else np.zeros((0, 2), np.int64)
    # Each pair of regions once (every rank joins every pair, one at a time): by one key
    # where it fits, which sorts far faster than rows.
    regions = int(rank_starts[-1])
    if len(edges) and regions * regions < _KEY_LIMIT:
        key = np.unique(edges[:, 0] * regions + edges[:, 1])
        edges = np.stack([key // regions, key % regions], axis=1)
    elif len(edges):
        edges = np.unique(edges, axis=0)
    keys = np.zeros(count, np.int64)
    if count:
        with device:
            k = tack.empty((count,), tack.i64)
            _root_keys(cells, labels, hidden, index, tack.array(global_start, tack.i64), k)
        keys = k.numpy()
    size = {g: sizes.numpy().astype(np.int64)} if sizes is not None else (
        {g: np.zeros(count, np.int64)} if min_size is not None else None)
    number = _joined_regions(blocks, {g: count}, {g: edges}, {g: keys}, size,
                             int(min_size) if min_size is not None else None)
    return number[g]
