# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Advection through an AMR hierarchy of image boxes in one process: ``streamlines``
and ``advect`` of an ``AMRDataSet`` run the advection kernel (``_advect``) on a mesh of
every level's cells at once, so a particle crosses from box to box and level to level
inside one launch, with no handoff between boxes. (Box by box, as pieces, a particle
stops at every box face and goes on in the next round: AMR-Wind's 1000 streamlines of
200 steps over its 15,598 boxes took 63.6 s that way and 0.36 s this way, on 8 CPU
threads.)

The mesh (``_HierarchyMesh``) answers what ``_advect`` and the fields read by cell id
ask of a mesh (``by_id._MeshSearch``'s): ``find_from(p, hint)``, the cell holding
``p`` -- the finest leaf, by the levels' lattices, as ``probe`` finds it
(``_amr_probe._HierarchySearch.locate``), its id the hierarchy's (its boxes' cells end
to end, the layout of the joined fields) -- trying the particle's last cell first,
where it holds ``p`` well inside (``shapes.WELL_INSIDE``): a leaf no finer box covers,
so no other leaf can hold ``p`` then; ``ncells``; and ``cells.point_id`` for point
data. The velocity is the joined field's, read as for one dataset (``_CellValues``,
``_PointValues``): at each point the finest leaf's, as VTK's
``vtkAMRInterpolatedVelocityField`` takes the finest box's."""

import numpy as np

import tack
from tack import arrays
from tack.dataset import shapes
from tack.dataset.algorithms._amr_probe import _HierarchySearch, _search
from tack.dataset.by_id import _as_vectors, _CellValues, _NoPolyhedra, _PointValues

__all__ = ["across_ranks", "hierarchy_mesh"]

#: log2 of the cells in a bucket of the cell-to-box table: 512, fewer than a box of
#: 8^3 cells has, so a bucket of such boxes spans at most two.
_BUCKET = tack.constant(9)


@tack.func
def _slot_of_cell(cell_slot, slot_start, e):
    """The slot (a box whose values are here, in the order they are joined) holding
    cell ``e`` of the joined values: its bucket's first slot, then as many steps as
    slots start in the bucket after it."""
    q = cell_slot[e >> _BUCKET]
    while slot_start[q + 1] <= e:
        q += 1
    return q


@tack.device_class
class _HierarchyCells(_NoPolyhedra):
    """The hierarchy's cells by id, for point data (``by_id._PointValues``): each cell's
    corners as the points of the part of its box here (its window: ``box_lo`` and
    ``box_hi`` are the windows' corners), in VTK's order."""

    def __init__(self, box_lo, box_hi, slot_start, slot_box, point_start, cell_slot,
                 dimension):
        self.box_lo = box_lo
        self.box_hi = box_hi
        self.slot_start = slot_start
        self.slot_box = slot_box
        self.point_start = point_start
        self.cell_slot = cell_slot
        self.dimension = dimension

    @tack.func
    def num_points(self, e):
        return 8 if self.dimension == 3 else 4

    @tack.func
    def point_id(self, e, j):
        q = _slot_of_cell(self.cell_slot, self.slot_start, e)
        b = self.slot_box[q]
        nx = self.box_hi[3 * b] - self.box_lo[3 * b]
        ny = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
        local = e - self.slot_start[q]
        i = local % nx
        rest = local // nx
        k = rest // ny
        return self.point_start[b] + (i + ((j ^ (j >> 1)) & 1)) + (
            (rest - k * ny + ((j >> 1) & 1)) + (k + (j >> 2)) * (ny + 1)) * (nx + 1)


@tack.device_class
class _HierarchyMesh(_HierarchySearch):
    """The hierarchy as one mesh for advection (the module's docstring)."""

    def __init__(self, tables, dimension, dtype, device, ncells):
        super().__init__(tables, dimension, dtype, device)
        # The boxes whose values are here (every box in one process; across ranks a
        # rank's own and its halo's), in the order their values are joined: slots.
        starts = np.asarray(tables["cell_start"], np.int64)
        slot_box = np.flatnonzero(starts >= 0)
        slot_box = slot_box[np.argsort(starts[slot_box], kind="stable")]
        total = np.concatenate([starts[slot_box], [ncells]])
        buckets = (ncells >> int(_BUCKET)) + 1
        first = np.searchsorted(total, np.arange(buckets, dtype=np.int64) << int(_BUCKET),
                                side="right") - 1
        with device:
            # Each slot's first cell and, past the last, the total: where a cell's slot
            # ends; and each slot's box.
            self.slot_start = tack.array(total, tack.i64)
            self.slot_box = tack.array(slot_box.astype(np.int64), tack.i64)
            self.cell_slot = tack.array(first.astype(np.int64), tack.i64)
        self.ncells = int(ncells)
        self.cells = _HierarchyCells(self.win_lo, self.win_hi, self.slot_start,
                                     self.slot_box, self.point_start, self.cell_slot,
                                     int(dimension))

    @tack.func
    def find(self, p):
        """``(e, kind, pc, tet)``: the finest leaf holding ``p`` (``ncells`` for none)."""
        b, local, pc, held = self.locate(p)
        e = self.ncells + 0 * b
        kind = 0
        if b >= 0:
            ci, cj, ck = self._corner(b, local, 0)
            at = self.held_at(b, ci + self.box_lo[3 * b], cj + self.box_lo[3 * b + 1],
                              ck + self.box_lo[3 * b + 2])
            if at >= 0:                         # a cell whose values are here
                e = at
                kind = self.kind
        return e, kind, pc, -1

    @tack.func
    def find_from(self, p, hint):
        """``find``, trying cell ``hint`` first: taken where it holds ``p`` well inside
        (``shapes.WELL_INSIDE``), as ``_MeshSearch.find_from`` takes it -- a leaf, which
        no finer box covers, so no other leaf holds ``p`` -- its coordinates computed as
        ``locate`` computes them."""
        e = self.ncells + 0 * hint
        kind = 0
        pc = p - p
        if hint >= 0 and hint < self.ncells:
            pts = tack.local_array_like(self.lo, 24)
            q = _slot_of_cell(self.cell_slot, self.slot_start, hint)
            b = self.slot_box[q]
            # The cell's place in its box's window, then in the box.
            w = hint - self.slot_start[q]
            wx = self.win_hi[3 * b] - self.win_lo[3 * b]
            wy = self.win_hi[3 * b + 1] - self.win_lo[3 * b + 1]
            wr = w // wx
            wk = wr // wy
            cx = self.box_hi[3 * b] - self.box_lo[3 * b]
            cy = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
            local = (w - wr * wx + self.win_lo[3 * b] - self.box_lo[3 * b]) + cx * (
                (wr - wk * wy + self.win_lo[3 * b + 1] - self.box_lo[3 * b + 1])
                + cy * (wk + self.win_lo[3 * b + 2] - self.box_lo[3 * b + 2]))
            ox = self.box_origin[3 * b]
            oy = self.box_origin[3 * b + 1]
            oz = self.box_origin[3 * b + 2]
            sx = self.box_spacing[3 * b]
            sy = self.box_spacing[3 * b + 1]
            sz = self.box_spacing[3 * b + 2]
            for n in range(8 if self.DIMENSION == 3 else 4):
                ci, cj, ck = self._corner(b, local, n)
                pts[3 * n] = ox + ci * sx
                pts[3 * n + 1] = oy + cj * sy
                pts[3 * n + 2] = oz + ck * sz
            converged = 0
            inside = 0
            if self.DIMENSION == 3:
                pc, converged = self.hexa.world_to_parametric(pts, p)
                inside = self.hexa.is_inside(pc, -shapes.WELL_INSIDE)
            else:
                pc, converged = self.quad.world_to_parametric(pts, p)
                inside = self.quad.is_inside(pc, -shapes.WELL_INSIDE)
            if converged == 1 and inside == 1:
                e = hint
                kind = self.kind
        if e == self.ncells:
            e, kind, pc, tet = self.find(p)
        return e, kind, pc, -1


def hierarchy_mesh(amr, field, locator=None):
    """``(box, mesh, velocity)`` for advecting through ``amr`` by ``field`` (a name):
    one of its boxes, for the frame, element type and units; the hierarchy's mesh
    (``_HierarchyMesh``); the velocity by the hierarchy's cell ids, 3-vectors on
    points or cells. Image boxes, one device, one process. ``locator`` must be None:
    the hierarchy's search is its levels' lattices."""
    from tack.dataset.spaces import H1, Constant, Values

    if locator is not None:
        raise ValueError("an AMR hierarchy is searched by its levels' lattices: give it "
                         "no locator")
    if not isinstance(field, str):
        raise TypeError(f"advection through an AMR hierarchy takes the velocity by name, "
                        f"not a {type(field).__name__}")

    if amr.world.size > 1 or amr.layers:
        raise NotImplementedError(
            "advection through an AMR hierarchy is for one process and boxes without "
            "ghost layers: across ranks, or after ghost_cells, advect its boxes as pieces "
            "(amr._as_pieces())")
    boxes = [box for _, box in amr]
    first = boxes[0]
    # The mesh depends on the boxes alone, which a hierarchy never changes: made once
    # and kept on it, the search probe uses (57 ms a call on AMR-Wind's 15,598
    # boxes, of a call of about 100).
    search = _search(amr, boxes)
    if search is None:
        raise NotImplementedError(
            "advection through an AMR hierarchy takes image boxes on one device: advect "
            "other boxes as pieces (amr._as_pieces())")
    space = first.fields[field].space
    on_points = (isinstance(space, H1) and space.order == 1) or (
        isinstance(space, Values) and space.on == "points")
    on_cells = isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells")
    if not (on_points or on_cells):
        raise NotImplementedError(
            f"advection through an AMR hierarchy takes a velocity on points (linear) or "
            f"cells; {field!r} is in {type(space).__name__}")
    with first.device:
        mesh = search.with_marks(arrays._joined([b.ghosts.cells for b in boxes]))
        values = arrays._joined([arrays.materialize(b.fields[field].values) for b in boxes])
        if arrays.width_of(values) != 3:
            raise TypeError("advection needs a field of 3-vectors")
        values = _as_vectors(values, first.dtype)
        velocity = _PointValues(values) if on_points else _CellValues(values)
    return first, mesh, velocity


# -- across ranks ---------------------------------------------------------------------

#: The least a rank's halo reaches beyond its leaves, in cells of each leaf's level.
_HALO = 1


def _widths(spacings, reach, dimension=3):
    """Per level the cells (at least ``_HALO``) that ``reach``, a distance either way,
    spans along the level's finest live axis: the halo a step of that reach needs at
    that level. A 2D hierarchy's third spacing is no axis's."""
    live = np.asarray(spacings, np.float64)[:, :dimension]
    finest = np.where(live > 0, live, np.inf).min(axis=1)
    cells = np.ceil(abs(float(reach)) / finest - 1e-9)
    return np.maximum(np.nan_to_num(cells, nan=_HALO, posinf=_HALO), _HALO).astype(np.int64)


@tack.kernel
def _chunk_speeds(values, n, chunk, out):
    # The greatest |v|^2 of each chunk of ``chunk`` of the ``n`` 3-vectors.
    for c in range(out.shape[0]):
        top = values[c * chunk].dot(values[c * chunk]) * 0
        stop = min(c * chunk + chunk, n)
        for i in range(c * chunk, stop):
            v = values[i]
            top = max(top, v.dot(v))
        out[c] = top


def _fastest(values):
    """The greatest speed among ``values`` (3-vectors), on the host; 0 for none."""
    n = arrays.size_of(values)
    if not n:
        return 0.0
    chunk = 4096
    out = tack.empty((-(-n // chunk),), arrays.dtype_of(values))
    _chunk_speeds(values, n, chunk, out)
    return float(np.sqrt(np.max(out.numpy().astype(np.float64))))


@tack.kernel
def _owners_of(mesh, points, owner, ranks, held):
    # Each point's finest leaf by the search over every rank's boxes, and its rank.
    for i in range(points.shape[0]):
        b, e, pc, h = mesh.locate(points[i])
        r = tack.i32(-1)
        if b >= 0:
            r = owner[b]
        ranks[i] = r
        held[i] = h


@tack.kernel
def _gather_ranges(src, starts, offsets, out):
    # Range r (a row of a box's part) copied from ``src`` at ``starts[r]`` to ``out`` at
    # ``offsets[r]``: a thread a row, so nothing is searched.
    for r in range(starts.shape[0]):
        at = starts[r]
        for i in range(offsets[r], offsets[r + 1]):
            out[i] = src[at + i - offsets[r]]


def _ranges(src, starts, counts, element):
    """``src``'s ranges ``[starts[r], starts[r] + counts[r])`` end to end, gathered in
    one launch, into a new array of ``element``."""
    total = int(counts.sum())
    out = tack.empty((total,), element)
    if total:
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        _gather_ranges(src, tack.array(starts.astype(np.int64), tack.i64),
                       tack.array(offsets, tack.i64), out)
    return out


@tack.kernel
def _as_halo(marks):
    # A halo cell is another rank's: a whole step ending there hands the particle off.
    for i in range(marks.shape[0]):
        marks[i] = tack.u8(tack.i32(marks[i]) | 1)


def _owners(amr):
    """Each box's rank, in the hierarchy's global order (each level's, rank by rank),
    and this rank's boxes' global ids."""
    counts = amr.world._allgather([len(list(level)) for level in amr.levels])
    owner, mine, start = [], [], 0
    for level in range(amr.num_levels):
        for rank, part in enumerate(counts):
            owner.extend([rank] * part[level])
            if rank == amr.world.rank:
                mine.extend(range(start, start + part[level]))
            start += part[level]
    return np.asarray(owner, np.int64), np.asarray(mine, np.int64)


def _sizes(amr):
    """Each box's cells and points (global order), as ``_amr_probe._tables`` counts
    them."""
    d = amr.dimension
    lo = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])[:, 0]
    hi = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])[:, 1]
    live = np.arange(3) < d
    return (np.prod(np.maximum(hi - lo, 1), axis=1),
            np.prod(np.where(live, hi - lo + 1, 1), axis=1))


@tack.kernel
def _near_leaves(search, first, second, level_of, scale, widths, nlevels, dimension, needed):
    # Pair p is needed where a leaf of box ``first[p]`` (a cell of it no box of the next
    # level covers, by the levels' bins) lies within ``widths[level]`` cells of its
    # level of box ``second[p]``: the cells of ``first``'s level that ``second``
    # covers, grown by that and clipped to ``first``, searched until one is a leaf.
    for p in range(first.shape[0]):
        a = first[p]
        b = second[p]
        la = level_of[a]
        lb = level_of[b]
        width = widths[la]
        lo0 = tack.i64(0)
        hi0 = tack.i64(0)
        lo1 = tack.i64(0)
        hi1 = tack.i64(0)
        lo2 = tack.i64(0)
        hi2 = tack.i64(0)
        for d in range(3):
            sa = scale[3 * la + d]
            sb = scale[3 * lb + d]
            alo = search.box_lo[3 * a + d]
            ahi = search.box_hi[3 * a + d]
            flo = alo
            fhi = max(ahi, alo + 1)
            if d < dimension:
                flo = max((search.box_lo[3 * b + d] * sb) // sa - width, alo)
                fhi = min(-((-(search.box_hi[3 * b + d] * sb)) // sa) + width, ahi)
            if d == 0:
                lo0 = flo
                hi0 = fhi
            elif d == 1:
                lo1 = flo
                hi1 = fhi
            else:
                lo2 = flo
                hi2 = fhi
        found = 0
        finer = la + 1 < nlevels
        r0 = tack.i64(1)
        r1 = tack.i64(1)
        r2 = tack.i64(1)
        if finer:
            r0 = scale[3 * la] // scale[3 * la + 3]
            r1 = scale[3 * la + 1] // scale[3 * la + 4]
            r2 = scale[3 * la + 2] // scale[3 * la + 5]
        if dimension == 2:
            r2 = tack.i64(1)
        # The footprint holds a leaf where the next level's boxes, coarsened, cover less
        # than all of it: their covered volume summed over the boxes the level's bins
        # give, each counted in the bin of its meeting's low corner. Exact where those
        # boxes lie on whole cells of this level (as AMReX's do); else walk the cells.
        scan = 1
        if hi0 <= lo0 or hi1 <= lo1 or hi2 <= lo2:
            scan = 0
        elif not finer:
            found = 1                       # the finest level's cells are all leaves
            scan = 0
        else:
            lf = la + 1
            a3 = 3 * lf
            f0 = lo0 * r0
            g0 = hi0 * r0
            f1 = lo1 * r1
            g1 = hi1 * r1
            f2 = lo2 * r2
            g2 = hi2 * r2
            s0 = search.bin_size[a3]
            s1 = search.bin_size[a3 + 1]
            s2 = search.bin_size[a3 + 2]
            o0 = search.lvl_lo[a3]
            o1 = search.lvl_lo[a3 + 1]
            o2 = search.lvl_lo[a3 + 2]
            bx0 = max((f0 - o0) // s0, 0)
            bx1 = min((g0 - 1 - o0) // s0, search.bin_dims[a3] - 1)
            by0 = max((f1 - o1) // s1, 0)
            by1 = min((g1 - 1 - o1) // s1, search.bin_dims[a3 + 1] - 1)
            bz0 = max((f2 - o2) // s2, 0)
            bz1 = min((g2 - 1 - o2) // s2, search.bin_dims[a3 + 2] - 1)
            covered = tack.i64(0)
            misaligned = 0
            for bz in range(bz0, bz1 + 1):
                for by in range(by0, by1 + 1):
                    for bx in range(bx0, bx1 + 1):
                        b = search.bin_start[lf] + bx + search.bin_dims[a3] * (
                            by + search.bin_dims[a3 + 1] * bz)
                        for m in range(search.offsets[b], search.offsets[b + 1]):
                            j = search.bin_ids[m]
                            m0 = max(search.box_lo[3 * j], f0)
                            n0 = min(search.box_hi[3 * j], g0)
                            m1 = max(search.box_lo[3 * j + 1], f1)
                            n1 = min(search.box_hi[3 * j + 1], g1)
                            m2 = max(search.box_lo[3 * j + 2], f2)
                            n2 = min(search.box_hi[3 * j + 2], g2)
                            if (m0 < n0 and m1 < n1 and m2 < n2 and (m0 - o0) // s0 == bx
                                    and (m1 - o1) // s1 == by and (m2 - o2) // s2 == bz):
                                if (search.box_lo[3 * j] % r0 != 0
                                        or search.box_hi[3 * j] % r0 != 0
                                        or search.box_lo[3 * j + 1] % r1 != 0
                                        or search.box_hi[3 * j + 1] % r1 != 0
                                        or search.box_lo[3 * j + 2] % r2 != 0
                                        or search.box_hi[3 * j + 2] % r2 != 0):
                                    misaligned = 1
                                else:
                                    covered += ((n0 - m0) // r0) * ((n1 - m1) // r1) * (
                                        (n2 - m2) // r2)
            if misaligned == 0:
                scan = 0
                if covered < (hi0 - lo0) * (hi1 - lo1) * (hi2 - lo2):
                    found = 1
        k = lo2
        while k < hi2 and found == 0 and scan == 1:
            j = lo1
            while j < hi1 and found == 0:
                i = lo0
                while i < hi0 and found == 0:
                    leaf = 1
                    if finer:
                        # Covered where a box of the next level holds its first or
                        # its last child.
                        if search._box_of(la + 1, i * r0, j * r1, k * r2) >= 0:
                            leaf = 0
                        elif search._box_of(la + 1, i * r0 + r0 - 1, j * r1 + r1 - 1,
                                            k * r2 + r2 - 1) >= 0:
                            leaf = 0
                    if leaf == 1:
                        found = 1
                    i += 1
                j += 1
            k += 1
        needed[p] = found


def _halo_pairs(amr, owner, widths, search=None):
    """``(first, second)``: box ``first`` grown by ``widths[level]`` cells of its level
    meets box ``second`` of another rank, compared on the finest level's lattice; found
    by bins on the current device (``_box_pairs``). With ``search`` (the levels' bins
    over every box), only where ``second`` comes within that of a leaf of ``first``
    (``_near_leaves``): a finer box deep inside a coarse box's refined cells is no
    neighbour of its leaves."""
    from tack.dataset._box_pairs import pairs

    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    level_of = np.concatenate([np.full(len(amr._boxes[level]), level)
                               for level in range(nlevels)])
    s = scale[level_of]
    lo = np.concatenate([amr._boxes[level] for level in range(nlevels)])[:, 0] * s
    hi = np.concatenate([amr._boxes[level] for level in range(nlevels)])[:, 1] * s
    widths = np.asarray(widths, np.int64)
    grow = widths[level_of][:, None] * s
    found = pairs(np.stack([lo - grow, hi + grow], axis=1),
                  np.stack([lo, hi], axis=1), amr.dimension, closed=False, distinct=True)
    first = found.first.numpy().astype(np.int64) if found.count else np.zeros(0, np.int64)
    second = found.second.numpy().astype(np.int64) if found.count else np.zeros(0, np.int64)
    across = owner[first] != owner[second]
    first, second = first[across], second[across]
    if search is None or not len(first):
        return first, second
    needed = tack.empty((len(first),), tack.i32)
    _near_leaves(search, tack.array(first, tack.i64), tack.array(second, tack.i64),
                 tack.array(level_of.astype(np.int64), tack.i64),
                 tack.array(scale.reshape(-1), tack.i64), tack.array(widths, tack.i64), nlevels,
                 amr.dimension, needed)
    keep = needed.numpy() == 1
    return first[keep], second[keep]


def _finest(amr):
    """Per level its cells' size in the finest level's (``(levels, 3)``), each box's level,
    and each box's corners on the finest level's lattice (global order)."""
    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    level_of = np.concatenate([np.full(len(amr._boxes[level]), level)
                               for level in range(nlevels)]).astype(np.int64)
    s = scale[level_of]
    every = np.concatenate([amr._boxes[level] for level in range(nlevels)])
    return scale, level_of, every[:, 0] * s, every[:, 1] * s


def _windows(amr, owner, first, second, widths):
    """The parts of boxes each rank holds of other ranks' (``(rank, box, lo, hi)`` rows,
    by rank, then box): for each pair, where ``second`` meets ``first`` grown by
    ``widths[level]`` cells of ``first``'s level, in ``second``'s level's cells (a cell
    overlapping it counts), and of the pairs of one rank and box the box around their
    parts. Along an axis past the hierarchy's dimension, the box's extent."""
    scale, level_of, lo, hi = _finest(amr)
    every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
    if not len(first):
        return (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3), np.int64),
                np.zeros((0, 3), np.int64))
    s1 = scale[level_of[first]]
    s2 = scale[level_of[second]]
    grow = np.asarray(widths, np.int64)[level_of[first]][:, None] * s1
    meet_lo = np.maximum(lo[first] - grow, lo[second])
    meet_hi = np.minimum(hi[first] + grow, hi[second])
    part_lo = meet_lo // s2
    part_hi = -(-meet_hi // s2)
    live = np.arange(3) < amr.dimension
    part_lo = np.where(live, part_lo, every[second, 0])
    part_hi = np.where(live, part_hi, every[second, 1])
    rank = owner[first]
    keys, at = np.unique(rank * len(owner) + second, return_inverse=True)
    out_lo = np.full((len(keys), 3), np.iinfo(np.int64).max, np.int64)
    out_hi = np.full((len(keys), 3), np.iinfo(np.int64).min, np.int64)
    np.minimum.at(out_lo, at, part_lo)
    np.maximum.at(out_hi, at, part_hi)
    return keys // len(owner), keys % len(owner), out_lo, out_hi


@tack.kernel
def _part_rows(lo, hi, box_lo, box_hi, start, plus, rows_at, starts, counts):
    # A thread a part: the rows (x runs) of the window [lo, hi) of its box [box_lo,
    # box_hi) among the box's values from ``start``, written from ``rows_at[n]`` on,
    # x fastest, then y, then z; ``plus`` 1 for the box's points (the window's corners
    # included), 0 for its cells. In 2D (``hi`` z one past ``lo`` z) one layer.
    for n in range(start.shape[0]):
        nx = box_hi[3 * n] - box_lo[3 * n] + plus
        ny = box_hi[3 * n + 1] - box_lo[3 * n + 1] + plus
        rows_y = hi[3 * n + 1] - lo[3 * n + 1] + plus
        layers = hi[3 * n + 2] - lo[3 * n + 2] + plus
        at = rows_at[n]
        for k in range(layers):
            for j in range(rows_y):
                starts[at] = start[n] + (lo[3 * n] - box_lo[3 * n]) + nx * (
                    (lo[3 * n + 1] + j - box_lo[3 * n + 1])
                    + ny * (lo[3 * n + 2] + k - box_lo[3 * n + 2]))
                counts[at] = hi[3 * n] - lo[3 * n] + plus
                at += 1


def _rows(lo, hi, box_lo, box_hi, start, points, dimension):
    """The rows (x runs) of the windows ``[lo, hi)`` (``(n, 3)``) of boxes ``[box_lo,
    box_hi)`` among their values from ``start`` (each part's in turn), as ``(starts,
    counts)``, x fastest, then y, then z: of their cells, or with ``points`` of their
    points (the windows' corners included). One kernel, a thread a part."""
    plus = 1 if points else 0
    lo = np.asarray(lo, np.int64).reshape(-1, 3).copy()
    hi = np.asarray(hi, np.int64).reshape(-1, 3).copy()
    if dimension < 3:                                   # one layer of points or cells
        hi[:, 2] = lo[:, 2] + 1 - plus
    per = (hi[:, 1] - lo[:, 1] + plus) * (hi[:, 2] - lo[:, 2] + plus)
    rows_at = np.concatenate([[0], np.cumsum(per)]).astype(np.int64)
    total = int(rows_at[-1])
    starts = tack.empty((max(total, 1),), tack.i64)
    counts = tack.empty((max(total, 1),), tack.i64)
    if len(lo) and total:
        def i64(a):
            return tack.array(np.ascontiguousarray(np.asarray(a, np.int64).reshape(-1)), tack.i64)

        _part_rows(i64(lo), i64(hi), i64(box_lo), i64(box_hi), i64(start), plus,
                   i64(rows_at), starts, counts)
    return starts.numpy()[:total], counts.numpy()[:total]


#: The most arrays a rank's values are read through in place (``tack.arrays.Concatenate``
#: of its boxes' runs and its halo, as ``_piece_set._MOST_IMPLICIT``); more are copied.
_MOST_RUNS = 32


def _in_runs(parts):
    """``parts`` (1-D arrays) as few arrays: each run of stored parts that abut in one
    buffer, in order (an AMR hierarchy's boxes of a level, as ``vtk_to_dataset`` and
    the sources make them), as one view of it (``tack.arrays._joined_view``)."""
    out, run = [], []

    def close():
        if run:
            out.append(run[0] if len(run) == 1 else arrays._joined_view(run))
            run.clear()

    for part in parts:
        buffer = getattr(part, "_buffer", None)
        root = getattr(buffer, "_root", None)
        if run and root is not None and root is getattr(run[-1]._buffer, "_root", None) \
                and buffer._start == run[-1]._buffer._start + run[-1].scalar_size \
                and part.dtype == run[-1].dtype:
            run.append(part)
            continue
        close()
        if root is None:
            out.append(part)
        else:
            run.append(part)
    close()
    return out


def _end_to_end(parts):
    """``parts`` as one array by id: their runs (``_in_runs``) read in place through
    ``tack.arrays.Concatenate`` where there are at most ``_MOST_RUNS``, else copied."""
    runs = _in_runs(parts)
    if len(runs) == 1:
        return runs[0]
    if len(runs) <= _MOST_RUNS:
        return arrays.Concatenate(*runs)
    return arrays._joined(parts)


class _Boxes:
    """Every rank's boxes, made once (collective) and kept on the hierarchy: their
    images (gathered) and ranks, this rank's boxes' global ids, each level's cell size,
    and the levels' bins over every box (a ``_HierarchySearch`` holding no values)."""

    def __init__(self, amr, boxes, placed, dtype, device):
        from tack.dataset.algorithms._amr_probe import _HierarchySearch, _image_rows, _tables

        world = amr.world
        rows = _image_rows(boxes) if boxes else np.zeros((0, 9))
        levels = np.asarray([level for level, _ in placed], np.int64)
        gathered = world._allgather([rows[levels == level] for level in range(amr.num_levels)])
        self.images = np.concatenate([part[level] for level in range(amr.num_levels)
                                      for part in gathered]).reshape(-1, 9)
        self.owner, self.mine = _owners(amr)
        _, level_of, _, _ = _finest(amr)
        self.spacings = np.stack([np.abs(self.images[level_of == level, 3:6]).min(axis=0)
                                  for level in range(amr.num_levels)])
        self.tables = _tables(amr, boxes, rows=self.images, dtype=dtype)
        with device:
            self.search = _HierarchySearch(self.tables, amr.dimension, dtype, device)


class _Layout:
    """What advecting through an AMR hierarchy over ranks with a halo of ``widths``
    (cells a level) needs that only its boxes decide, made once for those widths
    (collective) and kept on it: the boxes this rank holds the values of (its own,
    then its halo's parts, by source rank and box) and where they start, the mesh over
    them, and what each rank sends."""

    def __init__(self, amr, every_box, boxes, dtype, device, widths):
        world = amr.world
        me = world.rank
        self.images, self.owner, self.mine = every_box.images, every_box.owner, every_box.mine
        cells, points = _sizes(amr)
        tables = dict(every_box.tables)
        with device:
            first, second = _halo_pairs(amr, self.owner, widths, every_box.search)
        owner = self.owner
        d = amr.dimension
        every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
        # The parts of other ranks' boxes each rank holds: where they meet its boxes
        # grown by a cell (the pairs near a leaf, _halo_pairs).
        rank, box, part_lo, part_hi = _windows(amr, owner, first, second, widths)
        live = np.arange(3) < d
        part_cells = np.prod(np.maximum(part_hi - part_lo, 1), axis=1)
        part_points = np.prod(np.where(live, part_hi - part_lo + 1, 1), axis=1)
        cell_start = np.full(len(owner), -1, np.int64)
        point_start = np.full(len(owner), -1, np.int64)
        # This rank's own boxes first, whole, in its order; then its halo by source
        # rank, then box (the order _windows gives).
        cell_start[self.mine] = np.concatenate([[0], np.cumsum(cells[self.mine])[:-1]])
        point_start[self.mine] = np.concatenate([[0], np.cumsum(points[self.mine])[:-1]])
        own_cells = int(cells[self.mine].sum())
        own_points = int(points[self.mine].sum())
        win_lo, win_hi = every[:, 0].copy(), every[:, 1].copy()
        mine = np.flatnonzero(rank == me)
        mine = mine[np.lexsort((box[mine], owner[box[mine]]))]
        cell_start[box[mine]] = own_cells + np.concatenate(
            [[0], np.cumsum(part_cells[mine])[:-1]]).astype(np.int64)
        point_start[box[mine]] = own_points + np.concatenate(
            [[0], np.cumsum(part_points[mine])[:-1]]).astype(np.int64)
        win_lo[box[mine]], win_hi[box[mine]] = part_lo[mine], part_hi[mine]
        #: Per source rank, the boxes whose parts this rank receives, in order.
        self.receives = {}
        for r in range(world.size):
            got = box[mine][owner[box[mine]] == r]
            if len(got):
                self.receives[r] = got
        #: Per destination rank, the rows of this rank's own values it sends: its
        #: boxes' parts there, x fastest, as (starts, counts) of cells and of points.
        self.sends = {}
        for r in range(world.size):
            rows = np.flatnonzero((rank == r) & (owner[box] == me) & (r != me))
            if not len(rows):
                continue
            rows = rows[np.argsort(box[rows], kind="stable")]
            g = box[rows]
            with device:
                self.sends[r] = (*_rows(part_lo[rows], part_hi[rows], every[g, 0],
                                        every[g, 1], cell_start[g], False, d),
                                 *_rows(part_lo[rows], part_hi[rows], every[g, 0],
                                        every[g, 1], point_start[g], True, d))
        self.local = {int(g): k for k, g in enumerate(self.mine)}
        tables["cell_start"], tables["point_start"] = cell_start, point_start
        tables["win_lo"], tables["win_hi"] = win_lo, win_hi
        self.halo_cells = int(part_cells[mine].sum())
        ncells = own_cells + self.halo_cells
        with device:
            self.mesh = _HierarchyMesh(tables, amr.dimension, dtype, device, ncells)
            self.owner_on = tack.array(owner.astype(np.int32), tack.i32)
        self.box = None
        if boxes:
            own = self.images[self.mine]
            lower = own[:, 0:3].min(axis=0)
            upper = (own[:, 0:3] + (own[:, 6:9] - 1) * own[:, 3:6]).max(axis=0)
            from tack.dataset.locator import _TOLERANCE

            grow = _TOLERANCE * float(np.linalg.norm(upper - lower))
            self.box = (lower - grow, upper + grow)


class _AcrossRanks:
    """Advection through an AMR hierarchy over MPI ranks, for ``_particles._rounds``:
    one block a rank, whose mesh is the search over every rank's boxes (the images
    gathered once) with the values of its own boxes and a halo -- every other rank's
    box that meets one of its own grown by ``_HALO`` cells of that box's level, whole,
    received in one ``tack.communication`` exchange a call. A box whose values are
    elsewhere is found and holds nothing (``_HierarchySearch.locate``), so a particle
    there is outside the rank's mesh; ``Routing`` sends each particle to the rank of
    the finest leaf holding it, which every rank finds alike from the box tables. A
    whole step ending in a halo cell hands the particle to its owner (``_run``'s
    ``ghosts``), so the path is one process's wherever a step stays within the halo;
    one that leaves the halo ends at the rank's boundary, as pieces without ghost cells
    do. The boxes' layout and mesh are made once and kept on the hierarchy
    (``_Layout``); the rank's own values are read where they are (``_end_to_end``).

    ``__call__(origin, nothing)`` (collective) makes the block: ``pieces`` (the frame,
    a box, or ``nothing`` on a rank without boxes), ``fields``, ``box`` (its boxes'
    bounds for ``Routing``), ``holds`` and ``run`` (``_run``'s mesh, velocity and
    handoff marks)."""

    def __init__(self, amr, field):
        self.amr = amr
        self.field = field

    def __call__(self, origin, nothing, longest, unit="time"):
        from tack.dataset.algorithms._amr_probe import _image_rows
        from tack.dataset.amr import _box_device
        from tack.dataset.spaces import H1, Constant, Values

        amr, field, world = self.amr, self.field, self.amr.world
        placed = list(amr)
        boxes = [box for _, box in placed]
        kind = None
        if boxes:
            space = boxes[0].fields[field].space
            if (isinstance(space, H1) and space.order == 1) or (
                    isinstance(space, Values) and space.on == "points"):
                kind = "points"
            elif isinstance(space, Constant) or (isinstance(space, Values)
                                                and space.on == "cells"):
                kind = "cells"
        # A box without the field fails every rank alike, none left in the gather.
        missing = [k for k, box in enumerate(boxes) if field not in box.fields.keys()]
        lost = [m for m in world._allgather(missing[0] if missing else None) if m is not None]
        if lost:
            rank = next(r for r, m in enumerate(world._allgather(bool(missing))) if m)
            raise KeyError(f"box {lost[0]} of rank {rank} has no field {field!r}")
        devices = {_box_device(box) for box in boxes}
        every_box = amr.__dict__.get("_advection_boxes")
        images = None
        if every_box is None and boxes:
            images = _image_rows(boxes)
        mine_info = None if not boxes else (
            (every_box is not None or images is not None) and len(devices) == 1, kind,
            str(boxes[0].dtype), tuple(boxes[0].origin), str(boxes[0].unit),
            str(boxes[0].fields[field].unit),
            all(str(b.fields[field].unit) == str(boxes[0].fields[field].unit)
                and type(b.fields[field].space) is type(space) for b in boxes))
        every = [i for i in world._allgather(mine_info) if i is not None]
        if not every or not all(i[0] and i[-1] for i in every) \
                or len({i[1:-1] for i in every}) != 1 or every[0][1] is None:
            raise NotImplementedError(
                "advection through an AMR hierarchy over ranks takes axis-aligned image "
                "boxes of one element type, origin and unit, one device a rank, and a "
                "velocity on points (linear) or cells, of one unit: advect its boxes as "
                "pieces (amr._as_pieces())")
        kind = every[0][1]
        frame = boxes[0] if boxes else nothing
        dtype = frame.dtype
        device = devices.pop() if boxes else frame.device
        device = device if isinstance(device, tack.Device) else tack.device(device)
        if every_box is None:
            # The boxes never change once a hierarchy is made: their tables are made on
            # the first call, as one process keeps its mesh (_advection_mesh).
            every_box = amr._advection_boxes = _Boxes(amr, boxes, placed, dtype, device)
        me = world.rank
        # The values and marks are the boxes' as Tack last wrote them: kept, with the
        # fastest speed among them and the halo received for them, until any rank's
        # change (one gather to agree).
        read = [[box.ghosts.cells, box.fields[field].values] for box in boxes]
        # Written outside Tack, no revision tells: nothing derived from them is kept.
        outside = any(world._allgather(bool(arrays._outside(read))))
        token = object() if outside else arrays._revision(read)
        speeds = amr.__dict__.setdefault("_advection_speeds", {})
        if speeds.get(field, (None,))[0] != token:
            with device:
                own = [arrays.materialize(b.fields[field].values) for b in boxes]
                speeds[field] = (token, _fastest(_end_to_end(own)) if own else 0.0)
        # A step's stages lie within its length of where it starts: the halo spans the
        # longest step's reach (at the fastest speed, in time), in cells of each level,
        # so every whole step from this rank's leaves is one process's.
        fastest = max(world._allgather(speeds[field][1]))
        reach = float(longest) * (fastest if unit == "time" else 1.0)
        widths = _widths(every_box.spacings, reach, amr.dimension)
        # The layout and the halo of the last widths alone (a field's): another step
        # or speed makes them again rather than keeping every one.
        layout = amr.__dict__.get("_advection_layout")
        if layout is None or layout[0] != tuple(widths):
            amr._advection_layout = (tuple(widths), _Layout(amr, every_box, boxes, dtype,
                                                            device, widths))
        layout = amr._advection_layout[1]
        values = amr.__dict__.setdefault("_advection_values", {})
        kept = values.get(field)
        if all(world._allgather(kept is not None and kept[0] == (token, tuple(widths)))):
            mesh, velocity, joined_marks = kept[1]
        else:
            values.pop(field, None)
            mesh, velocity, joined_marks = self._values(layout, boxes, field, kind, dtype,
                                                        device)
            if not outside:
                values[field] = ((token, tuple(widths)), (mesh, velocity, joined_marks))
        owner_on = layout.owner_on

        def holds(g, x):
            n = len(x)
            if not n:
                return np.zeros(0, np.int64)
            with device:
                at = tack.empty((n,), tack.vec(3, dtype))
                tack.copyto(at, np.ascontiguousarray(x, dtype.numpy_dtype).reshape(-1, 3))
                ranks = tack.empty((n,), tack.i32)
                held = tack.empty((n,), tack.i32)
                _owners_of(mesh, at, owner_on, ranks, held)
            return np.where(ranks.numpy() == me, 1 + held.numpy(), 0)

        self.pieces, self.fields, self.box = [frame], [field], layout.box
        self.holds = holds if boxes else (lambda g, x: np.zeros(len(x), np.int64))
        self.run = None if not boxes else {"mesh": mesh, "by_id": velocity,
                                           "ghosts": joined_marks}
        return self

    def _values(self, layout, boxes, field, kind, dtype, device):
        """The mesh with the rank's marks, the velocity by cell id and the marks
        (collective: the halo's are received): this rank's boxes' read in place, the
        halo's sent by one gather of each destination's boxes' ranges."""
        from tack import communication as tc

        world = self.amr.world
        me = world.rank
        marks = [box.ghosts.cells for box in boxes]
        values = [arrays.materialize(box.fields[field].values) for box in boxes]
        with device:
            own_marks = _end_to_end(marks) if marks else None
            own_values = _end_to_end(values) if values else None
            outgoing = {me: {}}
            width = arrays.width_of(values[0]) if values else None
            element = (tack.vec(width, arrays.dtype_of(values[0])) if width
                       else arrays.dtype_of(values[0])) if values else None
            for rank, (c_starts, c_counts, p_starts, p_counts) in layout.sends.items():
                starts, counts = ((c_starts, c_counts) if kind == "cells"
                                  else (p_starts, p_counts))
                outgoing[me][rank] = {
                    "marks": _ranges(own_marks, c_starts, c_counts, tack.u8),
                    "values": _ranges(own_values, starts, counts, element)}
        received = tc.Blocks([device], world).exchange(outgoing)[me]
        with device:
            for source in sorted(layout.receives):
                message = received[source]
                halo = message["marks"]
                if len(halo):
                    _as_halo(halo)
                marks.append(halo)
                values.append(message["values"])
            joined_marks = _end_to_end(marks) if marks else tack.zeros((1,), tack.u8)
            mesh = layout.mesh.with_marks(joined_marks)
            velocity = None
            if values:
                joined = _as_vectors(_end_to_end(values), dtype)
                velocity = _PointValues(joined) if kind == "points" else _CellValues(joined)
        return mesh, velocity, joined_marks


def across_ranks(amr, field, locator=None):
    """What ``_particles._rounds`` takes to advect through ``amr`` over its ranks
    (``_AcrossRanks``), after the same refusals as one process's."""
    if locator is not None:
        raise ValueError("an AMR hierarchy is searched by its levels' lattices: give it "
                         "no locator")
    if not isinstance(field, str):
        raise TypeError(f"advection through an AMR hierarchy takes the velocity by name, "
                        f"not a {type(field).__name__}")
    if amr.layers:
        raise NotImplementedError(
            "advection through an AMR hierarchy takes boxes without ghost layers: after "
            "ghost_cells, advect its boxes as pieces (amr._as_pieces())")
    return _AcrossRanks(amr, field)
