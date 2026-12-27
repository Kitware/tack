# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A box's neighbours read in place: what a ghost of a box would hold, read where it
is, with no grown box set (``docs/design/plans/amr-filters-memory.md``, D5).

``ghost_cells`` fills a box's ghosts by three rules (``algorithms/amr_ghosts.py``):

1. a ghost a sibling holds is that sibling's value (the lowest sibling holding it),
   as AMReX's ``FillBoundary`` gives it; a box's own point that a lower sibling
   holds too is that sibling's;
2. a ghost no sibling holds is the coarser level's: the coarse cell's value for a
   cell (injection), the coarse cell's corners by linear weights for a point
   (``FillPatchTwoLevels``), in the fill's arithmetic and order;
3. a ghost nothing holds is hidden, and a ghost of a hidden source is hidden too.

``Neighbours`` reads a box's entry at any index of its level by the same rules, from
the box set's own values and marks where they are and, over MPI ranks, from a halo of
the one field: the boxes other ranks own that a box's ghosts may read, received once
(`neighbours`) and held beside the own values, never joined with them (D1's rule 2).
Boxes are found through the hierarchy's box table (``_box_table``), as the crack-free
contour and the advection find them. ``finite_differences`` and ``upwind_flux`` of a
hierarchy read their stencils' neighbours through it."""

import numpy as np

import tack
from tack import arrays
from tack.dataset.ghosts import Ghosts

__all__ = ["Neighbours", "Reading", "components", "neighbours"]


@tack.device_class
class Neighbours:
    """The values (one scalar component of a field) and marks of a hierarchy's
    entries of one kind, cells or points, by global box (``BoxTable``'s ids): box
    ``b``'s entries start at ``slot[b]``, this rank's own boxes' below ``n_own``
    (the box set's order: ``own[g * vs + vo]``, ``own_marks[g]``), its halo's after
    (``halo[(g - n_own) * hs + ho]``, ``halo_marks[g - n_own]``), -1 for a box this
    rank does not hold. ``ratio`` holds each level's ratio to the next (three a
    level), ``dens`` the weights' denominator of a point interpolated in each level's
    cells (the ratios' product, in the field's type)."""

    #: Points (1) or cells (0): compiled in, the instance's.
    points = 0
    #: An integer field (1): a point interpolated in the coarser level takes its
    #: heaviest corner's value, as the fill picks it.
    integer = 0
    #: The kind's hidden mark.
    bit = 0

    def __init__(self, table, slot, n_own, own, vs, vo, own_marks, halo, hs, ho, halo_marks,
                 ratio, dens, points, integer, near_start, near):
        self.table = table
        self.slot = slot
        self.near_start, self.near = near_start, near
        self.n_own = int(n_own)
        self.own, self.vs, self.vo = own, int(vs), int(vo)
        self.own_marks = own_marks
        self.halo, self.hs, self.ho = halo, int(hs), int(ho)
        self.halo_marks = halo_marks
        self.ratio, self.dens = ratio, dens
        self.points = int(points)
        self.integer = int(integer)
        self.bit = int(Ghosts.HIDDENPOINT if points else Ghosts.HIDDENCELL)
        self.d = int(table.d)

    @tack.func
    def sibling(self, b, q0, q1, q2, closed, below):
        """The lowest box of ``b``'s level other than ``b`` and below ``below`` that
        holds index ``q`` (closed with ``closed``), or -1: ``BoxTable.find``'s answer,
        from the siblings meeting the region of ``b``'s grown extent ``q`` is in (one
        of 27: below, within or above ``b`` along each axis), which are few, in
        increasing order (`_regions`)."""
        r = 0 * q0
        for a in range(self.d):
            q = q0 if a == 0 else (q1 if a == 1 else q2)
            lo = self.table.lo[3 * b + a]
            hi = self.table.hi[3 * b + a]
            side = 1
            if q < lo:
                side = 0
            elif q > hi or (closed == 0 and q == hi):
                side = 2
            r += side * (1 if a == 0 else (3 if a == 1 else 9))
        if self.d < 3:
            r += 9
        if self.d < 2:
            r += 3
        found = 0 * q0 - 1
        m = self.near_start[27 * b + r]
        end = self.near_start[27 * b + r + 1]
        while m < end and found < 0:
            j = self.near[m]
            if j != b and j < below and self.table.holds(j, q0, q1, q2, closed) == 1:
                found = j
            m += 1
        return found

    @tack.func
    def entry(self, b, q0, q1, q2):
        """Box ``b``'s entry at index ``q`` of its level (one it holds), as a slot."""
        lo0 = self.table.lo[3 * b]
        lo1 = self.table.lo[3 * b + 1]
        nx = self.table.hi[3 * b] - lo0 + self.points
        flat = q2 - self.table.lo[3 * b + 2] if self.d > 2 else q2 - q2
        if self.d > 1:
            flat = flat * (self.table.hi[3 * b + 1] - lo1 + self.points) + (q1 - lo1)
        return self.slot[b] + flat * nx + (q0 - lo0)

    @tack.func
    def value(self, g):
        """Slot ``g``'s value, in the field's type."""
        if g < self.n_own:
            v = self.own[g * self.vs + self.vo]
        else:
            v = self.halo[(g - self.n_own) * self.hs + self.ho]
        return v

    @tack.func
    def hidden(self, g):
        """Whether slot ``g`` is hidden (1) or not (0)."""
        m = 0
        if g < self.n_own:
            m = tack.i32(self.own_marks[g])
        else:
            m = tack.i32(self.halo_marks[g - self.n_own])
        return 1 if (m & self.bit) != 0 else 0

    @tack.func
    def cell(self, b, q0, q1, q2):
        """``read`` of a cell field: the box's own cell, else the lowest sibling's
        holding it, else the coarse cell's holding it (``_ghost_cells_of``'s)."""
        level = self.table.level[b]
        g = 0 * q0 - 1
        if self.table.holds(b, q0, q1, q2, 0) == 1:
            g = self.entry(b, q0, q1, q2)
        else:
            s = self.sibling(b, q0, q1, q2, 0, self.table.count)
            if s >= 0:
                g = self.entry(s, q0, q1, q2)
            elif level > 0:
                c0 = q0 // self.ratio[3 * level - 3]
                c1 = q1 // self.ratio[3 * level - 2]
                c2 = q2 // self.ratio[3 * level - 1]
                t = self.table.find(level - 1, c0, c1, c2, 0, -1, self.table.count)
                if t >= 0:
                    g = self.entry(t, c0, c1, c2)
        v = self.value(max(g, 0 * g))
        h = 1
        if g >= 0:
            h = self.hidden(g)
        return v, h

    @tack.func
    def point(self, b, q0, q1, q2):
        """``read`` of a point field: the box's own point unless a lower sibling holds
        it too, then that sibling's; a ghost the lowest sibling's holding it, else
        interpolated in the coarser level (``_ghost_points_of``'s)."""
        level = self.table.level[b]
        g = 0 * q0
        v = self.value(g)
        h = 1
        if self.table.holds(b, q0, q1, q2, 1) == 1:
            g = self.entry(b, q0, q1, q2)
            s = self.sibling(b, q0, q1, q2, 1, b)
            v = self.value(g)
            h = self.hidden(g)
            if s >= 0:
                k = self.entry(s, q0, q1, q2)
                v = self.value(k)
                h = h | self.hidden(k)
        else:
            s = self.sibling(b, q0, q1, q2, 1, self.table.count)
            if s >= 0:
                g = self.entry(s, q0, q1, q2)
                v = self.value(g)
                h = self.hidden(g)
            elif level > 0:
                v, h = self.coarse(level - 1, q0, q1, q2)
        return v, h

    @tack.func
    def coarse(self, lc, q0, q1, q2):
        """A point of level ``lc + 1`` interpolated in the cell of level ``lc`` holding
        it (``_coarse_corners``'): its corners' values by linear weights (an integer
        field: its heaviest corner's), summed in the corners' order, each weight
        its integer numerator over the ratios' product in the field's type; hidden
        where no coarse box holds it, or a corner is hidden."""
        r0 = self.ratio[3 * lc]
        r1 = self.ratio[3 * lc + 1]
        r2 = self.ratio[3 * lc + 2]
        big = self.table.count
        t = self.table.find_scaled(lc, q0, q1, q2, r0, r1, r2)
        total = self.value(0 * q0)
        h = 1
        if t >= 0:
            h = 0
            lo0 = self.table.lo[3 * t]
            hi0 = self.table.hi[3 * t]
            c0 = min(max(q0 // r0, lo0), hi0 - 1)
            c1 = q1 - q1
            c2 = q2 - q2
            if self.d > 1:
                c1 = min(max(q1 // r1, self.table.lo[3 * t + 1]), self.table.hi[3 * t + 1] - 1)
            if self.d > 2:
                c2 = min(max(q2 // r2, self.table.lo[3 * t + 2]), self.table.hi[3 * t + 2] - 1)
            t0 = q0 - c0 * r0
            t1 = q1 - c1 * r1
            t2 = q2 - c2 * r2
            corners = 1
            for a in range(self.d):
                corners = corners * 2
            first = 1
            best = 0 * q0
            for c in range(corners):
                a0 = c & 1
                a1 = (c >> 1) & 1
                a2 = (c >> 2) & 1
                w = t0 if a0 == 1 else r0 - t0
                if self.d > 1:
                    w = w * (t1 if a1 == 1 else r1 - t1)
                if self.d > 2:
                    w = w * (t2 if a2 == 1 else r2 - t2)
                if w > 0:
                    k0 = c0 + a0
                    k1 = c1 + a1 if self.d > 1 else c1
                    k2 = c2 + a2 if self.d > 2 else c2
                    # The corner's owner: the lowest coarse box holding it; one strictly
                    # inside t is t's alone.
                    inside = 1 if k0 > lo0 and k0 < hi0 else 0
                    if self.d > 1 and (k1 <= self.table.lo[3 * t + 1]
                                       or k1 >= self.table.hi[3 * t + 1]):
                        inside = 0
                    if self.d > 2 and (k2 <= self.table.lo[3 * t + 2]
                                       or k2 >= self.table.hi[3 * t + 2]):
                        inside = 0
                    owner = t
                    if inside == 0:
                        owner = self.table.find(lc, k0, k1, k2, 1, -1, big)
                    g = self.entry(owner, k0, k1, k2)
                    h = h | self.hidden(g)
                    v = self.value(g)
                    if self.integer == 1:
                        if first == 1 or w > best:
                            total = v
                            best = w
                    else:
                        weight = w / self.dens[lc]
                        if first == 1:
                            total = v * weight
                        else:
                            total += v * weight
                    first = 0
        return total, h


@tack.device_class
class _CellNeighbours(Neighbours):
    """``Neighbours`` of a cell field."""

    @tack.func
    def read(self, b, q0, q1, q2):
        """``(value, hidden)`` at index ``q`` of box ``b``'s level, as ``b`` grown to
        it would hold it (the module's rules): its own entry, a sibling's, or the
        coarser level's; hidden (1) where nothing holds it, or its source is."""
        return self.cell(b, q0, q1, q2)


@tack.device_class
class _PointNeighbours(Neighbours):
    """``Neighbours`` of a point field."""

    @tack.func
    def read(self, b, q0, q1, q2):
        """``_CellNeighbours.read`` of a point field."""
        return self.point(b, q0, q1, q2)


def _clipped(amr, layers):
    """Every box's extent grown by ``layers`` cells within its level's domain (as
    ``ghost_cells`` grows it), every rank's, level by level: ``(n, 2, 3)``."""
    d = amr.dimension
    out = []
    for level in range(amr.num_levels):
        lo, hi = amr.level_domain(level)
        grown = np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3).copy()
        grown[:, 0, :d] = np.maximum(grown[:, 0, :d] - layers, np.asarray(lo)[:d])
        grown[:, 1, :d] = np.minimum(grown[:, 1, :d] + layers, np.asarray(hi)[:d])
        out.append(grown)
    return out


def _volume(lo, hi, d):
    return np.prod(np.maximum(hi[:, :d] - lo[:, :d], 0), axis=1)


def _reaches(amr, extents, points, device):
    """Which boxes each box's ghosts may read, over every rank's boxes (global ids):
    ``(first, second)``, box ``first[p]`` reads ``second[p]``; and each box's flag,
    whether some ghost of it may have no source (1), which only a box its siblings
    do not cover, nor its level's coarser one, has. A box's siblings that meet its
    grown extent (closed for points); the coarse boxes that meet it coarsened (one
    more coarse point a side for a point's corners)."""
    from tack.dataset._box_pairs import pairs

    d = amr.dimension
    starts = np.concatenate([[0], np.cumsum([len(b) for b in amr._boxes])]).astype(np.int64)
    first, second = [], []
    open_ = np.zeros(int(starts[-1]), np.int64)
    for level in range(amr.num_levels):
        boxes = np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3)
        ext = extents[level]
        if not len(boxes):
            continue
        with device:
            found = pairs(ext, boxes, d, closed=bool(points))
            a = found.first.numpy() if found.count else np.zeros(0, np.int64)
            b = found.second.numpy() if found.count else np.zeros(0, np.int64)
        first.append(a + starts[level])
        second.append(b + starts[level])
        # Whether the level's boxes cover the grown extent: their cells in it.
        meet = np.minimum(ext[a, 1], boxes[b, 1]), np.maximum(ext[a, 0], boxes[b, 0])
        covered = np.bincount(a, _volume(meet[1], meet[0], d), len(boxes))
        sibling = covered >= _volume(ext[:, 0], ext[:, 1], d)
        if level == 0:
            open_[starts[level]:starts[level + 1]] = ~sibling
            continue
        r = np.ones(3, np.int64)
        r[:d] = np.asarray(amr.ratios[level - 1], np.int64)[:d]
        coarse = np.asarray(amr._boxes[level - 1], np.int64).reshape(-1, 2, 3)
        cells = np.stack([ext[:, 0] // r, (ext[:, 1] - 1) // r + 1], axis=1)
        cells[:, :, d:] = ext[:, :, d:]
        region = cells.copy()
        if points:
            region = np.stack([ext[:, 0] // r - 1, ext[:, 1] // r + 1], axis=1)
            region[:, :, d:] = ext[:, :, d:]
        if not len(coarse):
            open_[starts[level]:starts[level + 1]] = ~sibling
            continue
        with device:
            found = pairs(region, coarse, d, closed=bool(points))
            a = found.first.numpy() if found.count else np.zeros(0, np.int64)
            b = found.second.numpy() if found.count else np.zeros(0, np.int64)
        first.append(a + starts[level])
        second.append(b + starts[level - 1])
        meet = np.minimum(cells[a, 1], coarse[b, 1]), np.maximum(cells[a, 0], coarse[b, 0])
        covered = np.bincount(a, _volume(meet[1], meet[0], d), len(boxes))
        under = covered >= _volume(cells[:, 0], cells[:, 1], d)
        open_[starts[level]:starts[level + 1]] = ~(sibling | under)
    cat = (lambda x: np.concatenate(x) if x else np.zeros(0, np.int64))
    return cat(first), cat(second), open_


def _regions(amr, extents, first, second, mine, points):
    """Each of this rank's boxes' siblings by region of its grown extent, for
    ``Neighbours.sibling``: region ``r`` of box ``g`` (global ids; 27 a box, below,
    within or above the box along each axis, x fastest; within along the axes a
    hierarchy lacks) holds ``near[near_start[27 g + r]:near_start[27 g + r + 1]]``,
    in increasing order, the siblings meeting it (``first``, ``second``: the pairs of
    a box and a sibling meeting its grown extent, `_reaches`')."""
    d = amr.dimension
    every = np.concatenate([np.asarray(b, np.int64).reshape(-1, 2, 3) for b in amr._boxes])
    grown = np.concatenate(extents)
    level = np.concatenate([np.full(len(b), k, np.int64) for k, b in enumerate(amr._boxes)])
    keep = np.isin(first, mine) & (level[first] == level[second])
    a, b = first[keep], second[keep]
    lo, hi, elo, ehi = every[a, 0], every[a, 1], grown[a, 0], grown[a, 1]
    blo, bhi = every[b, 0], every[b, 1]
    close = 1 if points else 0
    # Along each axis, whether the sibling meets the strip below the box, the box's
    # span and the strip above (points: q < lo, lo <= q <= hi, q > hi; cells: q <
    # lo, lo <= q < hi, q >= hi), on the integer indices of the grown extent.
    sides = np.zeros((len(a), 3, 3), bool)
    for x in range(3):
        if x >= d:
            sides[:, x, 1] = True
            continue
        top = bhi[:, x] + close - 1                     # the sibling's last index
        sides[:, x, 0] = (blo[:, x] <= lo[:, x] - 1) & (top >= elo[:, x])
        sides[:, x, 1] = (blo[:, x] <= hi[:, x] + close - 1) & (top >= lo[:, x])
        last = ehi[:, x] + close - 1                     # the grown extent's last
        sides[:, x, 2] = (blo[:, x] <= last) & (top >= hi[:, x] + close)
    region = (sides[:, 0, :, None, None] & sides[:, 1, None, :, None]
              & sides[:, 2, None, None, :])             # (pair, x, y, z)
    pair, rx, ry, rz = np.nonzero(region)
    keys = 27 * a[pair] + rx + 3 * ry + 9 * rz
    order = np.lexsort((b[pair], keys))
    near = b[pair][order]
    counts = np.bincount(keys, minlength=27 * len(every))
    near_start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    # Each box's faces a lower sibling meets (closed), a bit a face (2 a for the lower
    # one along axis a, 2 a + 1 the upper): only on those may a lower sibling hold
    # one of its own points, which is then that sibling's.
    faces = np.zeros(len(every), np.int64)
    lower = b < a
    for x in range(d):
        across = np.ones(len(a), bool)
        for y in range(d):
            if y != x:
                across &= (blo[:, y] <= hi[:, y]) & (bhi[:, y] >= lo[:, y])
        for side, at in ((0, lo[:, x]), (1, hi[:, x])):
            meets = lower & across & (blo[:, x] <= at) & (bhi[:, x] >= at)
            np.bitwise_or.at(faces, a[meets], 1 << (2 * x + side))
    return near_start, near.astype(np.int64), faces


class Reading:
    """What `neighbours` found for a field of a hierarchy's box set: a reader of each
    component (`reader`), and for each of this rank's boxes (the box set's order)
    its global id (``gid``), its grown extent (``extent``, ``(n, 2, 3)``), whether
    a ghost of it may have no source (``open``) and the faces on which a lower sibling
    may hold its points (``faces``, a bit a face, `_regions`'); and whether any rank's
    boxes hide an entry of the kind (``any_hidden``)."""

    def __init__(self, **parts):
        self.__dict__.update(parts)

    def reader(self, own, vs, vo, component):
        """The ``Neighbours`` of the field's ``component`` (whose ``read`` gives
        ``(value, hidden)`` at an index of a box's level): this rank's values
        ``own[g * vs + vo]`` (the box set's), its halo's that component."""
        with self.device:
            kind = _PointNeighbours if self.points else _CellNeighbours
            return kind(self.table, self.slot, self.n_own, own, vs, vo, self.marks,
                              self.halo, self.width, component, self.halo_marks, self.ratio,
                              self.dens, self.points, self.integer, self.near_start,
                              self.near)


def neighbours(amr, data, name, marks, kind, layers):
    """`Reading` of field ``name`` of the box set ``data`` (``amr.box_set``'s), its
    ``kind`` ("cells" or "points") and the box set's ``marks`` of that kind, for its
    boxes grown by ``layers`` cells: the halo, over ranks, of the boxes other ranks
    own that their ghosts read, whole, values and marks (one exchange). Collective
    over the hierarchy's ranks: the halo is exchanged, and the hidden marks asked
    about, on every rank, one with no boxes too."""
    from tack import communication as tc
    from tack.dataset._box_table import box_table
    from tack.dataset.algorithms._amr_advection import _owners
    from tack.dataset.algorithms._common import _field
    from tack.dataset.ghosts import _has

    world = amr.world
    d = amr.dimension
    points = kind == "points"
    device = data.device
    owner, mine = _owners(amr)
    extents = _clipped(amr, layers)
    first, second, open_ = _reaches(amr, extents, points, device)
    near_start, near, faces = _regions(amr, extents, first, second, mine, points)
    values = _field(data, name).values
    scalar = arrays.dtype_of(values)
    width = arrays.width_of(values) or 1
    bit = Ghosts.HIDDENPOINT if points else Ghosts.HIDDENCELL
    any_hidden = any(world._allgather(bool(_has(marks, bit))))
    every = np.concatenate([np.asarray(b, np.int64).reshape(-1, 2, 3) for b in amr._boxes])
    span = every[:, 1, :d] - every[:, 0, :d] + (1 if points else 0)
    sizes = np.prod(span, axis=1).astype(np.int64)
    n_own = int(sizes[mine].sum())
    slot = np.full(max(len(every), 1), -1, np.int64)
    slot[mine] = np.concatenate([[0], np.cumsum(sizes[mine])[:-1]]).astype(np.int64)
    with device:
        halo_values = tack.zeros((width,), scalar)
        halo_marks = tack.zeros((1,), tack.u8)
    if world.size > 1:
        # The boxes other ranks own that this rank's ghosts read, and what this rank
        # sends: every rank finds every pair alike from the box lists.
        across = owner[first] != owner[second]
        first, second = first[across], second[across]
        boxes = {int(g): box for g, (_, box) in zip(mine, amr)}
        outgoing = {}
        for rank in range(world.size):
            if rank == world.rank:
                continue
            send = np.unique(second[(owner[first] == rank) & (owner[second] == world.rank)])
            if not len(send):
                continue
            with device:
                parts, given = [], []
                for g in send:
                    box = boxes[int(g)]
                    held = getattr(box.ghosts, kind, None) if box.ghosts is not None else None
                    given.append(held if held is not None
                                 else tack.zeros((int(sizes[g]),), tack.u8))
                    parts.append(_scalars(_field(box, name).values))
                outgoing[rank] = {"ids": tack.array(send.astype(np.int64), tack.i64),
                                  "marks": tack.concat(given),
                                  "values": tack.concat(parts)}
        received = tc.Blocks([device], world).exchange({world.rank: outgoing})[world.rank]
        del outgoing
        ids, held, got = [], [], []
        for source in sorted(received):
            message = received[source]
            ids.append(message["ids"].numpy())
            held.append(message["marks"])
            got.append(message["values"])
        if ids:
            at = np.concatenate(ids)
            slot[at] = n_own + np.concatenate([[0], np.cumsum(sizes[at])[:-1]])
            with device:
                halo_marks = tack.concat(held) if len(held) > 1 else held[0]
                halo_values = tack.concat(got) if len(got) > 1 else got[0]
    nlevels = amr.num_levels
    ratio = np.ones((max(nlevels, 1), 3), np.int64)
    dens = np.ones(max(nlevels, 1), np.float64)
    for level, r in enumerate(amr.ratios):
        ratio[level, :d] = np.asarray(r, np.int64)[:d]
        dens[level] = float(np.prod(ratio[level, :d]))
    integer = scalar.numpy_dtype.kind != "f"
    weight = scalar if not integer else tack.f32
    gids = np.asarray(mine, np.int64)
    with device:
        return Reading(
            device=device, table=box_table(amr, device), slot=tack.array(slot, tack.i64),
            near_start=tack.array(near_start.astype(np.int32), tack.i32),
            near=tack.array((near if len(near) else np.zeros(1, np.int64)).astype(np.int32),
                            tack.i32),
            n_own=n_own, marks=marks, halo=halo_values, width=width, halo_marks=halo_marks,
            ratio=tack.array(ratio.reshape(-1), tack.i64),
            dens=tack.array(dens.astype(weight.numpy_dtype), weight), points=points,
            integer=integer, gid=gids,
            extent=(np.concatenate(extents)[gids] if len(gids)
                    else np.zeros((0, 2, 3), np.int64)),
            open=open_[gids], faces=faces[gids], any_hidden=any_hidden, scalar=scalar)


def components(values):
    """A field's values as each component's ``(array, stride, offset)``: component
    ``c`` of entry ``g`` at ``array[g * stride + offset]``, read where they are (an
    implicit array's components through ``tack.arrays.ExtractComponent``), as
    `Reading.reader` takes them."""
    from tack.lang.array import SoaArray

    width = arrays.width_of(values) or 1
    if isinstance(values, SoaArray):
        return [(c, 1, 0) for c in values.components]
    if isinstance(values, tack.Array):
        flat = values._scalar_view() if arrays.width_of(values) else values
        return [(flat, width, comp) for comp in range(width)]
    if arrays.width_of(values):
        return [(arrays.ExtractComponent(values, comp), 1, 0) for comp in range(width)]
    return [(values, 1, 0)]


def _scalars(values):
    """A box's field values as flat scalars (a vector's components interleaved), as
    the halo's messages hold them."""
    values = arrays.materialize(values)
    return values._scalar_view() if arrays.width_of(values) else values
