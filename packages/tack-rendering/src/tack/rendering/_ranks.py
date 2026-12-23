# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Volume rendering over MPI ranks: regions, the data each needs, and compositing.

**Regions.** The domain is cut into one box a rank by a kd-tree (``kd_regions``, in
``tack.dataset._kd``): each cut across the region's longest axis, on level 0's cells,
where the boxes' weight on either side is in proportion to the ranks each side takes.
A box weighs its cells, whole, on the side of its centre: the regions the readers deal
the boxes by (``tack.dataset._kd.deal``), so a hierarchy read over ranks moves only
the boxes within reach of another region. Or, balanced for a transfer function
(``visible_weights``), what a march spends on it, spread over its volume: its active
cells the table can show, each by its size squared (the rays that cross it). The
regions do not overlap and the tree orders them for any view (``front_to_back``), so each rank renders
its region alone and the pictures composite in that order: no data moves between
frames.

**What a rank holds.** A region's samples read the tents of cells within a cell (of
their level) of it, so a rank holds every box, of any level, that meets its region
grown by ``_REACH`` cells of the box's level, received once from the ranks that hold
them (``region_boxes``). Each source masks its coarse cells against the global child
boxes before exchange, including children outside the receiving region's halo.

**Compositing** (``composite``): the ordered compositor (``_compositor``), radix-kr over
sparse pictures in the regions' visibility order. Each rank's picture is nonzero only
where its region projects (``screen_rect``). Every message goes through
``tack.communication``."""


import numpy as np

import tack
from tack import communication as tc
from tack.dataset._kd import _nearest_cut, kd_regions, level0_extents, scales  # noqa: F401
from tack.dataset.by_id import _MASKED
from tack.dataset.partitioned import agree
from tack.rendering._amr import _cell_scalars, _cell_values, _masked_cells
from tack.rendering._march import _table_range, _transfer, transfer_table

__all__ = ["box_extents", "composite", "front_to_back", "kd_regions", "measured_weights",
           "own_ring", "region_boxes", "ring", "screen_rect", "visible_weights"]

#: How far a region reaches for the cells whose tents meet it, in cells of each level.
_REACH = 2


def _eye(view):
    """The camera's position (``(x, y, z)``) for a perspective ``view``, or ``None``
    with the direction it looks along for an orthographic one."""
    m = np.asarray(view, np.float64)
    rows = m[[0, 1, 3]]
    try:
        return np.linalg.solve(rows[:, :3], -rows[:, 3]), None
    except np.linalg.LinAlgError:
        inverse = np.linalg.inv(m)
        a = inverse @ np.array([0.0, 0.0, 0.0, 1.0])
        b = inverse @ np.array([0.0, 0.0, 1.0, 1.0])
        return None, b[:3] / b[3] - a[:3] / a[3]


def front_to_back(tree, view, origin, spacing):
    """The regions in the order the camera of ``view`` sees them, nearest first: at
    each cut the side holding the camera before the other (the cut in world
    coordinates, level 0's ``origin`` and ``spacing``)."""
    if not tree:
        return [0]
    eye, direction = _eye(view)
    order = []

    def visit(node):
        if node < 0:
            order.append(-1 - node)
            return
        axis, c, first, second = tree[node]
        plane = origin[axis] + c * spacing[axis]
        near_first = (eye[axis] < plane) if eye is not None else (direction[axis] > 0)
        for child in ((first, second) if near_first else (second, first)):
            visit(child)

    visit(0)
    return order


def screen_rect(view, size, bounds):
    """The pixels ``(row0, row1, col0, col1)`` (half open, row 0 at the top) the box
    ``bounds`` ``(x0, x1, y0, y1, z0, z1)`` can cover through ``view``; the whole image
    where a corner is behind the camera."""
    w, h = (int(v) for v in size)
    corners = np.array([[bounds[i], bounds[2 + j], bounds[4 + k], 1.0]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    clip = corners @ np.asarray(view, np.float64).T
    if (clip[:, 3] <= 0).any():
        return 0, h, 0, w
    ndc = clip[:, :2] / clip[:, 3:]
    cols = (ndc[:, 0] + 1) / 2 * w
    rows = (1 - ndc[:, 1]) / 2 * h
    c0, c1 = int(np.floor(cols.min())) - 1, int(np.ceil(cols.max())) + 1
    r0, r1 = int(np.floor(rows.min())) - 1, int(np.ceil(rows.max())) + 1
    r0, r1 = min(max(r0, 0), h), min(max(r1, 0), h)
    c0, c1 = min(max(c0, 0), w), min(max(c1, 0), w)
    return r0, max(r1, r0), c0, max(c1, c0)


def composite(world, picture, rect, order, size, device, stats=None):
    """The ranks' pictures composited, on rank 0 (``None`` on the others): ``picture``
    this rank's premultiplied RGBA (a flat device array of ``w * h`` or ``(h, w, 4)``),
    nonzero only in ``rect`` (its region's ``screen_rect``), ``order`` the regions (one
    a rank) nearest first. The ordered compositor (``_compositor.composite_ordered``)."""
    from tack.rendering._compositor import composite_ordered

    place = list(order).index(world.rank)
    return composite_ordered(world, [(place, picture, rect)], size, device, stats=stats)


@tack.kernel
def _box_counts(values, marks, starts, tf, lo, scale, out):
    # A thread a box: how many of its active cells (no finer box over them, not hidden)
    # the table gives some opacity. Counted in integers, so no device needs f64.
    for b in range(out.shape[0]):
        n = tack.i64(0)
        for c in range(starts[b], starts[b + 1]):
            if (tack.i32(marks[c]) & _MASKED) == 0:
                if _transfer(tf, (values[c] - lo) * scale)[3] > 0.0:
                    n += 1
        out[b] = n


def visible_weights(amr, field, table, lo, hi):
    """Every box's weight for a march of ``table`` over ``[lo, hi]`` (collective, in
    ``amr.boxes(level)``'s order level by level): its active cells the table can show,
    each by its cell size squared in level 0's cells, plus a thousandth of its cells so
    that a region the table hides still divides. Counted on each box's rank in one
    launch."""
    from tack import arrays
    from tack.dataset.amr import _by_device

    def local():
        tf = transfer_table(table)
        low, high = _table_range(lo, hi)
        scale = _scales(amr)
        placed = list(amr)
        boxes = [box for _, box in placed]
        counts = np.empty(len(boxes), np.int64)
        for device, indices in _by_device(boxes):
            with device:
                held = [boxes[k] for k in indices]
                parts = [_cell_scalars(box, field) for box in held]
                parts = [v if v.dtype == tack.f32 else v.astype(tack.f32) for v in parts]
                marks = [box.ghosts.cells for box in held]
                starts = np.cumsum([0, *(b.num_cells for b in held)], dtype=np.int64)
                out = tack.empty((len(held),), tack.i64)
                _box_counts(arrays._joined(parts), arrays._joined(marks), tack.array(starts),
                            tack.array(tf, tack.vec4(tack.f32)), low, 1.0 / (high - low), out)
                counts[indices] = out.numpy()
        mine = [[] for _ in range(amr.num_levels)]
        for (level, box), count in zip(placed, counts, strict=True):
            size = float(np.mean(scale[level]))
            mine[level].append((float(count) + 1e-3 * box.num_cells) * size**2)
        return mine

    gathered = agree(amr.world, local)
    return np.concatenate([np.asarray([w for part in gathered for w in part[level]],
                                      np.float64) for level in range(amr.num_levels)])


def box_extents(amr):
    """Every box's ``(lo, hi)`` in level 0's cells, as floats (``(n, 2, 3)``, in
    ``amr.boxes(level)``'s order level by level): what ``kd_regions`` weighs
    (``tack.dataset._kd.level0_extents``, as the readers find it)."""
    return level0_extents([amr.boxes(level) for level in range(amr.num_levels)],
                          amr.ratios)


def measured_weights(extents, weights, regions, times):
    """``weights`` (a box's each, over ``extents``) corrected by what each region took:
    a box's weight in each region it meets (its share of its volume there) scaled by
    that region's time over its weight, so a region that took longer than its weight
    said weighs more when the domain is cut again."""
    extents = np.asarray(extents, np.float64)
    weights = np.asarray(weights, np.float64)
    size = np.prod(np.maximum(extents[:, 1] - extents[:, 0], 1e-300), axis=1)
    shares = []
    for rlo, rhi in regions:
        a = np.maximum(extents[:, 0], rlo)
        b = np.minimum(extents[:, 1], rhi)
        shares.append(np.prod(np.maximum(b - a, 0), axis=1) / size)
    shares = np.stack(shares, axis=1)                   # (boxes, regions)
    held = (weights[:, None] * shares).sum(axis=0)
    times = np.asarray(times, np.float64)
    rate = np.where(held > 0, times / np.where(held > 0, held, 1.0), 0.0)
    if not (rate > 0).any():
        return weights
    rate = np.where(rate > 0, rate, rate[rate > 0].mean())
    return (weights[:, None] * shares * rate[None, :]).sum(axis=1)


def _owners(amr):
    """Each box's rank, level by level in ``amr.boxes(level)``'s order (each level's
    boxes rank by rank), and this rank's boxes' places in that order."""
    counts = amr.world._allgather([len(list(level)) for level in amr.levels])
    owner, mine = [], []
    for level in range(amr.num_levels):
        start = 0
        level_owner = []
        for rank, part in enumerate(counts):
            level_owner.extend([rank] * part[level])
            if rank == amr.world.rank:
                mine.append(np.arange(start, start + part[level]))
            start += part[level]
        owner.append(np.asarray(level_owner, np.int64))
    return owner, mine


def _scales(amr):
    """Per level the size of its cells in level 0's (``(levels, 3)``, floats)."""
    return scales(amr.ratios, amr.num_levels)


def level0_regions(cuts, origin, spacing):
    """A ``Cuts``' regions in level 0's cells, ``(lo, hi)`` each (floats; whole where a
    plane lies on a cell face to within rounding, as a hierarchy's ``kd_cuts`` puts
    them), from level 0's lattice ``origin`` and ``spacing``."""
    origin = np.asarray(origin, np.float64)
    spacing = np.asarray(spacing, np.float64)
    out = []
    for box in cuts.regions:
        corners = (np.asarray(box, np.float64).reshape(3, 2).T - origin) / spacing
        whole = np.rint(corners)
        near = np.abs(corners - whole) <= 1e-9 * np.maximum(1.0, np.abs(whole))
        corners = np.where(near, whole, corners)
        out.append((corners[0], corners[1]))
    return out


def region_boxes(amr, field, device, regions):
    """This rank's region and what it renders it from (collective): ``(region, levels,
    value_range)``, the region ``(lo, hi)`` in level 0's cells (this rank's of
    ``regions``, every rank's), and per level the boxes it holds as ``(lo, hi, values,
    masked)`` in ``amr.boxes(level)``'s order: each box meeting the region grown by
    ``_REACH`` cells of its level, its scalar values and hidden or refined cells,
    received from its owner wherever it is (the ring). The value range covers all
    sampled cells across the ranks."""
    world = amr.world
    scale = _scales(amr)
    every = [amr.boxes(level) for level in range(amr.num_levels)]

    def needed(rank, level):
        rlo, rhi = (np.asarray(v, np.float64) for v in regions[rank])
        grow = _REACH * scale[level]
        blo = every[level][:, 0] * scale[level]
        bhi = every[level][:, 1] * scale[level]
        ids = np.flatnonzero(np.all((blo < rhi + grow) & (bhi > rlo - grow), axis=1))
        # Each box's part within the region grown by the reach, in its level's cells:
        # all a sample in the region reads of it.
        wlo = np.floor(rlo / scale[level]).astype(np.int64) - _REACH
        whi = np.ceil(rhi / scale[level]).astype(np.int64) + _REACH
        boxes = every[level][ids]
        windows = np.stack([np.maximum(boxes[:, 0], wlo), np.minimum(boxes[:, 1], whi)],
                           axis=1)
        return ids, windows

    # Every rank finds the same regions, so every rank refuses alike, before any
    # message: a region of the domain level 0 leaves empty would have no hierarchy.
    empty = [rank for rank in range(world.size) if not len(needed(rank, 0)[0])]
    if empty:
        raise ValueError(
            f"region {empty[0]} of the domain, {tuple(int(v) for v in regions[empty[0]][0])} "
            f"to {tuple(int(v) for v in regions[empty[0]][1])} in level 0's cells, has no "
            f"box near it: level 0 covers too little of the domain for {world.size} ranks")
    levels, value_range, _ = ring(amr, field, device, needed)
    return regions[world.rank], levels, value_range


def own_ring(amr, field, device):
    """What a rank renders its own boxes from, where they are (collective): ``(levels,
    value_range, owned)``, as ``ring`` gives them: its own boxes, and of every other
    rank's box within a tent's reach of one of its leaves (a cell of its own boxes no
    finer box covers) the part within ``_REACH`` cells of that box's level of the
    own box; ``owned`` this rank's boxes among them."""
    from tack.dataset.algorithms._amr_advection import _Boxes, _finest, _halo_pairs

    nlevels = amr.num_levels
    every = [amr.boxes(level) for level in range(nlevels)]
    placed = list(amr)
    boxes = [box for _, box in placed]
    every_box = amr.__dict__.get("_advection_boxes")
    if every_box is None:
        dtype = boxes[0].dtype if boxes else tack.f32
        every_box = amr._advection_boxes = _Boxes(amr, boxes, placed, dtype, device)
    owner = every_box.owner
    scale, level_of, lo, hi = _finest(amr)
    # Pairs (own box, another rank's box) near a leaf of the own box, by the levels'
    # bins on the device: grown by the reach in level 0's cells, the most a tent of any
    # level reaches.
    widths = [_REACH * int(scale[0].max() // scale[level].max()) for level in range(nlevels)]
    with device:
        first, second = _halo_pairs(amr, owner, widths, every_box.search)
    # Each pair's part of the other box: within the reach in that box's level's cells.
    s2 = scale[level_of[second]]
    meet_lo = np.maximum(lo[first] - _REACH * s2, lo[second]) // s2
    meet_hi = -(-np.minimum(hi[first] + _REACH * s2, hi[second]) // s2)
    # The search reached in level 0's cells; a finer box it found may lie past the
    # reach in its own cells.
    met = np.all(meet_lo < meet_hi, axis=1)
    first, second = first[met], second[met]
    meet_lo, meet_hi = meet_lo[met], meet_hi[met]
    keys, at = np.unique(owner[first] * len(owner) + second, return_inverse=True)
    part_lo = np.full((len(keys), 3), np.iinfo(np.int64).max, np.int64)
    part_hi = np.full((len(keys), 3), np.iinfo(np.int64).min, np.int64)
    np.minimum.at(part_lo, at, meet_lo)
    np.maximum.at(part_hi, at, meet_hi)
    rank_of, box_of = keys // len(owner), keys % len(owner)
    starts = np.concatenate([[0], np.cumsum([len(b) for b in every])])
    owned_by = [np.asarray(owner[starts[level]:starts[level + 1]]) for level in range(nlevels)]

    def needed(rank, level):
        own = np.flatnonzero(owned_by[level] == rank)
        here = (rank_of == rank) & (box_of >= starts[level]) & (box_of < starts[level + 1])
        ids = np.concatenate([own, box_of[here] - starts[level]])
        windows = np.concatenate([every[level][own],
                                  np.stack([part_lo[here], part_hi[here]], axis=1)])
        order = np.argsort(ids, kind="stable")
        return ids[order], windows[order]

    return ring(amr, field, device, needed)


def ring(amr, field, device, needed):
    """The boxes each rank needs (``needed(rank, level)``: indices into
    ``amr.boxes(level)`` and each box's window, the part of it needed, ``(n, 2, 3)``
    in its level's cells), the windows sent once from their owners (collective):
    ``(levels, value_range, owned)``, per level this rank's as ``(lo, hi, values,
    masked)`` of the windows in ``amr.boxes(level)``'s order, the range of every
    rank's sampled cells, and per level which of them are this rank's own boxes."""
    world = amr.world
    me = world.rank
    nlevels = amr.num_levels
    every = [amr.boxes(level) for level in range(nlevels)]
    owner, mine = _owners(amr)

    # Read each source box once and classify it against every child box.
    # Share only the range and validation outcome in this collective.
    sources = {}

    def read_local():
        low, high = np.inf, -np.inf
        for level, pieces in enumerate(amr.levels):
            children = every[level + 1] if level + 1 < nlevels else ()
            ratio = amr.ratios[level] if len(children) else 1
            for g, box in zip(mine[level], pieces, strict=True):
                with box.device:
                    values = _cell_values(box, field)
                    mask = _masked_cells(box, *every[level][g], children, ratio)
                sources[level, g] = (values, mask)
                shown = values[~mask]
                if len(shown):
                    low, high = min(low, float(shown.min())), max(high, float(shown.max()))
        return low, high

    ranges = [(lo, hi) for lo, hi in agree(world, read_local) if lo <= hi]
    value_range = (min(r[0] for r in ranges), max(r[1] for r in ranges)) if ranges else (0.0, 0.0)
    blocks = tc.Blocks([device], world)
    outgoing = {me: {}}
    held = {}
    def window(key, wlo, whi):
        """A source box's values and mask in its window, cells x fastest. Level 0's
        boxes go whole: the sampler measures every level from the first cell of the
        level-0 boxes it is given, so trimming them would move its coordinates (and
        their f32 rounding), and level 0 is the least of a hierarchy's cells."""
        level, g = key
        blo, bhi = every[level][g]
        if level == 0:
            wlo, whi = blo, bhi
        values, mask = sources[key]
        if np.array_equal(wlo, blo) and np.array_equal(whi, bhi):
            return values, mask
        dims = (bhi - blo)[::-1]
        cut = tuple(slice(int(a - b), int(c - b)) for a, b, c in
                    zip(wlo[::-1], blo[::-1], whi[::-1]))
        return (values.reshape(dims)[cut].reshape(-1),
                mask.reshape(dims)[cut].reshape(-1))

    wanted_by = {rank: [needed(rank, level) for level in range(nlevels)]
                 for rank in range(world.size)}
    with device:
        for rank in range(world.size):
            entries = []
            for level, (ids, windows) in enumerate(wanted_by[rank]):
                for g, (wlo, whi) in zip(ids, windows):
                    if owner[level][g] == me:
                        if level == 0:
                            wlo, whi = every[level][g]
                        entries.append(((level, int(g)), wlo, whi))
            if rank == me:
                # These boxes are already on this host. Sending them via a GPU
                # would upload and immediately download the entire local share.
                held.update((key, window(key, wlo, whi)) for key, wlo, whi in entries)
            elif entries:
                parts = [window(key, wlo, whi) for key, wlo, whi in entries]
                header = np.array([[*key, *wlo, *whi] for key, wlo, whi in entries], np.int64)
                message = {"ids": tack.array(header.reshape(-1), tack.i64),
                           "values": tack.array(np.concatenate([p[0] for p in parts]))}
                if any(p[1].any() for p in parts):
                    message["masked"] = tack.array(
                        np.concatenate([p[1] for p in parts]).view(np.uint8), tack.u8)
                outgoing[me][rank] = message
    sources.clear()
    received = blocks.exchange(outgoing)[me]
    for message in received.values():
        rows = message["ids"].numpy().reshape(-1, 8)
        values = message["values"].numpy()
        marks = message["masked"].numpy() != 0 if "masked" in message else None
        at = 0
        for level, g, *corners in rows:
            n = int(np.prod(np.asarray(corners[3:]) - np.asarray(corners[:3])))
            held[(int(level), int(g))] = (values[at:at + n],
                                          None if marks is None else marks[at:at + n])
            at += n
    levels, owned = [], []
    for level in range(nlevels):
        ids, windows = wanted_by[me][level]
        if not len(ids):
            break
        if level == 0:
            windows = every[level][ids]
        levels.append((windows[:, 0], windows[:, 1],
                       [held[(level, int(g))][0] for g in ids],
                       [held[(level, int(g))][1] for g in ids]))
        owned.append(owner[level][ids] == me)
    return levels, value_range, owned


def lattices(amr):
    """Each level's cell size (``(levels, 3)``) and the origin of level 0's index 0
    (collective), every rank's boxes checked as one process checks them
    (``_amr._lattices``): images, of finite positive cells, their level's, on level 0's
    lattice where the data starts, and each level's cells the coarser level's over the
    ratio. A box that fails raises on every rank alike."""
    from tack.dataset.amr import _lattice

    world = amr.world

    def local():
        mine = []
        for level, pieces in enumerate(amr.levels):
            found = []
            for index, box in enumerate(pieces):
                lattice = _lattice(box, 3)
                if lattice is None:
                    raise TypeError(f"the AMR volume renderer takes image boxes; box {index} "
                                    f"of level {level} on rank {world.rank} is not one")
                found.append((tuple(map(float, lattice[0])), tuple(map(float, lattice[1]))))
            mine.append(found)
        return mine

    gathered = agree(world, local)
    every = [[(rank, k, lattice) for rank, part in enumerate(gathered)
              for k, lattice in enumerate(part[level])] for level in range(amr.num_levels)]
    # Compared where the data starts, as in one process: level 0's first cell,
    # refined level by level.
    base = np.asarray(amr.boxes(0)[:, 0].min(axis=0), np.int64)
    spacings, origin, start = [], None, None
    for level, boxes in enumerate(every):
        if not boxes:  # Proper nesting leaves all finer levels empty too.
            break
        spacing = np.array([lattice[0] for _, _, lattice in boxes], np.float64)
        corner = np.array([lattice[1] for _, _, lattice in boxes], np.float64)

        def where(k, boxes=boxes, level=level):
            return f"box {boxes[k][1]} of level {level} on rank {boxes[k][0]}"

        bad = ~(np.isfinite(spacing).all(axis=1) & (spacing > 0).all(axis=1))
        if bad.any():
            k = int(np.argmax(bad))
            raise ValueError(f"{where(k)} has a cell size of {tuple(spacing[k])}")
        size = spacing[0]
        off = ~np.isclose(spacing, size, rtol=1e-6, atol=0.0).all(axis=1)
        if off.any():
            k = int(np.argmax(off))
            raise ValueError(f"{where(k)} has cells of {tuple(spacing[k])}, its level "
                             f"{tuple(size)}")
        if level:
            base = base * np.asarray(amr.ratios[level - 1], np.int64)
        at = corner + np.asarray(base, np.float64) * spacing
        if origin is None:
            origin, start = corner[0], at[0]
        moved = (np.abs(at - start) > 1e-3 * spacing).any(axis=1)
        if moved.any():
            k = int(np.argmax(moved))
            raise ValueError(f"{where(k)} is off the hierarchy's lattice: the data's first "
                             f"cell is at {tuple(at[k])} on it, at {tuple(start)} on level 0's")
        if spacings:
            ratio = np.asarray(amr.ratios[level - 1], np.float64)
            if not np.allclose(size * ratio, spacings[-1], rtol=1e-6, atol=0.0):
                raise ValueError(f"level {level}'s cells {tuple(size)} are not level "
                                 f"{level - 1}'s {tuple(spacings[-1])} over the ratio "
                                 f"{tuple(ratio)}")
        spacings.append(size)
    return np.asarray(spacings, np.float64), np.asarray(origin, np.float64)
