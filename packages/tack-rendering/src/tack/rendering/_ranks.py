# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Volume rendering over MPI ranks: regions, the data each needs, and compositing.

**Regions.** The domain is cut into one box a rank by a kd-tree (``kd_regions``): each
cut across the region's longest axis, on level 0's cells, where the boxes' weight on
either side is in proportion to the ranks each side takes. A box weighs its cells, or,
balanced for a transfer function (``visible_weights``), what a march spends on it: its
active cells the table can show, each by its size squared (the rays that cross it). The regions do not
overlap and the tree orders them for any view (``front_to_back``), so each rank renders
its region alone and the pictures composite in that order: no data moves between
frames.

**What a rank holds.** A region's samples read the tents of cells within a cell (of
their level) of it, so a rank holds every box, of any level, that meets its region
grown by ``_REACH`` cells of the box's level, received once from the ranks that hold
them (``region_boxes``). A finer box meeting that grown region lies in a coarser one
that meets it too, so the boxes held nest, and a coarse cell is refined there where it
is in the whole: the region's samples are the whole hierarchy's. That takes fine boxes
on the coarse level's cells and ratios of at most ``2 * _REACH`` (AMReX's blocking
factors give both); a fine box covering only the far part of a coarse cell, or a ratio
of 5 or more, can lie beyond the reach, and that coarse cell is sampled as unrefined.

**Compositing** (``composite``): direct send. Each rank's picture is nonzero only where
its region projects (``screen_rect``); the image's rows are dealt to the ranks in
bands, each rank sends each band's owner its part of that band, each owner composites
what it receives front to back, and rank 0 gathers the bands. Every message goes
through ``tack.communication``."""

import numpy as np

import tack
from tack import communication as tc
from tack.dataset.by_id import _MASKED
from tack.rendering._amr import _hidden, _refined_by
from tack.rendering._march import _transfer

__all__ = ["box_extents", "composite", "front_to_back", "kd_regions", "measured_weights",
           "region_boxes", "sampled_range", "screen_rect", "visible_weights"]

#: How far a region reaches for the cells whose tents meet it, in cells of each level.
_REACH = 2


def kd_regions(lo, hi, boxes, weights, parts):
    """``(regions, tree)``: ``parts`` boxes ``(lo, hi)`` (integers, level 0's cells)
    cutting ``[lo, hi)``, and the tree that cut them: per node ``(axis, cut, left,
    right)``, a child a node's index or ``-1 - region`` for a leaf; node 0 the root, or
    no node at all for one part. ``boxes`` (``(n, 2, 3)``, in level 0's cells, as
    floats) weigh ``weights`` each, spread evenly over their volume."""
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    boxes = np.asarray(boxes, np.float64).reshape(-1, 2, 3)
    weights = np.asarray(weights, np.float64)
    regions, tree = [], []

    def inside(rlo, rhi):
        # Each box's weight inside the region: its share of its volume there.
        a = np.maximum(boxes[:, 0], rlo)
        b = np.minimum(boxes[:, 1], rhi)
        size = np.prod(np.maximum(boxes[:, 1] - boxes[:, 0], 1e-300), axis=1)
        share = np.prod(np.maximum(b - a, 0), axis=1) / size
        return weights * share, a, b

    def cut(rlo, rhi, n):
        if n == 1:
            regions.append((rlo.copy(), rhi.copy()))
            return -len(regions)
        axis = int(np.argmax(rhi - rlo))
        if rhi[axis] - rlo[axis] < 2:
            raise ValueError(f"the domain is too small to cut into {parts} regions")
        left = n // 2
        w, a, b = inside(rlo, rhi)
        total = w.sum()
        # The cut among the region's inner cell faces whose weight on the near side is
        # nearest its share; a region with no weight halves by length.
        if total > 0:
            c = _nearest_cut(a[:, axis], b[:, axis], w, int(rlo[axis]) + 1,
                             int(rhi[axis]) - 1, total * left / n)
        else:
            c = int(rlo[axis] + (rhi[axis] - rlo[axis]) * left // n)
        node = len(tree)
        tree.append(None)
        mid_hi, mid_lo = rhi.copy(), rlo.copy()
        mid_hi[axis] = c
        mid_lo[axis] = c
        first = cut(rlo, mid_hi, left)
        second = cut(mid_lo, rhi, n - left)
        tree[node] = (axis, c, first, second)
        return node

    cut(lo, hi, int(parts))
    return regions, tree


def _nearest_cut(a, b, w, first, last, share):
    """The integer ``c`` in ``[first, last]`` whose weight below it, of boxes spanning
    ``[a, b)`` along the axis with weight ``w`` spread evenly, is nearest ``share``;
    the lowest such. That weight is piecewise linear in ``c``, bending at the boxes'
    faces, so only the integers either side of a face or of where it reaches
    ``share`` can be nearest: the boxes' faces, not the region's cells, are walked,
    so a region of millions of cells costs what its boxes do."""
    keep = w > 0
    a, b, w = a[keep], b[keep], w[keep]
    slope = w / (b - a)
    # below(x) = sum over a_i <= x of slope_i (x - a_i), less the same over b_i <= x.
    order_a, order_b = np.argsort(a), np.argsort(b)
    sa, sb = a[order_a], b[order_b]
    ka = np.concatenate([[0.0], np.cumsum(slope[order_a])])
    kb = np.concatenate([[0.0], np.cumsum(slope[order_b])])
    ma = np.concatenate([[0.0], np.cumsum((slope * a)[order_a])])
    mb = np.concatenate([[0.0], np.cumsum((slope * b)[order_b])])

    def below(x):
        i = np.searchsorted(sa, x, side="right")
        j = np.searchsorted(sb, x, side="right")
        return x * (ka[i] - kb[j]) - (ma[i] - mb[j])

    faces = np.unique(np.concatenate([a, b]))
    at = below(faces)
    # Where the weight below reaches the share, between two faces (it never falls).
    k = int(np.searchsorted(at, share))
    reach = []
    if 0 < k < len(faces) and at[k] > at[k - 1]:
        reach.append(faces[k - 1] + (share - at[k - 1]) * (faces[k] - faces[k - 1])
                     / (at[k] - at[k - 1]))
    points = np.concatenate([faces, reach])
    candidates = np.unique(np.clip(np.concatenate(
        [np.floor(points), np.ceil(points), [first, last]]), first, last)).astype(np.int64)
    distance = np.abs(below(candidates.astype(np.float64)) - share)
    # Ties (a stretch no box weighs) go to the lowest, within the sums' rounding.
    tied = distance <= distance.min() + 1e-12 * float(w.sum())
    return int(candidates[np.argmax(tied)])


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


@tack.kernel
def _under(acc, frag, ar0, ac0, fcols, rows, cols, width):
    # Front to back: what ``acc`` (a band, ``width`` pixels a row) holds already covers
    # ``frag`` (``rows`` by ``cols`` pixels, ``fcols`` a row) by its opacity, the
    # fragment's first pixel at the band's row ``ar0`` and column ``ac0``.
    for n in range(rows * cols):
        i = n // cols
        j = n - i * cols
        a = (ar0 + i) * width + ac0 + j
        f = frag[i * fcols + j]
        acc[a] = acc[a] + f * (1.0 - acc[a][3])


def _bands(h, size):
    """Each rank's band of rows ``(start, stop)``."""
    edges = np.linspace(0, h, size + 1).round().astype(int)
    return [(int(edges[r]), int(edges[r + 1])) for r in range(size)]


def composite(world, picture, rect, order, size):
    """The ranks' pictures composited, on rank 0 (``None`` on the others): ``picture``
    this rank's ``(h, w, 4)`` premultiplied RGBA, nonzero only in ``rect`` (its
    region's ``screen_rect``), ``order`` the regions (one a rank) nearest first."""
    w, h = (int(v) for v in size)
    me, n = world.rank, world.size
    cpu = tack.device("cpu")
    blocks = tc.Blocks([cpu], world)
    bands = _bands(h, n)
    r0, r1, c0, c1 = rect
    outgoing = {me: {}}
    with cpu:
        for rank, (b0, b1) in enumerate(bands):
            a, z = max(r0, b0), min(r1, b1)
            if a >= z or c0 >= c1:
                continue
            part = np.ascontiguousarray(picture[a:z, c0:c1], np.float32).reshape(-1, 4)
            outgoing[me][rank] = {"rect": tack.array(np.array([a, z, c0, c1], np.int64),
                                                     tack.i64),
                                  "rgba": tack.array(part, tack.vec4(tack.f32))}
    received = blocks.exchange(outgoing)[me]
    b0, b1 = bands[me]
    rank_of_region = {region: k for k, region in enumerate(order)}
    with cpu:
        band = tack.zeros(((b1 - b0) * w,), tack.vec4(tack.f32))
        for source in sorted(received, key=lambda s: rank_of_region[s]):
            message = received[source]
            fa, fz, fc0, fc1 = (int(v) for v in message["rect"].numpy())
            rows, cols = fz - fa, fc1 - fc0
            if rows and cols:
                _under(band, message["rgba"], fa - b0, fc0, cols, rows, cols, w)
        gathered = blocks.exchange({me: {0: {"band": band}}})[me]
    if me != 0:
        return None
    out = np.zeros((h, w, 4), np.float32)
    for rank, (a, z) in enumerate(bands):
        if rank in gathered and z > a:
            out[a:z] = gathered[rank]["band"].numpy().reshape(z - a, w, 4)
    return out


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

    scale = _scales(amr)
    placed = list(amr)
    mine = [[] for _ in range(amr.num_levels)]
    if placed:
        boxes = [box for _, box in placed]
        levels = [level for level, _ in placed]
        cells = np.array([box.num_cells for box in boxes], np.int64)
        sizes = np.array([float(np.mean(scale[level])) ** 2 for level in levels])
        with boxes[0].device:
            values = arrays._joined([arrays.materialize(box.fields[field].values)
                                     for box in boxes])
            marks = arrays._joined([box.ghosts.cells for box in boxes])
            out = tack.empty((len(boxes),), tack.i64)
            span = float(hi) - float(lo)
            _box_counts(values, marks,
                        tack.array(np.concatenate([[0], np.cumsum(cells)]), tack.i64),
                        tack.array(np.asarray(table, np.float32), tack.vec4(tack.f32)),
                        float(lo), 1.0 / span if span > 0 else 0.0, out)
            # Each counted cell by its size squared, on the host in f64.
            weights = out.numpy().astype(np.float64) * sizes + 1e-3 * cells * sizes
        for level, w in zip(levels, weights):
            mine[level].append(float(w))
    gathered = amr.world._allgather(mine)
    return np.concatenate([np.asarray([w for part in gathered for w in part[level]],
                                      np.float64) for level in range(amr.num_levels)])


def box_extents(amr):
    """Every box's ``(lo, hi)`` in level 0's cells, as floats (``(n, 2, 3)``, in
    ``amr.boxes(level)``'s order level by level): what ``kd_regions`` weighs."""
    scale = _scales(amr)
    every = [amr.boxes(level) for level in range(amr.num_levels)]
    lo = np.concatenate([every[level][:, 0] * scale[level] for level in range(amr.num_levels)])
    hi = np.concatenate([every[level][:, 1] * scale[level] for level in range(amr.num_levels)])
    return np.stack([lo, hi], axis=1)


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
    scale = np.ones((amr.num_levels, 3), np.float64)
    for level in range(1, amr.num_levels):
        scale[level] = scale[level - 1] / np.asarray(amr.ratios[level - 1], np.float64)
    return scale


def region_boxes(amr, field, read, weights=None):
    """This rank's region and what it renders it from (collective): ``(region,
    regions, tree, levels)``, the region ``(lo, hi)`` in level 0's cells (``kd_regions``
    over every level's boxes, each weighing its cells or ``weights``, a weight a box in
    ``amr.boxes(level)``'s order level by level), every rank's, the tree, and per
    level the boxes it holds as ``(lo, hi, values, hidden)`` in ``amr.boxes(level)``'s
    order: each box meeting the region grown by ``_REACH`` cells of its level, its
    values (``read(box, field)``, f32 cells x fastest) and which of its cells the input
    hides (``HIDDENCELL``; None for none), received from the rank holding it."""
    world = amr.world
    me = world.rank
    nlevels = amr.num_levels
    scale = _scales(amr)
    every = [amr.boxes(level) for level in range(nlevels)]
    extents = box_extents(amr)
    lo0, hi0 = extents[:, 0], extents[:, 1]
    cells = np.concatenate([np.prod(every[level][:, 1] - every[level][:, 0], axis=1)
                            for level in range(nlevels)])
    dlo, dhi = (np.asarray(c, np.int64) for c in amr.domain)
    regions, tree = kd_regions(dlo, dhi, np.stack([lo0, hi0], axis=1),
                               cells if weights is None else weights, world.size)
    owner, mine = _owners(amr)
    local = [list(level) for level in amr.levels]

    def needed(rank, level):
        rlo, rhi = (np.asarray(v, np.float64) for v in regions[rank])
        grow = _REACH * scale[level]
        blo = every[level][:, 0] * scale[level]
        bhi = every[level][:, 1] * scale[level]
        return np.flatnonzero(np.all((blo < rhi + grow) & (bhi > rlo - grow), axis=1))

    # Every rank finds the same regions, so every rank refuses alike, before any
    # message: a region of the domain level 0 leaves empty would have no hierarchy.
    empty = [rank for rank in range(world.size) if not len(needed(rank, 0))]
    if empty:
        raise ValueError(
            f"region {empty[0]} of the domain, {tuple(int(v) for v in regions[empty[0]][0])} "
            f"to {tuple(int(v) for v in regions[empty[0]][1])} in level 0's cells, has no "
            f"box near it: level 0 covers too little of the domain for {world.size} ranks")

    cpu = tack.device("cpu")
    blocks = tc.Blocks([cpu], world)
    outgoing = {me: {}}
    with cpu:
        for rank in range(world.size):
            ids, values, hidden = [], [], []
            for level in range(nlevels):
                wanted = needed(rank, level)
                wanted = wanted[owner[level][wanted] == me]
                for g in wanted:
                    k = int(np.searchsorted(mine[level], g))
                    ids.append((level, int(g)))
                    values.append(read(local[level][k], field))
                    hidden.append(_hidden(local[level][k], len(values[-1])))
            if ids:
                outgoing[me][rank] = {
                    "ids": tack.array(np.asarray(ids, np.int64).reshape(-1), tack.i64),
                    "values": tack.array(np.concatenate(values).astype(np.float32))}
                if any(h.any() for h in hidden):
                    # The marks go only where a cell is hidden.
                    outgoing[me][rank]["hidden"] = tack.array(
                        np.concatenate(hidden).astype(np.uint8), tack.u8)
    received = blocks.exchange(outgoing)[me]
    held = {}
    for source, message in received.items():
        ids = message["ids"].numpy().reshape(-1, 2)
        values = message["values"].numpy()
        marks = message["hidden"].numpy() != 0 if "hidden" in message else None
        at = 0
        for level, g in ids:
            n = int(np.prod(every[level][g, 1] - every[level][g, 0]))
            held[(int(level), int(g))] = (values[at:at + n],
                                          None if marks is None else marks[at:at + n])
            at += n
    levels = []
    for level in range(nlevels):
        ids = needed(me, level)
        if not len(ids):
            break
        levels.append((every[level][ids, 0], every[level][ids, 1],
                       [held[(level, int(g))][0] for g in ids],
                       [held[(level, int(g))][1] for g in ids]))
    return regions[me], regions, tree, levels


def sampled_range(amr, field, read):
    """The whole hierarchy's value range over the cells a sample can reach, as one
    process's ``_hierarchy`` finds it (collective): each rank's boxes' cells that no
    finer box covers and the input does not hide (``read(box, field)``, the values),
    ``(0.0, 0.0)`` without any. A rank's held boxes cannot tell it: a coarse box
    reaching its region is covered in part by finer boxes that do not."""
    every = [amr.boxes(level) for level in range(amr.num_levels)]
    _, mine = _owners(amr)
    lo, hi = np.inf, -np.inf
    for level, boxes in enumerate(amr.levels):
        ratio = np.asarray(amr.ratios[level] if level < len(amr.ratios) else 1, np.int64)
        finer = every[level + 1] if level + 1 < amr.num_levels else np.zeros((0, 2, 3),
                                                                             np.int64)
        for g, box in zip(mine[level], boxes, strict=True):
            values = read(box, field)
            blo, bhi = every[level][g]
            shown = values[~(_refined_by(blo, bhi, finer, ratio).reshape(-1)
                             | _hidden(box, len(values)))]
            if len(shown):
                lo, hi = min(lo, float(shown.min())), max(hi, float(shown.max()))
    found = [r for r in amr.world._allgather((lo, hi)) if r[0] <= r[1]]
    if not found:
        return 0.0, 0.0
    return min(r[0] for r in found), max(r[1] for r in found)


def lattices(amr):
    """Each level's cell size (``(levels, 3)``) and the origin of level 0's index 0
    (collective), every rank's boxes checked as one process checks them
    (``_amr._lattices``): images, of finite positive cells, their level's, on level 0's
    lattice where the data starts, and each level's cells the coarser level's over the
    ratio. A box that fails raises on every rank alike."""
    from tack.dataset.amr import _lattice

    world = amr.world
    error, mine = None, []
    for level in range(amr.num_levels):
        found = []
        for index, box in enumerate(amr.levels[level]):
            lattice = _lattice(box, 3)
            if lattice is None:
                error = error or (f"the AMR volume renderer takes image boxes; box {index} "
                                  f"of level {level} on rank {world.rank} is not one")
                continue
            found.append((tuple(map(float, lattice[0])), tuple(map(float, lattice[1]))))
        mine.append(found)
    gathered = world._allgather((error, mine))
    errors = [e for e, _ in gathered if e is not None]
    if errors:
        raise TypeError(errors[0])
    every = [[(rank, k, lattice) for rank, (_, part) in enumerate(gathered)
              for k, lattice in enumerate(part[level])] for level in range(amr.num_levels)]
    if any(not level for level in every):
        raise TypeError("the AMR volume renderer takes image boxes")
    # Compared where the data starts, as in one process: level 0's first cell,
    # refined level by level.
    base = np.asarray(amr.boxes(0)[:, 0].min(axis=0), np.int64)
    spacings, origin, start = [], None, None
    for level, boxes in enumerate(every):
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
