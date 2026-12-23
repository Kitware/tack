# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The ordered compositor: pictures of pieces in one visibility order, over ranks.

Every renderer over ranks (AMR's kd regions, redistributed meshes, an octree
rank's boxes) gives this rank's pieces, each ``(place, picture, rect)``: its
place in one visibility order over every rank's pieces (0 nearest), its
premultiplied RGBA picture of the whole view, and the pixels it can cover. Or,
for opaque geometry, a depth with each (``mode="zbuffer"``), nearest wins.

What it takes from IceT (``ThirdParty/IceT`` in ParaView):

- **Sparse images.** A picture travels as the tiles (``_TILE`` pixels along
  the rows) where it is not empty, and two sparse pictures composite without
  being made dense: the union of their tiles, each pixel blended where both
  have it. Empty is transparent (blend) or at depth 1 or more (z-buffer).
- **Radix-k, with remainders (radix-kr).** The participants, in visibility
  order, form groups of at most ``k`` (8) a round; each member keeps one part
  of its group's image and receives that part from the others. A count with a
  prime factor above 7 folds its remainder first: each of the first ``r``
  pairs of neighbours in the order sends its back member's whole image to the
  front one, which goes on alone. A round of ``k`` participants is direct
  send; eight or fewer are one round.
- **Order by adjacency.** A round's members hold neighbouring ranges of the
  order, so each part composites front to back in member order: exact for
  any count. Parts are composited as they arrive (``Blocks.arrivals``),
  neighbouring ranges joined as both are there.
- **Interlacing.** The tiles are dealt to positions in bit-reversed order, and
  the parts are ranges of positions, so every part samples the whole view and
  the busy middle of a picture is shared out. Never undone: the collection
  places each tile where it belongs.
- **Transparent background** while compositing; the caller applies its own.

Beyond IceT: every step is a Tack kernel on the renderer's device, messages
go through ``tack.communication`` (GPU-aware where the world is), and the
collection is sparse too, to rank 0 or to every rank (``to="all"``: the
composited depth every rank's rays end at).

**Participants.** A rank's pieces at consecutive places merge on the rank
first into one participant; pieces at places apart are participants of their
own, so pieces interleaved with other ranks' (an octree's boxes in situ)
stay on radix-k. A rank with no pieces takes part with an empty picture at
the back of the order, sharing the compositing; in z-buffer mode every rank's
pieces merge into one (nearest wins in any order).
"""

import time

import numpy as np

import tack
from tack import communication as tc
from tack.algorithms.scan import exclusive_scan
from tack.rendering._march import OPAQUE

__all__ = ["composite_ordered", "composite_reentrant"]

#: Pixels a tile, along the rows: the unit of a sparse picture.
_TILE = 64
#: The most members a group of radix-k takes a round (IceT's ``MAGIC_K``).
_K = 8
#: Primes a group's size is made of: a count with a larger factor folds.
_SMALL_PRIMES = (2, 3, 5, 7)


# -- kernels -------------------------------------------------------------------

@tack.func
def _at(p, npix, width, r0, c0, pw, ph):
    # The view's pixel ``p`` in a picture of ``pw`` by ``ph`` pixels whose first is the
    # view's row ``r0``, column ``c0`` (the whole view, or a piece's rect): its index,
    # or -1 outside it (or past the view's end).
    out = tack.i64(-1)
    if p < npix:
        row = p // width
        col = p - row * width
        if row >= r0 and row < r0 + ph and col >= c0 and col < c0 + pw:
            out = (row - r0) * pw + (col - c0)
    return out


@tack.kernel
def _gather_rgba(picture, tiles, tile, npix, width, r0, c0, pw, ph, out, active):
    # A sparse picture's tiles from a dense one (the view's, or cropped to a rect):
    # pixel ``n`` of the gathered ``tiles``, transparent outside the picture; a tile
    # with any light on.
    for n in range(out.shape[0]):
        t = n // tile
        at = _at(tiles[t] * tile + (n - t * tile), npix, width, r0, c0, pw, ph)
        c = tack.vec4(0.0)
        if at >= 0:
            c = picture[at]
        out[n] = c
        if c[0] + c[1] + c[2] + c[3] > 0.0:
            tack.atomic_max(active, t, 1)


@tack.kernel
def _gather_depth(picture, depth, tiles, tile, npix, width, r0, c0, pw, ph, out, zout,
                  active):
    # As ``_gather_rgba``, with a depth a pixel: empty at 1 or more.
    for n in range(out.shape[0]):
        t = n // tile
        at = _at(tiles[t] * tile + (n - t * tile), npix, width, r0, c0, pw, ph)
        c = tack.vec4(0.0)
        z = 1.0
        if at >= 0:
            c = picture[at]
            z = depth[at]
        out[n] = c
        zout[n] = z
        if z < 1.0:
            tack.atomic_max(active, t, 1)


@tack.kernel
def _take(src, picks, tile, out):
    # The tiles ``picks`` of a sparse picture's pixels (or depths), in that order.
    for n in range(out.shape[0]):
        t = n // tile
        out[n] = src[picks[t] * tile + (n - t * tile)]


@tack.kernel
def _over(a, ia, b, ib, tile, out):
    # ``a`` over ``b`` on the union of their tiles: ``ia``/``ib`` each output
    # tile's in theirs, or -1.
    for n in range(out.shape[0]):
        t = n // tile
        j = n - t * tile
        f = tack.vec4(0.0)
        g = tack.vec4(0.0)
        if ia[t] >= 0:
            f = a[ia[t] * tile + j]
        if ib[t] >= 0:
            g = b[ib[t] * tile + j]
        out[n] = f + g * (1.0 - f[3])


@tack.kernel
def _nearer(a, za, ia, b, zb, ib, tile, out, zout):
    # The nearer of ``a`` and ``b`` a pixel, ``a`` on a tie.
    for n in range(out.shape[0]):
        t = n // tile
        j = n - t * tile
        f = tack.vec4(0.0)
        fz = 1.0
        if ia[t] >= 0:
            f = a[ia[t] * tile + j]
            fz = za[ia[t] * tile + j]
        g = tack.vec4(0.0)
        gz = 1.0
        if ib[t] >= 0:
            g = b[ib[t] * tile + j]
            gz = zb[ib[t] * tile + j]
        if gz < fz:
            out[n] = g
            zout[n] = gz
        else:
            out[n] = f
            zout[n] = fz


# -- sparse pictures -------------------------------------------------------------

class _Layout:
    """A view's tiles and their positions: ``perm[position]`` is a tile, positions
    in bit-reversed order of the tiles where interlaced, ``where[tile]`` its
    position."""

    def __init__(self, size, tile, interlace):
        self.w, self.h = (int(v) for v in size)
        self.npix = self.w * self.h
        self.tile = int(tile)
        self.count = max(-(-self.npix // self.tile), 1)
        tiles = np.arange(self.count, dtype=np.int64)
        if interlace and self.count > 1:
            bits = (self.count - 1).bit_length()
            reversed_ = np.zeros_like(tiles)
            for b in range(bits):
                reversed_ |= ((tiles >> b) & 1) << (bits - 1 - b)
            self.perm = np.argsort(reversed_, kind="stable")
        else:
            self.perm = tiles
        self.where = np.empty_like(self.perm)
        self.where[self.perm] = tiles

    def tiles_of(self, rect):
        """The tiles the rows ``rect`` ``(row0, row1, col0, col1)`` touch."""
        if rect is None:
            return np.arange(self.count, dtype=np.int64)
        r0, r1, c0, c1 = (int(v) for v in rect)
        r0, r1 = max(r0, 0), min(r1, self.h)
        c0, c1 = max(c0, 0), min(c1, self.w)
        if r0 >= r1 or c0 >= c1:
            return np.zeros(0, np.int64)
        rows = np.arange(r0, r1, dtype=np.int64)
        first = (rows * self.w + c0) // self.tile
        last = (rows * self.w + c1 - 1) // self.tile + 1
        marks = np.zeros(self.count + 1, np.int64)
        np.add.at(marks, first, 1)
        np.add.at(marks, last, -1)
        return np.flatnonzero(np.cumsum(marks[:-1]) > 0).astype(np.int64)


class _Sparse:
    """A sparse picture: its tiles' positions (host, ascending), their pixels and,
    in z-buffer mode, depths (device, ``tile`` a position)."""

    __slots__ = ("depth", "pos", "rgba")

    def __init__(self, pos, rgba, depth=None):
        self.pos, self.rgba, self.depth = pos, rgba, depth

    @classmethod
    def empty(cls, zmode):
        return cls(np.zeros(0, np.int64), tack.empty((0,), tack.vec4(tack.f32)),
                   tack.empty((0,), tack.f32) if zmode else None)

    def message(self):
        out = {"pos": tack.array(self.pos, tack.i64), "rgba": self.rgba}
        if self.depth is not None:
            out["depth"] = self.depth
        return out

    @classmethod
    def received(cls, message):
        return cls(message["pos"].numpy().astype(np.int64, copy=False), message["rgba"],
                   message.get("depth"))


def _vec4(picture, npix):
    """``picture`` as a flat device array of ``npix`` RGBA."""
    if isinstance(picture, np.ndarray):
        return tack.array(np.ascontiguousarray(picture, np.float32).reshape(npix, 4),
                          tack.vec4(tack.f32))
    return picture


def _flat(depth, npix):
    if isinstance(depth, np.ndarray):
        return tack.array(np.ascontiguousarray(depth, np.float32).reshape(npix), tack.f32)
    return depth


def _pixels(picture):
    """How many RGBA pixels ``picture`` holds (a NumPy ``(..., 4)`` array or a flat
    device array of ``vec4``)."""
    if isinstance(picture, np.ndarray):
        return picture.size // 4
    return len(picture)


def _frame(layout, picture, rect):
    """Where ``picture`` lies in the view: ``(r0, c0, pw, ph)``, the whole view, or
    ``rect`` where the picture holds exactly its pixels (cropped to it)."""
    count = _pixels(picture)
    if count == layout.npix:
        return 0, 0, layout.w, layout.h
    if rect is not None:
        r0, r1, c0, c1 = (int(v) for v in rect)
        if count == (r1 - r0) * (c1 - c0):
            if r0 < 0 or c0 < 0 or r1 > layout.h or c1 > layout.w:
                raise ValueError(f"a picture cropped to its rect needs the rect within the "
                                 f"view; {tuple(rect)} is not in {layout.h} by {layout.w}")
            return r0, c0, c1 - c0, r1 - r0
    raise ValueError(f"a piece's picture holds the view's {layout.npix} pixels, or its "
                     f"rect's; it holds {count}")


def _encoded(layout, picture, rect, depth=None):
    """A dense picture's tiles in ``rect`` that hold anything, as a sparse one; the
    picture the whole view's, or cropped to ``rect``."""
    zmode = depth is not None
    r0, c0, pw, ph = _frame(layout, picture, rect)
    tiles = layout.tiles_of(rect)
    if not len(tiles):
        return _Sparse.empty(zmode)
    pos = np.sort(layout.where[tiles])
    tiles = tack.array(layout.perm[pos], tack.i64)
    n = len(pos) * layout.tile
    rgba = tack.empty((n,), tack.vec4(tack.f32))
    active = tack.zeros((len(pos),), tack.i32)
    if zmode:
        z = tack.empty((n,), tack.f32)
        _gather_depth(_vec4(picture, pw * ph), _flat(depth, pw * ph), tiles, layout.tile,
                      layout.npix, layout.w, r0, c0, pw, ph, rgba, z, active)
    else:
        z = None
        _gather_rgba(_vec4(picture, pw * ph), tiles, layout.tile, layout.npix, layout.w,
                     r0, c0, pw, ph, rgba, active)
    kept = np.flatnonzero(active.numpy())
    if len(kept) == len(pos):
        return _Sparse(pos, rgba, z)
    return _picked(_Sparse(pos, rgba, z), kept, layout.tile)


def _picked(image, picks, tile):
    """The tiles ``picks`` (indices into ``image.pos``) of a sparse picture."""
    if len(picks) == len(image.pos):
        return image
    if not len(picks):
        return _Sparse.empty(image.depth is not None)
    at = tack.array(np.asarray(picks, np.int64), tack.i64)
    n = len(picks) * tile
    rgba = tack.empty((n,), tack.vec4(tack.f32))
    _take(image.rgba, at, tile, rgba)
    z = None
    if image.depth is not None:
        z = tack.empty((n,), tack.f32)
        _take(image.depth, at, tile, z)
    return _Sparse(image.pos[picks], rgba, z)


def _part(image, lo, hi, tile):
    """The tiles of a sparse picture at positions ``[lo, hi)``."""
    a, b = np.searchsorted(image.pos, [lo, hi])
    return _picked(image, np.arange(a, b, dtype=np.int64), tile)


def _joined(front, back, tile):
    """``front`` over ``back`` (or the nearer, in z-buffer mode): sparse to sparse."""
    if not len(back.pos):
        return front
    if not len(front.pos):
        return back
    pos = np.union1d(front.pos, back.pos)

    def index(image):
        at = np.searchsorted(image.pos, pos)
        hit = image.pos[np.minimum(at, len(image.pos) - 1)] == pos
        return tack.array(np.where(hit, at, -1).astype(np.int64), tack.i64)

    ia, ib = index(front), index(back)
    n = len(pos) * tile
    rgba = tack.empty((n,), tack.vec4(tack.f32))
    if front.depth is None:
        _over(front.rgba, ia, back.rgba, ib, tile, rgba)
        return _Sparse(pos, rgba)
    z = tack.empty((n,), tack.f32)
    _nearer(front.rgba, front.depth, ia, back.rgba, back.depth, ib, tile, rgba, z)
    return _Sparse(pos, rgba, z)


def _dense(layout, parts, zmode):
    """The view from disjoint sparse parts: ``(h, w, 4)`` RGBA, and ``(h, w)`` depth
    (1 where empty) in z-buffer mode. Placed on the host from the parts' tiles alone,
    so a GPU reads back what holds anything, not the whole view."""
    rgba = np.zeros((layout.count, layout.tile, 4), np.float32)
    z = np.ones((layout.count, layout.tile), np.float32) if zmode else None
    for image in parts:
        if not len(image.pos):
            continue
        tiles = layout.perm[image.pos]
        rgba[tiles] = image.rgba.numpy().reshape(-1, layout.tile, 4)
        if zmode:
            z[tiles] = image.depth.numpy().reshape(-1, layout.tile)
    picture = rgba.reshape(-1, 4)[:layout.npix].reshape(layout.h, layout.w, 4)
    if not zmode:
        return picture
    return picture, z.reshape(-1)[:layout.npix].reshape(layout.h, layout.w)


_layouts = {}


def _layout(size, tile, interlace):
    """The ``_Layout`` of a view, kept: a renderer composites one size frame after
    frame."""
    key = (int(size[0]), int(size[1]), int(tile), bool(interlace))
    if key not in _layouts:
        if len(_layouts) > 16:
            _layouts.clear()
        _layouts[key] = _Layout(size, tile, interlace)
    return _layouts[key]


# -- the schedule ----------------------------------------------------------------

def _smooth(n):
    """The largest count at most ``n`` made only of ``_SMALL_PRIMES``."""
    for m in range(n, 0, -1):
        rest = m
        for p in _SMALL_PRIMES:
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return m
    return 1


def _factors(n, k=_K):
    """``n`` (made of small primes) as group sizes of at most ``k``, largest first."""
    primes = []
    for p in reversed(_SMALL_PRIMES):
        while n % p == 0:
            primes.append(p)
            n //= p
    groups = []
    for p in primes:
        for i, g in enumerate(groups):
            if g * p <= k:
                groups[i] = g * p
                break
        else:
            groups.append(p)
    return sorted(groups, reverse=True)


def _schedule(count, k=_K):
    """Radix-kr over ``count`` participants in visibility order: the folded pairs
    ``r`` (participant ``2u + 1`` sends its picture to ``2u``), each unit's
    participant, and the rounds' group sizes."""
    units = _smooth(count)
    r = count - units
    members = [2 * u if u < r else u + r for u in range(units)]
    return r, members, _factors(units, k) if units > 1 else []


# -- the compositor --------------------------------------------------------------

def composite_ordered(world, pieces, size, device, mode="blend", to=0, interlace=True,
                      tile=_TILE, stats=None, merge=True):
    """Composites every rank's pieces in one visibility order (collective).

    Parameters
    ----------
    world : tack.communication.World
        The ranks; every rank calls, with or without pieces.
    pieces : list of tuple
        This rank's pieces, each ``(place, picture, rect)``, or in z-buffer mode
        ``(place, picture, rect, depth)``: its place in the visibility order (an
        integer, every rank's distinct, 0 nearest), its premultiplied RGBA picture
        of the whole view (a flat device array of ``w * h`` ``vec4`` or an
        ``(h, w, 4)`` NumPy array) or of its rect alone (``(row1 - row0) * (col1 -
        col0)`` pixels, rows of ``col1 - col0``), the pixels it can cover ``(row0,
        row1, col0, col1)`` (half open, row 0 at the top; ``None`` for all, and
        within the view for a cropped picture), and its depth (as its picture, f32,
        1 where empty).
    size : tuple of (int, int)
        The view's ``(w, h)``.
    device : tack.Device
        Where the compositing runs.
    mode : str, optional
        ``"blend"`` (default): front to back in order. ``"zbuffer"``: the nearest
        a pixel, the front participant's on a tie.
    to : int or str, optional
        The rank that gets the picture (default 0), or ``"all"``.
    interlace : bool, optional
        Deal tiles to parts in bit-reversed order (default ``True``).
    tile : int, optional
        Pixels a tile (default 64).
    stats : dict, optional
        Filled with the phases' times (ms), the rounds and the bytes this rank
        sent to others.
    merge : bool, optional
        Merge a rank's pieces at consecutive places before compositing (default
        ``True``); ``False`` makes every piece a participant of its own.

    Returns
    -------
    numpy.ndarray or tuple or None
        The ``(h, w, 4)`` premultiplied RGBA on the receiving rank(s), with the
        ``(h, w)`` depth in z-buffer mode; ``None`` elsewhere.

    Raises
    ------
    ValueError
        If ``mode`` or ``to`` is unknown, or two pieces share a place.
    """
    if mode not in ("blend", "zbuffer"):
        raise ValueError(f"mode is 'blend' or 'zbuffer', not {mode!r}")
    if not (to == "all" or (isinstance(to, (int, np.integer)) and 0 <= to < world.size)):
        raise ValueError(f"to is a rank or 'all', not {to!r}")
    zmode = mode == "zbuffer"
    w, h = (int(v) for v in size)
    layout = _layout((w, h), tile, interlace)
    timings = {} if stats is None else stats
    timings["sent_bytes"] = 0
    t0 = time.perf_counter()

    # This rank's participants: runs of consecutive places (all its pieces, in
    # z-buffer mode), each merged here; an empty one if it has no pieces.
    pieces = sorted(pieces, key=lambda piece: piece[0])
    runs = []
    for piece in pieces:
        if runs and merge and (zmode or piece[0] == runs[-1][-1][0] + 1):
            runs[-1].append(piece)
        else:
            runs.append([piece])
    with device:
        mine = []
        for run in runs:
            image = None
            for piece in run:
                encoded = _encoded(layout, piece[1], piece[2], piece[3] if zmode else None)
                image = encoded if image is None else _joined(image, encoded, layout.tile)
            mine.append((run[0][0], image))
        if not mine:
            mine.append((None, _Sparse.empty(zmode)))
    timings["encode_ms"] = 1000 * (time.perf_counter() - t0)

    blocks = tc.Blocks([device] * len(mine), world)
    firsts = blocks.all_gather({g: place for g, (place, _) in zip(blocks.local, mine)})
    every = blocks.all_gather({g: [piece[0] for piece in pieces] if g == blocks.local.start
                               else [] for g in blocks.local})
    flat = [p for part in every for p in part]
    if len(set(flat)) != len(flat):
        raise ValueError("two pieces share a place in the visibility order")
    # Participants in visibility order, the empty ones at the back.
    order = sorted(range(blocks.count),
                   key=lambda g: (firsts[g] is None, -1 if firsts[g] is None else firsts[g], g))
    images = {g: image for g, (_, image) in zip(blocks.local, mine)}
    ops = _Ops(join=lambda front, back: _joined(front, back, layout.tile),
               part=lambda image, lo, hi: _part(image, lo, hi, layout.tile),
               received=_Sparse.received, finished=lambda image: image)
    return _radix_kr(world, blocks, order, images, layout, ops, to, zmode, timings)


class _Ops:
    """What radix-k does with a kind of sparse picture: ``join(front, back)``,
    ``part(image, lo, hi)`` (its tiles at positions ``[lo, hi)``),
    ``received(message)`` (an image from ``image.message()``) and ``finished(image)``
    (the ``_Sparse`` picture it composites to)."""

    def __init__(self, join, part, received, finished):
        self.join, self.part, self.received, self.finished = join, part, received, finished


def _radix_kr(world, blocks, order, images, layout, ops, to, zmode, timings):
    """Radix-kr over the participants ``order`` (blocks, front first), each block's
    image in ``images``, and the collection to ``to``: the dense picture there."""
    def send(outgoing, sources):
        for parts in outgoing.values():
            for destination, message in parts.items():
                if blocks.rank_of(destination) != world.rank:
                    timings["sent_bytes"] += sum(a.nbytes for a in message.values())
        return blocks.arrivals(outgoing, sources)

    device = blocks.device(blocks.local.start)
    t1 = time.perf_counter()
    folds, units, groups = _schedule(blocks.count)
    with device:
        # The remainder: each folded pair's back member gives its front its picture.
        outgoing, sources = {}, {}
        for u in range(folds):
            front, back = order[2 * u], order[2 * u + 1]
            if back in images:
                outgoing[back] = {front: images[back].message()}
            if front in images:
                sources[front] = [back]
        for destination, _, message in send(outgoing, sources):
            images[destination] = ops.join(images[destination], ops.received(message))
        # The rounds: unit ``u``'s digits, its range of positions, its group.
        unit_of = {order[v]: u for u, v in enumerate(units)}
        ranges = dict.fromkeys(unit_of, (0, layout.count))
        stride = 1
        for k in groups:
            outgoing, sources, kept = {}, {}, {}
            for g in blocks.local:
                if g not in unit_of:
                    continue
                u = unit_of[g]
                digit = (u // stride) % k
                lo, hi = ranges[g]
                edges = [lo + (hi - lo) * j // k for j in range(k + 1)]
                partners = {j: order[units[u + (j - digit) * stride]] for j in range(k)}
                outgoing[g] = {}
                for j, partner in partners.items():
                    if j != digit:
                        outgoing[g][partner] = ops.part(images[g], edges[j],
                                                        edges[j + 1]).message()
                sources[g] = [p for j, p in partners.items() if j != digit]
                kept[g] = (digit, ops.part(images[g], edges[digit], edges[digit + 1]),
                           {p: j for j, p in partners.items()})
                ranges[g] = (edges[digit], edges[digit + 1])
            spans = {g: {} for g in kept}
            for g, (d, image, _) in kept.items():
                _settle(spans[g], d, image, k, ops.join)
            for destination, source, message in send(outgoing, sources):
                j = kept[destination][2][source]
                _settle(spans[destination], j, ops.received(message), k, ops.join)
            for g, joined in spans.items():
                images[g] = joined[(0, k)]
            stride *= k
    timings["rounds"] = len(groups) + (1 if folds else 0)
    timings["rounds_ms"] = 1000 * (time.perf_counter() - t1)

    # The collection: every unit's part, sparse, to the first block of each rank
    # that gets the picture.
    t2 = time.perf_counter()
    receivers = list(range(world.size)) if to == "all" else [int(to)]
    heads = [int(blocks._starts[r]) for r in receivers]
    unit_blocks = [order[v] for v in units]
    with device:
        outgoing = {g: {head: ops.finished(images[g]).message() for head in heads}
                    for g in blocks.local if g in unit_of}
        mine_heads = [head for head in heads if head in blocks.local]
        sources = dict.fromkeys(mine_heads, unit_blocks)
        parts = [_Sparse.received(message) for _, _, message in send(outgoing, sources)]
        result = _dense(layout, parts, zmode) if mine_heads else None
    timings["collect_ms"] = 1000 * (time.perf_counter() - t2)
    return result


def _settle(spans, j, image, k, join):
    """Adds member ``j``'s part to a group's ``spans`` (``{(first, stop): image}``) and
    joins (``join(front, back)``) every two that are the halves of a node of a fixed
    binary tree over the ``k`` members, the lower in front: whichever order the parts arrive in, they are
    joined alike, so the picture has the same bits every frame."""
    spans[(j, j + 1)] = image
    joined = True
    while joined:
        joined = False
        for (lo, hi) in list(spans):
            parent = _parent(lo, hi, 0, k)
            if parent is None:
                continue
            a, mid, b = parent
            if (a, mid) in spans and (mid, b) in spans:
                spans[(a, b)] = join(spans.pop((a, mid)), spans.pop((mid, b)))
                joined = True
                break


def _parent(lo, hi, a, b):
    """The node of the tree over ``[a, b)`` whose halves ``[lo, hi)`` is one of:
    ``(a, mid, b)``, or ``None`` for the root."""
    if (lo, hi) == (a, b):
        return None
    mid = (a + b) // 2
    if hi <= mid:
        found = _parent(lo, hi, a, mid)
    else:
        found = _parent(lo, hi, mid, b)
    return (a, mid, b) if found is None else found


# -- the re-entrant compositor -----------------------------------------------------

@tack.kernel
def _tidy(count, head, link, near, far, rgba):
    # A ray's own fragments, along its chain: those that show nothing dropped, those
    # that touch (one's far at or past the next's near) one, since nothing can lie
    # between them. The kept ones take the chain's first slots, in order.
    for k in range(count.shape[0]):
        w = 0
        n = count[k]
        if n > 0:
            s = head[k]
            q = s
            kept = -1
            for m in range(n):
                c = rgba[s]
                a = near[s]
                z = far[s]
                if c[3] > 0.0:
                    if w > 0 and a <= far[kept]:
                        prev = rgba[kept]
                        rgba[kept] = prev + c * (1.0 - prev[3])
                        far[kept] = max(far[kept], z)
                    else:
                        rgba[q] = c
                        near[q] = a
                        far[q] = z
                        kept = q
                        q = link[q]
                        w += 1
                s = link[s]
        count[k] = w


@tack.kernel
def _list_counts(count, tiles, tile, npix, out, active):
    # Each pixel's fragment count over the gathered ``tiles``; a tile with any.
    for n in range(out.shape[0]):
        t = n // tile
        p = tiles[t] * tile + (n - t * tile)
        c = 0
        if p < npix:
            c = count[p]
        out[n] = c
        if c > 0:
            tack.atomic_max(active, t, 1)


@tack.kernel
def _gather_lists(near, far, rgba, head, link, tiles, tile, counts, offsets, onear, ofar,
                  orgba):
    # The fragments of the gathered tiles' pixels, one list after another, each
    # pixel's along its chain.
    for n in range(counts.shape[0]):
        c = counts[n]
        if c > 0:
            t = n // tile
            p = tiles[t] * tile + (n - t * tile)
            o = offsets[n]
            s = head[p]
            for m in range(c):
                onear[o + m] = near[s]
                ofar[o + m] = far[s]
                orgba[o + m] = rgba[s]
                s = link[s]


@tack.kernel
def _pair_counts(ca, ia, cb, ib, tile, out):
    # The most fragments a pixel of the union of two lists' tiles can hold.
    for n in range(out.shape[0]):
        t = n // tile
        j = n - t * tile
        c = 0
        if ia[t] >= 0:
            c += ca[ia[t] * tile + j]
        if ib[t] >= 0:
            c += cb[ib[t] * tile + j]
        out[n] = c


@tack.kernel
def _merge_lists(ca, oa, near_a, far_a, rgba_a, ia, cb, ob, near_b, far_b, rgba_b, ib, tile,
                 bound, onear, ofar, orgba, ocount):
    # Each pixel's two lists merged by depth (two pointers, ``a``'s first on a tie):
    # fragments that touch or overlap joined, front over back, and those behind a
    # front already opaque dropped.
    for n in range(ocount.shape[0]):
        t = n // tile
        j = n - t * tile
        la = 0
        sa = 0
        if ia[t] >= 0:
            la = ca[ia[t] * tile + j]
            sa = oa[ia[t] * tile + j]
        lb = 0
        sb = 0
        if ib[t] >= 0:
            lb = cb[ib[t] * tile + j]
            sb = ob[ib[t] * tile + j]
        base = bound[n]
        w = 0
        pa = 0
        pb = 0
        have = 0
        done = 0
        cn = tack.f32(0.0)
        cf = tack.f32(0.0)
        cr = tack.vec4(0.0)
        prefix = tack.f32(0.0)
        while done == 0 and (pa < la or pb < lb):
            take_a = 0
            if pa < la:
                take_a = 1
                if pb < lb:
                    if near_b[sb + pb] < near_a[sa + pa]:
                        take_a = 0
            xn = tack.f32(0.0)
            xf = tack.f32(0.0)
            xr = tack.vec4(0.0)
            if take_a == 1:
                xn = near_a[sa + pa]
                xf = far_a[sa + pa]
                xr = rgba_a[sa + pa]
                pa += 1
            else:
                xn = near_b[sb + pb]
                xf = far_b[sb + pb]
                xr = rgba_b[sb + pb]
                pb += 1
            if have == 1 and xn <= cf:
                cr = cr + xr * (1.0 - cr[3])
                cf = max(cf, xf)
            else:
                if have == 1:
                    onear[base + w] = cn
                    ofar[base + w] = cf
                    orgba[base + w] = cr
                    w += 1
                    prefix = prefix + (1.0 - prefix) * cr[3]
                    if prefix >= OPAQUE:
                        done = 1
                cn = xn
                cf = xf
                cr = xr
                have = 1
        if done == 0 and have == 1:
            onear[base + w] = cn
            ofar[base + w] = cf
            orgba[base + w] = cr
            w += 1
        ocount[n] = w


@tack.kernel
def _compact_lists(bound, ocount, offsets, near, far, rgba, onear, ofar, orgba):
    for n in range(ocount.shape[0]):
        for m in range(ocount[n]):
            onear[offsets[n] + m] = near[bound[n] + m]
            ofar[offsets[n] + m] = far[bound[n] + m]
            orgba[offsets[n] + m] = rgba[bound[n] + m]


@tack.kernel
def _copy_range(src, start, out):
    for i in range(out.shape[0]):
        out[i] = src[start + i]


@tack.kernel
def _blend_lists(counts, offsets, rgba, out):
    # Each pixel's list front to back: its RGBA.
    for n in range(out.shape[0]):
        acc = tack.vec4(0.0)
        o = offsets[n]
        for m in range(counts[n]):
            acc = acc + rgba[o + m] * (1.0 - acc[3])
        out[n] = acc


def _scanned(counts):
    """Each list's start and their total (``exclusive_scan``)."""
    n = len(counts)
    offsets = tack.empty((max(n, 1),), tack.i32)
    total = int(exclusive_scan(counts, offsets, n)) if n else 0
    return offsets, total


class _Lists:
    """Sparse fragment lists: the tiles' positions (host, ascending), each pixel's
    fragment count and their start (device, ``tile`` a position), and the
    fragments' near and far depths and RGBA, one list after another."""

    __slots__ = ("counts", "far", "near", "offsets", "pos", "rgba", "total")

    def __init__(self, pos, counts, near, far, rgba, offsets=None, total=None):
        self.pos, self.counts, self.near, self.far, self.rgba = pos, counts, near, far, rgba
        if offsets is None:
            offsets, total = _scanned(counts)
        self.offsets, self.total = offsets, total

    @classmethod
    def empty(cls):
        return cls(np.zeros(0, np.int64), tack.empty((0,), tack.i32),
                   tack.empty((0,), tack.f32), tack.empty((0,), tack.f32),
                   tack.empty((0,), tack.vec4(tack.f32)), tack.empty((1,), tack.i32), 0)

    def message(self):
        return {"pos": tack.array(self.pos, tack.i64), "counts": self.counts,
                "near": self.near, "far": self.far, "rgba": self.rgba}

    @classmethod
    def received(cls, message):
        pos = message["pos"].numpy().astype(np.int64, copy=False)
        if not len(pos):
            return cls.empty()
        return cls(pos, message["counts"], message["near"], message["far"], message["rgba"])


def _recorded(layout, record, rect, tidy=True):
    """The fragments a march recorded (``FragmentRecord``, a ray a pixel), tidied
    (``_tidy``, in place), in the tiles of ``rect`` that hold any, as sparse lists."""
    if tidy:
        _tidy(record.count, record.head, record.link, record.near, record.far, record.rgba)
    tiles = layout.tiles_of(rect)
    if not len(tiles):
        return _Lists.empty()
    pos = np.sort(layout.where[tiles])
    order = tack.array(layout.perm[pos], tack.i64)
    counts = tack.empty((len(pos) * layout.tile,), tack.i32)
    active = tack.zeros((len(pos),), tack.i32)
    _list_counts(record.count, order, layout.tile, layout.npix, counts, active)
    kept = np.flatnonzero(active.numpy())
    if not len(kept):
        return _Lists.empty()
    if len(kept) < len(pos):
        pos = pos[kept]
        order = tack.array(layout.perm[pos], tack.i64)
        picked = tack.empty((len(pos) * layout.tile,), tack.i32)
        _take(counts, tack.array(kept.astype(np.int64), tack.i64), layout.tile, picked)
        counts = picked
    offsets, total = _scanned(counts)
    near = tack.empty((max(total, 1),), tack.f32)
    far = tack.empty((max(total, 1),), tack.f32)
    rgba = tack.empty((max(total, 1),), tack.vec4(tack.f32))
    _gather_lists(record.near, record.far, record.rgba, record.head, record.link, order,
                  layout.tile, counts, offsets, near, far, rgba)
    return _Lists(pos, counts, near, far, rgba, offsets, total)


def _merged(a, b, tile):
    """Two sparse fragment lists merged, a pixel's ``a`` first on a tie."""
    if not len(b.pos):
        return a
    if not len(a.pos):
        return b
    pos = np.union1d(a.pos, b.pos)

    def index(image):
        at = np.searchsorted(image.pos, pos)
        hit = image.pos[np.minimum(at, len(image.pos) - 1)] == pos
        return tack.array(np.where(hit, at, -1).astype(np.int64), tack.i64)

    ia, ib = index(a), index(b)
    n = len(pos) * tile
    most = tack.empty((n,), tack.i32)
    _pair_counts(a.counts, ia, b.counts, ib, tile, most)
    bound, room = _scanned(most)
    near = tack.empty((max(room, 1),), tack.f32)
    far = tack.empty((max(room, 1),), tack.f32)
    rgba = tack.empty((max(room, 1),), tack.vec4(tack.f32))
    counts = tack.empty((n,), tack.i32)
    _merge_lists(a.counts, a.offsets, a.near, a.far, a.rgba, ia, b.counts, b.offsets, b.near,
                 b.far, b.rgba, ib, tile, bound, near, far, rgba, counts)
    offsets, total = _scanned(counts)
    if total == room:
        return _Lists(pos, counts, near, far, rgba, offsets, total)
    onear = tack.empty((max(total, 1),), tack.f32)
    ofar = tack.empty((max(total, 1),), tack.f32)
    orgba = tack.empty((max(total, 1),), tack.vec4(tack.f32))
    _compact_lists(bound, counts, offsets, near, far, rgba, onear, ofar, orgba)
    return _Lists(pos, counts, onear, ofar, orgba, offsets, total)


def _list_part(image, lo, hi, tile):
    """The lists of the tiles at positions ``[lo, hi)``."""
    a, b = (int(v) for v in np.searchsorted(image.pos, [lo, hi]))
    if a == b:
        return _Lists.empty()
    if a == 0 and b == len(image.pos):
        return image
    first = int(image.offsets[a * tile])
    last = image.total if b * tile >= len(image.counts) else int(image.offsets[b * tile])
    counts = tack.empty(((b - a) * tile,), tack.i32)
    _copy_range(image.counts, a * tile, counts)
    size = max(last - first, 1)
    near = tack.empty((size,), tack.f32)
    far = tack.empty((size,), tack.f32)
    rgba = tack.empty((size,), tack.vec4(tack.f32))
    if last > first:
        for src, out in ((image.near, near), (image.far, far), (image.rgba, rgba)):
            _copy_range(src, first, out)
    return _Lists(image.pos[a:b], counts, near, far, rgba)


def _blended(image):
    """Each pixel's list front to back: a sparse picture."""
    if not len(image.pos):
        return _Sparse.empty(False)
    out = tack.empty((len(image.counts),), tack.vec4(tack.f32))
    _blend_lists(image.counts, image.offsets, image.rgba, out)
    return _Sparse(image.pos, out)


def composite_reentrant(world, pieces, size, device, to=0, interlace=True, tile=_TILE,
                        stats=None, tidy=True):
    """Composites every rank's fragments along each ray (collective).

    Each rank's march recorded, for each pixel, the stretches its ray spent in the
    rank's own data (``FragmentRecord``): fragments of several ranks interleave
    along a ray but never overlap, so each pixel's lists are merged by depth,
    whichever rank's they are, and blended front to back. Radix-kr as
    ``composite_ordered``, over the ranks in any order: at every round fragments
    that touch are joined and those behind an opaque front dropped.

    Parameters
    ----------
    world : tack.communication.World
        The ranks; every rank calls, with or without pieces.
    pieces : list of tuple
        This rank's pieces, each ``(record, rect)``: its fragments, a ray a pixel
        of the view (``FragmentRecord``), and the pixels they can be in
        ``(row0, row1, col0, col1)``, or ``None`` for all. Each piece is a
        participant of its own; a rank with none takes part with no fragments.
    size : tuple of (int, int)
        The view's ``(w, h)``.
    device : tack.Device
        Where the compositing runs.
    to : int or str, optional
        The rank that gets the picture (default 0), or ``"all"``.
    interlace : bool, optional
        Deal tiles to parts in bit-reversed order (default ``True``).
    tile : int, optional
        Pixels a tile (default 64).
    stats : dict, optional
        Filled as ``composite_ordered`` fills it, with the fragments this rank
        recorded.
    tidy : bool, optional
        Drop each ray's fragments that show nothing and join those that touch,
        in the records themselves (default ``True``); ``False`` while the march
        goes on, whose open fragments are the records' last.

    Returns
    -------
    numpy.ndarray or None
        The ``(h, w, 4)`` premultiplied RGBA on the receiving rank(s), ``None``
        elsewhere.
    """
    if not (to == "all" or (isinstance(to, (int, np.integer)) and 0 <= to < world.size)):
        raise ValueError(f"to is a rank or 'all', not {to!r}")
    w, h = (int(v) for v in size)
    layout = _layout((w, h), tile, interlace)
    timings = {} if stats is None else stats
    timings["sent_bytes"] = 0
    t0 = time.perf_counter()
    with device:
        mine = ([_recorded(layout, record, rect, tidy) for record, rect in pieces]
                or [_Lists.empty()])
    timings["encode_ms"] = 1000 * (time.perf_counter() - t0)
    timings["fragments"] = sum(image.total for image in mine)
    blocks = tc.Blocks([device] * len(mine), world)
    order = list(range(blocks.count))
    ops = _Ops(join=lambda front, back: _merged(front, back, layout.tile),
               part=lambda image, lo, hi: _list_part(image, lo, hi, layout.tile),
               received=_Lists.received, finished=_blended)
    return _radix_kr(world, blocks, order, dict(zip(blocks.local, mine)), layout, ops, to,
                     False, timings)
