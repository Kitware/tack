# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Routing points to the blocks that hold them, and answers back."""

import numpy as np

import tack
from tack.lang.array import Array

from ._kernels import gather, scatter


class Routing:
    """Finds the block that holds each point best; ``send`` and ``reply`` move values.

    A point is asked of every block whose box holds it (with a relative
    slack of 1e-6), and that block's ``holds`` says how well it holds each.
    The point goes to the block of the highest rank, the lowest such block on
    a tie: a locator that holds a point beats one only within its tolerance.
    Coordinates travel as their f64 bits in ``u64`` arrays, which every
    device stores, so a block decides on exactly the points it was given.
    ``destination`` is ``{gid: array}``, each point's block, or -1 where no
    block holds it.

    Parameters
    ----------
    blocks : Blocks
        The blocks.
    positions : dict of int to numpy.ndarray
        ``{gid: points}`` for every block on this rank, an ``(n, d)`` host
        array of coordinates each (``n`` may be 0).
    boxes : dict of int to tuple of (array_like, array_like) or None
        ``{gid: (lower, upper)}`` for every block on this rank, ``None`` for a
        block that holds nothing.
    holds : callable
        ``holds(gid, points)``, called by the block asked with the points it
        was asked about as an ``(m, d)`` float64 host array; it returns, per
        point, 0 for not at all or a rank (``True`` is 1).

    Raises
    ------
    ValueError
        If a block on this rank has no positions or box.
    """

    def __init__(self, blocks, positions, boxes, holds):
        self.blocks = blocks
        blocks._every_local(positions, "Routing's positions")
        blocks._every_local(boxes, "Routing's boxes")
        self._positions = {g: _points(positions[g]) for g in blocks.local}
        # The points' width, for a block that receives none (``send``): found once,
        # not by a pass over every block's points for each block that received none,
        # which made a round of 15,598 blocks' particles 17 s.
        widths = [x.shape[1] for x in self._positions.values() if x.ndim == 2]
        self._dimension = widths[0] if widths else 3
        every = blocks.all_gather({g: None if boxes[g] is None else
                                   tuple(np.asarray(c, np.float64) for c in boxes[g])
                                   for g in blocks.local})

        # 1. Each point to every block whose box holds it. The boxes are binned
        # once, when a block first asks, and every block's points are tested
        # against them: testing a block's points against every box, a Python loop
        # over the boxes for each block that asked, made a round of AMR-Wind's
        # streamlines over its 15,598 boxes about 0.5 s a block that asked.
        asked = {}
        index = None
        for g in blocks.local:
            x = self._positions[g]
            asked[g] = {}
            if not len(x):              # most of an AMR hierarchy's boxes ask nothing
                continue
            if index is None:
                index = _BoxIndex(every)
            for d, rows in index.query(x).items():
                if len(rows):
                    message = _bits(x[rows], blocks.device(g))
                    message["slot"] = tack.array(rows.astype(np.int64), tack.i64,
                                                 device=blocks.device(g))
                    asked[g][d] = message
        questions = blocks.exchange(asked)

        # 2. Each block says which it holds.
        answers = {}
        for g in blocks.local:
            answers[g] = {}
            for origin, message in questions[g].items():
                held = np.asarray(holds(g, _unbits(message))).astype(np.int32).reshape(-1)
                answers[g][origin] = {"slot": message["slot"],
                                      "held": tack.array(held, tack.i32,
                                                         device=blocks.device(g))}
        replies = blocks.exchange(answers)

        # 3. The highest rank takes it, the lowest block on a tie (replies come
        # in order of block, so a later one must rank strictly higher).
        self.destination = {}
        for g in blocks.local:
            n = len(self._positions[g])
            destination = np.full(n, -1, np.int64)
            best = np.zeros(n, np.int32)
            for d, reply in replies[g].items():
                slots = reply["slot"].numpy()
                rank = reply["held"].numpy()
                better = rank > best[slots]
                destination[slots[better]] = d
                best[slots[better]] = rank[better]
            self.destination[g] = destination
        self._arrivals = None

    def moved(self, gid, rows, positions, destination):
        """Records that some of a block's points moved, and where they now go.

        It updates the routing in place, as routing every point again would
        leave it, since a point's destination depends on it alone. Call it
        before ``send``.

        Parameters
        ----------
        gid : int
            The block, on this rank.
        rows : array_like of int
            The indices of the points that moved, among the block's.
        positions : array_like of float
            Their new positions, ``(len(rows), 3)``.
        destination : array_like of int
            The block holding each new position, another ``Routing``'s answer
            for them.
        """
        rows = np.asarray(rows, np.int64)
        if len(rows):
            # The original positions can be a caller-owned, read-only NumPy array.
            updated = self._positions[gid].copy()
            updated[rows] = _points(positions)
            self.destination[gid][rows] = np.asarray(destination, np.int64)
            self._positions[gid] = updated
            self._arrivals = None

    def send(self, values=None):
        """Moves values with the points to their destinations.

        Parameters
        ----------
        values : dict of int to dict of str to tack.Array, optional
            ``{gid: {name: array}}``, an element per point, on the block's device.

        Returns
        -------
        dict of int to tuple of (numpy.ndarray, dict of str to tack.Array)
            ``{gid: (positions, values)}`` for every block on this rank: the
            points that arrived as an ``(m, d)`` host array and their values on
            the block's device, in order of origin block and then of the points
            there. ``reply`` answers in that order.

        Raises
        ------
        TypeError
            If a value is not a Tack array.
        """
        blocks = self.blocks
        values = values or {g: {} for g in blocks.local}
        outgoing, self._order = {}, {}
        for g in blocks.local:
            outgoing[g] = {}
            for d, rows in _by_destination(self.destination[g]):
                device = blocks.device(g)
                message = _bits(self._positions[g][rows], device)
                message["slot"] = tack.array(rows.astype(np.int64), tack.i64, device=device)
                indices = tack.array(rows.astype(np.int64), tack.i64, device=device)
                for name, array in values.get(g, {}).items():
                    if not isinstance(array, Array):
                        raise TypeError(f"Routing.send() moves Tack arrays; block {g}'s "
                                        f"{name!r} is a {type(array).__name__}")
                    message["value." + name] = gather(array, indices)
                outgoing[g][int(d)] = message
        incoming = blocks.exchange(outgoing)
        arrived = {}
        self._arrivals = {}
        for g in blocks.local:
            parts = list(incoming[g].items())               # in order of origin
            self._arrivals[g] = [(origin, m["slot"], m["slot"].size) for origin, m in parts]
            x = (np.concatenate([_unbits(m) for _, m in parts]) if parts
                 else np.zeros((0, self._width()), np.float64))
            names = sorted({k for _, m in parts for k in m if k.startswith("value.")})
            joined = {}
            for name in names:
                pieces = [m[name] for _, m in parts]
                joined[name[len("value."):]] = pieces[0] if len(pieces) == 1 \
                    else tack.concat(pieces)
            arrived[g] = (x, joined)
        return arrived

    def reply(self, values, like):
        """Sends values back to where the points came from.

        Parameters
        ----------
        values : dict of int to dict of str to tack.Array
            ``{gid: {name: array}}``, an element for each point that arrived at
            the block, in ``send``'s order.
        like : dict of str to tack.ScalarType or tack.ElementType
            ``{name: element type}``, for blocks none of whose points were taken.

        Returns
        -------
        dict of int to dict of str to tack.Array
            ``{gid: {name: array}}`` for the blocks on this rank, an element per
            point of the block's ``positions``, zero where the point had no
            destination.

        Raises
        ------
        ValueError
            If ``send`` has not run.
        """
        if self._arrivals is None:
            raise ValueError("Routing.reply() answers what Routing.send() delivered: "
                             "send first")
        blocks = self.blocks
        outgoing = {}
        for g in blocks.local:
            outgoing[g] = {}
            start = 0
            for origin, slots, count in self._arrivals[g]:
                indices = tack.array(np.arange(start, start + count, dtype=np.int64),
                                     tack.i64, device=blocks.device(g))
                message = {"slot": slots.to_device(blocks.device(g))}
                for name in like:
                    message["value." + name] = gather(values[g][name], indices)
                outgoing[g][origin] = message
                start += count
        incoming = blocks.exchange(outgoing)
        out = {}
        for g in blocks.local:
            n = len(self._positions[g])
            out[g] = {}
            for name, dtype in like.items():
                array = tack.zeros((n,), dtype, device=blocks.device(g))
                for _, message in incoming[g].items():
                    scatter(message["value." + name], message["slot"], array)
                out[g][name] = array
        return out

    def _width(self):
        return self._dimension


def _by_destination(destination):
    """``(d, rows)`` for each destination ``d`` of ``destination`` (-1 for none left
    out), in order of ``d``, each one's rows ascending: one stable sort, not a
    pass over every point for each destination."""
    taken = np.flatnonzero(destination >= 0)
    if not len(taken):
        return []
    keys = destination[taken]
    small = np.int16 if keys.max() < 2 ** 15 else np.int64     # sorted by radix
    order = taken[np.argsort(keys.astype(small), kind="stable")]
    sorted_keys = destination[order]
    cuts = np.flatnonzero(np.diff(sorted_keys)) + 1
    return [(int(sorted_keys[run[0]]), order[run[0]:run[1]])
            for run in zip(np.concatenate(([0], cuts)), np.concatenate((cuts, [len(order)])))]


def _widened(box):
    """A box ``(lower, upper)`` widened by its slack: 1e-6 of its largest side, at
    least 1e-6."""
    lower, upper = box
    slack = 1e-6 * max(float(np.max(upper - lower)) if len(upper) else 0.0, 1.0)
    return lower - slack, upper + slack


def _inside(columns, rows, lower, upper):
    """Which of ``rows`` (indices into ``columns``, the points' coordinates by axis)
    lie in ``[lower, upper]``, every axis."""
    keep = np.ones(len(rows), bool)
    for axis in range(len(lower)):
        values = columns[axis][rows]
        keep &= (values >= lower[axis]) & (values <= upper[axis])
    return rows[keep]


#: Boxes up to this many are tested against every point; more are binned.
_DIRECT_BOXES = 4
#: Grid cells a box, about: a box's points and those of the cells its corners
#: cut, which it also tests, about (1 + 1 / 16 ** (1 / 3)) ** 3 = 2 of its own
#: (8 with 2 cells a box).
_CELLS_PER_BOX = 16
#: Point-box pairs tested at once, at most (a chunk's index arrays, 2**22 of each).
_PAIRS = 1 << 22
#: Cells a box is listed in, on average, at most (boxes that tile are listed in a
#: few), and 2**22 listings in all; past either the grid is coarsened. 256
#: coincident boxes were a million listings (56 MiB) on the grid sized for them.
_REGISTRATIONS = 64


class _BoxIndex:
    """Boxes (``(lower, upper)``, or ``None`` for a block holding nothing), widened by
    their slack (``_widened``), made ready to test points against: ``query``.

    Few boxes are tested against every point. More are binned on a grid over
    their union, about ``_CELLS_PER_BOX`` cells a box (at most 2**16 cells, and
    coarser where boxes overlap so much that their listings would pass
    ``_REGISTRATIONS`` a box): each box is listed in every cell its range of cells
    covers, the cells' lists end to end (``cell_boxes``, from ``offsets``), and a
    point is tested only against the boxes of its cell, every point's pairs at
    once, at most ``_PAIRS`` at a time. A point and a box's corners
    are placed by the same arithmetic, which rounding keeps in order, so no point
    in a box falls outside its cells. Testing every point against every box was
    2.6 s of a probe of 2M points over 64 pieces; a Python loop over the boxes
    for each query, 0.5 s a query over 15,598 boxes."""

    def __init__(self, boxes):
        ids, lows, highs = [], [], []
        for d, box in enumerate(boxes):
            if box is not None:
                lower, upper = _widened(box)
                ids.append(d)
                lows.append(lower)
                highs.append(upper)
        self.ids = np.array(ids, np.int64)
        self.cell_boxes = None
        if not ids:
            return
        self.lows = np.array(lows, np.float64).reshape(len(ids), -1)
        self.highs = np.array(highs, np.float64).reshape(len(ids), -1)
        if len(ids) <= _DIRECT_BOXES:
            return
        origin = self.lows.min(axis=0)
        # The grid's upper corner kept as it is: origin + extent can round below it.
        self.upper = self.highs.max(axis=0)
        extent = self.upper - origin
        live = extent > 0
        side = (np.prod(extent[live]) / (_CELLS_PER_BOX * len(ids))) ** (
            1.0 / max(int(live.sum()), 1)) if live.any() else 1.0
        dims = np.where(live, np.clip(np.ceil(extent / max(side, 1e-300)), 1, 2 ** 16), 1)
        while np.prod(dims) > 2 ** 16 - 1:
            dims = np.maximum(np.ceil(dims / 2), 1)
        self.origin = origin
        # Each box in every cell of its range. Boxes that overlap (coincident, say)
        # each cover many cells of a grid sized for boxes that tile, so the grid is
        # coarsened until the registrations fit the budget.
        budget = max(len(ids), min(_REGISTRATIONS * len(ids), 1 << 22))
        while True:
            self.dims = dims.astype(np.int64)
            self.inverse = np.where(live, self.dims / np.where(live, extent, 1.0), 0.0)
            first, last = self._cells(self.lows), self._cells(self.highs)
            span = last - first + 1
            per_box = np.prod(span, axis=1)
            if int(per_box.sum()) <= budget or not (dims > 1).any():
                break
            dims = np.maximum(np.ceil(dims / 2), 1)
        self.count = int(np.prod(self.dims))
        # Each box in every cell of its range, axis 0 fastest; then by cell, each
        # cell's boxes in order.
        box = np.repeat(np.arange(len(ids), dtype=np.int64), per_box)
        rest = np.arange(len(box), dtype=np.int64) - np.repeat(np.cumsum(per_box) - per_box,
                                                               per_box)
        cell = np.zeros(len(box), np.int64)
        stride = 1
        for axis in range(self.lows.shape[1]):
            along = span[box, axis]
            cell += (first[box, axis] + rest % along) * stride
            rest //= along
            stride *= int(self.dims[axis])
        order = np.argsort(cell, kind="stable")
        self.cell_boxes = box[order]
        # One cell past the grid, holding no box: where points outside it go.
        self.offsets = np.searchsorted(cell[order], np.arange(self.count + 2))

    def _cells(self, values):
        """The grid cell along each axis of each row of ``values`` (``(n, d)``)."""
        with np.errstate(invalid="ignore"):            # NaNs: outside, keyed apart
            return np.clip(np.floor((values - self.origin) * self.inverse), 0,
                           self.dims - 1).astype(np.int64)

    def query(self, x):
        """``{d: rows}``: the points of ``x`` (an ``(n, d)`` float64 array) in each box
        ``d`` (its place in the boxes given), the rows ascending, in order of ``d``;
        boxes holding none of them left out."""
        n = len(x)
        if not n or not len(self.ids):
            return {}
        columns = np.ascontiguousarray(x.T)
        every = np.arange(n, dtype=np.int64)
        if self.cell_boxes is None:
            found = {int(d): _inside(columns, every, lower, upper)
                     for d, lower, upper in zip(self.ids, self.lows, self.highs)}
            return {d: rows for d, rows in found.items() if len(rows)}
        # Each point's cell (outside the grid: the cell past it, holding no box).
        within = np.ones(n, bool)
        key = np.zeros(n, np.int64)
        stride = 1
        for axis in range(len(self.dims)):
            values = columns[axis]
            within &= (values >= self.origin[axis]) & (values <= self.upper[axis])
            with np.errstate(invalid="ignore"):
                key += np.clip(np.floor((values - self.origin[axis]) * self.inverse[axis]),
                               0, self.dims[axis] - 1).astype(np.int64) * stride
            stride *= int(self.dims[axis])
        key = np.where(within, key, self.count)
        begin = self.offsets[key]
        counts = self.offsets[key + 1] - begin
        # Every point against its cell's boxes, in chunks of at most _PAIRS pairs:
        # slices of the pairs end to end, a point's split between chunks where its
        # pairs alone are more (pair g of point p is slot begin[p] + g - starts[p]).
        ends = np.cumsum(counts)
        starts = ends - counts
        total = int(ends[-1])
        points, boxes = [], []
        for start in range(0, total, _PAIRS):
            stop = min(start + _PAIRS, total)
            lo, hi = np.searchsorted(ends, [start, stop - 1], side="right")
            held = np.minimum(ends[lo:hi + 1], stop) - np.maximum(starts[lo:hi + 1], start)
            point = np.repeat(every[lo:hi + 1], held)
            slot = begin[point] + np.arange(start, stop) - starts[point]
            box = self.cell_boxes[slot]
            keep = np.ones(len(point), bool)
            for axis in range(len(self.dims)):
                values = columns[axis][point]
                keep &= (values >= self.lows[box, axis]) & (values <= self.highs[box, axis])
            points.append(point[keep])
            boxes.append(box[keep])
        point = np.concatenate(points) if points else np.zeros(0, np.int64)
        if not len(point):              # in the boxes' cells, in none of the boxes
            return {}
        box = np.concatenate(boxes)
        order = _stable_order(box)                         # rows ascending within a box
        box, point = box[order], point[order]
        cuts = np.flatnonzero(np.diff(box)) + 1
        return {int(self.ids[box[a]]): point[a:b]
                for a, b in zip(np.concatenate(([0], cuts)), np.concatenate((cuts, [len(box)])))}


def _stable_order(keys):
    """A stable sort of ``keys`` (non-negative, below 2**32) by 16-bit radix passes:
    a million box numbers sort in 4 ms this way, 115 as 64-bit keys."""
    if not len(keys) or keys.max() < 2 ** 16:
        return np.argsort(keys.astype(np.uint16), kind="stable")
    order = np.argsort((keys & 0xFFFF).astype(np.uint16), kind="stable")
    return order[np.argsort((keys[order] >> 16).astype(np.uint16), kind="stable")]


def _in_boxes(x, boxes):
    """``{d: rows}``: the points of ``x`` (an ``(n, d)`` float64 array) in each box of
    ``boxes`` (``_BoxIndex``'s), the rows ascending; boxes holding none of them left
    out. A block asking nothing bins no box."""
    if not len(x):
        return {}
    return _BoxIndex(boxes).query(x)


def _points(points):
    """Points as an ``(n, d)`` float64 host array."""
    x = np.asarray(points, np.float64)
    return x if x.ndim == 2 else x.reshape(len(x), -1)


def _bits(x, device):
    bits = np.ascontiguousarray(np.asarray(x, np.float64)).view(np.uint64)
    bits = bits.reshape(len(x), -1)
    return {f"x{axis}": tack.array(bits[:, axis].copy(), tack.u64, device=device)
            for axis in range(bits.shape[1])}


def _unbits(message):
    axes = sorted(int(k[1:]) for k in message if k.startswith("x") and k[1:].isdigit())
    if not axes:
        return np.zeros((0, 0))
    return np.stack([message[f"x{axis}"].numpy().view(np.float64) for axis in axes], axis=1)
