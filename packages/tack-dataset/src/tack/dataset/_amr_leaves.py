# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Completing a leaves-only AMR hierarchy (``AMRDataSet.from_leaves``).

Many block-structured codes keep only the leaves: a refined block is replaced by
its children, and nothing coarser lies under them. ``AMRDataSet`` is the other
model, properly nested, and every algorithm relies on that. So the hierarchy is
given what it lacks: from the finest level down, each level gets the next finer
level's boxes, coarsened, where it holds nothing itself. Their cells are marked
``REFINEDCELL`` as any covered cell is, and their values are the finer data
averaged down (#640's plan, D1 to D7).

Which boxes are added is decided from the box lists on the host, alike on every
rank. An added box is the rank's of its first child, whose device, coordinate
origin, unit, time and kinds of field it takes."""

import itertools
import math

import numpy as np

import tack
from tack import arrays
from tack.arrays import CartesianProduct, UniformCoordinates
from tack.dataset import _box_pairs, ids
from tack.dataset._box_store import BoxStore, alike
from tack.dataset.amr import _box_device, _by_device
from tack.dataset.dataset import DataSet, Field
from tack.dataset.spaces import H1, Constant, Values
from tack.dataset.topology import StructuredTopology

__all__ = ["complete"]


# -- which boxes ------------------------------------------------------------------------

def _meeting(first, second, d):
    """``(i, j, volume)`` of each box ``i`` of ``first`` and ``j`` of ``second`` that share
    cells, and how many: host arrays, found on the CPU (boxes are host metadata)."""
    none = np.zeros(0, np.int64)
    if not len(first) or not len(second):
        return none, none, none
    with tack.device("cpu"):
        found = _box_pairs.pairs(first, second, d, closed=False)
        if not found.count:
            return none, none, none
        i = found.first.numpy()[:found.count].astype(np.int64)
        j = found.second.numpy()[:found.count].astype(np.int64)
    shared = np.minimum(first[i, 1], second[j, 1]) - np.maximum(first[i, 0], second[j, 0])
    return i, j, shared[:, :d].prod(axis=1)


def _volumes(boxes, d):
    return (boxes[:, 1, :d] - boxes[:, 0, :d]).prod(axis=1)


def _block_size(leaves, ratios, d):
    """The cells per axis of every block, where the leaves are an octree's blocks: all
    of one size, at multiples of it, and it a multiple of every ratio; else None."""
    every = np.concatenate(leaves)
    n = every[0, 1] - every[0, 0]
    whole = ((every[:, 1] - every[:, 0]) == n).all() and (every[:, 0, :d] % n[:d] == 0).all()
    if whole and all((n[:d] % np.asarray(r)[:d] == 0).all() for r in ratios):
        return n
    return None


def _without(box, others, d):
    """``box`` less ``others``: disjoint boxes."""
    pieces = [box]
    for other in others:
        out = []
        for piece in pieces:
            lo, hi = np.maximum(piece[0], other[0]), np.minimum(piece[1], other[1])
            if (lo[:d] >= hi[:d]).any():
                out.append(piece)
                continue
            rest = piece.copy()
            for a in range(d):
                if rest[0, a] < lo[a]:
                    part = rest.copy()
                    part[1, a] = lo[a]
                    out.append(part)
                    rest[0, a] = lo[a]
                if hi[a] < rest[1, a]:
                    part = rest.copy()
                    part[0, a] = hi[a]
                    out.append(part)
                    rest[1, a] = hi[a]
        pieces = out
    return pieces


def _disjoint(boxes, d):
    """Disjoint boxes covering what ``boxes`` cover: coarsened boxes overlap where fine
    ones split a coarse cell between them."""
    i, j, _ = _meeting(boxes, boxes, d)
    earlier = j < i
    if not earlier.any():
        return boxes
    i, j = i[earlier], j[earlier]
    order = np.lexsort((j, i))
    i, j = i[order], j[order]
    alone = np.ones(len(boxes), bool)
    alone[i] = False
    out = [boxes[alone]]
    split, starts = np.unique(i, return_index=True)
    for k, met in zip(split, np.split(j, starts[1:])):
        out.append(np.array(_without(boxes[k], boxes[met], d), np.int64).reshape(-1, 2, 3))
    return np.concatenate(out)


def _order(columns):
    """The order ``np.lexsort`` gives rows of ``columns`` (integers), the last one first,
    by one packed key where their ranges fit in 64 bits, which is much faster."""
    if not len(columns[0]):
        return np.zeros(0, np.int64)
    low = [int(c.min()) for c in columns]
    size = [int(c.max()) - at + 1 for c, at in zip(columns, low)]
    if math.prod(size) >= 2 ** 63:
        return np.lexsort(columns)
    key = columns[-1] - low[-1]
    for c, at, n in zip(columns[-2::-1], low[-2::-1], size[-2::-1]):
        key = key * n + (c - at)
    return np.argsort(key, kind="stable")


def _joined(boxes, d, first=None):
    """``boxes`` (disjoint) with those that share a whole face joined, again until none
    do, as AMReX's ``BoxList::simplify``: without it every fine box would have an
    ancestor of its own on each coarser level, shrinking down to single cells. With
    ``first``, a number a box, also the least of each joined box's."""
    a = quiet = 0
    while quiet < d or a != 0:          # ends in one order, whichever axis joined last
        across = [boxes[:, side, b] for b in range(d) if b != a for side in (0, 1)]
        order = _order([boxes[:, 0, a], *across])
        boxes = boxes[order]
        same = boxes[1:, 0, a] == boxes[:-1, 1, a]
        for b in range(d):
            for side in (0, 1) if b != a else ():
                same &= boxes[1:, side, b] == boxes[:-1, side, b]
        if first is not None:
            first = first[order]
        if same.any():
            starts = np.concatenate([[0], np.flatnonzero(~same) + 1])
            ends = np.append(starts[1:], len(boxes)) - 1
            run = boxes[starts]
            run[:, 1, a] = boxes[ends, 1, a]
            boxes = run
            if first is not None:
                first = np.minimum.reduceat(first, starts)
            quiet = 0
        quiet += 1
        a = (a + 1) % d
    return boxes if first is None else (boxes, first)


def _text(box, d):
    return f"[{tuple(int(v) for v in box[0, :d])}, {tuple(int(v) for v in box[1, :d])})"


def _parents(level, own, fine, ratio, block, d):
    """The boxes to add to ``level``, which holds ``own``, for ``fine`` (the next finer
    level's boxes, those added to it included), and the first of ``fine`` under each;
    in that one's order."""
    ratio = np.asarray(ratio, np.int64)
    coarsened = np.stack([fine[:, 0] // ratio, -(-fine[:, 1] // ratio)], 1)
    i, j, shared = _meeting(coarsened, own, d)
    held = np.bincount(i, shared, len(fine)).astype(np.int64)
    partly = np.flatnonzero((held > 0) & (held < _volumes(coarsened, d)))
    if len(partly):
        k = int(partly[0])
        other = int(j[i == k].min())
        raise ValueError(
            f"a box of level {level + 1} ({_text(fine[k], d)}), coarsened, lies partly on box "
            f"{other} of level {level} ({_text(own[other], d)}): each box of a leaves-only "
            f"hierarchy is over none of the coarser level's, or wholly over them")
    alone = np.flatnonzero(held == 0)
    wanted = coarsened[alone]
    if not len(wanted):
        return wanted, np.zeros(0, np.int64)
    if (fine[alone][:, :, :d] % ratio[:d] == 0).all():
        return _aligned_parents(wanted, alone, block, d)

    def covered(boxes):
        """The first fine box under each of ``boxes``, and whether they fill it."""
        i, j, shared = _meeting(boxes * ratio[None, None], fine, d)
        first = np.full(len(boxes), len(fine), np.int64)
        np.minimum.at(first, i, j)
        inside = np.bincount(i, shared, len(boxes)).astype(np.int64)
        return first, inside == _volumes(boxes, d) * int(ratio[:d].prod())

    added, first = np.zeros((0, 2, 3), np.int64), np.zeros(0, np.int64)
    if block is not None:                       # an octree: a block a parent
        at, of = np.unique(wanted[:, 0] // block, axis=0, return_inverse=True)
        added = np.stack([at * block, at * block + block], 1)
        added[:, 0, d:], added[:, 1, d:] = 0, 1
        first, full = covered(added)
        # A hole stays one: of a block whose children do not fill it, only their part.
        wanted = wanted[~full[of.reshape(-1)]]
        added, first = added[full], first[full]
    if len(wanted):
        rest = _joined(_disjoint(np.unique(wanted, axis=0), d), d)
        under, full = covered(rest)
        short = ~full
        if short.any():
            at = rest[int(np.flatnonzero(short)[0])]
            raise ValueError(
                f"level {level + 1}'s boxes cover only part of some cells of level {level}, "
                f"which has no box there (within {_text(at, d)} of level {level}): a "
                f"leaves-only hierarchy's boxes refine whole cells")
        added, first = np.concatenate([added, rest]), np.concatenate([first, under])
    order = np.argsort(first, kind="stable")
    return added[order], first[order]


def _aligned_parents(wanted, alone, block, d):
    """`_parents`' boxes where the fine boxes start and end on the ratio's multiples:
    ``wanted``, those of index ``alone`` coarsened, are then disjoint and of whole
    coarse cells, so nothing is searched for."""
    added, first = np.zeros((0, 2, 3), np.int64), np.zeros(0, np.int64)
    if block is not None:                       # an octree: a block a parent
        of, last = wanted[:, 0] // block, (wanted[:, 1] - 1) // block
        order = _order([of[:, a] for a in range(d)])
        new = np.ones(len(order), bool)
        new[1:] = (of[order[1:]] != of[order[:-1]]).any(axis=1)
        starts, which = np.flatnonzero(new), np.cumsum(new) - 1
        parent = np.empty(len(order), np.int64)
        parent[order] = which
        # A hole stays one: of a block whose children do not fill it, only their part.
        # A box over two blocks came of such a hole, so neither is full.
        inside = np.where((of == last)[:, :d].all(axis=1), _volumes(wanted, d), 0)
        full = np.add.reduceat(inside[order], starts) == int(block[:d].prod())
        at = of[order[starts[full]]]
        added = np.stack([at * block, at * block + block], 1)
        added[:, 0, d:], added[:, 1, d:] = 0, 1
        first = alone[np.minimum.reduceat(order, starts)[full]]
        left = ~full[parent]
        wanted, alone = wanted[left], alone[left]
    if len(wanted):
        rest, under = _joined(wanted, d, alone)
        added, first = np.concatenate([added, rest]), np.concatenate([first, under])
    order = np.argsort(first, kind="stable")
    return added[order], first[order]


class _Level:
    """A completed level's boxes on every rank, in global order: each box, its rank,
    whether it was added, and, if so, its first child's place in the finer level."""

    def __init__(self, leaves, ranks, added, owners, first):
        boxes = np.concatenate([leaves, added]).reshape(-1, 2, 3)
        rank = np.concatenate([ranks, owners]).astype(np.int64)
        made = np.repeat([False, True], [len(leaves), len(added)])
        child = np.concatenate([np.full(len(leaves), -1, np.int64), first])
        order = np.lexsort((np.arange(len(boxes)), made, rank))
        self.boxes, self.rank, self.added, self.child = (
            part[order] for part in (boxes, rank, made, child))


def completed(leaves, ranks, ratios, d):
    """Every level's boxes (`_Level`), the added ones among them, from the leaves'
    boxes and ranks a level: what a reader needs to lay out a hierarchy's arrays
    before it reads any data."""
    block = _block_size(leaves, ratios, d)
    none = np.zeros((0, 2, 3), np.int64), np.zeros(0, np.int64)
    levels = [_Level(leaves[-1], ranks[-1], none[0], none[1], none[1])]
    for level in range(len(leaves) - 2, -1, -1):
        finer = levels[0]
        added, first = none
        if len(finer.boxes):
            added, first = _parents(level, leaves[level], finer.boxes, ratios[level], block, d)
        levels.insert(0, _Level(leaves[level], ranks[level], added, finer.rank[first], first))
    return levels


# -- their geometry ---------------------------------------------------------------------

def _kinds_of_geometry(given):
    """``{"image", "rectilinear"}``, those the boxes have; any other is refused."""
    kinds = set()
    for level, pieces in enumerate(given):
        for k, piece in enumerate(pieces):
            coordinates = piece.geometry.values
            if isinstance(coordinates, UniformCoordinates) and not coordinates.ORIENTED:
                kinds.add("image")
            elif isinstance(coordinates, CartesianProduct):
                kinds.add("rectilinear")
            else:
                raise ValueError(
                    f"from_leaves completes a hierarchy of image or rectilinear boxes; box "
                    f"{k} of level {level} is neither (axis-aligned "
                    f"tack.arrays.UniformCoordinates or CartesianProduct)")
    return kinds


def _lattice(box):
    """An image box's spacing and its level's index 0's place, three axes each."""
    coordinates = box.geometry.values
    spacing = np.asarray(coordinates._spacing, np.float64)
    offset = np.zeros(3)
    offset[:len(box.topology.offset)] = box.topology.offset
    corner = np.asarray(coordinates._origin, np.float64) + np.asarray(box.origin, np.float64)
    return spacing, corner - offset * spacing


class _Images:
    """Added image boxes, on their level's lattice: its leaves', or the finer level's
    where it has none."""

    def __init__(self, world, d):
        self.world, self.d = world, d
        self.lattice = None             # the last level's: (spacing, index 0's place)

    def level(self, level, leaves, ratio):
        found = [entry for entry in self.world._allgather(
            _lattice(leaves[0]) if leaves else None) if entry is not None]
        finer, ratio = self.lattice, np.asarray(ratio, np.float64)
        if finer is not None:
            expected = finer[0] * ratio, finer[1]
        if found and finer is not None:
            spacing, start = found[0]
            d = self.d
            if (np.abs(spacing - expected[0])[:d] > 1e-6 * np.abs(spacing[:d])).any() or \
                    (np.abs(start - expected[1])[:d] > 1e-3 * np.abs(spacing[:d])).any():
                raise ValueError(
                    f"level {level}'s boxes and level {level + 1}'s are not on lattices that "
                    f"are {tuple(int(r) for r in ratio[:d])} apart: spacing "
                    f"{tuple(spacing[:d])} from {tuple(start[:d])}, against "
                    f"{tuple(expected[0][:d])} from {tuple(expected[1][:d])}")
        self.lattice = found[0] if found else (expected if finer is not None else None)

    def corners(self, boxes, origin):
        """The added ``boxes``' corners relative to ``origin`` (one, or one a box)."""
        spacing, start = self.lattice
        return start + boxes[:, 0] * spacing - np.asarray(origin, np.float64).reshape(-1, 3)

    def coordinates(self, boxes, likes):
        """The coordinates of added ``boxes``, each with the origin, element type and
        device of the leaf in ``likes``."""
        if not likes:
            return []
        spacing = self.lattice[0]
        corners = self.corners(boxes, [like.origin for like in likes])
        dims = boxes[:, 1] - boxes[:, 0]
        dims[:, :self.d] += 1
        spacing = tuple(spacing.tolist())
        return [UniformCoordinates._assembled(tuple(n), tuple(corner), spacing,
                                              like.geometry.values.dtype, _box_device(like))
                for n, corner, like in zip(dims.tolist(), corners.tolist(), likes)]


class _Axes:
    """Added rectilinear boxes: each axis takes every ``ratio``-th coordinate of the finer
    level's. A level's boxes agree on the coordinate of each index along an axis."""

    def __init__(self, world, d):
        self.world, self.d = world, d
        self.finer = None               # per axis, the finer level's (indices, coordinates)
        self.ratio = None

    def _along(self, start, coordinates, origin, a):
        """A box's coordinates along axis ``a``, and the index of its first."""
        if isinstance(coordinates, UniformCoordinates):
            values = coordinates._origin[a] + coordinates._spacing[a] * \
                np.arange(coordinates.dims[a], dtype=np.float64)
        else:
            values = (coordinates.xs, coordinates.ys, coordinates.zs)[a].numpy()
        return int(start[a]), values.astype(np.float64) + origin[a]

    def level(self, level, leaves, ratio):
        self.ratio = np.asarray(ratio, np.int64)

    def coordinates(self, boxes, likes):
        out = []
        for box, like in zip(boxes, likes):
            given, axes = like.geometry.values, []
            for a in range(3):
                if a < self.d:
                    index, values = self.finer[a]
                    at = np.arange(box[0, a], box[1, a] + 1) * self.ratio[a]
                    axes.append(values[np.searchsorted(index, at)] - like.origin[a])
                elif isinstance(given, UniformCoordinates):
                    axes.append(np.array([given._origin[a]]))
                else:
                    axes.append((given.xs, given.ys, given.zs)[a].numpy())
            out.append(CartesianProduct(*axes, dtype=arrays.dtype_of(given),
                                        device=_box_device(like)))
        return out

    def done(self, level, leaves, added):
        """Keep the level's coordinates for the next coarser one: its leaves', and the
        ``added`` boxes' ``(box, coordinates, leaf)``."""
        parts = [(leaf.topology.offset, leaf.geometry.values, leaf.origin) for leaf in leaves]
        parts += [(box[0], coordinates, like.origin) for box, coordinates, like in added]

        def merged(parts):
            """Each index of ``(index, low, high)`` parts once, its least and greatest
            coordinate."""
            index, low, high = (np.concatenate(each) for each in zip(*parts))
            order = np.argsort(index, kind="stable")
            found, starts = np.unique(index[order], return_index=True)
            return (found, np.minimum.reduceat(low[order], starts),
                    np.maximum.reduceat(high[order], starts))

        self.finer = []
        for a in range(self.d):
            mine = [(start + np.arange(len(v)), v, v)
                    for start, v in (self._along(*part, a) for part in parts)]
            # Each rank's boxes as one first: their number is not sent.
            every = [part for part in self.world._allgather(merged(mine) if mine else None)
                     if part is not None]
            if not every:
                self.finer.append((np.zeros(0, np.int64), np.zeros(0)))
                continue
            found, low, high = merged(every)
            size = (high.max() - low.min()) / max(found[-1] - found[0], 1)
            if (high - low > 1e-3 * size).any():
                k = int(np.argmax(high - low))
                raise ValueError(
                    f"level {level}'s rectilinear boxes disagree on the coordinate of point "
                    f"{int(found[k])} along axis {a}: {low[k]!r} and {high[k]!r}")
            self.finer.append((found, low))


# -- their fields -----------------------------------------------------------------------

def _entry(name, field):
    """What a field is, comparable between boxes and ranks."""
    from tack.dataset.algorithms.ghost_cells import _kind

    values = field.values
    scalar = arrays.dtype_of(values)
    element = values.dtype if isinstance(values, tack.Array) else (
        tack.vec(arrays.width_of(values), scalar) if arrays.width_of(values) else scalar)
    extent = field.kind.extent if field.kind is not None else None
    return (name, _kind(field), type(field.space).__name__, scalar.numpy_dtype.str,
            str(element), extent == "extensive")


def _schema(world, given, one=False):
    """The fields every leaf has, in one order (`_entry`); refused on every rank where
    the leaves' differ or one cannot be averaged onto a parent. ``one``: this rank's
    leaves are known to be alike, so the first says it for all."""
    from tack.dataset.partitioned import agree

    def mine():
        found = {}
        for level, pieces in enumerate(given):
            for k, piece in enumerate(pieces):
                found.setdefault(tuple(_entry(n, f) for n, f in piece.fields.entries()),
                                 (level, k))
                if one:
                    break
            if one and found:
                break
        if len(found) > 1:
            (a, at), (b, other) = list(found.items())[:2]
            names = sorted({e[0] for e in set(a) ^ set(b)}) or [e[0] for e in a]
            raise ValueError(f"from_leaves takes boxes with the same fields: box {at[1]} of "
                             f"level {at[0]} and box {other[1]} of level {other[0]} differ in "
                             f"{', '.join(map(repr, names))}")
        for name, on, space, _, _, extensive in next(iter(found), ()):
            if on is None:
                raise TypeError(f"from_leaves averages fields on points or cells onto the boxes "
                                f"it adds; {name!r} is in {space}")
            if extensive and on == "points":
                raise ValueError(f"from_leaves does not coarsen an extensive point field, as "
                                 f"{name!r} is: a coarse point takes the fine point's value "
                                 f"there, losing the amounts of the fine points between; give "
                                 f"it as a density, or on cells, where it is summed")
        return next(iter(found), None)

    every = [part for part in agree(world, mine) if part is not None]
    if any(part != every[0] for part in every):
        raise ValueError("from_leaves takes boxes with the same fields, on every rank")
    return every[0] if every else ()


def _joined_values(device, starts, given):
    """A field's values on ``device`` in one new array: ``given`` each box's own, from
    its place in ``starts``, or None for an added box, left to `_average`."""
    with device:
        given = [(start, arrays.materialize(values))
                 for start, values in zip(starts, given) if values is not None]
        # Every added box has a leaf under it on its device.
        whole = tack.empty((int(starts[-1]),), given[0][1].dtype)
        arrays._copy_runs([v for _, v in given], [int(at) for at, _ in given], whole)
    return whole


def _values(leaves, likes, counts, fields):
    """Every box's fields' values, a list of each field's: this rank's boxes' views of
    one new array a field and device, the boxes in the hierarchy's order. ``leaves``:
    each box's leaf, whose values are copied, or None for an added box; ``likes``: each
    box's leaf, or the first under it; ``counts``: how many values each box has of each
    field."""
    out = [[None] * len(likes) for _ in range(fields)]
    entries = [None if leaf is None else leaf.fields.entries() for leaf in leaves]
    for device, ks in _by_device(likes):
        for e in range(fields):
            starts = list(itertools.accumulate((counts[e][k] for k in ks), initial=0))
            whole = _joined_values(device, starts, [
                None if entries[k] is None else entries[k][e][1].values for k in ks])
            for k, view in zip(ks, whole._row_views(starts)):
                out[e][k] = view
    return out


def _store(leaves, known, amr, counts, corners, spacing, like):
    """The hierarchy's boxes as a table (`_box_store`), its fields' values the leaves'
    and, for the added boxes, still to be averaged. ``leaves``: the rank's, ``known``
    what a table needs of them (`_box_store.alike`), ``counts`` each level's; ``corners``
    and ``spacing``: each level's added boxes' images; ``like``: each box's leaf (its own,
    or the first under it), by its place in ``leaves``."""
    starts = np.concatenate([[0], np.cumsum([len(at) for at in like])])
    every = np.concatenate(like)
    # A level's leaves come first, then the boxes added.
    own = np.concatenate([np.arange(len(at)) < n for n, at in zip(counts, like)])
    corner, step = known.corners[every], known.spacing[every]
    for level, n in enumerate(counts):
        if starts[level] + n < starts[level + 1]:
            at = slice(starts[level] + n, starts[level + 1])
            corner[at], step[at] = corners[level], spacing[level]
    boxes = np.concatenate([amr._boxes[level][amr._first[level]:amr._first[level] + len(at)]
                            for level, at in enumerate(like)])
    span = boxes[:, 1, :amr.dimension] - boxes[:, 0, :amr.dimension]
    reach = np.maximum((span + 1).prod(axis=1), 12 * span.prod(axis=1))
    devices, part_of = [], np.zeros(len(leaves), np.int64)
    # In the order the hierarchy's boxes come to them.
    order = every[np.sort(np.unique(every, return_index=True)[1])]
    for p, (device, ks) in enumerate(_by_device([leaves[k] for k in order])):
        devices.append(device)
        part_of[order[ks]] = p
    store = BoxStore(boxes, starts, amr.dimension, corner, step, known.dtype, known.frame,
                     known.wide[every] | (reach > ids.LIMIT), devices, part_of[every])
    store.fields = known.fields
    for field, values in zip(known.fields, known.values):
        for p, device in enumerate(devices):
            ks = store.members[p]
            field.values.append(_joined_values(
                device, store.starts[field.on][p].tolist(),
                [values[k] if mine else None
                 for k, mine in zip(every[ks].tolist(), own[ks].tolist())]))
    return store


def _with_values(leaf, values):
    """A copy of ``leaf``, its fields its own objects, of ``values``."""
    out = leaf._with_ghosts(leaf.ghosts, check=False)
    for entry, new in zip(out._fields._entries, values):
        given = entry[1]
        field = entry[1] = type(given).__new__(type(given))
        field.__dict__.update(given.__dict__)       # copy.copy's, without its protocol
        field.values = new
    return out


def _parent(cells, like, coordinates, values, d):
    """An added box of ``cells``: its fields as those of the leaf ``like``, of
    ``values``. Assembled unchecked: its parts are made here, of its sizes."""
    lo, hi = cells.tolist()
    dims = tuple(hi[a] - lo[a] + 1 for a in range(d))
    device = _box_device(like)
    size = max(math.prod(dims), 12 * math.prod(n - 1 for n in dims))
    topology = StructuredTopology._assembled(
        dims, tuple(lo[:d]), ids.choose(like.topology.id_dtype, size), device._backend)
    entries = []
    for (name, field), new in zip(like.fields.entries(), values):
        space = field.space
        if isinstance(space, Values):
            target = Values(topology, space.on)
        else:
            target = Constant(topology) if isinstance(space, Constant) else H1(topology)
        made = Field._assembled(target, new, field.unit)
        made._kind = field.kind
        entries.append((name, made))
    return DataSet._assembled(topology, Field._assembled(H1(topology), coordinates, like.unit),
                              entries, origin=like.origin, time=like.time,
                              time_unit=like.time_unit)


def _average(amr, schema, values, store=None):
    """Fill the added boxes' fields (``values``, each field's of this rank's boxes in the
    hierarchy's order, or its `StoredField` in ``store``), finest level first, by
    ``average_down``'s rules; an integer cell field that is not extensive (a label) takes
    the fine cell's at the coarse cell's low corner."""
    from tack.dataset.algorithms.amr_ghosts import _average_level, _Groups

    starts = list(itertools.accumulate((len(pieces) for pieces in amr.levels), initial=0))
    for level in range(amr.num_levels - 2, -1, -1):
        onto = amr._added[level]
        if not onto.any():
            continue
        groups = _Groups(amr, amr._extents, levels=(level, level + 1), store=store)
        for e, (_, on, _, code, _, extensive) in enumerate(schema):
            how = ("points" if on == "points" else "sum" if extensive else
                   "average" if np.dtype(code).kind == "f" else "first")
            # The type from any box: a rank may have none on these two levels.
            if store is not None:
                given, dtype = values[e], values[e].values[0].dtype
            else:
                given = values[e][starts[level]:starts[level + 2]]
                dtype = values[e][0].dtype if values[e] else None
            _average_level(amr, groups, level, how, given, dtype, onto=onto)


def complete(cls, given, ratios, domain, world):
    """``AMRDataSet.from_leaves``: ``given`` each level's list of this rank's leaves."""
    from tack.dataset.partitioned import agree

    amr = cls.__new__(cls)
    amr.world = world
    amr.dimension = d = amr._dimension(given)
    amr.ratios = amr._ratios(ratios, len(given))
    counts = amr._gather(amr._indices(given))
    amr._check_overlaps()
    ranks = [np.repeat(np.arange(len(n)), n) for n in counts]
    levels = completed(amr._boxes, ranks, amr.ratios, d)
    if not any(level.added.any() for level in levels):
        amr._made(given, domain, nested=True)
        return amr

    every = [leaf for pieces in given for leaf in pieces]
    known = alike(every, d)             # this rank's: a table of its boxes, or none
    kinds = set().union(*agree(world, lambda: {"image"} if known is not None else
                               _kinds_of_geometry(given)))
    images = kinds == {"image"}
    geometry = _Images(world, d) if images else _Axes(world, d)
    schema = _schema(world, given, one=known is not None)
    first = list(itertools.accumulate((len(pieces) for pieces in given), initial=0))
    # Each level's boxes of this rank: its leaves, then those added; ``like`` the leaf each
    # is made like (its own, or its first child's, down to a leaf), by its place in ``every``.
    n = len(given)
    like, places, new, corners, spacing = ([None] * n for _ in range(5))
    for level in range(n - 1, -1, -1):
        here, leaves = levels[level], given[level]
        geometry.level(level, leaves, amr.ratios[level] if level < n - 1 else (1, 1, 1))
        mine = np.flatnonzero(here.rank == world.rank)
        # A rank's boxes are together in a level's order, the added ones last.
        amr._first[level] = int(np.searchsorted(here.rank, world.rank))
        amr._boxes[level] = here.boxes
        made = mine[here.added[mine]]
        under = (like[level + 1][here.child[made] - amr._first[level + 1]] if len(made)
                 else np.zeros(0, np.int64))
        like[level] = np.concatenate([np.arange(first[level], first[level + 1]), under])
        new[level] = here.boxes[made]
        if images:
            places[level] = geometry.lattice
            if known is not None and len(made):
                corners[level] = geometry.corners(new[level], known.frame["origin"])
                spacing[level] = geometry.lattice[0]
        else:
            under = [every[k] for k in under]
            places[level] = geometry.coordinates(new[level], under)
            geometry.done(level, leaves, list(zip(new[level], places[level], under)))
    added = [level.added for level in levels]
    if images and known is not None:
        store = _store(every, known, amr, [len(pieces) for pieces in given], corners, spacing,
                       like)
        amr._made_of(store, given, domain, added, nested=True)
        _average(amr, schema, store.fields, store)
        return amr

    if images:
        for level, lattice in enumerate(places):
            geometry.lattice = lattice
            places[level] = geometry.coordinates(new[level],
                                                 [every[k] for k in like[level][len(given[level]):]])
    likes = [[every[k] for k in at] for at in like]
    own = [leaf for pieces, boxes in zip(given, new) for leaf in (*pieces, *[None] * len(boxes))]
    mine = np.concatenate([amr._boxes[level][amr._first[level]:amr._first[level] + len(at)]
                           for level, at in enumerate(likes)])
    span = mine[:, 1, :d] - mine[:, 0, :d]
    sizes = {"cells": span.prod(axis=1).tolist(), "points": (span + 1).prod(axis=1).tolist()}
    values = _values(own, [leaf for level in likes for leaf in level],
                     [sizes[on] for _, on, *_ in schema], len(schema))
    boxes, k = [], 0
    for level, leaves in enumerate(given):
        row = [_with_values(leaf, [v[k + n] for v in values]) for n, leaf in enumerate(leaves)]
        k += len(row)
        for cells, coordinates, leaf in zip(new[level], places[level],
                                            likes[level][len(leaves):]):
            row.append(_parent(cells, leaf, coordinates, [v[k] for v in values], d))
            k += 1
        boxes.append(row)
    amr._made(boxes, domain, added, own=True, nested=True)
    _average(amr, schema, values)
    return amr
