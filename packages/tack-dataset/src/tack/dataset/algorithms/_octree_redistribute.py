# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree's leaves redistributed into kd regions (``td.kd_cuts`` and
``td.redistribute`` of an ``OctreeDataSet``; plan ``octree-redistribution.md``).

- **Cuts on a lattice** (D2): every plane lies on level ``L``'s lattice over the
  root grid (a quarter root by default), so a leaf of level ``L`` or finer never
  crosses one. Each split shares the leaves by count, from their centres: every rank
  counts its own leaves along the split's axis, the ranks add the counts
  (``all_reduce``, one for every split of a depth of the tree), and every rank picks
  the same plane. The result is a ``Cuts``, the meshes' type, so geometry is cut by
  the same planes.
- **Leaves a plane crosses** (D3) go whole to every region they meet; a leaf
  belongs to the region its centre lies in (as ``Cuts.region_of`` has it), and in the others it
  is marked ``DUPLICATECELL``.
- **The move** (D4): each rank sends its own leaves (never placeholders or ghosts),
  with their tree, level, key, whether they are hidden and their fields, in one
  exchange: to each rank whose regions they reach, and to each whose regions they
  touch, as their ring. A region's reach is its box grown by how far the leaves
  that cross into it stick out (one small ``all_reduce``), so every leaf touching
  one it holds comes too: a superset of ``ghost_cells``' one-leaf ring, without
  probing. Each rank makes its leaves one local forest (``partial``), owned where
  the region holding their centre is its own, ``DUPLICATECELL`` elsewhere.

Every point of the lattice, a plane or a leaf's face, is computed from the root line
below it and a fraction of the root (``_at``): a dyadic fraction, so the same point
is the same float wherever it is computed, and a leaf whose face lies on a plane is
on one side of it.
"""

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _unkey

__all__ = ["octree_kd_cuts", "octree_redistribute", "regions_of"]

_REMOTE = int(Ghosts.REMOTECELL)
_DUPLICATE = int(Ghosts.DUPLICATECELL)
_HIDDEN = int(Ghosts.HIDDENCELL)


def _lattice(octree):
    """The root grid: its cells along each axis (1 along z in 2D), its lines relative
    to the origin (a 2D grid's z its plane's, twice), and the origin."""
    from tack.dataset.octree import _root_axes, _root_cells

    d = octree.dimension
    axes = list(_root_axes(octree.roots))
    dims = [len(axes[a]) - 1 for a in range(d)]
    if d == 2:
        z = float(_root_cells(octree.roots)[0][0, 2])
        axes.append(np.array([z, z]))
        dims.append(1)
    return dims, axes, np.asarray(octree.origin, np.float64)


def _at(lines, root, numerator, shift):
    """World positions (less the origin) of ``root + numerator / 2**shift`` (arrays)
    on an axis whose root lines are ``lines``: a whole root's line exactly, else the
    line below and a dyadic fraction of the root, so the same point is the same float
    however it is spelled."""
    shift = np.atleast_1d(np.asarray(shift, np.int64))
    numerator = np.atleast_1d(np.asarray(numerator, np.int64))
    root = np.atleast_1d(np.asarray(root, np.int64)) + (numerator >> shift)
    numerator = numerator & ((np.int64(1) << shift) - 1)
    root = np.minimum(root, len(lines) - 1)
    out = lines[root].astype(np.float64)
    inside = numerator != 0
    r = root[inside]
    scale = np.broadcast_to(np.ldexp(1.0, shift), numerator.shape)[inside]
    out[inside] = lines[r] + (lines[np.minimum(r + 1, len(lines) - 1)] - lines[r]) * \
        (numerator[inside] / scale)
    return out


@tack.kernel
def _leaf_boxes(nodes, tree, level, key, nx, ny, dimension, finest, lo, size):
    # Each node's box on the finest level's lattice over the whole root grid: its
    # lower corner (three i64 a node; z 0 in 2D) and its side.
    for c in range(nodes.shape[0]):
        n = nodes[c]
        lv = tack.i64(level[n])
        i, j, m = _unkey(key[n], lv, dimension)
        shift = tack.i64(finest) - lv
        t = tree[n]
        lo[3 * c] = ((t % nx) << tack.i64(finest)) + (tack.i64(i) << shift)
        lo[3 * c + 1] = (((t // nx) % ny) << tack.i64(finest)) + (tack.i64(j) << shift)
        if dimension == 3:
            lo[3 * c + 2] = ((t // (nx * ny)) << tack.i64(finest)) + (tack.i64(m) << shift)
        else:
            lo[3 * c + 2] = tack.i64(0)
        size[c] = tack.i64(1) << shift


@tack.kernel
def _owners(lo, size, axis, ceil1, floor1, ceil2, below, above, owner, meets):
    # Each leaf's owner, the region its centre lies in (a centre on a plane is above
    # it), and how many regions its open box overlaps, by the cuts' tree: a plane at
    # p is below a box from lo when lo < ceil(p), above it when lo + size > floor(p),
    # and a centre is below when 2 lo + size < ceil(2 p).
    for c in range(size.shape[0]):
        s = size[c]
        node = tack.i32(0)
        while node >= 0:
            a = axis[node]
            if 2 * lo[3 * c + a] + s < ceil2[node]:
                node = below[node]
            else:
                node = above[node]
        owner[c] = -1 - node
        stack = tack.local_array(tack.i32, 128)
        stack[0] = tack.i32(0)
        top = 1
        k = 0
        while top > 0:
            top -= 1
            p = stack[top]
            if p < 0:
                k += 1
            else:
                a = axis[p]
                x = lo[3 * c + a]
                if x < ceil1[p]:
                    stack[top] = below[p]
                    top += 1
                if x + s > floor1[p]:
                    stack[top] = above[p]
                    top += 1
        meets[c] = tack.i32(k)


@tack.kernel
def _touching(lo, size, dimension, below, above, reach_lo, reach_hi, write, offsets, counts,
              out):
    # The regions whose reach each leaf's closed box touches, by the cuts' tree,
    # past every subtree whose regions' reach it misses (``reach_lo``, ``reach_hi``:
    # for each node and side, the union of the reach of its regions there, rounded
    # inward to the lattice). Run twice: to count (``write`` 0, to ``counts``) and,
    # after a scan, to write them from ``offsets[c]``.
    for c in range(size.shape[0]):
        s = size[c]
        at = tack.i64(0)
        if write == 1:
            at = offsets[c]
        stack = tack.local_array(tack.i32, 128)
        stack[0] = tack.i32(0)
        top = 1
        k = tack.i64(0)
        while top > 0:
            top -= 1
            p = stack[top]
            if p < 0:
                if write == 1:
                    out[at + k] = -1 - p
                k += 1
            else:
                for side in range(2):
                    b = 6 * p + 3 * side
                    hit = 1
                    for a in range(dimension):
                        x = lo[3 * c + a]
                        if x > reach_hi[b + a] or x + s < reach_lo[b + a]:
                            hit = 0
                    if hit == 1:
                        if side == 0:
                            stack[top] = below[p]
                        else:
                            stack[top] = above[p]
                        top += 1
        if write == 0:
            counts[c] = k


def _plane_lattice(axes, origin, finest):
    """A world position along an axis on the finest lattice (relative to the root
    grid): an integer where it is a lattice point, to within rounding, else the
    fraction."""
    def at(a, position):
        lines = axes[a]
        x = position - origin[a]
        i = int(np.clip(np.searchsorted(lines, x, side="right") - 1, 0, len(lines) - 2))
        v = (i + (x - lines[i]) / (lines[i + 1] - lines[i])) * float(1 << finest)
        r = round(v)
        return float(r) if abs(v - r) < 1e-6 else v
    return at


def _deinterleave(key, level, dimension):
    """Each node's integer coordinates in its tree at its level, ``(n, 3)``."""
    key = np.asarray(key, np.uint64)
    out = np.zeros((len(key), 3), np.int64)
    bits = int(level.max()) if len(level) else 0
    for b in range(bits):
        for a in range(dimension):
            out[:, a] |= ((key >> np.uint64(dimension * b + a)) & np.uint64(1)).astype(
                np.int64) << b
    return out


def _own_leaves(octree):
    """This rank's own leaves (neither placeholders nor ghosts): their indices."""
    marks = octree.marks.numpy()
    return np.flatnonzero(octree.is_leaf & ((marks & (_REMOTE | _DUPLICATE)) == 0))


def _places(octree, which, dims):
    """The leaves ``which``: their root's cell ``(n, 3)``, their coordinates in it
    ``(n, 3)`` and their level."""
    tree = octree._tree[which].astype(np.int64)
    level = octree._level[which].astype(np.int64)
    nx, ny = dims[0], dims[1]
    root = np.stack([tree % nx, tree // nx % ny, tree // (nx * ny)], axis=1)
    return root, _deinterleave(octree._key[which], level, octree.dimension), level


def octree_kd_cuts(octree, parts=None, level=None):
    """``td.kd_cuts`` of a rank's local forest: collective over ``octree.world``."""
    from tack.dataset.algorithms.redistribute import Cuts

    world = octree.world
    parts = world.size if parts is None else int(parts)
    if parts < 1:
        raise ValueError(f"kd_cuts makes at least one region, not {parts}")
    blocks = tc.Blocks([octree.device], world)
    me = blocks.local.start
    finest = int(blocks.all_reduce({me: octree.finest}, op="max"))
    lattice = min(2, finest) if level is None else int(level)
    if lattice < 0:
        raise ValueError(f"kd_cuts' lattice is a level, 0 or finer, not {lattice}")
    d = octree.dimension
    dims, axes, origin = _lattice(octree)
    extent = [dims[a] << lattice if a < d else 1 for a in range(3)]
    own = _own_leaves(octree)
    root, coords, lv = _places(octree, own, dims)
    # Each leaf's centre on the lattice, in halves of its cells: a leaf at least as
    # fine as the lattice lies in one cell (its centre that cell's), a coarser one
    # spans 2**(lattice - level) cells.
    span = np.where(lv < lattice, 1 << np.maximum(lattice - lv, 0), 1)
    corner = np.where(lv[:, None] >= lattice,
                      coords >> np.maximum(lv - lattice, 0)[:, None],
                      coords << np.maximum(lattice - lv, 0)[:, None])
    corner = (root << lattice) + corner
    centre = 2 * corner + np.where(lv[:, None] >= lattice, 1, span[:, None])
    cell = centre // 2                     # a centre on a plane counts above it

    def world_at(a, v):
        return float(_at(axes[a], v >> lattice, v & ((1 << lattice) - 1), lattice)[0]
                     + origin[a]) if a < d else float(axes[a][0] + origin[a])

    tree = []
    regions = [None] * parts
    # A depth of the tree at a time: (node, lo, hi, first region, parts, its leaves).
    nodes = [(None, [0, 0, 0], list(extent), 0, parts, np.arange(len(own)))]
    while nodes:
        splits, done = [], []
        for parent, lo, hi, first, n, which in nodes:
            if n == 1:
                done.append((parent, first, lo, hi))
                continue
            lengths = [world_at(a, hi[a]) - world_at(a, lo[a]) if a < d and
                       hi[a] - lo[a] > 1 else -1.0 for a in range(3)]
            axis = int(np.argmax(lengths))
            if lengths[axis] < 0:
                raise ValueError(f"kd_cuts: {parts} regions cannot be cut on level "
                                 f"{lattice}'s lattice: a region is one cell wide")
            splits.append((parent, lo, hi, first, n, which, axis))
        for parent, first, lo, hi in done:
            box = tuple(v for a in range(3) for v in (world_at(a, lo[a]), world_at(a, hi[a])))
            regions[first] = box
            _attach(tree, parent, -1 - first)
        if not splits:
            break
        counts = [np.bincount(cell[which, axis] - lo[axis], minlength=hi[axis] - lo[axis])
                  for _, lo, hi, _, _, which, axis in splits]
        bounds = np.cumsum([0] + [len(c) for c in counts])
        total = blocks.all_reduce({me: np.concatenate(counts).astype(np.int64)})
        nodes = []
        for k, (parent, lo, hi, first, n, which, axis) in enumerate(splits):
            line = np.asarray(total[bounds[k]:bounds[k + 1]], np.int64)
            below = n // 2
            plane = lo[axis] + _median(line, below / n)
            node = len(tree)
            tree.append([axis, world_at(axis, plane), None, None])
            _attach(tree, parent, node)
            low = cell[which, axis] < plane
            upper, lower = list(hi), list(lo)
            upper[axis], lower[axis] = plane, plane
            nodes.append(((node, 2), lo, upper, first, below, which[low]))
            nodes.append(((node, 3), lower, hi, first + below, n - below, which[~low]))
    return Cuts([tuple(t) for t in tree], regions)


def _median(line, share):
    """Where to cut a line of counts (cells ``0 .. len - 1``) so about ``share`` of
    the count lies below: a plane strictly inside, ``1 .. len - 1``."""
    c = np.cumsum(line)
    if c[-1] == 0:
        return max(1, len(line) // 2)
    k = int(np.searchsorted(c, c[-1] * share))
    # Below the plane after cell k, or before it, whichever comes nearer the share.
    before = c[k - 1] if k > 0 else 0
    plane = k + 1 if abs(c[k] - c[-1] * share) <= abs(before - c[-1] * share) else k
    return int(min(max(plane, 1), len(line) - 1))


def _attach(tree, parent, child):
    """Makes ``child`` (a node's index, or ``-1 - region``) a child of ``parent``
    (``(node, slot)``, slot 2 below and 3 above), or nothing for the root."""
    if parent is not None:
        node, slot = parent
        tree[node][slot] = child


def _meets_lattice(tree, plane, lo, hi):
    """For boxes ``lo``, ``hi`` on the lattice (``(n, 3)``): every (box, region) whose
    open boxes overlap, by the cuts' ``tree`` and its planes ``plane`` on the lattice."""
    leaves, found = [], []
    stack = [(0, np.arange(len(lo)))]
    while stack:
        node, which = stack.pop()
        if not len(which):
            continue
        if node < 0:
            leaves.append(which)
            found.append(np.full(len(which), -1 - node, np.int64))
            continue
        axis, _, below, above = tree[node]
        stack.append((below, which[lo[which, axis] < plane[node]]))
        stack.append((above, which[hi[which, axis] > plane[node]]))
    if not leaves:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(leaves), np.concatenate(found)


def _subtree_reach(tree, low, high):
    """For each node of the cuts' ``tree`` and each side, the union of the reach
    (``low``, ``high``: each region's, ``(parts, 3)`` on the lattice) of its regions
    there, rounded inward to lattice integers: ``(6 * nodes,)`` i64 each, lower and
    upper."""
    spans = {}

    def span(child):
        if child < 0:
            return low[-1 - child], high[-1 - child]
        if child not in spans:
            _, _, below, above = tree[child]
            (a, b), (c, e) = span(below), span(above)
            spans[child] = (np.minimum(a, c), np.maximum(b, e))
        return spans[child]

    out_lo = np.zeros((len(tree), 2, 3), np.int64)
    out_hi = np.zeros((len(tree), 2, 3), np.int64)
    for node, (_, _, below, above) in enumerate(tree):
        for side, child in enumerate((below, above)):
            a, b = span(child)
            out_lo[node, side] = np.ceil(a)
            out_hi[node, side] = np.floor(b)
    return out_lo.reshape(-1), out_hi.reshape(-1)


def octree_redistribute(octree, cuts, names):
    """``td.redistribute`` of a rank's local forest: collective over ``octree.world``."""
    from tack.dataset.octree import OctreeDataSet

    world = octree.world
    parts = len(cuts.regions)
    if parts < world.size:
        raise ValueError(f"redistribute: {parts} regions for {world.size} ranks; every "
                         f"rank needs one")
    if ((octree.marks.numpy() & _DUPLICATE) != 0).any():
        raise ValueError("redistribute moves an octree's own leaves: give it without its "
                         "ghost ring (each rank grows the ring of its region)")
    shares = np.array_split(np.arange(parts), world.size)
    rank_of = np.zeros(parts, np.int64)
    for rank, share in enumerate(shares):
        rank_of[share] = rank
    blocks = tc.Blocks([octree.device], world)
    me = blocks.local.start
    from tack.algorithms import gather

    d = octree.dimension
    dims, axes, origin = _lattice(octree)
    finest = int(blocks.all_reduce({me: octree.finest}, op="max"))
    at = _plane_lattice(axes, origin, finest)
    own = _own_leaves(octree)
    n = len(own)
    # The cuts on the lattice: each plane's ceiling, floor and doubled ceiling, the
    # regions' boxes, and the tree as arrays (one region: a tree of one plane past
    # the domain, every leaf below it).
    tree = cuts.tree or [(0, np.inf, -1, -1)]
    plane = np.array([at(a, p) if np.isfinite(p) else float(dims[a] << finest)
                      for a, p, _, _ in tree])
    boxes = np.array([[at(a, r[2 * a]) if a < d else 0.0 for a in range(3)] +
                      [at(a, r[2 * a + 1]) if a < d else 1.0 for a in range(3)]
                      for r in cuts.regions])
    with octree.device:
        nodes = tack.array(own.astype(np.int64), tack.i64)
        lo = tack.empty((3 * n,), tack.i64)
        size = tack.empty((n,), tack.i64)
        axis = tack.array(np.array([a for a, _, _, _ in tree], np.int32), tack.i32)
        below = tack.array(np.array([b for _, _, b, _ in tree], np.int32), tack.i32)
        above = tack.array(np.array([b for _, _, _, b in tree], np.int32), tack.i32)
        owner = tack.empty((n,), tack.i32)
        meets = tack.empty((n,), tack.i32)
        if n:
            _leaf_boxes(nodes, octree.tree, octree.level, octree.key, dims[0], dims[1], d,
                        finest, lo, size)
            _owners(lo, size, axis, tack.array(np.ceil(plane).astype(np.int64), tack.i64),
                    tack.array(np.floor(plane).astype(np.int64), tack.i64),
                    tack.array(np.ceil(2 * plane).astype(np.int64), tack.i64), below, above,
                    owner, meets)
    owner = owner.numpy().astype(np.int64)
    # Each region's reach: its box grown by the leaves crossing into it (those that
    # meet more than one region: few), the same on every rank.
    low, high = boxes[:, :3].copy(), boxes[:, 3:].copy()
    crossing = np.flatnonzero(meets.numpy() > 1)
    if len(crossing):
        corner = lo.numpy().reshape(-1, 3)[crossing].astype(np.float64)
        side = size.numpy()[crossing].astype(np.float64)
        leaf, region = _meets_lattice(tree, plane, corner, corner + side[:, None])
        np.minimum.at(low, region, corner[leaf])
        np.maximum.at(high, region, (corner + side[:, None])[leaf])
    low = blocks.all_reduce({me: low}, op="min")
    high = blocks.all_reduce({me: high}, op="max")
    reach_lo, reach_hi = _subtree_reach(tree, low, high)
    # Every leaf to each rank whose regions' reach it touches (its ring), once a
    # rank; owned there where that rank holds the region of its centre.
    with octree.device:
        reach_lo = tack.array(reach_lo, tack.i64)
        reach_hi = tack.array(reach_hi, tack.i64)
        counts = tack.empty((n,), tack.i64)
        if n:
            _touching(lo, size, d, below, above, reach_lo, reach_hi, 0, counts, counts,
                      counts)
        number = counts.numpy()
        offsets = np.concatenate(([0], np.cumsum(number)[:-1])).astype(np.int64)
        total = int(number.sum())
        found = tack.empty((max(total, 1),), tack.i32)
        if n:
            _touching(lo, size, d, below, above, reach_lo, reach_hi, 1,
                      tack.array(offsets, tack.i64), counts, found)
    region = found.numpy()[:total].astype(np.int64)
    leaf = np.repeat(np.arange(n), number)
    destination = rank_of[region]
    if total and parts > world.size:
        # A leaf reaching several of one rank's regions goes to it once.
        pairs = np.sort(leaf * world.size + destination)
        pairs = pairs[np.concatenate(([True], pairs[1:] != pairs[:-1]))]
        leaf, destination = pairs // world.size, pairs % world.size
    copy = rank_of[owner[leaf]] != destination
    hidden = (octree.marks.numpy()[own] & _HIDDEN) != 0
    flags = (hidden[leaf] * 1 + copy * 2).astype(np.uint8)
    # Grouped by rank: a radix sort of small integers, and the groups' bounds by count.
    narrow = np.int16 if world.size < 2 ** 15 else np.int32
    order = np.argsort(destination.astype(narrow), kind="stable")
    bounds = np.concatenate(([0], np.cumsum(np.bincount(destination, minlength=world.size))))
    ranks = np.flatnonzero(np.diff(bounds))
    starts, ends = bounds[ranks], bounds[ranks + 1]
    values = {name: octree._field_values(name) for name in names}
    outgoing = {me: {}}
    with octree.device:
        for rank, first, last in zip(ranks, starts, ends):
            chosen = order[first:last]
            where = tack.array(own[leaf[chosen]].astype(np.int64), tack.i64)
            message = {"tree": gather(octree.tree, where), "level": gather(octree.level, where),
                       "key": gather(octree.key, where),
                       "flags": tack.array(flags[chosen], tack.u8)}
            for name, v in values.items():
                message["f:" + name] = gather(v, where)
            outgoing[me][int(rank)] = message
    received = blocks.exchange(outgoing)[me]
    parts_of = {c: [np.asarray(arrays.to_host(m[c])) for m in received.values()]
                for c in ("tree", "level", "key", "flags", *("f:" + n for n in names))}

    def joined(c, dtype, shape=()):
        got = parts_of[c]
        return np.concatenate(got) if got else np.zeros((0, *shape), dtype)

    flags = joined("flags", np.uint8)
    out = OctreeDataSet(octree.roots, joined("tree", np.int64), joined("level", np.int64),
                        joined("key", np.uint64),
                        fields={name: joined("f:" + name,
                                             arrays.dtype_of(values[name]).numpy_dtype,
                                             (arrays.width_of(values[name]),)
                                             if arrays.width_of(values[name]) else ())
                                for name in names},
                        mask=(flags & 1) != 0, world=world,
                        units={k: u for k, u in octree.units.items() if k in names},
                        partial=True, _duplicate=(flags & 2) != 0)
    out.cuts = cuts
    return out


def regions_of(cuts, world):
    """The regions of ``cuts`` a rank of ``world`` holds once redistributed: every
    rank's, in order, as ``redistribute`` shares them out (``array_split``)."""
    return [[int(k) for k in share]
            for share in np.array_split(np.arange(len(cuts.regions)), world.size)]


def _array(host):
    """A host array of a field's values as a Tack array on the current device."""
    host = np.ascontiguousarray(host)
    if host.ndim == 2:
        from tack.lang.types import from_numpy_dtype
        return tack.array(host, tack.vec(host.shape[1], from_numpy_dtype(host.dtype)))
    return tack.array(host)
