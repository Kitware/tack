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
  belongs to the region its centre lies in (``Cuts.region_of``), and in the others it
  is marked ``DUPLICATECELL``.
- **The move** (D4): each rank sends its own leaves (never placeholders or ghosts)
  to the ranks holding the regions they meet, with their tree, level, key, whether
  they are hidden and their fields; each rank's leaves make a local forest
  (``partial``), its ghost ring is grown (``ghost_cells``), and the copies of D3 are
  marked last, since the ring is grown from a forest without ghosts.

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


def _meets(cuts, lo, hi):
    """For leaves of boxes ``lo``, ``hi`` (``(n, 3)``, world): every (leaf, region)
    whose boxes overlap, by walking the cuts' tree (a box with a face on a plane is
    on one side of it)."""
    leaves, found = [], []
    if not cuts.tree:
        return np.arange(len(lo)), np.zeros(len(lo), np.int64)
    stack = [(0, np.arange(len(lo)))]
    while stack:
        node, which = stack.pop()
        if not len(which):
            continue
        if node < 0:
            leaves.append(which)
            found.append(np.full(len(which), -1 - node, np.int64))
            continue
        axis, position, below, above = cuts.tree[node]
        stack.append((below, which[lo[which, axis] < position]))
        stack.append((above, which[hi[which, axis] > position]))
    if not leaves:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(leaves), np.concatenate(found)


def octree_redistribute(octree, cuts, names):
    """``td.redistribute`` of a rank's local forest: collective over ``octree.world``."""
    from tack.dataset.algorithms.ghost_cells import ghost_cells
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
    d = octree.dimension
    dims, axes, origin = _lattice(octree)
    own = _own_leaves(octree)
    root, coords, lv = _places(octree, own, dims)
    lo = np.empty((len(own), 3))
    hi = np.empty((len(own), 3))
    for a in range(3):
        if a < d:
            lo[:, a] = _at(axes[a], root[:, a], coords[:, a], lv)
            hi[:, a] = _at(axes[a], root[:, a], coords[:, a] + 1, lv)
        else:
            lo[:, a] = hi[:, a] = axes[a][0]
    lo += origin
    hi += origin
    owner = cuts.region_of((lo + hi) / 2) if len(own) else np.zeros(0, np.int64)
    leaf, region = _meets(cuts, lo, hi)
    destination = rank_of[region]
    # A leaf goes once to each rank, however many of its regions it meets there; it
    # is a copy there unless that rank holds the region its centre lies in.
    pairs = np.unique(np.stack([leaf, destination], axis=1), axis=0) if len(leaf) else \
        np.zeros((0, 2), np.int64)
    leaf, destination = pairs[:, 0], pairs[:, 1]
    copy = rank_of[owner[leaf]] != destination
    hidden = (octree.marks.numpy()[own] & _HIDDEN) != 0
    values = {name: np.asarray(arrays.to_host(octree._field_values(name))) for name in names}
    outgoing = {me: {}}
    with octree.device:
        for rank in np.unique(destination):
            sent = leaf[destination == rank]
            nodes = own[sent]
            message = {"tree": tack.array(octree._tree[nodes].astype(np.int64), tack.i64),
                       "level": tack.array(octree._level[nodes].astype(np.int64), tack.i64),
                       "key": tack.array(np.asarray(octree._key[nodes], np.uint64), tack.u64),
                       "flags": tack.array((hidden[sent] * 1 + copy[destination == rank] * 2)
                                           .astype(np.uint8), tack.u8)}
            for name, v in values.items():
                message["f:" + name] = _array(v[nodes])
            outgoing[me][int(rank)] = message
    received = blocks.exchange(outgoing)[me]
    parts_of = {c: [np.asarray(arrays.to_host(m[c])) for m in received.values()]
                for c in ("tree", "level", "key", "flags", *("f:" + n for n in names))}

    def joined(c, dtype, shape=()):
        got = parts_of[c]
        return np.concatenate(got) if got else np.zeros((0, *shape), dtype)

    tree = joined("tree", np.int64)
    level = joined("level", np.int64)
    key = joined("key", np.uint64)
    flags = joined("flags", np.uint8)
    fields = {name: joined("f:" + name, values[name].dtype, values[name].shape[1:])
              for name in names}
    units = {k: u for k, u in octree.units.items() if k in names}
    # The region's leaves as a local forest, copies counted as its own, grown by its
    # ring; then the copies marked.
    forest = OctreeDataSet(octree.roots, tree, level, key, fields=fields,
                           mask=(flags & 1) != 0, world=world, units=units, partial=True)
    grown = ghost_cells(forest, fields=list(names))
    duplicate = (grown.marks.numpy() & _DUPLICATE) != 0
    copies = (flags & 2) != 0
    if copies.any():
        duplicate |= _matching(grown, tree[copies], level[copies], key[copies])
    marks = grown.marks.numpy()
    out = OctreeDataSet(grown.roots, grown._tree, grown._level, grown._key,
                        fields={n: grown.fields[n] for n in names},
                        mask=(marks & _HIDDEN) != 0, world=world, units=units,
                        _ordered=True, _remote=(marks & _REMOTE) != 0, _duplicate=duplicate)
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


def _matching(octree, tree, level, key):
    """Which of ``octree``'s nodes are among the nodes ``(tree, level, key)``: each
    node packed into one int64 (its key, its level, its tree above them) where that
    fits, else compared as rows."""
    from tack.dataset.octree import _packing

    keys = np.concatenate([np.asarray(key, np.uint64), octree._key]).view(np.int64)
    levels = np.concatenate([np.asarray(level, np.int64), octree._level.astype(np.int64)])
    trees = np.concatenate([np.asarray(tree, np.int64), octree._tree.astype(np.int64)])
    inner = _packing(levels, keys)
    outer = None if inner is None else _packing(trees, (levels << inner) | keys)
    n = len(np.asarray(tree))
    if outer is not None:
        packed = (trees << outer) | (levels << inner) | keys
        wanted = np.sort(packed[:n])
        mine = packed[n:]
        at = np.minimum(np.searchsorted(wanted, mine), max(len(wanted) - 1, 0))
        return (wanted[at] == mine) if len(wanted) else np.zeros(len(mine), bool)
    rows = np.stack([trees, levels, keys], axis=1)
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    hit = np.zeros(int(inverse.max()) + 1, bool)
    hit[inverse[:n]] = True
    return hit[inverse[n:]]
