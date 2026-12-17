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


def _touching(cuts, low, high, lo, hi):
    """For leaves of boxes ``lo``, ``hi`` (``(n, 3)``, world): every (leaf, region)
    where the leaf's closed box touches the region's reach ``low[k]``, ``high[k]``, by
    walking the cuts' tree past every subtree whose regions' reach it misses."""
    if not cuts.tree:
        hit = np.all((lo <= high[0]) & (hi >= low[0]), axis=1)
        return np.flatnonzero(hit), np.zeros(int(hit.sum()), np.int64)
    # Each subtree's reach: the union of its regions'.
    reach = {}

    def span(node):
        if node < 0:
            return low[-1 - node], high[-1 - node]
        if node not in reach:
            _, _, below, above = cuts.tree[node]
            (a, b), (c, e) = span(below), span(above)
            reach[node] = (np.minimum(a, c), np.maximum(b, e))
        return reach[node]

    span(0)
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
        for child in cuts.tree[node][2:]:
            a, b = span(child)
            stack.append((child, which[np.all((lo[which] <= b) & (hi[which] >= a), axis=1)]))
    if not leaves:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(leaves), np.concatenate(found)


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
    # Each region's reach: its box grown by the leaves that cross into it.
    leaf, region = _meets(cuts, lo, hi)
    boxes = np.asarray(cuts.regions, np.float64)
    low, high = boxes[:, ::2].copy(), boxes[:, 1::2].copy()
    np.minimum.at(low, region, lo[leaf])
    np.maximum.at(high, region, hi[leaf])
    low = blocks.all_reduce({me: low}, op="min")
    high = blocks.all_reduce({me: high}, op="max")
    # Every leaf to each rank whose regions it reaches or touches (its ring), once a
    # rank; owned there where that rank holds the region its centre lies in.
    leaf, region = _touching(cuts, low, high, lo, hi)
    destination = rank_of[region]
    if len(leaf) and parts > world.size:
        # A leaf reaching several of one rank's regions goes to it once.
        pairs = np.sort(leaf * world.size + destination)
        pairs = pairs[np.concatenate(([True], pairs[1:] != pairs[:-1]))]
        leaf, destination = pairs // world.size, pairs % world.size
    copy = rank_of[owner[leaf]] != destination
    hidden = (octree.marks.numpy()[own] & _HIDDEN) != 0
    values = {name: np.asarray(arrays.to_host(octree._field_values(name))) for name in names}
    outgoing = {me: {}}
    with octree.device:
        for rank in np.unique(destination):
            chosen = destination == rank
            sent = leaf[chosen]
            nodes = own[sent]
            message = {"tree": tack.array(octree._tree[nodes].astype(np.int64), tack.i64),
                       "level": tack.array(octree._level[nodes].astype(np.int64), tack.i64),
                       "key": tack.array(np.asarray(octree._key[nodes], np.uint64), tack.u64),
                       "flags": tack.array((hidden[sent] * 1 + copy[chosen] * 2)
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

    flags = joined("flags", np.uint8)
    out = OctreeDataSet(octree.roots, joined("tree", np.int64), joined("level", np.int64),
                        joined("key", np.uint64),
                        fields={name: joined("f:" + name, values[name].dtype,
                                             values[name].shape[1:]) for name in names},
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
