# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The connected components of an octree's visible leaves, through the faces
between them (``td.connected_components`` of an ``OctreeDataSet``; plan
``octrees.md``, D5): astrophysics' clump finder is ``connected_components`` of a
``threshold``.

Union-find on the device over the face list (``_octree_topology.faces``): each
face between two visible leaves hooks the larger root under the smaller (an
atomic minimum, so concurrent hooks agree), then every leaf jumps to its root,
until nothing changes. A component's root is its lowest node, so the components
are numbered in the order of their lowest node, as a mesh's are by their lowest
cell.
"""

import tack
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts


@tack.kernel
def _visible_leaves(marks, refined_or_hidden, labels):
    # A visible leaf starts as its own root; any other node -1.
    for n in range(labels.shape[0]):
        labels[n] = n if (marks[n] & refined_or_hidden) == 0 else -1


@tack.kernel
def _hook_faces(small, large, labels, changed):
    for f in range(small.shape[0]):
        a = small[f]
        b = large[f]
        if b >= 0:
            la = labels[a]
            lb = labels[b]
            if la >= 0 and lb >= 0 and la != lb:
                tack.atomic_min(labels, max(la, lb), min(la, lb))
                if changed[0] == 0:
                    tack.atomic_max(changed, 0, 1)


@tack.kernel
def _jump(labels):
    for v in range(labels.shape[0]):
        r = labels[v]
        if r >= 0:
            while labels[r] != r:
                r = labels[r]
            labels[v] = r


@tack.kernel
def _roots(labels, flags):
    for n in range(flags.shape[0]):
        flags[n] = 1 if labels[n] == n else 0


@tack.kernel
def _numbered(labels, numbers, out):
    for n in range(out.shape[0]):
        out[n] = numbers[labels[n]] - 1 if labels[n] >= 0 else -1


def _across_ranks(octree, labels, label):
    """The regions of a rank's part, grown by its ghost ring (collective): its local
    components (``labels``, each leaf's root, ghosts included) joined across the
    seams and numbered as one process numbers the whole's.

    A ghost leaf is its owner's leaf, so the component holding it here and the one
    holding it on its owner are one region: every rank shares its ghosts' keys and
    components, each owner matches them to its own leaves, and every rank joins
    the pairs alike (union-find on the host, over each rank's components). A
    region's number is its place among the regions ordered by their lowest own
    leaf in pre-order (by tree, then key carried to the finest level), the order
    of the lowest nodes one process numbers by. The ghosts take their owners'."""
    import numpy as np

    from tack.dataset.octree import MAX_LEVEL

    world, d = octree.world, octree.dimension
    lab = np.asarray(labels.numpy()).astype(np.int64)
    marks = octree.marks.numpy()
    visible = lab >= 0
    own = visible & ((marks & int(Ghosts.REMOTECELL | Ghosts.DUPLICATECELL)) == 0)
    ghost = visible & ((marks & int(Ghosts.DUPLICATECELL)) != 0)
    tree, level, key = octree._tree, octree._level, octree._key
    carried = key << (d * (MAX_LEVEL[d] - level)).astype(np.uint64)
    # Each local component's lowest own leaf: (tree, carried key), sorted per component.
    lowest = {}
    if own.any():
        c, t, k = lab[own], tree[own], carried[own]
        order = np.lexsort((k, t, c))
        firsts = order[np.r_[True, c[order][1:] != c[order][:-1]]]
        lowest = {int(a): (int(b), int(e)) for a, b, e in zip(c[firsts], t[firsts], k[firsts])}
    kind = np.dtype([("tree", np.int64), ("level", np.int64), ("key", np.uint64)])

    def rows(which):
        out = np.empty(int(which.sum()), kind)
        out["tree"], out["level"], out["key"] = tree[which], level[which], key[which]
        return out

    ghosts = world._allgather((rows(ghost), lab[ghost]))
    # Ties: another rank's ghost that is this rank's own leaf.
    mine = rows(own)
    order = np.argsort(mine, kind="stable")
    sorted_rows, sorted_labels = mine[order], lab[own][order]
    ties = []
    for r, (theirs, their_labels) in enumerate(ghosts):
        if r == world.rank or not len(theirs):
            continue
        at = np.searchsorted(sorted_rows, theirs)
        at = np.minimum(at, max(len(sorted_rows) - 1, 0))
        hit = (len(sorted_rows) > 0) & (sorted_rows[at] == theirs) if len(sorted_rows) else \
            np.zeros(len(theirs), bool)
        ties += [((r, int(a)), (world.rank, int(sorted_labels[i])))
                 for a, i in zip(their_labels[hit], at[hit])]
    everything = world._allgather((ties, lowest))
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r, (_, low) in enumerate(everything):
        for c in low:
            find((r, c))
    for rank_ties, _ in everything:
        for a, b in rank_ties:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    first = {}
    for r, (_, low) in enumerate(everything):
        for c, here in low.items():
            root = find((r, c))
            if root not in first or here < first[root]:
                first[root] = here
    number = {root: i for i, root in enumerate(sorted(first, key=first.get))}
    out = np.full(len(lab), -1, np.int64)
    if visible.any():
        components, at = np.unique(lab[visible], return_inverse=True)
        numbers = np.array([number.get(find((world.rank, int(c))), -1) for c in components],
                           np.int64)
        out[visible] = numbers[at]
    with octree.device:
        return tack.array(out.astype(label.numpy_dtype), label)


def octree_components(octree):
    """``octree`` with a field ``region``: each visible leaf's component, through the
    faces between visible leaves, numbered from 0 in the order of each component's
    lowest node; -1 at refined and hidden nodes."""
    from tack.algorithms import inclusive_scan
    from tack.dataset.algorithms.octrees import _with

    n = octree.num_nodes
    found = ot.faces(octree)
    # 32-bit labels while the nodes' numbers fit: the hooks are atomic minima, which
    # Metal and Level Zero have for 32-bit integers only.
    label = tack.i32 if n < 2**31 - 1 else tack.i64
    with octree.device:
        labels = tack.empty((n,), label)
        region = tack.empty((n,), label)
        if n:
            _visible_leaves(octree.marks, int(Ghosts.REFINEDCELL | Ghosts.HIDDENCELL), labels)
            changed = tack.zeros((1,), tack.i32)
            while True:
                changed.fill(0)
                _hook_faces(found.small, found.large, labels, changed)
                _jump(labels)
                if int(changed[0]) == 0:
                    break
            if octree.world.size == 1:
                flags = tack.empty((n,), tack.i32)
                numbers = tack.empty((n,), label)
                _roots(labels, flags)
                inclusive_scan(flags, numbers, n)
                _numbered(labels, numbers, region)
    if octree.world.size > 1:
        region = _across_ranks(octree, labels, label)
    fields = dict(octree.fields)
    fields["region"] = region
    return _with(octree, list(fields), fields)
