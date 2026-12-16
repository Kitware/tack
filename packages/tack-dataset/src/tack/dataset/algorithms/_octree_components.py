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


def octree_components(octree):
    """``octree`` with a field ``region``: each visible leaf's component, through the
    faces between visible leaves, numbered from 0 in the order of each component's
    lowest node; -1 at refined and hidden nodes."""
    if octree.world.size > 1:
        raise NotImplementedError("connected_components of an octree over ranks joins each rank's "
                                  "regions across the seams: not made yet")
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
            flags = tack.empty((n,), tack.i32)
            numbers = tack.empty((n,), label)
            _roots(labels, flags)
            inclusive_scan(flags, numbers, n)
            _numbered(labels, numbers, region)
    fields = dict(octree.fields)
    fields["region"] = region
    return _with(octree, list(fields), fields)
