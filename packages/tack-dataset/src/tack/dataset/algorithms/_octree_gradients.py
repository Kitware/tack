# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Gradients of an octree's cell fields (``td.gradients`` of an ``OctreeDataSet``;
plan ``octrees.md``, D6 and D7): a local linear fit at each visible leaf, by least
squares over the visible leaves across its faces, each weighted by the inverse
squared distance between centres. Exact for a linear field, it needs only face
neighbours and gives a value on every leaf, at a hidden neighbour or the domain's
edge too.

Across a face is the neighbour itself when it is an equal or larger leaf, or the
leaves of a refined neighbour's subtree that touch the face (2^(d-1) of them with
2:1 balance, more without), found by a stack down its children; a refined node's
value is never read. Each leaf's list is counted, scanned and written, then each
leaf solves its 3x3 normal equations (in 2D the z row pinned, the gradient's z
zero), NaN where they are singular: neighbours on a line or in a plane, beside
hidden leaves or the domain's edge. A vector field's components are fitted one at a time, the gradient of
component ``i`` along axis ``j`` at entry ``3 * i + j``.
"""

import numpy as np

import tack
from tack import arrays
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts

_REFINED = int(Ghosts.REFINEDCELL)
_HIDDEN = int(Ghosts.HIDDENCELL)
_DUPLICATE = int(Ghosts.DUPLICATECELL)


@tack.kernel
def _face_leaves(leaf, neighbours, number, table, marks, refined, hidden, dimension, write,
                 numbers, counts, out):
    # The visible leaves across each leaf's faces: a neighbour that is a leaf, or
    # the leaves of a refined neighbour's subtree on the facing side (its children
    # with the mirrored octant bit, down to the leaves, by a stack). Run twice: to
    # count (``write`` 0, to ``counts``) and, after a scan, to write them at
    # ``numbers[c] - counts[c]``.
    for c in range(leaf.shape[0]):
        n = leaf[c]
        k = tack.i64(0)
        at = tack.i64(0)
        if write == 1:
            at = numbers[c] - counts[c]
        stack = tack.local_array(tack.i32, 128)
        corners = 1 << dimension
        for f in range(2 * dimension):
            axis = f // 2
            facing = 1 - f % 2
            q = neighbours[n * (2 * dimension) + f]
            if q >= 0:
                stack[0] = q
                top = 1
                while top > 0:
                    top -= 1
                    p = stack[top]
                    if (marks[p] & refined) != 0:
                        r = (number[p] - 1) * corners
                        for j in range(corners):
                            if ((j >> axis) & 1) == facing:
                                stack[top] = table[r + j]
                                top += 1
                    elif (marks[p] & hidden) == 0:
                        if write == 1:
                            out[at + k] = tack.i64(p)
                        k += 1
        if write == 0:
            counts[c] = tack.i32(k)


@tack.kernel
def _fit(leaf, numbers, counts, across, lo, size, marks, hidden, dimension, values, nan, out):
    # Least squares over the leaves across each leaf's faces, by inverse squared
    # distance: the gradient a linear field has, exactly, at the leaf's node. NaN
    # on a hidden leaf, or one whose neighbours do not span the space.
    for c in range(leaf.shape[0]):
        n = leaf[c]
        x = lo[n] + size[n] * 0.5
        v = values[n]
        a00 = 0.0 * x[0]
        a01 = a00
        a02 = a00
        a11 = a00
        a12 = a00
        a22 = a00
        b = tack.vec3(a00)
        for k in range(numbers[c] - counts[c], numbers[c]):
            m = across[k]
            dx = lo[m] + size[m] * 0.5 - x
            w = 1.0 / dx.dot(dx)
            dv = (values[m] - v) * w
            a00 = a00 + w * dx[0] * dx[0]
            a01 = a01 + w * dx[0] * dx[1]
            a02 = a02 + w * dx[0] * dx[2]
            a11 = a11 + w * dx[1] * dx[1]
            a12 = a12 + w * dx[1] * dx[2]
            a22 = a22 + w * dx[2] * dx[2]
            b = b + dx * dv
        if dimension == 2:
            a22 = a22 + 1.0                         # no z: the row pinned, its unknown 0
        a = tack.mat3(a00, a01, a02, a01, a11, a12, a02, a12, a22)
        det = a.determinant()
        # Weighted by inverse squared distance, the entries are of order one: a
        # determinant this small against the trace's cube is a singular matrix
        # (neighbours in a plane or on a line) that rounding left positive.
        scale = a00 + a11 + a22
        if det > 1e-6 * scale * scale * scale and (marks[n] & hidden) == 0:
            out[n] = a.inverse() @ b
        else:
            out[n] = tack.vec3(nan)


@tack.kernel
def _place(g, component, out):
    # A component's gradient into the vector field's: entries 3 * component + j.
    for n in range(out.shape[0]):
        for j in range(3):
            out[n][3 * component + j] = g[n][j]


def _face_lists(octree):
    """Each leaf's visible leaves across its faces: ``(leaf, numbers, counts,
    across)`` device arrays, leaf ``c``'s at ``across[numbers[c] - counts[c]:
    numbers[c]]``."""
    from tack.algorithms import inclusive_scan

    d = octree.dimension
    neighbours = ot.face_neighbours(octree)
    number, table = ot.children(octree)
    count = int(octree.is_leaf.sum())
    with octree.device:
        leaf = tack.array(np.flatnonzero(octree.is_leaf).astype(np.int64), tack.i64)
        counts = tack.empty((count,), tack.i32)
        numbers = tack.empty((count,), tack.i64)
        across = tack.empty((1,), tack.i64)
        if count:
            _face_leaves(leaf, neighbours, number, table, octree.marks, _REFINED, _HIDDEN, d, 0,
                         numbers, counts, numbers)
            total = int(inclusive_scan(counts, numbers, count))
            across = tack.empty((max(total, 1),), tack.i64)
            _face_leaves(leaf, neighbours, number, table, octree.marks, _REFINED, _HIDDEN, d, 1,
                         numbers, counts, across)
    return leaf, numbers, counts, across


def octree_gradients(octree, name):
    """The gradient of cell field ``name`` at every node: a device array, a ``vec3``
    of a scalar field or ``3k`` values of a ``k``-vector's, NaN at refined nodes,
    hidden leaves and leaves whose neighbours do not span the space."""
    from tack.dataset.octree import _compute_type

    values = octree._field_values(name)
    width = arrays.width_of(values)
    dtype = _compute_type(octree.device, tack.f32)
    n = octree.num_nodes
    leaf, numbers, counts, across = _face_lists(octree)
    with octree.device:
        fitted = tack.full((n,), float("nan"), tack.vec3(dtype))
        components = [values] if not width else \
            [arrays.ExtractComponent(values, c) for c in range(width)]
        out = fitted if not width else tack.empty((n,), tack.vec(3 * width, dtype))
        lo, size = octree.geometry() if n else (None, None)
        for c, component in enumerate(components):
            if len(leaf):
                # A ghost's gradient is its owner's: NaN here.
                _fit(leaf, numbers, counts, across, lo, size, octree.marks,
                     _HIDDEN | _DUPLICATE, octree.dimension, arrays.Cast(component, dtype),
                     float("nan"), fitted)
            if width and n:
                _place(fitted, c, out)
    return out
