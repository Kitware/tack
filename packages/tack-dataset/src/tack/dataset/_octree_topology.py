# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree's topology, derived once from its nodes in pre-order and kept on the
octree, so that no filter searches the keys (plan ``octrees.md``, D2).

Everything comes down the trees a level at a time, as VTK's hyper tree grid
cursors carry it:

- **Subtree ends**, bottom-up: a leaf's subtree ends at the next node, a refined
  node's where its last child's does, its children found by hopping from the
  first (the next node) over each child's subtree.
- **The children table:** each refined node's children in key order, read off the
  subtree ends; a child by its octant in two reads.
- **Parents:** each refined node written into its children's entries.
- **Neighbourhoods:** each node's 3^d neighbours at its level (x fastest, the node
  in the middle), each the node there or the coarser leaf holding the place, or -1
  beyond the roots: the roots' rows from the roots' grid, then each child's row
  from its parent's (the neighbour at an offset of a child is in its parent's
  neighbour at the half offset, at the octant its parity gives).
- **Face neighbours:** the 2d faces of the same, carried down alone: across the face
  toward a sibling, the sibling; across the other, in the parent's neighbour there.
- **Faces:** each face between leaves once, from its smaller side (the lower side
  between equals), and each leaf's face on the domain's boundary.

The study (``vis/octrees``) first found all of these by binary searches of the
keys; carrying them down was what made its filters faster than VTK's.
"""

from typing import NamedTuple

import numpy as np

import tack
from tack.dataset.ghosts import Ghosts

# Offset o's components in a row of 3^d (x fastest), as 32-bit tables: o % 3 - 1,
# (o // 3) % 3 - 1, o // 9 - 1. A GPU has no integer division (Metal emulates
# 64-bit division, the loops' indices being 64-bit), and these run for every
# entry of every row: on an M1 Max a remesh's rows at 1.9M nodes took about 50 ms
# in these kernels with the divisions.
_OX = tack.constant(tuple(o % 3 - 1 for o in range(27)), tack.i32)
_OY = tack.constant(tuple((o // 3) % 3 - 1 for o in range(27)), tack.i32)
_OZ = tack.constant(tuple(o // 9 - 1 for o in range(27)), tack.i32)

_REFINED = int(Ghosts.REFINEDCELL)


class OctreeChildren(NamedTuple):
    """The children of an octree's refined nodes (``OctreeDataSet.children``).

    Attributes
    ----------
    number : tack.Array
        Each node's number among the refined nodes, from 1; i32, one a node,
        meaningless at a leaf.
    children : tack.Array
        Each refined node's ``2^d`` children in key order (octant ``j``'s bits x
        lowest); i32 of shape ``(refined nodes, 2^d)``: node ``n``'s child ``j``
        is ``children[number[n] - 1, j]``.
    """

    number: tack.Array
    children: tack.Array


class OctreeFaces(NamedTuple):
    """The faces between an octree's leaves, each once (``faces``).

    Attributes
    ----------
    small : tack.Array
        The node on the face's smaller side, whose square the face is (i64).
    large : tack.Array
        The node across it, -1 on the domain's boundary (i64).
    direction : tack.Array
        Which face of ``small`` it is: axis ``direction // 2``, the upper side when
        odd (u8).
    """

    small: tack.Array
    large: tack.Array
    direction: tack.Array


def _derived(octree, name, make):
    """``octree``'s ``name``, made by ``make(octree)`` on first use and kept."""
    kept = octree._topology
    if name not in kept:
        kept[name] = make(octree)
    return kept[name]


# -- subtree ends, the children table, parents ---------------------------------


@tack.kernel
def _next_nodes(end):
    for n in range(end.shape[0]):
        end[n] = n + 1


@tack.kernel
def _last_child_ends(nodes, dimension, end):
    for k in range(nodes.shape[0]):
        n = nodes[k]
        c = n + 1
        for j in range(1 << dimension):
            c = end[c]
        end[n] = c


def refined_by_level(octree):
    """The refined nodes of each level, finest level first, as device i64 arrays
    (empty levels left out): the order bottom-up passes take them in, and top-down
    ones reversed. Made once an octree."""
    def make(octree):
        refined = ~octree.is_leaf
        level = octree._level
        with octree.device:
            return [tack.array(nodes.astype(np.int64), tack.i64) for nodes in
                    (np.flatnonzero(refined & (level == lv))
                     for lv in range(octree.finest - 1, -1, -1)) if len(nodes)]
    return _derived(octree, "refined_by_level", make)


def subtree_ends(octree):
    """Where each node's subtree ends: its descendants are the nodes
    ``[n + 1, end[n])``. A device i64 array, made once an octree, bottom-up a level
    at a time: ``2^d`` reads a refined node, no search."""
    def make(octree):
        with octree.device:
            end = tack.empty((octree.num_nodes,), tack.i64)
            if octree.num_nodes:
                _next_nodes(end)
                for nodes in refined_by_level(octree):
                    _last_child_ends(nodes, octree.dimension, end)
        return end
    return _derived(octree, "subtree_ends", make)


@tack.kernel
def _refined_flags(marks, refined, out):
    for n in range(out.shape[0]):
        out[n] = 1 if (marks[n] & refined) != 0 else 0


@tack.kernel
def _child_table(numbers, marks, refined, end, dimension, children):
    # A refined node's children in key order: the next node, then each child's
    # subtree end.
    for n in range(numbers.shape[0]):
        if (marks[n] & refined) != 0:
            r = numbers[n] - 1
            c = n + 1
            for j in range(1 << dimension):
                children[r * (1 << dimension) + j] = tack.i32(c)
                c = end[c]


def children(octree):
    """The children table (``OctreeChildren``), made once an octree from the
    subtree ends: a tenth of the nodes' size in 3D (a number a node, eight children
    a refined node, as i32)."""
    from tack.algorithms import inclusive_scan

    def make(octree):
        n, d = octree.num_nodes, octree.dimension
        with octree.device:
            number = tack.empty((n,), tack.i32)
            count = 0
            if n:
                flags = tack.empty((n,), tack.i32)
                _refined_flags(octree.marks, _REFINED, flags)
                count = int(inclusive_scan(flags, number, n))
            table = tack.empty((count << d,), tack.i32)
            if count:
                _child_table(number, octree.marks, _REFINED, subtree_ends(octree), d, table)
        return OctreeChildren(number, table)
    return _derived(octree, "children", make)


@tack.kernel
def _child_parents(nodes, number, table, dimension, parent):
    for k in range(nodes.shape[0]):
        n = nodes[k]
        r = (number[n] - 1) * (1 << dimension)
        for j in range(1 << dimension):
            parent[table[r + j]] = n


def parents(octree):
    """Each node's parent, -1 at a root: a device i64 array, made once an octree,
    each refined node written into its children's entries."""
    def make(octree):
        number, table = children(octree)
        with octree.device:
            parent = tack.full((octree.num_nodes,), -1, tack.i64)
            for nodes in refined_by_level(octree):
                _child_parents(nodes, number, table, octree.dimension, parent)
        return parent
    return _derived(octree, "parents", make)


def roots(octree):
    """The nodes of level 0, the trees' roots, in their order: a host i64 array, made
    once an octree."""
    return _derived(octree, "roots", lambda o: np.flatnonzero(o._level == 0).astype(np.int64))


def nodes_per_level(octree):
    """How many nodes each level has: a host array of ``finest + 2`` counts (the
    last 0), made once an octree."""
    return _derived(octree, "nodes_per_level",
                    lambda o: np.bincount(o._level, minlength=o.finest + 2))


# -- neighbourhoods ------------------------------------------------------------


@tack.func
def _parent_offset(j, o, dimension):
    # Child j's (its octant's bits, x lowest) neighbour at offset o is in its
    # parent's neighbour at this offset of the parent's row: the child lattice
    # position (u) of the neighbour is -1..2 along each axis, in the parent's
    # neighbour at its half (-1, 0, 0, 1). (u + 2 is 1 to 4, so halving it is a
    # shift.)
    ux = tack.i32(j & 1) + _OX[o]
    uy = tack.i32((j >> 1) & 1) + _OY[o]
    po = ((ux + 2) >> 1) + 3 * ((uy + 2) >> 1)
    if dimension == 3:
        uz = tack.i32((j >> 2) & 1) + _OZ[o]
        po = po + 9 * ((uz + 2) >> 1)
    return po


@tack.func
def _octant(j, o, dimension):
    # ...and, when that neighbour is refined, at this octant of it: the child
    # lattice position's parity.
    ux = tack.i32(j & 1) + _OX[o]
    uy = tack.i32((j >> 1) & 1) + _OY[o]
    c = ((ux + 2) & 1) + 2 * ((uy + 2) & 1)
    if dimension == 3:
        uz = tack.i32((j >> 2) & 1) + _OZ[o]
        c = c + 4 * ((uz + 2) & 1)
    return c


@tack.func
def _descend(p, c, dimension, marks, refined, number, table):
    # Entry p of a parent's row, at a child's: p itself (a leaf, or -1), or its
    # child at octant c.
    if p >= 0:
        if (marks[p] & refined) != 0:
            p = table[(number[p] - 1) * (1 << dimension) + c]
    return p


@tack.kernel
def _root_map(roots, tree, root_of):
    for k in range(roots.shape[0]):
        root_of[tree[roots[k]]] = roots[k]


@tack.kernel
def _grid_rows(roots, tree, root_of, nx, ny, nz, dimension, span, rows):
    # Each root's 3^d neighbours on the roots' grid (x fastest), -1 beyond the
    # grid or where no tree has nodes.
    for k in range(roots.shape[0]):
        t = tack.i32(tree[roots[k]])            # a root's index: 32 bits, a division each
        x = t % nx
        y = (t // nx) % ny
        z = t // (nx * ny)
        for o in range(span):
            a = x + _OX[o]
            b = y + _OY[o]
            c = z
            if dimension == 3:
                c = z + _OZ[o]
            r = -1
            if a >= 0 and a < nx and b >= 0 and b < ny and c >= 0 and c < nz:
                r = root_of[a + nx * (b + ny * c)]
            rows[k * span + o] = r


def root_rows(octree):
    """Each root's row: for the nodes of level 0, in their order, the root at each
    of the 3^d offsets (x fastest, the root itself in the middle), -1 beyond the
    roots' grid or where no tree has nodes; a device i32 array, made once an
    octree. The descents start from these rows."""
    def make(octree):
        d = octree.dimension
        span = 3 ** d
        nx, ny, nz = ([n - 1 for n in octree.roots.topology.point_dims] + [1])[:3]
        level0 = roots(octree)
        with octree.device:
            rows = tack.empty((len(level0) * span,), tack.i32)
            if len(level0):
                roots_d = tack.array(level0, tack.i64)
                root_of = tack.full((nx * ny * nz,), -1, tack.i32)
                _root_map(roots_d, octree.tree, root_of)
                _grid_rows(roots_d, octree.tree, root_of, nx, ny, nz, d, span, rows)
        return rows
    return _derived(octree, "root_rows", make)


@tack.kernel
def _root_neighbourhoods(rows, count, span, centre, out):
    for k in range(count):
        n = rows[k * span + centre]
        for o in range(span):
            out[n * span + o] = rows[k * span + o]


@tack.kernel
def _child_neighbourhoods(nodes, number, table, marks, refined, dimension, span, rows):
    # A refined node's children's rows from its own.
    for k in range(nodes.shape[0]):
        n = nodes[k]
        corners = 1 << dimension
        r = (number[n] - 1) * corners
        for j in range(corners):
            c = table[r + j]
            for o in range(span):
                rows[c * span + o] = _descend(rows[n * span + _parent_offset(j, o, dimension)],
                                              _octant(j, o, dimension), dimension, marks,
                                              refined, number, table)


def neighbourhoods(octree):
    """Every node's row: its 3^d neighbours at its level (x fastest, the node in the
    middle), each the node there, or the coarser leaf holding the place, or -1
    beyond the roots; a device i32 array of ``3^d`` entries a node. Not kept (108
    MB at a million leaves in 3D): a filter builds it and lets it go."""
    d = octree.dimension
    span = 3 ** d
    n = octree.num_nodes
    number, table = children(octree)
    with octree.device:
        out = tack.empty((n * span,), tack.i32)
        if n:
            rows = root_rows(octree)
            _root_neighbourhoods(rows, len(rows) // span, span, span // 2, out)
            for nodes in reversed(refined_by_level(octree)):
                _child_neighbourhoods(nodes, number, table, octree.marks, _REFINED, d, span,
                                      out)
    return out


# -- faces -----------------------------------------------------------------------


@tack.kernel
def _root_faces(rows, count, span, dimension, out):
    # Each root's 2d face neighbours (axis f // 2, the upper side when f is odd),
    # from its row of 3^d.
    for k in range(count):
        n = rows[k * span + span // 2]
        for f in range(2 * dimension):
            stride = 1
            if f // 2 == 1:
                stride = 3
            if f // 2 == 2:
                stride = 9
            o = span // 2 + stride if f % 2 == 1 else span // 2 - stride
            out[n * (2 * dimension) + f] = rows[k * span + o]


@tack.kernel
def _child_faces(nodes, number, table, marks, refined, dimension, faces):
    # A refined node's children's face neighbours from its own: across the face
    # toward a sibling, the sibling; across the other, the parent's neighbour there
    # -- its child at the mirrored octant when refined, else itself (a coarser
    # leaf, or -1 beyond the roots).
    for k in range(nodes.shape[0]):
        n = nodes[k]
        corners = 1 << dimension
        r = (number[n] - 1) * corners
        for j in range(corners):
            c = table[r + j]
            for f in range(2 * dimension):
                axis = f // 2
                mirrored = j ^ (1 << axis)
                q = table[r + mirrored]
                if ((j >> axis) & 1) == f % 2:
                    q = faces[n * (2 * dimension) + f]
                    if q >= 0:
                        if (marks[q] & refined) != 0:
                            q = table[(number[q] - 1) * corners + mirrored]
                faces[c * (2 * dimension) + f] = q


def face_neighbours(octree):
    """Each node's neighbour across each of its 2d faces (axis ``f // 2``, the upper
    side when ``f`` is odd): the node at its level there, or the coarser leaf
    holding the place, or -1 beyond the roots; a device i32 array of ``2d`` entries
    a node, made once an octree."""
    def make(octree):
        d = octree.dimension
        n = octree.num_nodes
        number, table = children(octree)
        with octree.device:
            out = tack.empty((n * 2 * d,), tack.i32)
            if n:
                rows = root_rows(octree)
                _root_faces(rows, len(rows) // 3 ** d, 3 ** d, d, out)
                for nodes in reversed(refined_by_level(octree)):
                    _child_faces(nodes, number, table, octree.marks, _REFINED, d, out)
        return out
    return _derived(octree, "face_neighbours", make)


@tack.kernel
def _leaf_faces(leaf, neighbours, level, marks, refined, dimension, small, large, direction):
    # Slot c * 2d + f: leaf c's face f, or small -1 where the face is found from
    # its other side: a finer neighbour (refined at this level) finds it from its
    # own, an equal one from the lower side.
    for c in range(leaf.shape[0]):
        n = leaf[c]
        lv = level[n]
        for f in range(2 * dimension):
            other = neighbours[n * (2 * dimension) + f]
            slot = c * (2 * dimension) + f
            small[slot] = -1
            if other < 0:
                small[slot] = n
                large[slot] = -1
                direction[slot] = f
            elif (marks[other] & refined) == 0 and (level[other] < lv or
                                                    (level[other] == lv and f % 2 == 1)):
                small[slot] = n
                large[slot] = tack.i64(other)
                direction[slot] = f


@tack.kernel
def _kept(small, flags):
    for s in range(flags.shape[0]):
        flags[s] = 1 if small[s] >= 0 else 0


@tack.kernel
def _compacted(small, large, direction, numbers, out_small, out_large, out_direction):
    for s in range(small.shape[0]):
        if small[s] >= 0:
            k = numbers[s] - 1
            out_small[k] = small[s]
            out_large[k] = large[s]
            out_direction[k] = direction[s]


def faces(octree):
    """The faces between the leaves, and the leaves' faces on the domain's boundary,
    each once (``OctreeFaces``), made once an octree from ``face_neighbours``. A
    face is recorded from its smaller side, since a neighbour as large or larger
    covers the whole face (boxes are aligned at their level); between leaves of one
    size, from the lower side. Hidden leaves are leaves here."""
    from tack.algorithms import inclusive_scan

    def make(octree):
        d = octree.dimension
        with octree.device:
            leaf = tack.array(np.flatnonzero(octree.is_leaf).astype(np.int64), tack.i64)
            slots = len(leaf) * 2 * d
            small = tack.empty((slots,), tack.i64)
            large = tack.empty((slots,), tack.i64)
            direction = tack.empty((slots,), tack.u8)
            total = 0
            if slots:
                _leaf_faces(leaf, face_neighbours(octree), octree.level, octree.marks,
                            _REFINED, d, small, large, direction)
                flags = tack.empty((slots,), tack.i32)
                numbers = tack.empty((slots,), tack.i64)
                _kept(small, flags)
                total = int(inclusive_scan(flags, numbers, slots))
            out = OctreeFaces(tack.empty((total,), tack.i64), tack.empty((total,), tack.i64),
                              tack.empty((total,), tack.u8))
            if total:
                _compacted(small, large, direction, numbers, *out)
        return out
    return _derived(octree, "faces", make)
