# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree's cell field as a volume (plan ``octrees.md``, D11): ``OctreeTents``, the
march's sampler of an ``OctreeDataSet``; ``corner_values``, the tents at each leaf's
corners, made once; and ``OctreeRenderer``, a ``VolumeRenderer`` of them.

- **The lookup is a descent.** From the root cell holding a point, down the children
  table by the point's octant bits: one i32 read a level, no keys.
- **Values with sentinels.** One f32 a node: the value at a visible leaf,
  ``REFINED`` (descend) at a refined node, ``HIDDEN`` (nothing) at a hidden leaf.
- **Three reconstructions.** ``"tents"``: every visible leaf is a tent about its
  centre twice its size wide, and the value is the tents' weighted mean, as the AMR
  renderer samples boxes: trilinear between the centres of a uniform region and
  continuous where sizes change. ``"corners"``: those tents evaluated once at each
  leaf's eight corners (``corner_values``) and a sample trilinear in its leaf: equal
  to the tents at the corners, one descent and eight values a sample. ``"leaf"``:
  each leaf's own value.
- **Empty space.** Per macrocell, and per cell of the macrocells fine leaves reach,
  the least and greatest value a sample there can take: for corners and leaf values
  the ranges of the leaves the cell holds, for tents those of every leaf whose tent
  reaches it.
"""

import copy
import time
from math import floor

import numpy as np

import tack
from tack.dataset import _octree_topology as topology
from tack.dataset._octree_topology import _descend, _octant, _parent_offset
from tack.dataset.algorithms._octree_contour import _child_ranges, _leaf_ranges
from tack.dataset.algorithms.octrees import _flagged
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _root_axes, _root_cells, _unkey
from tack.rendering._march import DIVIDED, LEVELS
from tack.rendering._renderer import ROUND_MS, VolumeRenderer, _frame_shape

#: A refined node's value (descend), a hidden leaf's (nothing), and what a visible
#: leaf's value is above.
REFINED = tack.constant(-3.0e38)
HIDDEN = tack.constant(-2.0e38)
ACTIVE = tack.constant(-1.0e38)

_REFINED = int(Ghosts.REFINEDCELL)
_HIDDEN = int(Ghosts.HIDDENCELL)
#: Another rank's leaves in a rank's local forest: placeholders and the ghost ring.
_FOREIGN = int(Ghosts.REMOTECELL | Ghosts.DUPLICATECELL)
_MODES = {"tents": 0, "corners": 1, "leaf": 2}


@tack.kernel
def _node_values(values, marks, refined, hidden, out):
    for n in range(out.shape[0]):
        v = tack.f32(values[n])
        if (marks[n] & refined) != 0:
            v = REFINED
        elif (marks[n] & hidden) != 0:
            v = HIDDEN
        out[n] = v


def _checked(octree):
    """The octree's root lattice ``(nx, ny, nz)``, refusing what the sampler cannot
    take."""
    if octree.dimension != 3:
        raise ValueError("the volume renderer takes a 3D octree")
    if not octree.num_nodes:
        raise ValueError("the octree has no nodes")
    axes = _root_axes(octree.roots)
    if not all(len(a) < 3 or np.allclose(np.diff(a), np.diff(a)[0]) for a in axes):
        raise ValueError("the volume renderer takes roots of one size (uniform axes)")
    nx, ny, nz = (m - 1 for m in octree.roots.topology.point_dims)
    if max(nx, ny, nz) << octree.finest >= 1 << 31:
        raise ValueError("the finest level's lattice passes 2^31 cells along an axis")
    return int(nx), int(ny), int(nz)


@tack.device_class
class OctreeTents:
    """An octree's scalar cell field as the march's sampler.

    ``sample(p, first, stop, hint)`` gives the value at ``p``, the side of the leaf
    holding it (the march steps by it), 1 where data reaches ``p``, and the hint
    as given (a descent from the root cell needs none).

    Parameters
    ----------
    octree : tack.dataset.OctreeDataSet
        A 3D octree in one process, its roots of one size.
    field : str
        Name of a scalar field.
    reconstruction : str, optional
        ``"corners"`` (default): trilinear in each leaf's corner values, the tents
        evaluated there once (``corner_values``). ``"tents"``: the tents
        themselves, every visible leaf a tent about its centre twice its size wide,
        the value their weighted mean. ``"leaf"``: the leaf's value.
    corners : tack.Array, optional
        ``corner_values(octree, field)`` made before, for ``"corners"``.
    chunk : int, optional
        Nodes a launch when the corner values are made (``corner_values``).

    Raises
    ------
    ValueError
        If the octree is not 3D, is empty, has roots of several sizes, or
        ``reconstruction`` is not one of the three.

    Notes
    -----
    With tents, the value in a hidden leaf is what its visible neighbours' tents
    give, and nothing where none reaches; with corners and leaf values a hidden
    leaf shows nothing. Sampling is in the coordinates of the roots' lower corner
    less ``origin`` (the world's by default); ``OctreeRenderer`` marches a copy
    measured from that corner, in small numbers.
    """

    def __init__(self, octree, field, reconstruction="corners", corners=None, chunk=None):
        if reconstruction not in _MODES:
            raise ValueError(f"reconstruction is one of {', '.join(map(repr, _MODES))}, "
                             f"not {reconstruction!r}")
        nx, ny, nz = _checked(octree)
        number, table = topology.children(octree)
        roots = np.full(nx * ny * nz, -1, np.int32)
        level0 = np.flatnonzero(octree._level == 0)
        roots[octree._tree[level0]] = level0
        axes = _root_axes(octree.roots)
        origin = np.asarray(octree.origin, np.float64)
        _, sizes = _root_cells(octree.roots)
        with octree.device:
            self.number = number
            self.table = table if len(table) else tack.full((8,), -1, tack.i32)
            self.roots = tack.array(roots, tack.i32)
            values = tack.empty((octree.num_nodes,), tack.f32)
            _node_values(octree._field(field), octree.marks, _REFINED, _HIDDEN, values)
            self.values = values
            self.corners = tack.zeros((8,), tack.f32)
        self.nx, self.ny, self.nz = nx, ny, nz
        self.ox, self.oy, self.oz = (float(axes[a][0] + origin[a]) for a in range(3))
        self.sx, self.sy, self.sz = (float(s) for s in sizes[0])
        self.coarse = float(min(sizes[0]))
        #: Levels the octree has: ``sample``'s ``stop`` that reads every tent.
        self.nlevels = int(octree.finest) + 1
        self.mode = _MODES[reconstruction]
        if reconstruction == "corners":
            self.corners = corners if corners is not None else \
                corner_values(octree, field, chunk=chunk)

    @tack.func
    def leaf_at(self, p):
        """The leaf holding ``p`` (-1 where no tree is), its smallest side, its level,
        how far ``p`` is from its nearest face (in its sides) and ``p``'s place in
        it, 0 to 1 along each axis."""
        rx = (p[0] - self.ox) / self.sx
        ry = (p[1] - self.oy) / self.sy
        rz = (p[2] - self.oz) / self.sz
        ti = min(max(int(floor(rx)), 0), self.nx - 1)  # noqa: RUF046 (floor is f32 here)
        tj = min(max(int(floor(ry)), 0), self.ny - 1)  # noqa: RUF046
        tk = min(max(int(floor(rz)), 0), self.nz - 1)  # noqa: RUF046
        fx = min(max(rx - tack.f32(ti), 0.0), 0.999999)
        fy = min(max(ry - tack.f32(tj), 0.0), 0.999999)
        fz = min(max(rz - tack.f32(tk), 0.0), 0.999999)
        n = self.roots[ti + self.nx * (tj + self.ny * tk)]
        size = self.coarse
        depth = 0
        while n >= 0 and self.values[n] == REFINED:
            jx = 1 if fx >= 0.5 else 0
            jy = 1 if fy >= 0.5 else 0
            jz = 1 if fz >= 0.5 else 0
            fx = 2.0 * fx - tack.f32(jx)
            fy = 2.0 * fy - tack.f32(jy)
            fz = 2.0 * fz - tack.f32(jz)
            size = 0.5 * size
            depth += 1
            n = self.table[(self.number[n] - 1) * 8 + jx + 2 * jy + 4 * jz]
        inside = min(fx, 1.0 - fx, fy, 1.0 - fy, fz, 1.0 - fz)
        return n, size, depth, inside, fx, fy, fz

    @tack.func
    def node_at(self, level, i, j, k):
        """The node of ``level`` at that level's lattice cell ``(i, j, k)``, or -1
        where a coarser leaf holds the cell or no tree is."""
        n = tack.i32(-1)
        ti = i >> level
        tj = j >> level
        tk = k >> level
        if i >= 0 and j >= 0 and k >= 0 and ti < self.nx and tj < self.ny and tk < self.nz:
            n = self.roots[ti + self.nx * (tj + self.ny * tk)]
            d = level
            while n >= 0 and d > 0:
                if self.values[n] != REFINED:
                    n = tack.i32(-1)
                else:
                    d -= 1
                    n = self.table[(self.number[n] - 1) * 8 + ((i >> d) & 1) +
                                   2 * ((j >> d) & 1) + 4 * ((k >> d) & 1)]
        return n

    @tack.func
    def holder_at(self, level, i, j, k):
        """The node holding ``level``'s lattice cell ``(i, j, k)``: the node of that
        level there, or the coarser leaf holding it; and its level. -1 where no
        tree is."""
        n = tack.i32(-1)
        d = 0
        ti = i >> level
        tj = j >> level
        tk = k >> level
        if i >= 0 and j >= 0 and k >= 0 and ti < self.nx and tj < self.ny and tk < self.nz:
            n = self.roots[ti + self.nx * (tj + self.ny * tk)]
            left = level
            while n >= 0 and left > 0 and self.values[n] == REFINED:
                left -= 1
                d += 1
                n = self.table[(self.number[n] - 1) * 8 + ((i >> left) & 1) +
                               2 * ((j >> left) & 1) + 4 * ((k >> left) & 1)]
        return n, d

    @tack.func
    def tent_sum(self, p, first, stop):
        """The tents of the leaves of levels ``first`` to ``stop - 1`` at ``p``: their
        weighted mean (0 where none reaches) and their weights' sum. A level's tents
        reaching ``p`` are its eight lattice cells around it."""
        num = 0.0
        den = 0.0
        for wide in range(first, stop):
            level = tack.i32(wide)
            hx = self.sx / tack.f32(1 << level)
            hy = self.sy / tack.f32(1 << level)
            hz = self.sz / tack.f32(1 << level)
            ux = (p[0] - self.ox) / hx - 0.5
            uy = (p[1] - self.oy) / hy - 0.5
            uz = (p[2] - self.oz) / hz - 0.5
            i0 = int(floor(ux))  # noqa: RUF046
            j0 = int(floor(uy))  # noqa: RUF046
            k0 = int(floor(uz))  # noqa: RUF046
            for s in range(8):
                i = i0 + (s & 1)
                j = j0 + ((s >> 1) & 1)
                k = k0 + ((s >> 2) & 1)
                m = self.node_at(level, i, j, k)
                if m >= 0:
                    u = self.values[m]
                    if u > ACTIVE:
                        w = max(1.0 - abs(ux - tack.f32(i)), 0.0) * \
                            max(1.0 - abs(uy - tack.f32(j)), 0.0) * \
                            max(1.0 - abs(uz - tack.f32(k)), 0.0)
                        num += w * u
                        den += w
        value = 0.0
        if den > 0.0:
            value = num / den
        return value, den

    @tack.func
    def sample(self, p, first, stop, hint):
        """The value at ``p``, the side of the leaf holding it, 1 where data
        reaches ``p`` (0 in empty space), and ``hint`` unchanged. ``first`` and
        ``stop`` bound the levels whose tents reach ``p`` (``"tents"`` alone reads
        them)."""
        n, size, depth, inside, fx, fy, fz = self.leaf_at(p)
        value = 0.0
        valid = 0
        if self.mode == 0:
            last = stop
            # A finer leaf's tent reaches half its side beyond its faces: none
            # reaches a point further inside this leaf than a quarter of its side.
            if n >= 0 and inside > 0.25:
                last = min(last, depth + 1)
            value, den = self.tent_sum(p, first, last)
            valid = 1 if den > 0.0 else 0
        elif n >= 0 and self.values[n] > ACTIVE:
            valid = 1
            if self.mode == 2:
                value = self.values[n]
            else:
                # In 64 bits: n * 8 passes 2^31 past 268M nodes.
                c = tack.i64(n) * 8
                v00 = self.corners[c] * (1.0 - fx) + self.corners[c + 1] * fx
                v10 = self.corners[c + 2] * (1.0 - fx) + self.corners[c + 3] * fx
                v01 = self.corners[c + 4] * (1.0 - fx) + self.corners[c + 5] * fx
                v11 = self.corners[c + 6] * (1.0 - fx) + self.corners[c + 7] * fx
                value = (v00 * (1.0 - fy) + v10 * fy) * (1.0 - fz) + \
                    (v01 * (1.0 - fy) + v11 * fy) * fz
        return value, size, valid, hint


def _local(tents):
    """``tents`` measured from the roots' lower corner, for the march and the kernels
    here: a volume far from the origin keeps its small differences in f32."""
    local = copy.copy(tents)
    local.ox, local.oy, local.oz = 0.0, 0.0, 0.0
    return local


# -- the corner values -------------------------------------------------------------------


@tack.func
def _lattice(tree, level, key, n, nx, ny):
    """Node ``n``'s cell on its level's lattice over every root."""
    lv = level[n]
    i, j, m = _unkey(key[n], lv, 3)
    t = tree[n]
    ci = ((t % nx) << lv) + tack.i64(i)
    cj = (((t // nx) % ny) << lv) + tack.i64(j)
    ck = ((t // (nx * ny)) << lv) + tack.i64(m)
    return lv, ci, cj, ck


@tack.kernel
def _unbalanced(tents, tree, level, key, marks, refined, nx, ny, count):
    # Counts the leaves with a leaf more than one level coarser among the 26 cells of
    # their level around them.
    for n in range(marks.shape[0]):
        if (marks[n] & refined) == 0:
            lv, ci, cj, ck = _lattice(tree, level, key, n, nx, ny)
            far = 0
            for o in range(27):
                h, d = tents.holder_at(lv, ci + o % 3 - 1, cj + (o // 3) % 3 - 1,
                                       ck + o // 9 - 1)
                if h >= 0 and d < lv - 1:
                    far = 1
            if far == 1:
                tack.atomic_add(count, 0, 1)


@tack.device_class
class _OneField:
    """How many fields a corner pass makes, as a class constant, so the kernels
    compile for one field without the second's registers."""
    TWO = 0


@tack.device_class
class _TwoFields:
    TWO = 1


@tack.func
def _node_of(e, top, nodes, number, table):
    """Item ``e`` of a level's pass: on the top level the root ``nodes[e]``, below
    it child ``e % 8`` of parent ``nodes[e // 8]``."""
    c = tack.i64(0)
    if top == 1:
        c = nodes[e]
    else:
        p = nodes[e >> 3]
        c = tack.i64(table[(number[p] - 1) * 8 + (e & 7)])
    return c


@tack.func
def _row_entry(e, o, top, rows, marks, refined, number, table):
    """Entry ``o`` of item ``e``'s row (its neighbour there: the node of its level,
    the coarser leaf holding the place, or -1): on the top level the root's row,
    below it from the parent's row, a step down where that entry is refined."""
    h = tack.i32(-1)
    if top == 1:
        h = rows[e * 27 + o]
    else:
        j = tack.i32(e & 7)
        h = _descend(rows[(e >> 3) * 27 + _parent_offset(j, o, 3)], _octant(j, o, 3), 3, marks,
                     refined, number, table)
    return h


@tack.kernel
def _uniform_corners(tents, values_b, level, marks, refined, rows, nodes, top, slot, first,
                     count, fields, out_a, out_b, rest, next_rows):
    # One level's items first .. first + count (``_node_of``), each row made from
    # its parent's (``_row_entry``): a refined node's kept in ``next_rows`` for the
    # level below (at its place among the level's refined nodes, ``slot``); a
    # leaf's corners, where its 27 neighbours are all leaves of its level (or
    # nothing), each the plain mean of its eight cells' visible values, whose
    # weights are all an eighth (a power of two: the bits ``_corner_leaves``
    # gives). The other leaves are flagged in ``rest`` for it. A kernel of its own:
    # in one with the general case, its registers slowed these leaves too.
    for k in range(count):
        e = first + k
        rest[k] = 0
        n = _node_of(e, top, nodes, tents.number, tents.table)
        if (marks[n] & refined) != 0:
            r = tack.i64(slot[n]) * 27
            for o in range(27):
                next_rows[r + o] = _row_entry(e, o, top, rows, marks, refined, tents.number,
                                              tents.table)
        else:
            lv = level[n]
            value = tack.local_array(tack.f32, 27)
            value_b = tack.local_array(tack.f32, 27)
            uniform = 1
            for o in range(27):
                h = _row_entry(e, o, top, rows, marks, refined, tents.number, tents.table)
                u = HIDDEN
                ub = HIDDEN
                if h >= 0:
                    u = tents.values[h]
                    ub = u
                    if fields.TWO == 1:
                        ub = values_b[h]
                    if u == REFINED or level[h] != lv:
                        uniform = 0
                value[o] = u
                value_b[o] = ub
            rest[k] = 1 - uniform
            if uniform == 1:
                for c in range(8):
                    num = 0.0
                    den = 0.0
                    num_b = 0.0
                    den_b = 0.0
                    for s in range(8):
                        o = (c & 1) + (s & 1) + 3 * (((c >> 1) & 1) + ((s >> 1) & 1)) + \
                            9 * (((c >> 2) & 1) + ((s >> 2) & 1))
                        u = value[o]
                        if u > ACTIVE:
                            num += 0.125 * u
                            den += 0.125
                        if fields.TWO == 1:
                            ub = value_b[o]
                            if ub > ACTIVE:
                                num_b += 0.125 * ub
                                den_b += 0.125
                    result = 0.0
                    if den > 0.0:
                        result = num / den
                    out_a[n * 8 + c] = result
                    if fields.TWO == 1:
                        result_b = 0.0
                        if den_b > 0.0:
                            result_b = num_b / den_b
                        out_b[n * 8 + c] = result_b


@tack.kernel
def _corner_leaves(tents, values_b, tree, level, key, marks, refined, foreign, nx, ny, rows,
                   nodes, top, items, first, fields, out_a, out_b, unbalanced):
    # Each leaf's eight corners in a 2:1 balanced octree, where the tents reaching a
    # corner are the leaves touching it: among the eight cells of the leaf's level
    # around the corner (in its 27 neighbours, each found once by a descent, its
    # values and level read once), a leaf of that level weighing an eighth, a
    # coarser leaf holding a cell, counted once, by its own box, or a refined
    # node's leaf touching the corner, down the octants facing it, an eighth. For
    # the field of ``tents`` and, with ``two``, ``values_b``; a level's items
    # first + ``items`` (``_node_of``; rows as ``_uniform_corners`` reads them). Counts in ``unbalanced`` the leaves with a leaf more than a level
    # coarser among their neighbours, where this is not the tents.
    for k in range(items.shape[0]):
        e = first + items[k]
        n = _node_of(e, top, nodes, tents.number, tents.table)
        if (marks[n] & refined) == 0:
            lv, ci, cj, ck = _lattice(tree, level, key, n, nx, ny)
            near = tack.local_array(tack.i32, 27)
            depth = tack.local_array(tack.i32, 27)
            value = tack.local_array(tack.f32, 27)
            value_b = tack.local_array(tack.f32, 27)
            far = 0
            for o in range(27):
                h = _row_entry(e, o, top, rows, marks, refined, tents.number, tents.table)
                d = 0
                if h >= 0:
                    d = level[h]
                near[o] = h
                depth[o] = d
                u = HIDDEN
                ub = HIDDEN
                if h >= 0:
                    u = tents.values[h]
                    ub = u
                    if fields.TWO == 1:
                        ub = values_b[h]
                    if u != REFINED and d < lv - 1:
                        far = 1
                value[o] = u
                value_b[o] = ub
            # Another rank's leaf (a ghost, a placeholder) is its to make: the ring's
            # edge borders placeholders a level or more coarser.
            if far == 1 and (marks[n] & foreign) == 0:
                tack.atomic_add(unbalanced, 0, 1)
            f = tack.f32(1 << lv)
            hx = tents.sx / f
            hy = tents.sy / f
            hz = tents.sz / f
            for c in range(8):
                cx = c & 1
                cy = (c >> 1) & 1
                cz = (c >> 2) & 1
                num = 0.0
                den = 0.0
                num_b = 0.0
                den_b = 0.0
                for s in range(8):
                    sx = s & 1
                    sy = (s >> 1) & 1
                    sz = (s >> 2) & 1
                    o = cx + sx + 3 * (cy + sy) + 9 * (cz + sz)
                    q = near[o]
                    if q >= 0:
                        u = value[o]
                        ub = value_b[o]
                        w = 0.125
                        if u == REFINED:
                            # Its leaf touching the corner: the child facing it, 7 - s.
                            d = q
                            while d >= 0 and tents.values[d] == REFINED:
                                d = tents.table[(tents.number[d] - 1) * 8 + (7 - s)]
                            u = HIDDEN
                            ub = HIDDEN
                            if d >= 0:
                                u = tents.values[d]
                                ub = u
                                if fields.TWO == 1:
                                    ub = values_b[d]
                        elif depth[o] != lv:
                            # A coarser leaf: once, however many of the cells it holds,
                            # weighed by its own box (from the centre of a cell it holds).
                            for e in range(s):
                                if near[cx + (e & 1) + 3 * (cy + ((e >> 1) & 1)) +
                                        9 * (cz + ((e >> 2) & 1))] == q:
                                    w = 0.0
                            if w > 0.0:
                                g = tack.f32(1 << depth[o])
                                ax = tents.sx / g
                                ay = tents.sy / g
                                az = tents.sz / g
                                px = (tack.f32(ci + cx - 1 + sx) + 0.5) * hx
                                py = (tack.f32(cj + cy - 1 + sy) + 0.5) * hy
                                pz = (tack.f32(ck + cz - 1 + sz) + 0.5) * hz
                                vx = tack.f32(ci + cx) * hx
                                vy = tack.f32(cj + cy) * hy
                                vz = tack.f32(ck + cz) * hz
                                lx = floor(px / ax) * ax
                                ly = floor(py / ay) * ay
                                lz = floor(pz / az) * az
                                w = max(1.0 - abs(vx - lx - 0.5 * ax) / ax, 0.0) * \
                                    max(1.0 - abs(vy - ly - 0.5 * ay) / ay, 0.0) * \
                                    max(1.0 - abs(vz - lz - 0.5 * az) / az, 0.0)
                        if w > 0.0:
                            if u > ACTIVE:
                                num += w * u
                                den += w
                            if fields.TWO == 1 and ub > ACTIVE:
                                num_b += w * ub
                                den_b += w
                result = 0.0
                if den > 0.0:
                    result = num / den
                out_a[n * 8 + c] = result
                if fields.TWO == 1:
                    result_b = 0.0
                    if den_b > 0.0:
                        result_b = num_b / den_b
                    out_b[n * 8 + c] = result_b


@tack.kernel
def _exact_corners(tents, tree, level, key, marks, refined, nx, ny, stop, first, count, out):
    # Each leaf's eight corners, the tents of every level evaluated there: any octree.
    for k in range(count):
        n = first + k
        if (marks[n] & refined) == 0:
            lv, ci, cj, ck = _lattice(tree, level, key, n, nx, ny)
            f = tack.f32(1 << lv)
            for c in range(8):
                v = tack.vec3(tents.ox + tack.f32(ci + (c & 1)) * (tents.sx / f),
                              tents.oy + tack.f32(cj + ((c >> 1) & 1)) * (tents.sy / f),
                              tents.oz + tack.f32(ck + ((c >> 2) & 1)) * (tents.sz / f))
                value, _ = tents.tent_sum(v, 0, stop)
                out[n * 8 + c] = value


@tack.kernel
def _slots(nodes, slot):
    for k in range(nodes.shape[0]):
        slot[nodes[k]] = tack.i32(k)


def _balanced(octree, tents):
    """Whether no leaf has a leaf more than a level coarser among the cells of its
    level around it (faces, edges and corners), as xRAGE's and RAMSES's octrees."""
    nx, ny, _ = _checked(octree)
    with octree.device:
        count = tack.zeros((1,), tack.i32)
        _unbalanced(tents, octree.tree, octree.level, octree.key, octree.marks, _REFINED, nx,
                    ny, count)
        return int(count[0]) == 0


def corner_values(octree, *fields, chunk=None):
    """The tents' values at each leaf's eight corners, for ``OctreeTents``'s corners.

    Parameters
    ----------
    octree : tack.dataset.OctreeDataSet
        A 3D octree in one process.
    *fields : str
        Names of scalar fields; two at a time share one pass.
    chunk : int, optional
        Nodes a launch, each waited for, so a viewer drawing meanwhile is not
        held behind one launch of seconds; by default every node in one.

    Returns
    -------
    tack.Array or tuple of tack.Array
        Per field an f32 device array of 8 a node (x fastest at each corner,
        then y, then z; 0 at refined nodes); one array for one field.

    Raises
    ------
    TypeError
        If no field is named.

    Notes
    -----
    In a 2:1 balanced octree (no leaf touching one more than a level coarser,
    across faces, edges or corners) the tents reaching a corner are the leaves
    touching it. The pass walks the levels down from the roots: each node's 26
    neighbours come from its parent's, a step down where a neighbour is refined
    (no descent from a root), and a level keeps only its refined nodes' (27 i32
    each) for the next. A leaf whose neighbours are all leaves of its level
    (most) takes a kernel of its own, each corner the mean of eight values; the
    others a second, both fields' with two. The pass counts the leaves beside
    one more than a level coarser, and where there are any (an octree not
    balanced) the tents of every level are evaluated at each corner instead, a
    pass a field, which costs a descent per level and per cell around the
    corner. On an M1 Max a balanced octree of 25M nodes takes 0.4 s on the GPU
    and 0.7 s on the CPU.
    """
    if not fields:
        raise TypeError("corner_values needs a field")
    nx, ny, _ = _checked(octree)
    n = octree.num_nodes
    step = max(n, 1) if chunk is None else max(int(chunk), 1)
    out = []
    balanced = True
    # The levels' nodes: the roots, and each level's refined nodes, whose rows of
    # 27 neighbours a level keeps for the next (``slot``: a refined node's place
    # among its level's), so no leaf descends from its root.
    refined = ~octree.is_leaf
    with octree.device:
        levels = [tack.array(topology.roots(octree), tack.i64)]
        refined_nodes = [tack.array(np.flatnonzero(refined & (octree._level == lv))
                                    .astype(np.int64), tack.i64)
                         for lv in range(octree.finest + 1)]
        slot = tack.empty((n,), tack.i32)
        for kept in refined_nodes:
            if len(kept):
                _slots(kept, slot)
        for a in range(0, len(fields), 2):
            pair = fields[a:a + 2]
            tents = [OctreeTents(octree, name, "tents") for name in pair]
            made = [tack.zeros((n * 8,), tack.f32) for _ in pair]   # 0 at refined nodes
            unbalanced = tack.zeros((1,), tack.i32)
            start = 0
            # The leaves touching each corner, while no leaf has one more than a
            # level coarser beside it; else the tents of every level at each corner.
            two = _TwoFields() if len(pair) == 2 else _OneField()
            local = _local(tents[0])
            top, nodes, rows = 1, levels[0], topology.root_rows(octree)
            for lv in range(octree.finest + 1):
                if not balanced:
                    break
                items = len(nodes) if top else 8 * len(nodes)
                kept = refined_nodes[lv]
                next_rows = tack.empty((max(len(kept), 1) * 27,), tack.i32)
                for start in range(0, items, step):
                    count = min(step, items - start)
                    rest = tack.empty((count,), tack.i32)
                    _uniform_corners(local, tents[-1].values, octree.level, octree.marks,
                                     _REFINED, rows, nodes, top, slot, start, count, two,
                                     made[0], made[-1], rest, next_rows)
                    others = _flagged(rest)
                    if len(others):
                        _corner_leaves(local, tents[-1].values, octree.tree, octree.level,
                                       octree.key, octree.marks, _REFINED, _FOREIGN, nx, ny,
                                       rows, nodes, top, others, start, two, made[0], made[-1],
                                       unbalanced)
                    if chunk is not None:
                        tack.sync()
                balanced = int(unbalanced[0]) == 0                   # waits for the level
                top, nodes, rows = 0, kept, next_rows
            if not balanced:
                for start in range(0, n, step):
                    for t, values in zip(tents, made):
                        _exact_corners(_local(t), octree.tree, octree.level, octree.key,
                                       octree.marks, _REFINED, nx, ny, octree.finest + 1,
                                       start, min(step, n - start), values)
                    if chunk is not None:
                        tack.sync()
            out += made
    return out[0] if len(out) == 1 else tuple(out)


# -- the macrocells ----------------------------------------------------------------------


@tack.kernel
def _leaf_levels(level, out):
    for n in range(out.shape[0]):
        out[n] = tack.f32(level[n])


@tack.kernel
def _corner_ranges(corners, marks, refined_or_hidden, lo, hi):
    # A visible leaf's samples are within its corners' range: trilinear is convex.
    for n in range(lo.shape[0]):
        a = 3.0e38
        b = -3.0e38
        if (marks[n] & refined_or_hidden) == 0:
            for c in range(8):
                v = corners[tack.i64(n) * 8 + c]
                a = min(a, v)
                b = max(b, v)
        lo[n] = a
        hi[n] = b


def _node_ranges(octree, tents):
    """Per node the least and greatest value its subtree's visible leaves' samples
    take (their values, or for corners their corners'), and the least and greatest
    level of those leaves: f32 device arrays, greatest < least where none."""
    n = octree.num_nodes
    gone = _REFINED | _HIDDEN
    ends = topology.subtree_ends(octree)
    with octree.device:
        lo, hi = tack.empty((n,), tack.f32), tack.empty((n,), tack.f32)
        llo, lhi = tack.empty((n,), tack.f32), tack.empty((n,), tack.f32)
        if tents.mode == 1:
            _corner_ranges(tents.corners, octree.marks, gone, lo, hi)
        else:
            _leaf_ranges(tents.values, octree.marks, gone, 3.0e38, lo, hi)
        levels = tack.empty((n,), tack.f32)
        _leaf_levels(octree.level, levels)
        _leaf_ranges(levels, octree.marks, gone, 3.0e38, llo, lhi)
        for nodes in topology.refined_by_level(octree):
            _child_ranges(nodes, ends, lo, hi)
            _child_ranges(nodes, ends, llo, lhi)
    return lo, hi, llo, lhi


@tack.func
def _cell_range(tents, lo, hi, llo, lhi, depth, ci, cj, ck, exact):
    """Of lattice cell ``(ci, cj, ck)`` of level ``depth``: the least and greatest
    value a sample in it takes, and the least and greatest level of the leaves it
    comes from. With tents (``exact``), every leaf whose tent reaches the cell: at
    each level, the 27 cells around the one holding it (a leaf reaches half its side
    beyond its faces), the leaves there, and at ``depth`` the nodes' subtrees (finer
    leaves reach less than half a cell). Else the leaves the cell holds: its
    holder's subtree."""
    a = 3.0e38
    b = -3.0e38
    f = 3.0e38
    last = -3.0e38
    if exact == 1:
        for wide in range(depth + 1):
            c = tack.i32(wide)
            bi = ci >> (depth - c)
            bj = cj >> (depth - c)
            bk = ck >> (depth - c)
            for o in range(27):
                m = tents.node_at(c, bi + o % 3 - 1, bj + (o // 3) % 3 - 1, bk + o // 9 - 1)
                if m >= 0 and (c == depth or tents.values[m] != REFINED) and lo[m] <= hi[m]:
                    a = min(a, lo[m])
                    b = max(b, hi[m])
                    f = min(f, llo[m])
                    last = max(last, lhi[m])
    else:
        h, _ = tents.holder_at(depth, ci, cj, ck)
        if h >= 0 and lo[h] <= hi[h]:
            a = lo[h]
            b = hi[h]
            f = llo[h]
            last = lhi[h]
    return a, b, f, last


@tack.kernel
def _macro_cells(tents, lo, hi, llo, lhi, depth, gx, gy, exact, lows, highs, firsts, lasts):
    for n in range(lows.shape[0]):
        a, b, f, last = _cell_range(tents, lo, hi, llo, lhi, depth, n % gx, (n // gx) % gy,
                                    n // (gx * gy), exact)
        lows[n] = a
        highs[n] = b
        firsts[n] = tack.i32(f) if f <= last else 0
        lasts[n] = tack.i32(last) if f <= last else 0


@tack.kernel
def _sub_cells(tents, lo, hi, llo, lhi, divided, depth, gx, gy, shift, exact, lows, highs):
    # The cells of each divided macrocell, ``1 << shift`` along each axis, x fastest.
    for e in range(lows.shape[0]):
        across = 1 << shift
        m = tack.i64(divided[e >> (3 * shift)])
        local = e & ((1 << (3 * shift)) - 1)
        ci = ((m % gx) << shift) + (local & (across - 1))
        cj = (((m // gx) % gy) << shift) + ((local >> shift) & (across - 1))
        ck = ((m // (gx * gy)) << shift) + (local >> (2 * shift))
        a, b, _, _ = _cell_range(tents, lo, hi, llo, lhi, depth + shift, ci, cj, ck, exact)
        lows[e] = a
        highs[e] = b


class OctreeRenderer(VolumeRenderer):
    """Renders an ``OctreeDataSet``'s cell field as a volume.

    Parameters
    ----------
    octree : tack.dataset.OctreeDataSet
        A 3D octree in one process, its roots of one size.
    field : str
        Name of a scalar field.
    reconstruction : str, optional
        ``"corners"`` (default), ``"tents"`` or ``"leaf"`` (``OctreeTents``).
    macrocells : int, optional
        At most this many macrocells along the longest axis (default 64), at least
        one a root cell: the lattice a level of the octree, for skipping empty
        space.
    corners : tack.Array, optional
        ``corner_values(octree, field)`` made before, for ``"corners"``.
    chunk : int, optional
        Nodes a launch when the corner values are made.

    Raises
    ------
    ValueError
        If ``OctreeTents`` refuses the octree, tents are asked of an octree deeper
        than the march's words hold (15 levels), or over ranks parts without
        their ghost ring.

    Notes
    -----
    The opacity is per the finest leaf's smallest side (``unit_distance`` of
    them), and the default range of a table the field's over the visible leaves.

    Over MPI ranks (an octree whose ``world`` has more than one), every rank makes
    it from its part of the forest and calls ``render`` together (plan D12). Each
    part needs its ghost ring (``tack.dataset.ghost_cells``): corners and tents
    near its edge read the leaves across it, and a sample on a face it shares
    with another rank's leaves is in theirs, as in one process. A rank renders a
    fragment for each of its boxes, which follow its own partition: its whole roots
    merged into boxes, and in a root it shares, the largest nodes whose leaves are
    all its own (a partition by runs of roots gives each rank a few). A tree of axis
    planes over every rank's boxes, made once, orders them for any view, a box cut
    in two only where no plane separates it from the others. Each fragment is
    marched over its own pixels alone, and the fragments composite in that order
    (``tack.rendering._compositor.composite_ordered``): no data moves between frames.
    The opacity unit and the value range are the whole forest's. ``render`` gives
    the picture on rank 0 and ``None`` on the others; it agrees with one
    process's up to where the steps fall (a fragment starts its own), for 2:1
    balanced octrees with corners and tents.
    """

    def __init__(self, octree, field, reconstruction="corners", macrocells=64, corners=None,
                 chunk=None):
        self.world = octree.world
        if self.world.size == 1:
            self._made(octree, field, reconstruction, macrocells, corners, chunk,
                       octree.finest)
            self.region = None
            return
        from tack.dataset.partitioned import _agreed, _attempt

        # Every rank's facts first, so a refusal on one is raised on all.
        def facts():
            _checked(octree)
            return (octree.finest if octree.num_nodes else 0, _field_span(octree, field),
                    bool(((octree.marks.numpy() & Ghosts.DUPLICATECELL) != 0).any()))

        mine, error, said = _attempt(facts)
        gathered = self.world._allgather((mine, said))
        _agreed([s for _, s in gathered], error)
        finest = max(f[0] for f, _ in gathered)
        spans = [f[1] for f, _ in gathered if f[1] is not None]
        if not any(f[2] for f, _ in gathered):
            raise ValueError("over ranks, samples near a part's edge read the leaves across "
                             "it: grow each part by tack.dataset.ghost_cells first")
        if reconstruction == "tents" and finest + 1 > LEVELS:
            raise ValueError(f"the march's words hold {LEVELS} levels; this octree has "
                             f"{finest + 1}: render its corners")
        _, error, said = _attempt(self._made, octree, field, reconstruction, macrocells,
                                  corners, chunk, finest)
        _agreed(self.world._allgather(said), error)
        if spans:
            self.range = (min(a for a, _ in spans), max(b for _, b in spans))
        self._mine = _fragments(octree, finest)
        self._paths = self.world._allgather([path for _, path in self._mine])
        self.region = "ranks"

    def _made(self, octree, field, reconstruction, macrocells, corners, chunk, finest):
        """The renderer of this process's octree (a rank's part), the opacity per
        the finest leaf of level ``finest``."""
        tents = OctreeTents(octree, field, reconstruction, corners, chunk)
        exact = int(reconstruction == "tents")
        if exact and octree.finest + 1 > LEVELS:
            raise ValueError(f"the march's words hold {LEVELS} levels; this octree has "
                             f"{octree.finest + 1}: render its corners")
        nx, ny, nz = tents.nx, tents.ny, tents.nz
        depth = 0
        while max(nx, ny, nz) << (depth + 1) <= macrocells and depth < octree.finest:
            depth += 1
        dims = (nx << depth, ny << depth, nz << depth)
        marched = _local(tents)
        node = _node_ranges(octree, tents)
        count = int(np.prod(dims))
        with octree.device:
            lows, highs = tack.empty((count,), tack.f32), tack.empty((count,), tack.f32)
            firsts, lasts = tack.empty((count,), tack.i32), tack.empty((count,), tack.i32)
            _macro_cells(marched, *node, depth, dims[0], dims[1], exact, lows, highs, firsts,
                         lasts)
        value_range = _field_span(octree, field)
        if not exact:
            # The words' levels are for the tents alone; the macrocells' finest
            # leaves decide which are divided.
            self._finest = lasts.numpy()
            with octree.device:
                firsts, lasts = tack.zeros((count,), tack.i32), tack.zeros((count,), tack.i32)
        else:
            self._finest = lasts.numpy()
        corner = (tents.ox, tents.oy, tents.oz)
        side = (tents.sx, tents.sy, tents.sz)
        bounds = tuple(v for a in range(3) for v in
                       (corner[a], corner[a] + side[a] * (nx, ny, nz)[a]))
        grid = {"origin": (0.0, 0.0, 0.0), "size": tuple(s / (1 << depth) for s in side),
                "dims": dims}
        world = self.world
        VolumeRenderer.__init__(self, marched, bounds, tents.coarse / (1 << finest),
                                grid, lows, highs, firsts, lasts, value_range, octree.device,
                                corner, bounds)
        #: The sampler, in the octree's coordinates, for queries; the march's copy is
        #: measured from the roots' lower corner.
        self.sampler = tents
        self.octree = octree
        self.world = world
        self._node = node
        self._depth = depth
        self._exact = exact
        self._divided = {}

    def divided(self, shift):
        """Divides the macrocells fine leaves reach, ``1 << shift`` cells along each
        axis (see ``VolumeRenderer.divided``): those whose finest leaf is at most
        half such a cell."""
        if shift not in self._divided:
            finest = self._finest
            held = self.lows.numpy() <= self.highs.numpy()
            divided = np.flatnonzero(held & (finest >= self._depth + shift + 1))[:DIVIDED]
            index = np.full(len(finest), -1, np.int32)
            index[divided] = np.arange(len(divided), dtype=np.int32)
            count = max(len(divided), 1) << (3 * shift)
            with self.device:
                lows, highs = tack.empty((count,), tack.f32), tack.empty((count,), tack.f32)
                if len(divided):
                    _sub_cells(self._marched, *self._node,
                               tack.array(divided.astype(np.int32), tack.i32), self._depth,
                               self.grid["dims"][0], self.grid["dims"][1], int(shift),
                               self._exact, lows, highs)
            self._divided[shift] = {"index": index, "lows": lows, "highs": highs,
                                    "shift": int(shift), "count": len(divided)}
        return self._divided[shift]

    def render(self, view, size, table, lo=None, hi=None, depth=None, sample_distance=None,
               unit_distance=1.0, min_step=0.0, jitter=0.0, divide=3, region=None,
               moving=False, **options):
        """Renders the volume seen through a view (``VolumeRenderer.render``).

        Over MPI ranks every rank calls it together; each renders its fragments
        (see the class's notes), and rank 0 gets the composited picture, the
        others ``None``. ``jitter`` hashes a fragment's own pixels. A moving frame
        (``moving=True``) is the proxy's, drawn on rank 0 alone. Over ranks,
        ``stop``, ``deadline_ms`` and ``progress`` are not taken yet.
        """
        if self.world.size == 1 or moving:
            return VolumeRenderer.render(self, view, size, table, lo, hi, depth,
                                         sample_distance, unit_distance, min_step, jitter,
                                         divide, region, moving=moving, **options)
        unknown = set(options) - {"budget", "round_ms", "stop", "deadline_ms", "progress",
                                  "progress_ms"}
        if unknown:
            raise TypeError(f"render takes no {sorted(unknown)[0]!r}")
        if any(options.get(name) is not None for name in ("stop", "deadline_ms", "progress")):
            raise ValueError("over ranks, an octree's fragments are rendered whole: stop, "
                             "deadline_ms and progress are not taken yet")
        from tack.dataset.partitioned import _agreed, _attempt
        from tack.rendering._compositor import composite_ordered
        from tack.rendering._ranks import screen_rect

        sample_distance = 0.5 if sample_distance is None else sample_distance
        rounds = (options.get("budget"), options.get("round_ms", ROUND_MS))
        w, h = (int(v) for v in size)
        started = time.perf_counter()

        def fragments():
            if depth is not None:
                _frame_shape("depth", depth, (w, h))
            made, marching = [], 0.0
            for index, (box, _) in enumerate(self._mine):
                if region is not None:
                    box = tuple(max(a, b) if i % 2 == 0 else min(a, b)
                                for i, (a, b) in enumerate(zip(box, region)))
                    if any(box[2 * a] >= box[2 * a + 1] for a in range(3)):
                        continue
                r0, r1, c0, c1 = screen_rect(view, (w, h), box)
                if r1 <= r0 or c1 <= c0:
                    continue
                out = self._march(_cropped(view, (w, h), (r0, r1, c0, c1)), (c1 - c0, r1 - r0),
                                  table, lo, hi,
                                  None if depth is None else
                                  np.ascontiguousarray(np.asarray(depth)[r0:r1, c0:c1]),
                                  sample_distance, unit_distance, min_step, jitter, divide, box,
                                  *rounds)
                marching += self.timings.get("march_ms", 0.0)
                # The fragment's picture is its rectangle's alone, as the compositor
                # takes it.
                made.append((index, out, (r0, r1, c0, c1)))
            return made, marching

        result, error, said = _attempt(fragments)
        outcomes = self.world._allgather(((w, h), said))
        _agreed([s for _, s in outcomes], error)
        if any(other != (w, h) for other, _ in outcomes):
            raise ValueError("all ranks must render the same picture size")
        made, marching = result
        places = _places(self._paths, view)
        t = time.perf_counter()
        stats = {}
        out = composite_ordered(self.world,
                                [(places[(self.world.rank, index)], picture, rect)
                                 for index, picture, rect in made], (w, h), self.device,
                                stats=stats)
        self.timings = {"fragments": len(made), "march_ms": marching,
                        "composite_ms": 1000 * (time.perf_counter() - t),
                        "total_ms": 1000 * (time.perf_counter() - started),
                        "composite": stats}
        self.interrupted = False
        return out

    def _sampled(self, centres):
        """The field at ``centres`` as the march samples it (``VolumeRenderer._sampled``);
        over ranks, valid only in this rank's own fragments' boxes (half open), so a
        proxy's centre takes its owner's value, not a ghost leaf's: every rank's bounds
        are the whole root grid, and corners at the ghost ring's outer edge are not
        the owner's."""
        if self.region is None:
            return VolumeRenderer._sampled(self, centres)
        own = np.zeros(len(centres), bool)
        for box, _ in self._mine:
            lo, hi = np.asarray(box[0::2]), np.asarray(box[1::2])
            own |= np.all((centres >= lo) & (centres < hi), axis=1)
        at = np.flatnonzero(own)
        values = np.zeros(len(centres), np.float32)
        valid = np.zeros(len(centres), bool)
        values[at], valid[at] = VolumeRenderer._sampled(self, centres[at])
        return values, valid


def _field_span(octree, field):
    """The least and greatest value of ``field`` over the visible leaves this process
    owns (``None`` where it has none): a table's default range."""
    marks = octree.marks.numpy()
    own = octree.is_leaf & ((marks & (_FOREIGN | _HIDDEN)) == 0)
    values = np.asarray(octree._field(field).numpy())[own]
    values = values[np.isfinite(values)]
    return (float(values.min()), float(values.max())) if len(values) else None


def _cropped(view, size, rect):
    """``view`` cropped to the pixels ``rect`` (``(row0, row1, col0, col1)``) of a
    ``size`` picture: the view whose picture of ``rect``'s size is those pixels."""
    w, h = size
    r0, r1, c0, c1 = rect
    sx, sy = w / (c1 - c0), h / (r1 - r0)
    crop = np.eye(4)
    crop[0, 0], crop[0, 3] = sx, -(-1.0 + (c0 + c1) / w) * sx
    crop[1, 1], crop[1, 3] = sy, -(1.0 - (r0 + r1) / h) * sy
    return crop @ np.asarray(view, np.float64)


def _fragments(octree, finest=None):
    """This rank's fragments, collective over the octree's ranks: ``(box, path)`` each,
    its world box ``(x0, x1, y0, y1, z0, z1)`` and the splits of the visibility tree
    over every rank's boxes down to it, ``(axis, plane, side)``, side 0 below the
    plane (``_places`` orders them for a view). The boxes follow each rank's own
    partition (``_own_boxes``), cut only where no plane separates them
    (``_visibility_tree``). ``finest``, the deepest level over every rank, is
    gathered when not given."""
    world = octree.world
    if finest is None:
        finest = max(world._allgather(octree.finest if octree.num_nodes else 0))
    every = world._allgather(_own_boxes(octree, finest))
    nx, ny, nz = (int(m) - 1 for m in octree.roots.topology.point_dims)
    axes = _root_axes(octree.roots)
    origin = np.asarray(octree.origin, np.float64)
    o = [float(axes[a][0] + origin[a]) for a in range(3)]
    s = [float(axes[a][1] - axes[a][0]) / (1 << finest) for a in range(3)]

    def at(axis, v):
        return o[axis] + v * s[axis]

    return [(tuple(at(i // 2, v) for i, v in enumerate(box)),
             [(axis, at(axis, plane), side) for axis, plane, side in path])
            for rank, box, path in _visibility_tree(every) if rank == world.rank]


def _own_boxes(octree, finest):
    """Boxes covering exactly the leaves this process owns (neither placeholders nor
    ghosts), on the lattice of level ``finest`` (a root ``1 << finest`` units a side):
    ``(i0, i1, j0, j1, k0, k1)`` each, half open. The roots whose leaves are all its
    own merge into boxes (runs along x, then rows along y, then planes along z, as a
    partition by runs of roots makes at most a few of); in a root shared with other
    ranks, the largest nodes whose leaves are all its own."""
    nx, ny, nz = (int(m) - 1 for m in octree.roots.topology.point_dims)
    leaf = octree.is_leaf
    marks = octree.marks.numpy()
    level = octree._level
    whole = leaf & ((marks & _FOREIGN) == 0)            # all its leaves this rank's
    some = whole.copy()
    if octree.num_nodes and not leaf.all():
        number, table = topology.children(octree)
        number = number.numpy()
        table = table.numpy().reshape(-1, 8)
    for lv in range(octree.finest - 1, -1, -1):
        nodes = np.flatnonzero(~leaf & (level == lv))
        if len(nodes):
            kids = table[number[nodes] - 1]
            whole[nodes] = whole[kids].all(axis=1)
            some[nodes] = some[kids].any(axis=1)
    level0 = np.flatnonzero(level == 0)
    roots = octree._tree[level0].astype(np.int64)
    full = np.zeros(nx * ny * nz, bool)
    full[roots[whole[level0]]] = True
    one = 1 << finest
    out = [tuple(v * one for v in box) for box in _merged(full.reshape(nz, ny, nx))]

    def node(n, lo, side):
        if whole[n]:
            out.append(tuple(v for a in range(3) for v in (lo[a], lo[a] + side)))
            return
        if leaf[n] or not some[n]:
            return
        half = side // 2
        kids = table[number[n] - 1]
        for j in range(8):
            node(int(kids[j]), [lo[a] + ((j >> a) & 1) * half for a in range(3)], half)

    for n, t in zip(level0[some[level0] & ~whole[level0]], roots[some[level0] & ~whole[level0]]):
        t = int(t)
        node(int(n), [(t % nx) * one, (t // nx % ny) * one, (t // (nx * ny)) * one], one)
    return out


def _merged(full):
    """The cells of a boolean ``(nz, ny, nx)`` grid as boxes ``(i0, i1, j0, j1, k0,
    k1)``: runs along x, merged into rectangles along y where the next row has the
    same run, those into boxes along z where the next plane has the same rectangle."""
    nz, ny, nx = full.shape
    boxes, open_boxes = [], {}
    for k in range(nz + 1):
        rects = set()
        if k < nz and full[k].any():
            open_rects = {}
            for j in range(ny + 1):
                runs = set()
                if j < ny and full[k, j].any():
                    d = np.diff(np.concatenate(([0], full[k, j].view(np.int8), [0])))
                    runs = set(zip(np.flatnonzero(d == 1).tolist(),
                                   np.flatnonzero(d == -1).tolist()))
                for run in [r for r in open_rects if r not in runs]:
                    rects.add((*run, open_rects.pop(run), j))
                for run in runs:
                    open_rects.setdefault(run, j)
        for rect in [r for r in open_boxes if r not in rects]:
            boxes.append((*rect, open_boxes.pop(rect), k))
        for rect in rects:
            open_boxes.setdefault(rect, k)
    return sorted(boxes)


def _visibility_tree(every):
    """A tree of axis planes over every rank's boxes (``every[rank]``, disjoint
    integer boxes ``(i0, i1, j0, j1, k0, k1)``), the same on every rank: each node
    splits its boxes by the plane, among those crossing none, that halves them most
    evenly; where no plane crosses none (boxes interlocked as a pinwheel), by the
    plane crossing fewest, those boxes cut in two there. ``[(rank, box, path)]``, a
    leaf each, ``path`` the splits down to it, ``(axis, plane, side)``, side 0 below.
    Any view orders the leaves front to back by their paths (``_places``)."""
    items = [(rank, tuple(int(v) for v in box)) for rank, mine in enumerate(every)
             for box in mine]
    out = []
    stack = [(items, [])]
    while stack:
        items, path = stack.pop()
        if len(items) == 1:
            out.append((items[0][0], items[0][1], path))
            continue
        if not items:
            continue
        boxes = np.array([box for _, box in items], np.int64)
        axis, plane = _separating(boxes)
        if axis is None:
            axis, plane = _cutting(boxes)
        below, above = [], []
        for rank, box in items:
            lo, hi = box[2 * axis], box[2 * axis + 1]
            if hi <= plane:
                below.append((rank, box))
            elif lo >= plane:
                above.append((rank, box))
            else:
                cut = list(box)
                cut[2 * axis + 1] = plane
                below.append((rank, tuple(cut)))
                cut = list(box)
                cut[2 * axis] = plane
                above.append((rank, tuple(cut)))
        stack.append((above, [*path, (axis, plane, 1)]))
        stack.append((below, [*path, (axis, plane, 0)]))
    return out


def _separating(boxes):
    """The axis plane crossing none of ``boxes`` (``(n, 6)``) with boxes on both sides
    that halves them most evenly (the lower axis on a tie): ``(axis, plane)``, or
    ``(None, None)``."""
    n = len(boxes)
    best = None
    for axis in range(3):
        lo, hi = boxes[:, 2 * axis], boxes[:, 2 * axis + 1]
        order = np.argsort(lo, kind="stable")
        lo_sorted = lo[order]
        reach = np.maximum.accumulate(hi[order])
        # A plane at the k-th lowest start crosses nothing when every box starting
        # before it ends by it.
        k = np.flatnonzero(reach[:-1] <= lo_sorted[1:]) + 1
        if len(k):
            i = int(np.argmin(np.abs(2 * k - n)))
            score = abs(2 * int(k[i]) - n)
            if best is None or score < best[0]:
                best = (score, axis, int(lo_sorted[k[i]]))
    return (None, None) if best is None else best[1:]


def _cutting(boxes):
    """The axis plane, at a face of one of ``boxes`` strictly inside their bounds,
    crossing fewest of them, most evenly on a tie: ``(axis, plane)``."""
    n = len(boxes)
    best = None
    for axis in range(3):
        lo, hi = boxes[:, 2 * axis], boxes[:, 2 * axis + 1]
        planes = np.unique(np.concatenate((lo, hi)))
        planes = planes[(planes > lo.min()) & (planes < hi.max())]
        if not len(planes):
            continue
        starts = np.searchsorted(np.sort(lo), planes, side="left")     # lo < plane
        ends = np.searchsorted(np.sort(hi), planes, side="right")      # hi <= plane
        crossing = starts - ends
        balance = np.abs(starts + ends - n)
        i = int(np.lexsort((balance, crossing))[0])
        score = (int(crossing[i]), int(balance[i]))
        if best is None or score < best[0]:
            best = (score, axis, int(planes[i]))
    return best[1:]


def _places(paths, view):
    """Every rank's fragments' places in one order, nearest first, for ``view``: by
    their paths (``_fragments``), each split's side holding the camera first.
    ``{(rank, index): place}``."""
    from tack.rendering._ranks import _eye

    eye, direction = _eye(view)

    def key(path):
        digits = []
        for axis, plane, side in path:
            lower_near = (eye[axis] < plane) if eye is not None else (direction[axis] > 0)
            digits.append(0 if (side == 0) == lower_near else 1)
        return tuple(digits)

    every = [(key(path), rank, index) for rank, mine in enumerate(paths)
             for index, path in enumerate(mine)]
    return {(rank, index): place for place, (_, rank, index) in enumerate(sorted(every))}
