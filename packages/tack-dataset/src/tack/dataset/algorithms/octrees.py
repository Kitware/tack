# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Algorithms only an ``OctreeDataSet`` takes, octree in and octree out (plan
``octrees.md``, D4): nothing is interpolated, and the output is cell data on an
octree.

- ``average_up``: every refined node the mean of its visible leaves, weighted by
  measure, as VTK's ``vtkHyperTreeGridEvaluateCoarse`` averages. Each refined node
  sums its children's sums in child order, a level at a time from the finest, so
  the bits do not depend on the launch. (Prefix sums over the pre-order were tried
  first: a deep node's sum, a difference of two large prefix sums, lost 2e-9 of
  itself in f64 on a 10,000-node tree.)
- ``limit_depth``: the nodes down to a level, the new leaves averaged up, as
  ``vtkHyperTreeGridDepthLimiter`` after the coarse average.
- ``axis_slice``: the plane at a coordinate along one axis, as a 2D octree. The
  plane meets one node in each column of every level, so the nodes that hold it
  are a quadtree, each keyed by its key less that axis's bits.
- ``extract_box``: the subtrees that meet a box, each refined node's children
  kept whole.

``threshold`` of an octree (leaves outside a range hidden, the trees kept) is
here too, reached through ``td.threshold``.
"""

import copy
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

import tack
from tack import arrays
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _unkey

__all__ = ["Histogram", "average_up", "axis_slice", "extract_box", "histogram", "limit_depth",
           "project_along"]

_REFINED = int(Ghosts.REFINEDCELL)
_HIDDEN = int(Ghosts.HIDDENCELL)
_REMOTE = int(Ghosts.REMOTECELL)
_DUPLICATE = int(Ghosts.DUPLICATECELL)


def _octree(data, who):
    from tack.dataset.octree import OctreeDataSet

    if not isinstance(data, OctreeDataSet):
        raise TypeError(f"{who} takes an OctreeDataSet, not {type(data).__name__}")


def _names(octree, fields):
    """The fields to carry, by name: all by default."""
    from tack.dataset.box_set import field_keys

    names = field_keys(fields)
    if names is None:
        return list(octree.fields)
    for name in names:
        octree._field_values(name)          # a KeyError naming the octree's fields
    return names


def _with(octree, names, fields=None, marks=None):
    """A copy of ``octree`` sharing its nodes and what is derived from them, with the
    fields ``names`` (from ``fields``, else the octree's) and their units, and other
    marks if given."""
    out = copy.copy(octree)
    fields = octree.fields if fields is None else fields
    out.fields = {name: fields[name] for name in names}
    out.units = {name: unit for name, unit in octree.units.items() if name in out.fields}
    if marks is not None:
        out.marks = marks
    return out


def _floating(values):
    return np.issubdtype(arrays.dtype_of(values).numpy_dtype, np.floating)


@tack.kernel
def _indices(flags, numbers, out):
    for n in range(flags.shape[0]):
        if flags[n] == 1:
            out[numbers[n] - 1] = n


def _flagged(flags):
    """The indices where ``flags`` (a device i32 array of 0 and 1) is 1, in order: a
    device i64 array."""
    from tack.algorithms import inclusive_scan

    n = len(flags)
    numbers = tack.empty((n,), tack.i64)
    count = int(inclusive_scan(flags, numbers, n)) if n else 0
    out = tack.empty((count,), tack.i64)
    if count:
        _indices(flags, numbers, out)
    return out


def _kept_octree(octree, kept, hidden, fields, remote=None, duplicate=None):
    """A new octree of ``octree``'s nodes ``kept`` (device indices, in pre-order,
    closed under parents and taking every kept refined node's children), each
    ``hidden`` (a device u8 array, one a kept node) or not, with ``fields`` (device
    arrays, one value a node of ``octree``) gathered to them; ``remote`` (likewise)
    marks other ranks' placeholders, by default the kept nodes' own. Only the kept
    nodes come to the host."""
    from tack.algorithms import gather
    from tack.dataset.octree import OctreeDataSet

    with octree.device:
        tree, level, key = (_host(gather(a, kept)) for a in (octree.tree, octree.level,
                                                              octree.key))
        values = {name: _host(gather(v, kept)) for name, v in fields.items()}
        marks = _host(gather(octree.marks, kept))
        remote = (marks & _REMOTE) != 0 if remote is None else _host(remote) != 0
        duplicate = (marks & _DUPLICATE) != 0 if duplicate is None else _host(duplicate) != 0
    return OctreeDataSet(octree.roots, tree, level, key, fields=values, mask=_host(hidden),
                         world=octree.world,
                         units={k: u for k, u in octree.units.items() if k in values},
                         _ordered=True, _remote=remote if remote.any() else None,
                         _duplicate=duplicate if duplicate.any() else None)


# -- average_up --------------------------------------------------------------------


@tack.kernel
def _leaf_measures(size, dimension, marks, skip, m):
    # A visible leaf's measure (its sides' product); 0 at refined and hidden nodes.
    for n in range(m.shape[0]):
        measure = size[n][0] * size[n][1]
        if dimension == 3:
            measure = measure * size[n][2]
        m[n] = measure if (marks[n] & skip) == 0 else measure * 0.0


@tack.kernel
def _weighted(values, m, out):
    # A visible leaf's value times its measure; 0 elsewhere (a reader's refined
    # nodes may hold NaN).
    for n in range(out.shape[0]):
        w = m[n]
        out[n] = values[n] * w if w > 0.0 else w * 0.0


@tack.kernel
def _child_sums(nodes, number, table, dimension, sums):
    # A refined node's sum, its children's, added in child order.
    for k in range(nodes.shape[0]):
        n = nodes[k]
        r = (number[n] - 1) * (1 << dimension)
        total = sums[n] * 0.0
        for j in range(1 << dimension):
            total = total + sums[table[r + j]]
        sums[n] = total


@tack.kernel
def _means(values, sums, m, marks, refined, nan, out):
    # A leaf keeps its own value; a refined node takes its leaves' mean, NaN when
    # none is visible.
    for n in range(out.shape[0]):
        if (marks[n] & refined) == 0:
            out[n] = values[n]
        elif m[n] > 0.0:
            out[n] = sums[n] / m[n]
        else:
            out[n] = nan


@tack.kernel
def _component_means(values, sums, m, marks, refined, nan, c, out):
    # `_means` into component c of a vector field.
    for n in range(out.shape[0]):
        if (marks[n] & refined) == 0:
            out[n][c] = values[n]
        elif m[n] > 0.0:
            out[n][c] = sums[n] / m[n]
        else:
            out[n][c] = nan


def _sum_up(octree, sums):
    """``sums`` (a device array, one a node, the leaves' own) summed up the trees in
    place: each refined node its children's, finest level first."""
    number, table = ot.children(octree)
    for nodes in ot.refined_by_level(octree):
        _child_sums(nodes, number, table, octree.dimension, sums)


def _measures(octree, skip=_REFINED | _HIDDEN):
    """Each leaf's measure (0 where ``skip``'s marks are: by default each visible
    leaf's), and each node's such leaves' measure summed: device arrays in the type
    ``geometry`` is made in."""
    from tack.dataset.octree import _compute_type

    dtype = _compute_type(octree.device, octree.roots.dtype)
    n = octree.num_nodes
    with octree.device:
        leaf = tack.empty((n,), dtype)
        total = tack.empty((n,), dtype)
        if n:
            _, size = octree.geometry()
            _leaf_measures(size, octree.dimension, octree.marks, skip, leaf)
            tack.copyto(total, leaf)
            _sum_up(octree, total)
    return leaf, total


def _averaged(octree, values, leaf_measure, measure, split=None):
    """``values`` (a floating field, scalar or vector) with every refined node its
    visible leaves' mean by measure; ``split`` (``_SplitSums``, over ranks) gives
    the nodes other ranks hold parts of their sums (collective)."""
    dtype = arrays.dtype_of(measure)
    width = arrays.width_of(values)
    n = octree.num_nodes
    with octree.device:
        out = tack.empty_like(values)
        sums = tack.empty((n,), dtype)
        components = [values] if not width else \
            [arrays.ExtractComponent(values, c) for c in range(width)]
        for c, component in enumerate(components):
            if n:
                _weighted(arrays.Cast(component, dtype), leaf_measure, sums)
                _sum_up(octree, sums)
            if split is not None:
                sums = split(sums)                      # every rank, nodes or none
            if not n:
                continue
            if width:
                _component_means(component, sums, measure, octree.marks, _REFINED,
                                 float("nan"), c, out)
            else:
                _means(component, sums, measure, octree.marks, _REFINED, float("nan"), out)
    return out


def _averaged_fields(octree, names):
    """The fields ``names``, the floating ones averaged up, and each node's visible
    leaves' measure. Over ranks (collective), a ghost leaf is its owner's to count,
    and a node other ranks hold parts of gets every rank's sums (``_SplitSums``)."""
    over_ranks = octree.world.size > 1
    leaf_measure, measure = _measures(octree, _REFINED | _HIDDEN |
                                      (_DUPLICATE if over_ranks else 0))
    split = _SplitSums(octree) if over_ranks else None
    if split is not None:
        measure = split(measure)
    fields = {}
    for name in names:
        values = octree.fields[name]
        fields[name] = _averaged(octree, values, leaf_measure, measure, split) \
            if _floating(values) else values
    return fields, measure


@tack.kernel
def _own_leaves(marks, refined, foreign, out):
    # 1 at a leaf this rank owns (hidden or not), 0 elsewhere.
    for n in range(out.shape[0]):
        out[n] = 1.0 if (marks[n] & refined) == 0 and (marks[n] & foreign) == 0 else 0.0


@tack.kernel
def _foreign_leaves(marks, refined, foreign, out):
    # 1 at a leaf another rank owns (a placeholder or a ghost), 0 elsewhere.
    for n in range(out.shape[0]):
        out[n] = 1.0 if (marks[n] & refined) == 0 and (marks[n] & foreign) != 0 else 0.0


class _SplitSums:
    """The sums of the nodes of a split tree, every rank's added (plan D10).

    A node is split when another rank holds part of its subtree (a placeholder or
    a ghost below it). Each rank sums the subtrees it holds whole, in child order
    (``_sum_up``); for each split node it records its whole children's sums, by
    ``(tree, level, key)``, and every rank gets every record. A split node's sum is
    then its children's in child order, a child's being its record or, split too,
    its own children's: the additions one rank makes, so the same bits. Made once
    an averaging (gathers the records' keys); called on each array of sums
    (gathers their values); both collective."""

    def __init__(self, octree):
        from tack.dataset.octree import _compute_type

        self.octree = octree
        self.d = octree.dimension
        n = octree.num_nodes
        dtype = _compute_type(octree.device, octree.roots.dtype)
        with octree.device:
            foreign = tack.empty((n,), dtype)
            own = tack.empty((n,), dtype)
            if n:
                _foreign_leaves(octree.marks, _REFINED, _REMOTE | _DUPLICATE, foreign)
                _sum_up(octree, foreign)
                _own_leaves(octree.marks, _REFINED, _REMOTE | _DUPLICATE, own)
                _sum_up(octree, own)
        split = _host(foreign) > 0 if n else np.zeros(0, bool)
        # A split node with none of this rank's leaves below (an ancestor made for
        # ghosts alone) is not its to sum: the ranks whose leaves fill it hold it.
        held = _host(own) > 0 if n else np.zeros(0, bool)
        refined = ~octree.is_leaf
        # Records: the whole (not split) children of split nodes that are this rank's.
        marks = octree.marks.numpy()
        mine = (marks & (_REMOTE | _DUPLICATE)) == 0
        parent = _host(octree.parents()) if n else np.zeros(0, np.int64)
        has_parent = parent >= 0
        record = np.zeros(n, bool)
        record[has_parent] = split[parent[has_parent]] & ~split[has_parent] & mine[has_parent]
        self.record = np.flatnonzero(record)
        local = np.flatnonzero(split & refined & held)
        self.local = local[np.argsort(-octree._level[local], kind="stable")]  # finest first
        keys = self._keys(self.record)
        self.keys = [k for part in octree.world._allgather(keys) for k in part]

    def _keys(self, nodes):
        o = self.octree
        return [(int(t), int(lv), int(k)) for t, lv, k in
                zip(o._tree[nodes], o._level[nodes], o._key[nodes])]

    def __call__(self, sums, op="sum"):
        """``sums`` with every split node this rank holds made whole: its children's
        in child order, added, or with ``op`` ``"min"``/``"max"`` their least or
        greatest, NaN (nothing) left out, as ``deposit``'s ``_child_reduce``."""
        o = self.octree
        host = np.array(_host(sums)) if o.num_nodes else np.zeros(0)
        dtype = host.dtype.type if host.size else np.float64
        gathered = o.world._allgather(host[self.record])
        values = dict(zip(self.keys, (v for part in gathered for v in part)))
        found = {}

        def total(key):
            if key in values:
                return values[key]
            if key in found:
                return found[key]
            t, lv, k = key
            children = [total((t, lv + 1, (k << self.d) | j)) for j in range(1 << self.d)]
            if op == "sum":
                acc = dtype(0)
                for v in children:
                    acc = acc + v
            else:
                acc = children[0]
                for v in children:
                    if v == v:                          # not NaN
                        if acc != acc:
                            acc = v
                        else:
                            acc = min(acc, v) if op == "min" else max(acc, v)
            found[key] = acc
            return acc

        for n, key in zip(self.local, self._keys(self.local)):
            host[n] = total(key)
        if not o.num_nodes:
            return sums
        with o.device:
            return tack.array(host.astype(_host(sums).dtype), arrays.dtype_of(sums))


def average_up(octree, fields=None):
    """Gives each refined node the mean of its visible leaves, weighted by measure.

    Every floating-point field, scalar or vector, gets on each refined node the
    mean of the visible leaves below it, each weighted by its volume (area in
    2D), as ``vtkHyperTreeGridEvaluateCoarse``'s average does; a refined node with
    no visible leaf gets NaN. Leaves keep their own values. Other fields (integer
    ones) come along as they are. Each refined node sums its children's sums in
    child order, finest level first, so the result is the same bits however the
    launches run. Over ranks (collective), a node whose subtree several ranks hold
    gets every rank's leaves, added in child order as one rank adds them: the same
    bits, however the ranks are cut; a ghost leaf is counted by its owner.

    Parameters
    ----------
    octree : OctreeDataSet
        The octree.
    fields : str or sequence of str, optional
        The fields to carry, each averaged if floating-point; all by default.

    Returns
    -------
    OctreeDataSet
        The octree with the averaged fields, sharing its nodes and what is derived
        from them.

    Raises
    ------
    TypeError
        If ``octree`` is not an ``OctreeDataSet``.
    KeyError
        If a field is not the octree's.
    """
    _octree(octree, "average_up")
    names = _names(octree, fields)
    averaged, _ = _averaged_fields(octree, names)
    return _with(octree, names, averaged)


def limit_depth(octree, depth, fields=None):
    """Keeps the nodes down to a level, the nodes refined below it made leaves.

    A node at level ``depth`` that was refined becomes a leaf with its visible
    leaves' mean by measure (``average_up``), and hidden if none of them was
    visible; the deeper nodes are dropped. Without hidden leaves, the integrals
    (the measure-weighted sums over the leaves) are the octree's; a new leaf over
    some hidden ones takes the visible ones' mean over its whole measure.
    ``vtkHyperTreeGridDepthLimiter`` after ``vtkHyperTreeGridEvaluateCoarse`` gives
    the same. Integer fields keep each node's own value. Over ranks
    (collective), the averages are the whole forest's, and a new leaf whose
    leaves several ranks hold is the rank's whose first leaf it holds, a ghost
    on the others with leaves under it.

    Parameters
    ----------
    octree : OctreeDataSet
        The octree.
    depth : int
        The deepest level kept, 0 for the roots.
    fields : str or sequence of str, optional
        The fields to carry; all by default.

    Returns
    -------
    OctreeDataSet
        A new octree on the same roots.

    Raises
    ------
    TypeError
        If ``octree`` is not an ``OctreeDataSet``.
    ValueError
        If ``depth`` is negative.
    KeyError
        If a field is not the octree's.
    """
    _octree(octree, "limit_depth")
    depth = int(depth)
    if depth < 0:
        raise ValueError(f"limit_depth's depth is a level, 0 or more, not {depth}")
    names = _names(octree, fields)
    averaged, measure = _averaged_fields(octree, names)
    # This rank's leaves' measure (a local forest's): a new leaf with none of it is
    # another rank's placeholder; with some, its own if its first leaf (in pre-order)
    # is, else a ghost of the rank whose it is.
    _, here = _measures(octree, _REFINED | _REMOTE | _DUPLICATE)
    with octree.device:
        flags = tack.empty((octree.num_nodes,), tack.i32)
        if octree.num_nodes:
            _at_most(octree.level, depth, flags)
        kept = _flagged(flags)
        hidden = tack.empty((len(kept),), tack.u8)
        remote = tack.empty((len(kept),), tack.u8)
        duplicate = tack.empty((len(kept),), tack.u8)
        if len(kept):
            _limited_hidden(kept, octree.level, octree.marks, measure, here, _REFINED, _HIDDEN,
                            _REMOTE, _DUPLICATE, depth, hidden, remote, duplicate)
    return _kept_octree(octree, kept, hidden, averaged, remote, duplicate)


@tack.kernel
def _at_most(level, depth, flags):
    for n in range(flags.shape[0]):
        flags[n] = 1 if level[n] <= depth else 0


@tack.kernel
def _limited_hidden(kept, level, marks, measure, here, refined, hidden, remote, ghost, depth,
                    out, out_remote, out_ghost):
    # A node kept as it was keeps its marks. A node refined below ``depth`` becomes a
    # leaf hidden exactly when nothing under it was visible, whatever its own mark;
    # over ranks, another rank's placeholder when none of its leaves is this rank's,
    # and with some, this rank's when its first leaf in pre-order is (down the first
    # children, each the next node), else a ghost: one rank owns it, by place.
    for k in range(kept.shape[0]):
        n = kept[k]
        h = (marks[n] & hidden) != 0
        r = (marks[n] & remote) != 0
        g = (marks[n] & ghost) != 0
        if level[n] == depth and (marks[n] & refined) != 0:
            h = measure[n] == 0.0
            r = here[n] == 0.0
            first = n + 1
            while (marks[first] & refined) != 0:
                first = first + 1
            g = (not r) and (marks[first] & (remote | ghost)) != 0
        out[k] = 1 if h else 0
        out_remote[k] = 1 if r else 0
        out_ghost[k] = 1 if g else 0


def _host(values):
    return np.asarray(arrays.to_host(values))


# -- threshold ---------------------------------------------------------------------


@tack.kernel
def _hide_outside(values, marks, refined, hidden, lower, upper, out):
    # A leaf whose value is not in [lower, upper] (NaN included) is hidden; refined
    # nodes keep their marks.
    for n in range(out.shape[0]):
        mark = marks[n]
        if (mark & refined) == 0:
            v = values[n]
            inside = v >= lower and v <= upper
            if inside == 0:
                mark = mark | hidden
        out[n] = mark


def _threshold(octree, field, lower, upper, fields):
    """``td.threshold`` of an octree: the leaves whose ``field`` is not in
    ``[lower, upper]`` hidden, the trees kept."""
    from tack.dataset import units
    from tack.dataset.algorithms._common import _has_quantity, _inward

    if not isinstance(field, str):
        raise TypeError("an octree's threshold takes its field by name")
    values = octree._field_values(field)
    if arrays.width_of(values):
        raise TypeError("threshold needs a scalar field")
    unit = octree.units.get(field)
    lower, upper = (units.magnitude(v, unit, "threshold's bounds") if _has_quantity(v)
                    else v for v in (lower, upper))
    lower, upper = _inward(float(lower), float(upper), SimpleNamespace(values=values))
    with octree.device:
        marks = tack.empty((octree.num_nodes,), tack.u8)
        if octree.num_nodes:
            _hide_outside(values, octree.marks, _REFINED, _HIDDEN, lower, upper, marks)
    return _with(octree, _names(octree, fields), marks=marks)


# -- axis_slice ----------------------------------------------------------------------


@tack.func
def _interleave(i, j, bits):
    # Two coordinates' bits interleaved, i lowest: a 2D Morton key.
    code = tack.u64(0)
    for b in range(bits):
        code = code | (((i >> tack.u64(b)) & tack.u64(1)) << tack.u64(2 * b))
        code = code | (((j >> tack.u64(b)) & tack.u64(1)) << tack.u64(2 * b + 1))
    return code


@tack.kernel
def _plane_children(parents, number, table, marks, refined, axis, bit, out):
    # Each parent on the plane: its four children on it (the octants with ``bit``
    # along ``axis``), -1 in a leaf's slots.
    for k in range(parents.shape[0]):
        n = parents[k]
        for q in range(4):
            c = tack.i64(-1)
            if (marks[n] & refined) != 0:
                low = q & ((1 << axis) - 1)
                j = low | (bit << axis) | ((q >> axis) << (axis + 1))
                c = tack.i64(table[(number[n] - 1) * 8 + j])
            out[k * 4 + q] = c


@tack.kernel
def _present(slots, flags):
    for s in range(flags.shape[0]):
        flags[s] = 1 if slots[s] >= 0 else 0


@tack.kernel
def _packed(slots, numbers, out):
    for s in range(slots.shape[0]):
        if slots[s] >= 0:
            out[numbers[s] - 1] = slots[s]


@tack.kernel
def _dropped(held, tree, level, key, nx, ny, axis, out_tree, out_level, out_key):
    # Each held node dropped onto the plane of the other two axes: its root's column,
    # its level, and its 2D key (the other two axes' bits, in order).
    for k in range(held.shape[0]):
        n = held[k]
        lv = level[n]
        i, j, m = _unkey(key[n], lv, 3)
        t = tree[n]
        ti = t % nx
        tj = (t // nx) % ny
        tk = t // (nx * ny)
        if axis == 0:
            out_tree[k] = tj + ny * tk
            out_key[k] = _interleave(j, m, lv)
        elif axis == 1:
            out_tree[k] = ti + nx * tk
            out_key[k] = _interleave(i, m, lv)
        else:
            out_tree[k] = ti + nx * tj
            out_key[k] = _interleave(i, j, lv)
        out_level[k] = tack.i64(lv)


def axis_slice(octree, axis, position, fields=None):
    """Gives the plane at a coordinate along an axis of a 3D octree, as a 2D octree.

    The nodes that hold the plane, with their values and marks: a node whose box
    has the plane on its lower face is taken, as ``probe`` takes it. The 2D
    octree's x and y are the other two axes in order, and its roots lie at
    ``position``, so a slice along z is in place. Nothing is interpolated.

    Parameters
    ----------
    octree : OctreeDataSet
        A 3D octree.
    axis : int
        0, 1 or 2.
    position : float or quantity
        The plane's coordinate along ``axis``, in world coordinates.
    fields : str or sequence of str, optional
        The fields to carry; all by default.

    Returns
    -------
    OctreeDataSet
        A 2D octree on a rectilinear grid of the roots' other two axes.

    Raises
    ------
    TypeError
        If ``octree`` is not an ``OctreeDataSet``.
    ValueError
        If the octree is not 3D, ``axis`` is not 0, 1 or 2, or the plane misses
        the roots.
    KeyError
        If a field is not the octree's.
    """
    from tack.algorithms import gather, inclusive_scan
    from tack.dataset.algorithms._common import _length
    from tack.dataset.dataset import rectilinear_grid
    from tack.dataset.octree import OctreeDataSet, _root_axes

    _octree(octree, "axis_slice")
    if octree.dimension != 3:
        raise ValueError("axis_slice takes a 3D octree")
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"axis_slice's axis is 0, 1 or 2, not {axis}")
    names = _names(octree, fields)
    position = float(_length(octree, position, "axis_slice's position"))
    u, v = [a for a in range(3) if a != axis]
    axes = _root_axes(octree.roots)
    origin = np.asarray(octree.origin, np.float64)
    x = position - origin[axis]
    lines = axes[axis]
    if not lines[0] <= x <= lines[-1]:
        raise ValueError(f"the plane at {position} misses the roots along axis {axis}")
    root = int(np.clip(np.searchsorted(lines, x, side="right") - 1, 0, len(lines) - 2))
    finest = octree.finest
    g = int(np.clip(np.floor((x - lines[root]) / (lines[root + 1] - lines[root]) * (1 << finest)),
                    0, (1 << finest) - 1))
    nx, ny, _ = [m - 1 for m in octree.roots.topology.point_dims]
    # The roots in the plane's slab, then down a level at a time: each refined node
    # on the plane has four children on it. The work is the plane's nodes, not the
    # octree's.
    level0 = ot.roots(octree)
    t = octree._tree[level0]
    column = (t % nx, (t // nx) % ny, t // (nx * ny))[axis]
    found = [level0[column == root]]
    number, table = ot.children(octree)
    with octree.device:
        parents = tack.array(found[0], tack.i64)
        for lv in range(1, finest + 1):
            if not len(parents):
                break
            slots = tack.empty((4 * len(parents),), tack.i64)
            _plane_children(parents, number, table, octree.marks, _REFINED, axis,
                            (g >> (finest - lv)) & 1, slots)
            flags = tack.empty((len(slots),), tack.i32)
            numbers = tack.empty((len(slots),), tack.i64)
            _present(slots, flags)
            count = int(inclusive_scan(flags, numbers, len(slots)))
            parents = tack.empty((count,), tack.i64)
            if count:
                _packed(slots, numbers, parents)
                found.append(_host(parents))
        held_host = np.concatenate(found)
        count = len(held_host)
        held = tack.array(held_host, tack.i64)
        tree, level, key = (tack.empty((count,), t) for t in (tack.i64, tack.i64, tack.u64))
        if count:
            _dropped(held, octree.tree, octree.level, octree.key, nx, ny, axis, tree, level,
                     key)
        values = {name: _host(gather(octree.fields[name], held)) for name in names}
        marks = _host(gather(octree.marks, held))
    roots = rectilinear_grid(axes[u] + origin[u], axes[v] + origin[v], (position,),
                             dtype=octree.roots.dtype, unit=octree.unit)
    remote = (marks & _REMOTE) != 0
    duplicate = (marks & _DUPLICATE) != 0
    return OctreeDataSet(roots, _host(tree), _host(level), _host(key), fields=values,
                         mask=(marks & _HIDDEN) != 0, world=octree.world,
                         units={k: w for k, w in octree.units.items() if k in values},
                         _remote=remote if remote.any() else None,
                         _duplicate=duplicate if duplicate.any() else None)


# -- extract_box -----------------------------------------------------------------------


@tack.kernel
def _meets_box(lo, size, dimension, x0, y0, z0, x1, y1, z1, out):
    # Whether each node's box meets the open box (touching does not count).
    for n in range(out.shape[0]):
        a = lo[n]
        b = lo[n] + size[n]
        inside = a[0] < x1 and b[0] > x0 and a[1] < y1 and b[1] > y0
        if dimension == 3:
            inside = inside and a[2] < z1 and b[2] > z0
        out[n] = 1 if inside else 0


@tack.kernel
def _keep_children(nodes, number, table, dimension, meets, keep):
    # A refined node that meets the box keeps all its children, so the kept refined
    # nodes are whole; those outside become hidden leaves.
    for k in range(nodes.shape[0]):
        n = nodes[k]
        if meets[n] == 1:
            r = (number[n] - 1) * (1 << dimension)
            for j in range(1 << dimension):
                keep[table[r + j]] = 1


def extract_box(octree, lower, upper, fields=None):
    """Keeps the subtrees that meet a box.

    Every node whose box meets the open box from ``lower`` to ``upper`` is kept,
    with its values. A refined node that meets it keeps all its children, so those
    outside become hidden leaves; nodes that only touch the box are left out. The
    visible leaves are the octree's visible leaves that meet the box.

    Parameters
    ----------
    octree : OctreeDataSet
        The octree.
    lower, upper : sequence of float or quantity
        The box's corners, in world coordinates (two numbers each in 2D, three in
        3D).
    fields : str or sequence of str, optional
        The fields to carry; all by default.

    Returns
    -------
    OctreeDataSet
        A new octree on the same roots.

    Raises
    ------
    TypeError
        If ``octree`` is not an ``OctreeDataSet``.
    KeyError
        If a field is not the octree's.
    """
    from tack.dataset.algorithms._common import _length

    _octree(octree, "extract_box")
    names = _names(octree, fields)
    d = octree.dimension
    origin = np.asarray(octree.origin, np.float64)
    lower = np.asarray(_length(octree, lower, "extract_box's lower corner"), np.float64)
    upper = np.asarray(_length(octree, upper, "extract_box's upper corner"), np.float64)
    lower = np.append(lower[:d] - origin[:d], -np.inf) if d == 2 else lower[:3] - origin
    upper = np.append(upper[:d] - origin[:d], np.inf) if d == 2 else upper[:3] - origin
    number, table = ot.children(octree)
    n = octree.num_nodes
    with octree.device:
        meets = tack.empty((n,), tack.i32)
        keep = tack.empty((n,), tack.i32)
        if n:
            lo, size = octree.geometry()
            _meets_box(lo, size, d, *map(float, lower), *map(float, upper), meets)
            tack.copyto(keep, meets)
            for nodes in ot.refined_by_level(octree):
                _keep_children(nodes, number, table, d, meets, keep)
        kept = _flagged(keep)
        hidden = tack.empty((len(kept),), tack.u8)
        if len(kept):
            _box_hidden(kept, octree.marks, meets, _HIDDEN, hidden)
    return _kept_octree(octree, kept, hidden, {name: octree.fields[name] for name in names})


@tack.kernel
def _box_hidden(kept, marks, meets, hidden, out):
    # Hidden in the octree, or a sibling outside the box.
    for k in range(kept.shape[0]):
        n = kept[k]
        out[k] = 1 if (marks[n] & hidden) != 0 or meets[n] == 0 else 0


# -- project_along ---------------------------------------------------------------------


@tack.kernel
def _contributions(order, marks, refined_or_hidden, values, weights, size, axis, sums, wsums):
    # Sorted entry s: its node's value times weight times length along the axis, and
    # weight times length, for a visible leaf; 0 otherwise.
    for s in range(order.shape[0]):
        n = order[s]
        sums[s] = 0.0
        wsums[s] = 0.0
        if (marks[n] & refined_or_hidden) == 0:
            length = size[n][axis]
            sums[s] = values[n] * weights[n] * length
            wsums[s] = weights[n] * length


@tack.kernel
def _preorder_keys(tree, level, key, finest, out):
    # Each 2D node's place in pre-order, one u64: its column, then its key carried to
    # the finest level (2 bits a level), then its level (5 bits), so a node comes
    # before its descendants and equal nodes are adjacent.
    for k in range(out.shape[0]):
        carried = key[k] << tack.u64(2 * (finest - level[k]))
        out[k] = (tack.u64(tree[k]) << tack.u64(2 * finest + 5)) | (carried << tack.u64(5)) | \
            tack.u64(level[k])


@tack.kernel
def _runs(flags, numbers, st, sl, sk, count, out_tree, out_level, out_key, offsets):
    # Each run's first entry: its 2D node, and where it starts.
    for s in range(flags.shape[0]):
        if flags[s] == 1:
            k = numbers[s] - 1
            out_tree[k] = st[s]
            out_level[k] = sl[s]
            out_key[k] = sk[s]
            offsets[k] = s
        if s == 0:
            offsets[count] = flags.shape[0]


@tack.kernel
def _down_to_children(nodes, number, table, dimension, total, wtotal):
    # A refined node's column so far added to its children's.
    for k in range(nodes.shape[0]):
        n = nodes[k]
        r = (number[n] - 1) * (1 << dimension)
        for j in range(1 << dimension):
            c = table[r + j]
            total[c] = total[c] + total[n]
            wtotal[c] = wtotal[c] + wtotal[n]


@tack.kernel
def _column_values(total, wtotal, marks, refined, weighted, nan, out):
    for n in range(out.shape[0]):
        out[n] = nan
        if (marks[n] & refined) == 0:
            if weighted == 0:
                out[n] = total[n]
            elif wtotal[n] > 0:
                out[n] = total[n] / wtotal[n]


def project_along(octree, field, axis, weight=None):
    """Integrates a cell field along an axis of a 3D octree, as a 2D octree.

    Each 3D node dropped onto the plane of the other two axes is a node of a
    quadtree (its key less that axis's bits), so the projection is exact and as
    adaptive as the columns: on each 2D leaf, the integral of ``field`` over its
    column, each visible 3D leaf adding its value times its length along the
    axis; a column density, as yt projects RAMSES data. With ``weight``, the
    column's mean of ``field`` weighted by it along the line of sight,
    ``sum(value * weight * length) / sum(weight * length)``. Refined 2D nodes get
    their leaves' mean (``average_up``). Hidden leaves add nothing.

    Parameters
    ----------
    octree : OctreeDataSet
        A 3D octree.
    field : str
        The scalar field to integrate.
    axis : int
        0, 1 or 2: the line of sight.
    weight : str, optional
        A scalar field to weight the mean by.

    Returns
    -------
    OctreeDataSet
        A 2D octree over the other two axes in order, its roots' plane at the
        roots' lower side along ``axis``, with the field ``field``: the
        integral's unit is the field's times length, the weighted mean's the
        field's. Over ranks (collective), the whole projection on every rank,
        each column's partial sums added in rank order: it agrees with one
        rank's to rounding.

    Raises
    ------
    TypeError
        If ``octree`` is not an ``OctreeDataSet``, or a field is not scalar.
    ValueError
        If the octree is not 3D, or ``axis`` is not 0, 1 or 2.
    KeyError
        If a field is not the octree's.
    """
    from tack.algorithms import argsort, gather, inclusive_scan, segment_reduce
    from tack.dataset import units as _units
    from tack.dataset.dataset import rectilinear_grid
    from tack.dataset.octree import OctreeDataSet, _compute_type, _root_axes, _run_starts

    _octree(octree, "project_along")
    if octree.dimension != 3:
        raise ValueError("project_along takes a 3D octree")
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"project_along's axis is 0, 1 or 2, not {axis}")
    u, v = [a for a in range(3) if a != axis]
    n = octree.num_nodes
    nx, ny, _ = [m - 1 for m in octree.roots.topology.point_dims]
    dtype = _compute_type(octree.device, tack.f32)
    with octree.device:
        values = octree._field(field).astype(dtype)
        weights = tack.ones((n,), dtype) if weight is None else \
            octree._field(weight).astype(dtype)
        every = tack.arange(n, dtype=tack.i64)
        tree2, level2, key2 = (tack.empty((n,), t) for t in (tack.i64, tack.i64, tack.u64))
        if n:
            _dropped(every, octree.tree, octree.level, octree.key, nx, ny, axis, tree2, level2,
                     key2)
        # Grouped by 2D node. In one process, when a node's column, carried key and
        # level fit in 64 bits: one sort, into the 2D octree's pre-order (so it is
        # made without sorting again). Else stable sorts by key, level, then column.
        finest = octree.finest
        columns = [nx, ny, octree.roots.topology.point_dims[2] - 1]
        columns = columns[u] * columns[v]
        packed = octree.world.size == 1 and \
            max(1, (columns - 1).bit_length()) + 2 * finest + 5 <= 64
        if packed:
            keys = tack.empty((n,), tack.u64)
            if n:
                _preorder_keys(tree2, level2, key2, finest, keys)
            order = argsort(keys, index_dtype=tack.i64)
        else:
            order = argsort(key2, index_dtype=tack.i64)
            order = gather(order, argsort(gather(level2, order), index_dtype=tack.i64))
            order = gather(order, argsort(gather(tree2, order), index_dtype=tack.i64))
        st, sl, sk = (gather(c, order) for c in (tree2, level2, key2))
        flags = tack.empty((n,), tack.i32)
        numbers = tack.empty((n,), tack.i64)
        count = 0
        if n:
            _run_starts(st, sl, sk, flags)
            count = int(inclusive_scan(flags, numbers, n))
        utree, ulevel, ukey = (tack.empty((count,), t) for t in (tack.i64, tack.i64, tack.u64))
        offsets = tack.empty((count + 1,), tack.i64)
        sums, wsums = tack.empty((n,), dtype), tack.empty((n,), dtype)
        if n:
            _runs(flags, numbers, st, sl, sk, count, utree, ulevel, ukey, offsets)
            _, size = octree.geometry()
            _contributions(order, octree.marks, _REFINED | _HIDDEN | _DUPLICATE, values, weights,
                           size, axis, sums, wsums)
            total = segment_reduce(sums, offsets)
            wtotal = segment_reduce(wsums, offsets)
        else:
            total, wtotal = tack.empty((0,), dtype), tack.empty((0,), dtype)
    axes = _root_axes(octree.roots)
    origin = np.asarray(octree.origin, np.float64)
    roots = rectilinear_grid(axes[u] + origin[u], axes[v] + origin[v],
                             (float(axes[axis][0] + origin[axis]),),
                             dtype=octree.roots.dtype, unit=octree.unit)
    columns = (_host(utree), _host(ulevel), _host(ukey), _host(total), _host(wtotal))
    if octree.world.size > 1:
        # Every rank's columns, each node's partial sums added in rank order: the
        # whole 2D octree on every rank, agreeing with one rank's to rounding.
        columns = _joined_columns(octree.world._allgather(columns))
    # Sorted into pre-order (``packed``): the 2D nodes keep every refined node's
    # children (a 3D node's eight drop onto four), so they need no sorting again.
    out = OctreeDataSet(roots, *columns[:3], fields={"sum": columns[3], "weight": columns[4]},
                        _ordered=packed)
    # Each 2D node's column down to it: its own plus its ancestors', a level at a
    # time from the roots, through the children table.
    number, table = ot.children(out)
    with out.device:
        total, wtotal = out.fields["sum"], out.fields["weight"]
        for nodes in reversed(ot.refined_by_level(out)):
            _down_to_children(nodes, number, table, 2, total, wtotal)
        column = tack.empty((out.num_nodes,), dtype)
        if out.num_nodes:
            _column_values(total, wtotal, out.marks, _REFINED, 0 if weight is None else 1,
                           float("nan"), column)
    unit = octree.units.get(field)
    if weight is None and unit is not None:
        unit = _units.derived(unit, octree.unit) if octree.unit else unit
    out.fields = {field: column}
    out.units = {field: unit} if unit is not None else {}
    return average_up(out, field)


def _joined_columns(parts):
    """``project_along``'s 2D nodes and partial sums from every rank (``parts``, in
    rank order), each node once, its sums added in rank order."""
    tree = np.concatenate([p[0] for p in parts])
    level = np.concatenate([p[1] for p in parts])
    key = np.concatenate([p[2] for p in parts])
    total = np.concatenate([p[3] for p in parts])
    weight = np.concatenate([p[4] for p in parts])
    order = np.lexsort((key, level, tree))           # stable: rank order kept in a group
    rows = np.stack([tree[order], level[order], key[order].astype(np.int64)], axis=1)
    starts = np.flatnonzero(np.r_[True, (rows[1:] != rows[:-1]).any(axis=1)])
    t, s = total[order], weight[order]
    summed_t = np.array([_in_order(t[a:b]) for a, b in zip(starts, np.r_[starts[1:], len(t)])],
                        t.dtype)
    summed_w = np.array([_in_order(s[a:b]) for a, b in zip(starts, np.r_[starts[1:], len(s)])],
                        s.dtype)
    return (tree[order][starts], level[order][starts], key[order][starts], summed_t, summed_w)


def _in_order(values):
    acc = values[0]
    for v in values[1:]:
        acc = acc + v
    return acc


# -- histogram ---------------------------------------------------------------------------


class Histogram(NamedTuple):
    """An octree's leaves binned (``histogram``): host arrays, one entry a bin.

    Attributes
    ----------
    count : numpy.ndarray
        The visible leaves in each bin.
    weight : numpy.ndarray
        Their weights' sum: measure times the weight field.
    means : dict
        Each field's weighted mean in each bin, by name; NaN in an empty bin.
    """

    count: np.ndarray
    weight: np.ndarray
    means: dict


@tack.func
def _bin(edges, v):
    # The bin of v among the edges, -1 outside; the last edge's value is in the
    # last bin, as NumPy's histogram has it.
    n = edges.shape[0]
    b = -1
    if v >= edges[0] and v <= edges[n - 1]:
        lo = 0
        hi = n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if v < edges[mid]:
                hi = mid
            else:
                lo = mid
        b = lo
    return b


@tack.kernel
def _bins(first, second, edges1, edges2, two, size, dimension, weight, marks, refined_or_hidden,
          keys, weights):
    # Each visible leaf's bin (-1 elsewhere, or outside the edges), and its weight:
    # its measure times the weight field.
    for n in range(keys.shape[0]):
        keys[n] = tack.i64(-1)
        weights[n] = 0.0 * weight[n]
        if (marks[n] & refined_or_hidden) == 0:
            b = _bin(edges1, first[n])
            if two == 1 and b >= 0:
                c = _bin(edges2, second[n])
                b = b * (edges2.shape[0] - 1) + c if c >= 0 else -1
            if b >= 0:
                measure = size[n][0] * size[n][1]
                if dimension == 3:
                    measure = measure * size[n][2]
                keys[n] = tack.i64(b)
                weights[n] = measure * weight[n]


@tack.kernel
def _weighted_in_order(order, values, weights, out):
    for s in range(out.shape[0]):
        n = order[s]
        out[s] = values[n] * weights[n]


def histogram(octree, by, edges, weight=None, means=()):
    """Bins an octree's visible leaves by one field or two: profiles and phase plots.

    Each visible leaf is weighted by its measure (volume, or area in 2D) times
    ``weight``, as yt's profiles weight cells by mass. A profile is one field's
    means over bins of radius, say; a phase plot is two fields' bins of a
    weight. The leaves are sorted by bin and each bin's sums taken in that order
    (``reduce_by_key``), so the bits do not depend on the launch. Over ranks
    (collective), every rank gets the whole's bins, the ranks' added in rank
    order: counts exactly, sums to rounding.

    Parameters
    ----------
    octree : OctreeDataSet
        The octree.
    by : str or pair of str
        The field to bin by, or two for a two-dimensional histogram.
    edges : sequence of float, or a pair of them
        The bins' edges, ascending (with two fields, one sequence each); a value
        on the last edge is in the last bin, as in NumPy's ``histogram``.
    weight : str, optional
        A scalar field each leaf's measure is multiplied by; by default 1.
    means : sequence of str, optional
        Fields whose weighted mean to take in each bin.

    Returns
    -------
    Histogram
        ``count``, ``weight`` and ``means``, each of shape ``(bins,)`` or, for two
        fields, ``(bins of the first, bins of the second)``.

    Raises
    ------
    TypeError
        If ``octree`` is not an ``OctreeDataSet``, or a field is not scalar.
    ValueError
        If ``by`` is not one name or two, or edges are not ascending, two or
        more.
    KeyError
        If a field is not the octree's.
    """
    from tack.algorithms import argsort, gather, reduce_by_key, unique
    from tack.dataset.octree import _compute_type

    _octree(octree, "histogram")
    two = isinstance(by, (tuple, list))
    names = list(by) if two else [by]
    if two and len(names) != 2:
        raise ValueError("histogram's by is one field's name or two")
    edge_arrays = [np.asarray(e, np.float64) for e in (edges if two else (edges,))]
    for e in edge_arrays:
        if e.ndim != 1 or len(e) < 2 or (np.diff(e) <= 0).any():
            raise ValueError("histogram's edges are ascending, two or more")
    shape = tuple(len(e) - 1 for e in edge_arrays)
    bins = int(np.prod(shape))
    means = [means] if isinstance(means, str) else list(means)
    n = octree.num_nodes
    dtype = _compute_type(octree.device, tack.f32)
    count = np.zeros(bins, np.int64)
    total = np.zeros(bins, np.float64)
    sums = {name: np.zeros(bins, np.float64) for name in means}
    with octree.device:
        first = octree._field(names[0]).astype(dtype)
        second = octree._field(names[1]).astype(dtype) if two else first
        mean_values = {name: octree._field(name).astype(dtype) for name in means}
        e1 = tack.array(edge_arrays[0].astype(dtype.numpy_dtype), dtype)
        e2 = tack.array(edge_arrays[1].astype(dtype.numpy_dtype), dtype) if two else e1
        w = tack.ones((n,), dtype) if weight is None else octree._field(weight).astype(dtype)
        if n:
            _, size = octree.geometry()
            keys = tack.empty((n,), tack.i64)
            weights = tack.empty((n,), dtype)
            _bins(first, second, e1, e2, int(two), size, octree.dimension, w, octree.marks,
                  _REFINED | _HIDDEN | _DUPLICATE, keys, weights)
            order = argsort(keys, index_dtype=tack.i64)
            sorted_keys = gather(keys, order)
            distinct, counts = unique(sorted_keys)
            distinct, counts = _host(distinct), _host(counts)
            inside = distinct >= 0
            count[distinct[inside]] = counts[inside]
            total[distinct[inside]] = _host(
                reduce_by_key(sorted_keys, gather(weights, order))[1])[inside]
            for name, values in mean_values.items():
                product = tack.empty((n,), dtype)
                _weighted_in_order(order, values, weights, product)
                sums[name][distinct[inside]] = _host(reduce_by_key(sorted_keys, product)[1])[inside]
    if octree.world.size > 1:
        # Every rank's bins, added in rank order: counts exactly, sums to rounding.
        parts = octree.world._allgather((count, total, sums))
        count = sum((p[0] for p in parts[1:]), parts[0][0].copy())
        total = parts[0][1].copy()
        for p in parts[1:]:
            total = total + p[1]
        sums = {name: parts[0][2][name].copy() for name in means}
        for p in parts[1:]:
            for name in means:
                sums[name] = sums[name] + p[2][name]
    out = {name: np.divide(sums[name], total, out=np.full(bins, np.nan),
                           where=total != 0).reshape(shape) for name in means}
    return Histogram(count.reshape(shape), total.reshape(shape), out)
