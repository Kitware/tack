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

import numpy as np

import tack
from tack import arrays
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _unkey

__all__ = ["average_up", "axis_slice", "extract_box", "limit_depth"]

_REFINED = int(Ghosts.REFINEDCELL)
_HIDDEN = int(Ghosts.HIDDENCELL)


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


def _kept_octree(octree, kept, hidden, fields):
    """A new octree of ``octree``'s nodes ``kept`` (device indices, in pre-order,
    closed under parents and taking every kept refined node's children), each
    ``hidden`` (a device u8 array, one a kept node) or not, with ``fields`` (device
    arrays, one value a node of ``octree``) gathered to them. Only the kept nodes
    come to the host."""
    from tack.algorithms import gather
    from tack.dataset.octree import OctreeDataSet

    with octree.device:
        tree, level, key = (_host(gather(a, kept)) for a in (octree.tree, octree.level,
                                                              octree.key))
        values = {name: _host(gather(v, kept)) for name, v in fields.items()}
    return OctreeDataSet(octree.roots, tree, level, key, fields=values, mask=_host(hidden),
                         world=octree.world,
                         units={k: u for k, u in octree.units.items() if k in values},
                         _ordered=True)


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


def _measures(octree):
    """Each visible leaf's measure (0 elsewhere), and each node's visible leaves'
    measure summed: device arrays in the type ``geometry`` is made in."""
    from tack.dataset.octree import _compute_type

    dtype = _compute_type(octree.device, octree.roots.dtype)
    n = octree.num_nodes
    with octree.device:
        leaf = tack.empty((n,), dtype)
        total = tack.empty((n,), dtype)
        if n:
            _, size = octree.geometry()
            _leaf_measures(size, octree.dimension, octree.marks, _REFINED | _HIDDEN, leaf)
            tack.copyto(total, leaf)
            _sum_up(octree, total)
    return leaf, total


def _averaged(octree, values, leaf_measure, measure):
    """``values`` (a floating field, scalar or vector) with every refined node its
    visible leaves' mean by measure."""
    dtype = arrays.dtype_of(measure)
    width = arrays.width_of(values)
    n = octree.num_nodes
    with octree.device:
        out = tack.empty_like(values)
        if not n:
            return out
        sums = tack.empty((n,), dtype)
        components = [values] if not width else \
            [arrays.ExtractComponent(values, c) for c in range(width)]
        for c, component in enumerate(components):
            _weighted(arrays.Cast(component, dtype), leaf_measure, sums)
            _sum_up(octree, sums)
            if width:
                _component_means(component, sums, measure, octree.marks, _REFINED,
                                 float("nan"), c, out)
            else:
                _means(component, sums, measure, octree.marks, _REFINED, float("nan"), out)
    return out


def _averaged_fields(octree, names):
    """The fields ``names``, the floating ones averaged up, and each node's visible
    leaves' measure."""
    leaf_measure, measure = _measures(octree)
    fields = {}
    for name in names:
        values = octree.fields[name]
        fields[name] = _averaged(octree, values, leaf_measure, measure) \
            if _floating(values) else values
    return fields, measure


def average_up(octree, fields=None):
    """Gives each refined node the mean of its visible leaves, weighted by measure.

    Every floating-point field, scalar or vector, gets on each refined node the
    mean of the visible leaves below it, each weighted by its volume (area in
    2D), as ``vtkHyperTreeGridEvaluateCoarse``'s average does; a refined node with
    no visible leaf gets NaN. Leaves keep their own values. Other fields (integer
    ones) come along as they are. Each refined node sums its children's sums in
    child order, finest level first, so the result is the same bits however the
    launches run.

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
    the same. Integer fields keep each node's own value.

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
    with octree.device:
        flags = tack.empty((octree.num_nodes,), tack.i32)
        if octree.num_nodes:
            _at_most(octree.level, depth, flags)
        kept = _flagged(flags)
        hidden = tack.empty((len(kept),), tack.u8)
        if len(kept):
            _limited_hidden(kept, octree.level, octree.marks, measure, _REFINED, _HIDDEN, depth,
                            hidden)
    return _kept_octree(octree, kept, hidden, averaged)


@tack.kernel
def _at_most(level, depth, flags):
    for n in range(flags.shape[0]):
        flags[n] = 1 if level[n] <= depth else 0


@tack.kernel
def _limited_hidden(kept, level, marks, measure, refined, hidden, depth, out):
    # A mark hides a leaf: a node refined below ``depth`` becomes a leaf hidden
    # exactly when nothing under it was visible, whatever its own mark.
    for k in range(kept.shape[0]):
        n = kept[k]
        h = (marks[n] & hidden) != 0
        if level[n] == depth and (marks[n] & refined) != 0:
            h = measure[n] == 0.0
        out[k] = 1 if h else 0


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
        hidden = (_host(gather(octree.marks, held)) & _HIDDEN) != 0
    roots = rectilinear_grid(axes[u] + origin[u], axes[v] + origin[v], (position,),
                             dtype=octree.roots.dtype, unit=octree.unit)
    return OctreeDataSet(roots, _host(tree), _host(level), _host(key), fields=values,
                         mask=hidden, world=octree.world,
                         units={k: w for k, w in octree.units.items() if k in values})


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
