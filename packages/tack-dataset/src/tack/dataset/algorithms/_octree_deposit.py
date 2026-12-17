# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Points deposited onto an octree's leaves (``td.deposit`` with an
``OctreeDataSet`` for its grid; plan ``octrees.md``, D5), as yt deposits RAMSES's
stars and dark matter onto the gas: each point in the visible leaf holding it, as
``probe`` finds it (nearest grid point).

The points are sorted by leaf and each leaf's count and reduction taken in that
order (``reduce_by_key``), so the bits do not depend on the launch. A refined
node then takes its subtree's: counts and sums add up the children table, a
mean is the subtree's sum over its count, and extrema are the children's.
"""

import numpy as np

import tack
from tack import arrays
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts

_SUM = tack.constant(0, tack.i32)
_MIN = tack.constant(1, tack.i32)
_MAX = tack.constant(2, tack.i32)


@tack.kernel
def _scatter(keys, values, out):
    for k in range(keys.shape[0]):
        if keys[k] >= 0:
            out[keys[k]] = values[k]


@tack.kernel
def _child_reduce(nodes, number, table, dimension, op, values):
    # A refined node's value from its children's, in child order: their sum, or
    # their least or greatest, NaN (nothing) left out.
    for k in range(nodes.shape[0]):
        n = nodes[k]
        r = (number[n] - 1) * (1 << dimension)
        acc = values[n] * 0
        if op != _SUM:
            acc = values[table[r]]
        for j in range(1 << dimension):
            v = values[table[r + j]]
            if op == _SUM:
                acc = acc + v
            elif v == v:                                # not NaN
                if acc != acc:
                    acc = v
                elif op == _MIN:
                    acc = min(acc, v)
                else:
                    acc = max(acc, v)
        values[n] = acc


@tack.kernel
def _finished(acc, counts, size, dimension, mean, per_volume, nan, out):
    # A mean divides by the count; per_volume by the node's measure.
    for n in range(out.shape[0]):
        v = acc[n]
        if mean == 1:
            v = acc[n] / counts[n] if counts[n] > 0 else nan
        if per_volume == 1:
            measure = size[n][0] * size[n][1]
            if dimension == 3:
                measure = measure * size[n][2]
            v = v / measure
        out[n] = v


def _up(octree, values, op):
    number, table = ot.children(octree)
    for nodes in ot.refined_by_level(octree):
        _child_reduce(nodes, number, table, octree.dimension, op, values)


def _routed(octree, x, values):
    """The points ``x`` (and their ``values``) of every rank that this rank's own
    visible leaves hold: each sent to the rank whose leaf holds it, a point no
    rank's visible leaf holds dropped, as one process drops it (collective)."""
    from tack import communication as tc

    blocks = tc.Blocks([octree.device], octree.world)
    g = blocks.local.start
    mine = Ghosts.HIDDENCELL | Ghosts.REMOTECELL | Ghosts.DUPLICATECELL

    def holds(gid, y):
        return (arrays.to_host(octree._found(y, mine)) >= 0).astype(np.int64)

    routing = tc.Routing(blocks, {g: x}, {g: octree._box()}, holds)
    sent = None if values is None else {g: {"value": values}}
    y, moved = routing.send(sent)[g]
    return np.asarray(y, np.float64).reshape(-1, 3), None if values is None else moved["value"]


def octree_deposit(data, octree, field, reduce, per_volume):
    """``data``'s points deposited onto ``octree``'s visible leaves: the octree with
    a field ``deposit``, one value a node."""
    from tack.algorithms import argsort, gather, reduce_by_key, unique
    from tack.dataset import units
    from tack.dataset.algorithms.deposit import _check_piece
    from tack.dataset.algorithms.octrees import _with
    from tack.dataset.carry import _point_values
    from tack.dataset.dataset import is_field_key
    from tack.dataset.octree import _compute_type

    _check_piece(data, field)
    n = data.num_points
    positions = np.asarray(arrays.to_host(arrays.materialize(
        _point_values(data.geometry.values, n))), np.float64).reshape(-1, 3)
    x = positions + (np.asarray(data.origin, np.float64) - np.asarray(octree.origin, np.float64))
    counted = field is None or reduce == "count"
    f = None if field is None else (data.fields[field] if is_field_key(field) else field)
    dtype = _compute_type(octree.device, tack.f32) if counted or per_volume or reduce == "mean" \
        else arrays.dtype_of(f.values)
    nodes = octree.num_nodes
    over_ranks = octree.world.size > 1
    values = None if counted else arrays.materialize(_point_values(f.values, n))
    if values is not None and values.device != octree.device:
        values = values.to_device(octree.device)
    if over_ranks:
        # Each point to the rank whose own visible leaf holds it, with its value.
        x, values = _routed(octree, x, values)
        n = len(x)
    with octree.device:
        found = octree._found(x)                        # -1 outside, or in a hidden leaf
        counts = tack.zeros((nodes,), tack.i64)
        acc = tack.zeros((nodes,), dtype) if reduce in ("count", "sum", "mean") else \
            tack.full((nodes,), float("nan"), dtype)
        if n:
            order = argsort(found, index_dtype=tack.i64)
            keys = gather(found, order)
            distinct, many = unique(keys)
            _scatter(distinct, many.astype(tack.i64), counts)
            if not counted:
                op = "sum" if reduce in ("sum", "mean") else reduce
                _, reduced = reduce_by_key(keys, gather(values, order).astype(dtype), op=op)
                _scatter(distinct, reduced, acc)
        if nodes:
            _up(octree, counts, _SUM)
            if not counted:
                _up(octree, acc, {"sum": _SUM, "mean": _SUM, "min": _MIN, "max": _MAX}[reduce])
    if over_ranks:
        # A node several ranks' leaves fill: every rank's, in child order (collective).
        from tack.dataset.algorithms.octrees import _SplitSums

        split = _SplitSums(octree)
        counts = split(counts)
        if not counted:
            acc = split(acc, "sum" if reduce in ("sum", "mean") else reduce)
    with octree.device:
        if nodes and counted:
            acc = counts.astype(dtype)
        if counted and not per_volume:
            out = counts
        else:
            out = tack.empty((nodes,), dtype)
            if nodes:
                _, size = octree.geometry()
                _finished(acc, counts, size, octree.dimension, int(reduce == "mean" and
                                                                     not counted),
                          int(bool(per_volume)), float("nan"), out)
    unit = "dimensionless" if counted else (f.unit if f is not None else None)
    if per_volume and unit is not None:
        unit = units.derived(unit, (octree.unit, -octree.dimension)) if octree.unit else unit
    out_octree = _with(octree, list(octree.fields))
    out_octree.fields = {**out_octree.fields, "deposit": out}
    if unit is not None:
        out_octree.units = {**out_octree.units, "deposit": unit}
    return out_octree
