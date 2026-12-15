# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``entropy``: the Shannon entropy, in bits, of a scalar field's values in ``bins`` equal bins over their range: ``-sum(p log2 p)`` over the bins' shares, as Viskores' Entropy filter."""

import numpy as np

import tack
from tack.arrays import size_of, width_of
from tack.dataset.algorithms._common import _stored_field
from tack.dataset.algorithms.statistics import _over_pieces
from tack.dataset.ghosts import owned_values
from tack.dataset.partitioned import PartitionedDataSet
from tack.runtime.dispatch import on_inputs_device

__all__ = ['entropy']


@on_inputs_device
def _extrema(data, field):
    """The minimum and maximum of the values of one dataset's scalar field that it
    owns, or ``None`` for no values."""
    field = _stored_field(data, field)
    if width_of(field.values):
        raise TypeError("entropy takes a scalar field")
    values = owned_values(data, field)
    if size_of(values) == 0:
        return None
    return values.min(), values.max()


@on_inputs_device
def _counts(data, field, bins, value_range, weights=None):
    from tack.algorithms import histogram

    field = _stored_field(data, field)
    values = owned_values(data, field)
    if weights is not None:
        from tack.dataset.algorithms.statistics import _weights

        w = owned_values(data, _weights(data, field, weights))
        return _weighted_counts(values, w, bins, value_range)
    counts, _ = histogram(values, bins=bins, range=value_range)
    return np.asarray(counts.numpy() if hasattr(counts, "numpy") else counts, float)


def _host_weighted_counts(values, weights, bins, value_range):
    """``_weighted_counts`` of host arrays (an octree's selected leaves)."""
    values = np.asarray(values, np.float64)
    lo, hi = value_range if value_range is not None else (values.min(), values.max())
    span = hi - lo
    index = np.zeros(len(values), np.int64) if span == 0 else \
        np.clip(((values - lo) / span * bins).astype(np.int64), 0, bins - 1)
    return np.bincount(index, weights=weights, minlength=bins).astype(float)


def _weighted_counts(values, weights, bins, value_range):
    """The weights' sum in each of ``bins`` equal bins over ``value_range`` (the
    values' own when None), values outside counted in the end bins, as the
    unweighted histogram counts them: ``histogram``'s weighted sums, on the
    values' device, the same bits on every backend. Integer weights are summed
    in the device's widest float."""
    from tack import arrays
    from tack.algorithms import histogram

    if weights.dtype not in (tack.f32, tack.f64):
        wide = tack.f64 if weights.device._backend.supports_f64 else tack.f32
        weights = arrays.materialize(weights).astype(wide)
    sums, _ = histogram(values, bins=bins, range=value_range, weights=weights)
    return np.asarray(sums.numpy(), float)


@on_inputs_device
def entropy(data, field, bins=10, weights=None, level=None):
    """Computes the Shannon entropy, in bits, of a field's values in equal bins.

    It is ``-sum(p log2 p)`` over the bins' shares, as Viskores' Entropy
    filter. Ghosts are left out: cells and points ``data.ghosts`` marks a
    duplicate or hidden. Over a ``PartitionedDataSet``, the range is the
    whole's, and each piece's histogram over what it owns, made on its own
    device, is summed, over every rank of ``data.world``. Over an
    ``AMRDataSet``, the same over every box of every level, refined cells and
    points left out; over an ``OctreeDataSet``, its leaves (or one
    ``level``'s nodes).

    Parameters
    ----------
    data : DataSet, PartitionedDataSet, AMRDataSet or OctreeDataSet
        The data.
    field : Field or str or tuple
        A scalar field, or its key; a name every piece or box has.
    bins : int, optional
        The number of bins (default 10).
    weights : str or Field, optional
        ``"volume"`` or a field, as ``statistics`` takes them: each bin's share
        is then the weights' sum in it over theirs.
    level : int, optional
        Of an ``OctreeDataSet``, one level's nodes in place of its leaves.

    Returns
    -------
    float
        The entropy, in bits.

    Raises
    ------
    TypeError
        If the field is not scalar, or ``level`` is given for data that is
        not an ``OctreeDataSet``.
    ValueError
        If there are no values.
    """
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.octree import OctreeDataSet

    if isinstance(data, OctreeDataSet):
        return data._entropy(field, bins, weights, level)
    if level is not None:
        raise TypeError("level= picks an octree's level; this is not an OctreeDataSet")
    if isinstance(data, AMRDataSet):
        return _bits(_amr_counts(data, field, bins, weights))
    if isinstance(data, PartitionedDataSet):
        from tack.dataset.algorithms.statistics import _per_piece

        given = {}
        extrema = [e for e in _over_pieces(
            data, lambda piece: _extrema(piece, given[id(piece)][0]),
            first=lambda: given.update(_per_piece(data, field, weights, "entropy")))
            if e is not None]
        if not extrema:
            raise ValueError("entropy of no values")
        value_range = (float(np.min([e[0] for e in extrema])),
                       float(np.max([e[1] for e in extrema])))

        def counts(piece):
            field, weights = given[id(piece)]
            if _extrema(piece, field) is None:
                return np.zeros(bins)
            return _counts(piece, field, bins, value_range, weights)
        p = sum(_over_pieces(data, counts))
    else:
        if _extrema(data, field) is None:
            raise ValueError("entropy of no values")
        # The histogram's own range, as before: it refuses one that is not finite.
        p = _counts(data, field, bins, None, weights)
    return _bits(p)


def _amr_counts(amr, field, bins, weights):
    """The bins' counts (or weights) of an ``AMRDataSet``: each level's boxes on a
    device as one array (`statistics._level_values`: the owned values, refined
    ones left out), one extrema and one histogram a level and device, rather than
    a box at a time; every rank's gathered in the blocks' order, as
    ``statistics`` gathers its moments. Boxes `_level_values` does not serve go
    box by box."""
    from tack import communication as tc
    from tack.dataset.algorithms.statistics import _level_groups, _level_values, _per_piece

    given = _per_piece(amr._as_pieces(), field, weights, "entropy")
    groups = _level_groups(amr)
    blocks = tc.Blocks([device for device, _ in groups], amr.world)
    taken = {}

    def extrema(g, boxes):
        with boxes[0].device:
            taken[g] = _level_values(boxes, given, amr.dimension)
            if taken[g] is None:
                found = [e for e in (_extrema(b, given[id(b)][0]) for b in boxes)
                         if e is not None]
                return (min(e[0] for e in found), max(e[1] for e in found)) if found else None
            values = taken[g][0]
            if width_of(values):
                raise TypeError("entropy takes a scalar field")
            return (values.min(), values.max()) if size_of(values) else None

    found = [e for e in blocks.all_gather({g: extrema(g, boxes) for g, (_, boxes)
                                           in zip(blocks.local, groups)}) if e is not None]
    if not found:
        raise ValueError("entropy of no values")
    value_range = (float(np.min([e[0] for e in found])), float(np.max([e[1] for e in found])))

    def counts(g, boxes):
        from tack.algorithms import histogram

        with boxes[0].device:
            if taken[g] is None:
                total = np.zeros(bins)
                for b in boxes:
                    f, w = given[id(b)]
                    if _extrema(b, f) is not None:
                        total += _counts(b, f, bins, value_range, w)
                return total
            values, w = taken[g]
            if not size_of(values):
                return np.zeros(bins)
            if w is not None:
                return _weighted_counts(values, w, bins, value_range)
            out, _ = histogram(values, bins=bins, range=value_range)
            return np.asarray(out.numpy() if hasattr(out, "numpy") else out, float)

    return sum(blocks.all_gather({g: counts(g, boxes) for g, (_, boxes)
                                  in zip(blocks.local, groups)}))


def _bits(p):
    """The entropy, in bits, of bins' counts (or weights)."""
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return 0.0 - float((p * np.log2(p)).sum())     # 0.0, not -0.0, for one value
