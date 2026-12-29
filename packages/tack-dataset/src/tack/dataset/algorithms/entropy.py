# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``entropy``: the Shannon entropy, in bits, of a scalar field's values in ``bins`` equal bins over their range: ``-sum(p log2 p)`` over the bins' shares, as Viskores' Entropy filter.

The values a dataset or an AMR level owns are read where they are, the ghost
marks beside them (``docs/design/plans/amr-filters-memory.md``, D9): their
extrema by chunks (``_chunk_extrema``), their histogram skipping the others
(``_owned_rows``, ``_owned_bins``), with no flag, id or copy an entry. Weighted
bins are summed in blocks of the owned values in order, so there the owned ids
are listed (counted first, sized by their count) and the values and weights
read through them."""

import numpy as np

import tack
from tack.algorithms.stats import _BLOCK, _MIN_BLOCKS, _bin_of, _sum_rows
from tack.arrays import Permutation, dtype_of, materialize, size_of, width_of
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
    entries = _in_place(data, field)
    if entries is not None:
        found = _owned_extrema(*entries)
        return None if found is None else found[1:]
    values = owned_values(data, field)
    if size_of(values) == 0:
        return None
    return values.min(), values.max()


@on_inputs_device
def _counts(data, field, bins, value_range, weights=None):
    from tack.algorithms import histogram

    field = _stored_field(data, field)
    entries = _in_place(data, field) if weights is None else None
    if entries is not None:
        if value_range is None:
            # The histogram's own range, as it finds it.
            _, lo, hi = _owned_extrema(*entries)
            if not (np.isfinite(float(lo)) and np.isfinite(float(hi))):
                raise ValueError(f"autodetected range of [{float(lo)}, {float(hi)}] is not "
                                 "finite; pass a finite range")
            value_range = (lo, hi)
        return _owned_histogram(*entries, bins, value_range)
    values = owned_values(data, field)
    if weights is not None:
        from tack.dataset.algorithms.statistics import _weights

        w = owned_values(data, _weights(data, field, weights))
        return _weighted_counts(values, w, bins, value_range)
    counts, _ = histogram(values, bins=bins, range=value_range)
    return np.asarray(counts.numpy() if hasattr(counts, "numpy") else counts, float)


def _in_place(data, field):
    """``(values, marks, skipped)`` of a stored field with a value a cell or a point
    and ghost marks for them, read where they are; None where the owned values are
    to be taken (`owned_values`): no marks, several values an entity, or marks
    `owned_values` refuses."""
    from tack.dataset.ghosts import Ghosts, refuse_lost

    ghosts = data.ghosts
    if ghosts is None:
        return None
    on_points, on_cells = refuse_lost(data, field.space)
    marks, skipped = ((ghosts.points, Ghosts.SKIPPED_POINTS) if on_points else
                      (ghosts.cells, Ghosts.SKIPPED_CELLS) if on_cells else (None, None))
    if marks is None or size_of(field.values) != marks.shape[0]:
        return None
    return materialize(field.values), marks, int(skipped)


# The entries one thread of ``_chunk_extrema`` reads, in order.
_EXTREMA_CHUNK = tack.constant(4096, tack.i64)


@tack.kernel
def _chunk_extrema(values, marks, skipped, n, counts, lows, highs, nans):
    # Chunk c's owned entries: how many, their least and greatest, and whether one is
    # NaN (min and max prefer a number to NaN, where Array.min gives NaN).
    for c in range(counts.shape[0]):
        start = c * _EXTREMA_CHUNK
        end = min(start + _EXTREMA_CHUNK, n)
        j = start
        while j < end and (tack.i32(marks[j]) & skipped) != 0:
            j += 1
        low = values[start]
        high = values[start]
        if j < end:
            low = values[j]
            high = values[j]
        count = tack.i64(0)
        nan = 0
        for i in range(j, end):
            if (tack.i32(marks[i]) & skipped) == 0:
                x = values[i]
                low = min(low, x)
                high = max(high, x)
                if x != x:
                    nan = 1
                count += 1
        counts[c] = count
        lows[c] = low
        highs[c] = high
        nans[c] = nan


def _owned_extrema(values, marks, skipped):
    """``(count, least, greatest)`` of the entries of ``values`` that ``marks`` leaves
    (none of the bits ``skipped``), or None for none; NaN for both where one is NaN,
    as ``Array.min`` and ``max`` of them give. A count, a least and a greatest a
    chunk of ``_EXTREMA_CHUNK`` entries, reduced on the host."""
    n = int(size_of(values))
    chunks = -(-n // int(_EXTREMA_CHUNK))
    if chunks == 0:
        return None
    counts = tack.empty((chunks,), tack.i64)
    lows = tack.empty((chunks,), dtype_of(values))
    highs = tack.empty((chunks,), dtype_of(values))
    nans = tack.empty((chunks,), tack.i32)
    _chunk_extrema(values, marks, skipped, n, counts, lows, highs, nans)
    counts = counts.numpy()
    some = counts > 0
    if not some.any():
        return None
    count = int(counts.sum())
    if nans.numpy()[some].any():
        return count, np.float64(np.nan), np.float64(np.nan)
    return count, lows.numpy()[some].min(), highs.numpy()[some].max()


@tack.kernel
def _owned_rows(values, marks, skipped, rows, lo, inv_bin_width, n_bins, block, n_blocks, n):
    # `histogram`'s rows (`_histogram_rows`) of the owned entries alone.
    for b in range(n_blocks):
        row = b * n_bins
        for t in range(n_bins):
            rows[row + t] = 0
        for i in range(b * block, min(b * block + block, n)):
            if (tack.i32(marks[i]) & skipped) == 0:
                k = row + _bin_of(values[i], lo, inv_bin_width, n_bins)
                rows[k] += 1


@tack.kernel
def _owned_bins(values, marks, skipped, counts, lo, inv_bin_width, n_bins, n):
    # `histogram`'s atomics (`_histogram_kernel`) on the owned entries alone.
    for i in range(n):
        if (tack.i32(marks[i]) & skipped) == 0:
            tack.atomic_add(counts, _bin_of(values[i], lo, inv_bin_width, n_bins), 1)


def _owned_histogram(values, marks, skipped, bins, value_range):
    """The counts, as floats, of ``tack.algorithms.histogram`` of the entries of
    ``values`` that ``marks`` leaves, over ``value_range``, without taking them: the
    same bins from the same arithmetic, the others skipped where they are."""
    from tack.runtime.dispatch import get_backend

    if int(bins) < 1:
        raise ValueError(f"histogram needs at least 1 bin, not {bins}")
    lo, hi = float(value_range[0]), float(value_range[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"histogram range [{lo}, {hi}] is not finite")
    if lo > hi:
        raise ValueError(f"histogram range [{lo}, {hi}] has its minimum above its maximum")
    if hi == lo:
        hi = lo + 1.0
    inv_bw = 1.0 / ((hi - lo) / bins)
    bins = int(bins)
    n = int(size_of(values))
    counts = tack.empty((bins,), tack.i32)
    block = max(_BLOCK, 16 * bins)
    n_blocks = -(-n // block)
    if not get_backend().supports_workgroups and n_blocks >= _MIN_BLOCKS:
        rows = tack.empty((n_blocks * bins,), tack.i32)
        _owned_rows(values, marks, skipped, rows, lo, inv_bw, bins, block, n_blocks, n)
        _sum_rows(rows, counts, bins, n_blocks)
    else:
        counts.fill(0)
        if n:
            _owned_bins(values, marks, skipped, counts, lo, inv_bw, bins, n)
    return np.asarray(counts.numpy(), float)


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
    device as one array (`statistics._level_arrays`: the values where they are, a
    level's boxes end to end, and their marks beside them), one extrema and one
    histogram a level and device, rather than a box at a time, of the values the
    marks leave (refined and ghost ones left out, read in place); every rank's
    gathered in the blocks' order, as ``statistics`` gathers its moments. Boxes
    `_level_arrays` does not serve go box by box. A hierarchy kept as a table is read
    from it (`statistics._stored_groups`)."""
    from tack import communication as tc
    from tack.dataset.algorithms.statistics import (
        _level_arrays,
        _level_groups,
        _per_piece,
        _stored_groups,
    )

    stored = _stored_groups(amr, field, weights)
    if stored is not None:              # each group's boxes: none made
        groups = [(device, (), read, id_dtype) for device, read, id_dtype in stored[1]]
    else:
        given = _per_piece(amr._as_pieces(), field, weights, "entropy")
        groups = [(device, boxes, lambda boxes=boxes: _level_arrays(boxes, given, amr.dimension),
                   boxes[0].id_dtype) for device, boxes in _level_groups(amr)]
    blocks = tc.Blocks([device for device, *_ in groups], amr.world)
    taken = {}

    def extrema(g, device, boxes, read, id_dtype):
        with device:
            taken[g] = read()
            if taken[g] is None:
                found = [e for e in (_extrema(b, given[id(b)][0]) for b in boxes)
                         if e is not None]
                return (min(e[0] for e in found), max(e[1] for e in found)) if found else None
            values, marks, skipped = taken[g][:3]
            if width_of(values):
                raise TypeError("entropy takes a scalar field")
            found = _owned_extrema(values, marks, int(skipped))
            taken[g] += (0 if found is None else found[0],)
            return None if found is None else found[1:]

    found = [e for e in blocks.all_gather({g: extrema(g, *group) for g, group
                                           in zip(blocks.local, groups)}) if e is not None]
    if not found:
        raise ValueError("entropy of no values")
    value_range = (float(np.min([e[0] for e in found])), float(np.max([e[1] for e in found])))

    def counts(g, device, boxes, read, id_dtype):
        from tack.dataset.ghosts import owned_ids
        from tack.dataset.ids import at_least

        with device:
            if taken[g] is None:
                total = np.zeros(bins)
                for b in boxes:
                    f, w = given[id(b)]
                    if _extrema(b, f) is not None:
                        total += _counts(b, f, bins, value_range, w)
                return total
            values, marks, skipped, w, count = taken[g]
            if not count:
                return np.zeros(bins)
            if w is None:
                return _owned_histogram(values, marks, int(skipped), bins, value_range)
            # Weighted sums are made by blocks of the owned values in order: those
            # are listed, by their count, and read through the list.
            ids = owned_ids(marks, skipped, at_least(id_dtype, marks.shape[0]))
            if ids is not None:
                values, w = Permutation(ids, values), Permutation(ids, w)
            return _weighted_counts(values, w, bins, value_range)

    return sum(blocks.all_gather({g: counts(g, *group) for g, group
                                  in zip(blocks.local, groups)}))


def _bits(p):
    """The entropy, in bits, of bins' counts (or weights)."""
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return 0.0 - float((p * np.log2(p)).sum())     # 0.0, not -0.0, for one value
