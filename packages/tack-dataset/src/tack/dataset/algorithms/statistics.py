# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``statistics``: descriptive statistics of a scalar field's values, as Viskores' Statistics filter gives them: a ``Statistics`` (a NamedTuple) of ``n``, ``min``, ``max``, ``sum``, ``mean``, the central moment sums ``m2``, ``m3``, ``m4``, ``sample_variance`` (``m2 / (n - 1)``), ``population_variance`` (``m2 / n``), their standard deviations, ``skewness`` (``sqrt(n) m3 / m2^1.5``) and ``kurtosis`` (``n m4 / m2^2``, not the excess), the last two 0 for a constant field. Moments are taken about the mean."""

import math
from typing import NamedTuple, Optional

import numpy as np

import tack
from tack.arrays import size_of, width_of
from tack.dataset.algorithms._common import _converted, _field, _floating_dtype, _stored_field
from tack.dataset.ghosts import owned_values
from tack.dataset.partitioned import PartitionedDataSet, agree, fields_of
from tack.runtime.dispatch import on_inputs_device

__all__ = ['Statistics', 'statistics']


#: Values one thread adds (`_partial_sums`) before the partial sums are added in
#: f64 on the host (`_sum`).
_SUM_CHUNK = 256


@tack.kernel
def _partial_sums(values, n, chunk, out):
    # Each chunk's sum with Kahan's compensation: an AMR level's cells have one
    # volume, and adding equal f32 values in order rounds the same way every time
    # (2e-6 of a level's volume in chunks of 256). Tack does not reassociate the
    # additions, so the compensation is kept.
    for c in range(out.shape[0]):
        s = 0.0
        carry = 0.0
        for k in range(c * chunk, min(n, c * chunk + chunk)):
            y = values[k] - carry
            t = s + y
            carry = (t - s) - y
            s = t
        out[c] = s


def _sum(values):
    """``values``' sum, a Python float. ``Array.sum()`` is NumPy's pairwise sum on
    the CPU, but on a GPU it adds an f32 array on the device with f32 partial sums,
    whose error grows with the length: 3e-4 in the volume of an AMR level of 160M
    cells on Metal (#314). There each thread adds `_SUM_CHUNK` values, compensated,
    and the partial sums are added in f64 on the host, as the boxes' moments were
    merged when statistics took them box by box."""
    if values.device.type == "cpu" or values.dtype != tack.f32:
        return values.sum()
    n = size_of(values)
    parts = tack.empty((-(-n // _SUM_CHUNK),), values.dtype, device=values.device)
    _partial_sums(values, n, _SUM_CHUNK, parts)
    return float(np.sum(parts.numpy(), dtype=np.float64))


#: What ``_term`` computes of a value: its weight times it, its weight squared, or
#: (``_POWERS``) its central power 2, 3 or 4, times its weight with weights.
_WX, _W2 = 0, 1
_POWERS = (2, 3, 4)


@tack.func
def _term(values, weights, weighted, mean, what, i):
    # The expressions statistics stored an array of each of, each product rounded as
    # it was (w d^2 d is (w d^2) d), so the sums of them are the same bits. Every
    # value is read and the term chosen by selects, with no branch in the loop.
    x = values[i]
    w = weights[i]
    d = x - mean
    d2 = d * d
    wd2 = w * d2
    p = wd2 if weighted == 1 else d2
    power = p if what == 2 else (p * d if what == 3 else p * d2)
    return w * x if what == 0 else (w * w if what == 1 else power)


@tack.kernel
def _terms(values, weights, weighted, mean, what, out):
    for i in range(out.shape[0]):
        out[i] = _term(values, weights, weighted, mean, what, i)


@tack.kernel
def _term_partial_sums(values, weights, weighted, mean, what, n, chunk, out):
    # _partial_sums of _term's values, each added as it is computed.
    for c in range(out.shape[0]):
        s = 0.0
        carry = 0.0
        for k in range(c * chunk, min(n, c * chunk + chunk)):
            v = _term(values, weights, weighted, mean, what, k)
            y = v - carry
            t = s + y
            carry = (t - s) - y
            s = t
        out[c] = s


def _term_sum(values, weights, mean, what, scratch):
    """``_sum`` of ``_term``'s values over ``values`` (``weights`` one per value, or
    None), the same bits as summing an array of them: on a GPU's f32 values added as
    they are computed (``_partial_sums``' chunks), else written into ``scratch`` (an
    array of ``values``' size and type, reused for every term) and summed. Returns
    ``scratch``, made if None, for the next term."""
    weighted = 0 if weights is None else 1
    if weights is None:
        weights = values
    n = size_of(values)
    if values.device.type != "cpu" and values.dtype == tack.f32:
        parts = tack.empty((-(-n // _SUM_CHUNK),), values.dtype, device=values.device)
        _term_partial_sums(values, weights, weighted, mean, what, n, _SUM_CHUNK, parts)
        return float(np.sum(parts.numpy(), dtype=np.float64)), scratch
    if scratch is None:
        scratch = tack.empty((n,), values.dtype, device=values.device)
    _terms(values, weights, weighted, mean, what, scratch)
    return _sum(scratch), scratch


class Statistics(NamedTuple):
    """Holds what ``statistics`` returns: Python numbers, by name (``s.mean``).

    Parameters
    ----------
    n : int
        The number of values.
    min : float
        The least value.
    max : float
        The greatest value.
    sum : float
        The (weighted) sum.
    mean : float
        The (weighted) mean.
    m2 : float
        The second central moment sum.
    m3 : float
        The third central moment sum.
    m4 : float
        The fourth central moment sum.
    sample_variance : float
        The sample variance.
    population_variance : float
        The population variance.
    sample_stddev : float
        The sample standard deviation.
    population_stddev : float
        The population standard deviation.
    skewness : float
        The skewness.
    kurtosis : float
        The kurtosis (not the excess).
    weight : float, optional
        The sum of the weights: ``n`` without them.
    unit : str, optional
        The values' unit (``Field.unit``), or ``None`` if unknown.
    weight_unit : str, optional
        The weights' unit: ``"dimensionless"`` without weights, a measure's
        unit for ``"volume"``.
    """
    n: int
    min: float
    max: float
    sum: float
    mean: float
    m2: float
    m3: float
    m4: float
    sample_variance: float
    population_variance: float
    sample_stddev: float
    population_stddev: float
    skewness: float
    kurtosis: float
    #: The sum of the weights: ``n`` without them.
    weight: float = 0.0
    #: The values' unit (``Field.unit``), or ``None`` if unknown.
    unit: Optional[str] = None
    #: The weights' unit: ``"dimensionless"`` without weights.
    weight_unit: Optional[str] = None

    def unit_of(self, name):
        """Gives the unit of a statistic.

        ``min``, ``max`` and ``mean`` are in the values' unit, ``sum`` in it
        times the weights', the moment sums ``m2`` ... ``m4`` in its powers times
        the weights', the variances in its square and the standard deviations in
        it (a difference of degrees Celsius is in kelvin), ``skewness``,
        ``kurtosis`` and ``n`` pure numbers, ``weight`` in the weights' unit.

        Parameters
        ----------
        name : str
            The statistic's name (``"mean"``, ``"sum"``, ...).

        Returns
        -------
        str or None
            The unit, or ``None`` if unknown.

        Raises
        ------
        KeyError
            If there is no statistic of that name.
        """
        from tack.dataset import units

        u, w = self.unit, self.weight_unit
        if name not in self._fields or name in ("unit", "weight_unit"):
            raise KeyError(f"no statistic {name!r}")
        if name in ("min", "max", "mean"):
            return u
        if name == "sum":
            return u if w == "dimensionless" else units.derived(u, w)
        if name in ("m2", "m3", "m4"):
            return units.derived((units.delta(u), int(name[1])), w)
        if name.endswith("variance"):
            return units.derived((units.delta(u), 2))
        if name.endswith("stddev"):
            return units.delta(u)
        if name == "weight":
            return w
        return "dimensionless"                   # n, skewness, kurtosis


class _Moments(NamedTuple):
    """A partial reduction. The residuals retain low bits for subsequent merges."""
    n: int
    weight: float
    weight2: float
    low: float
    high: float
    total: float
    mean: float
    m2: float
    m3: float
    m4: float
    mean_error: float = 0.0
    sum_error: float = 0.0


def _sum_error(a, b, rounded):
    """Roundoff in the floating-point addition rounded = a + b (TwoSum)."""
    b_part = rounded - a
    return (a - (rounded - b_part)) + (b - b_part)


_device_sum_error = tack.func(_sum_error)


@on_inputs_device
def _moments(data, field, weights=None):
    """``(n, W, W2, min, max, sum, mean, m2, m3, m4)`` of one dataset's scalar field,
    over the values it owns (not its ghosts), the moments about their own mean
    in a second pass, weighted by ``weights`` (``W`` their sum, ``W2`` the sum of
    their squares; both ``n`` without); ``None`` for no values."""
    field = _stored_field(data, field)
    if width_of(field.values):
        raise TypeError("statistics takes a scalar field")
    source = owned_values(data, field)
    return _array_moments(source, None if weights is None
                          else owned_values(data, _weights(data, field, weights)))


def _per_piece(data, field, weights, what):
    """``{id(piece): (field, weights)}``: each piece's field and weights, resolved
    once a piece (``fields_of``); ``"volume"`` and no weights as they are."""
    pieces = list(data)
    fields = fields_of(data, field, what)
    if weights is None or (isinstance(weights, str) and weights == "volume"):
        per = [weights] * len(pieces)
    else:
        per = fields_of(data, weights, f"{what}' weights")
    return {id(p): (f, w) for p, f, w in zip(pieces, fields, per)}


def _units(data, field, weights):
    """``(unit, weight_unit)`` of one dataset's ``field`` weighted by ``weights``."""
    from tack.dataset.algorithms._common import _measure_unit

    field = _field(data, field)
    if weights is None:
        return field.unit, "dimensionless"
    if isinstance(weights, str) and weights == "volume":
        return field.unit, _measure_unit(data)
    return field.unit, _field(data, weights).unit


def _weights(data, field, weights):
    """The ``Field`` of weights: each cell's measure for ``"volume"``, or a field of
    ``data`` (a name or a ``Field``) on the same entities as ``field``."""
    from tack.dataset.algorithms.cell_geometry import cell_geometry
    from tack.dataset.algorithms.ghost_cells import _kind

    kind = _kind(field)
    if isinstance(weights, str) and weights == "volume":
        if kind != "cells":
            raise TypeError("volume weights are a cell's measure: they take a cell field")
        return cell_geometry(data).measure
    weights = _stored_field(data, weights)
    if _kind(weights) != kind or width_of(weights.values):
        raise TypeError("weights are a scalar field on the same entities as the field "
                        "(points or cells), or \"volume\"")
    return weights


@on_inputs_device
def _array_moments(source, weights=None):
    """``_moments`` of an array of values (and of weights, one per value)."""
    n = size_of(source)
    if n == 0:
        return None
    if weights is not None:
        return _weighted_moments(source, weights, n)
    values = _converted(source, _floating_dtype(source))
    # Integer sums are exact in f64 up to 2**53 and cannot wrap; summing the
    # converted f32 values was off by 57 for a million i32 values of 1001.
    # NumPy reduces integer fields on the host anyway.
    total = _sum(values) if values is source else float(
        np.sum(source.numpy(), dtype=np.float64))
    mean = total / n
    # The powers of differences from a mean are fractions, whatever the values are:
    # each summed in turn, through one array of them at most (_term_sum).
    sums, scratch = [], None
    for power in _POWERS:
        moment, scratch = _term_sum(values, None, mean, power, scratch)
        sums.append(moment)
    return _Moments(n, float(n), float(n), source.min(), source.max(), total, mean, *sums)


def _weighted_moments(source, weights, n):
    from tack import arrays

    values = _converted(source, _floating_dtype(source))
    weights = _converted(arrays.materialize(weights), values.dtype)
    total_weight = _sum(weights)
    if not total_weight > 0:
        raise ValueError("statistics with weights needs a positive sum of weights")
    total, scratch = _term_sum(values, weights, 0.0, _WX, None)
    squares, scratch = _term_sum(values, weights, 0.0, _W2, scratch)
    mean = total / total_weight
    sums = []
    for power in _POWERS:
        moment, scratch = _term_sum(values, weights, mean, power, scratch)
        sums.append(moment)
    return _Moments(n, total_weight, squares, source.min(), source.max(), total, mean,
                    *sums)


def _merged(a, b):
    """The moments of two sets of values from each one's (Pebay's pairwise update,
    "Formulas for robust, one-pass parallel computation of covariances and
    arbitrary-order statistical moments", 2008)."""
    na, nb = a.weight, b.weight
    n = na + nb
    d = (b.mean - a.mean) + (b.mean_error - a.mean_error)
    # Normalize before taking powers: a small volume cubed can underflow
    # even when every moment is representable.
    fa, fb = na / n, nb / n
    cross = min(na, nb) * max(fa, fb)
    between = cross * d * d
    m2 = a.m2 + b.m2 + between
    m3 = a.m3 + b.m3 + between * d * (fa - fb) + 3.0 * d * (fa * b.m2 - fb * a.m2)
    m4 = (a.m4 + b.m4 + between * d * d * (fa * fa - fa * fb + fb * fb)
          + 6.0 * d * (d * (fa * fa * b.m2 + fb * fb * a.m2))
          + 4.0 * d * (fa * b.m3 - fb * a.m3))
    total = a.total + b.total
    sum_error = 0.0
    if math.isfinite(total):
        rest = _sum_error(a.total, b.total, total) + (a.sum_error + b.sum_error)
        rounded = total + rest
        sum_error = _sum_error(total, rest, rounded)
        total = rounded
    step = a.mean_error + d * fb
    mean = a.mean + step
    mean_error = _sum_error(a.mean, step, mean)
    if not math.isfinite(total) or not math.isfinite(mean) or abs(mean) < 1e-8 * max(abs(a.mean), abs(b.mean)):
        mean = total / n
        mean_error = sum_error / n
    # NaN propagates through the extrema, as an array's own do.
    return _Moments(a.n + b.n, n, a.weight2 + b.weight2, float(np.min([a.low, b.low])),
                    float(np.max([a.high, b.high])), total, mean, m2, m3, m4, mean_error, sum_error)


def _over_pieces(data, each, first=None):
    """``each(piece)`` for every piece of a partitioned dataset over every rank of its
    world, in the pieces' global order (ranks in order, each rank's pieces in
    order), after ``first()`` if given; if either raises on any rank, every rank
    raises (``agree``)."""
    from tack.dataset.partitioned import agree

    def mine():
        if first is not None:
            first()
        return [each(piece) for piece in data]

    return [part for parts in agree(data.world, mine) for part in parts]


def _amr_statistics(amr, field, weights):
    """``statistics`` of an ``AMRDataSet``: each level's boxes on a device reduced as
    one array (`_level_moments`), the parts gathered over the hierarchy's world and
    combined in order, as pieces' are."""
    from tack.dataset import units
    from tack.dataset.algorithms._common import _measure_unit

    def local():
        stored = _stored_groups(amr, field, weights)
        if stored is not None:
            box, groups = stored
            moments = []
            for device, read, id_dtype in groups:
                with device:
                    moments.append(_joined_moments(read(), id_dtype))
            return [_units(box, field, weights)], moments
        pieces = amr._as_pieces()
        given = _per_piece(pieces, field, weights, "statistics")
        if weights is None:
            mine = [(f.unit, "dimensionless") for f, _ in given.values()]
        elif isinstance(weights, str) and weights == "volume":
            measure = _measure_unit(pieces[0]) if len(pieces) else None
            mine = [(f.unit, measure) for f, _ in given.values()]
        else:
            mine = [_units(piece, *given[id(piece)]) for piece in pieces]
        return mine, [_level_moments(boxes, given, amr.dimension) for _, boxes in _level_groups(amr)]

    # Share errors as well as records so a rank with invalid data cannot strand
    # its peers in a collective. The records are in rank, level and device order.
    gathered = agree(amr.world, local)
    every = [pair for labels, _ in gathered for pair in labels]
    unit = units.common("statistics' boxes' field", [u for u, _ in every])
    weight_unit = units.common("statistics' boxes' weights", [w for _, w in every])
    moments = None
    for _, parts in gathered:
        for part in parts:
            if part is not None:
                moments = part if moments is None else _merged(moments, part)
    if moments is None:
        raise ValueError("statistics of no values")
    return _summary(moments)._replace(unit=unit, weight_unit=weight_unit)


def _level_groups(amr):
    """``[(device, boxes)]``: this rank's boxes of each level on each device, the
    levels in order, what `_level_arrays` joins into one array each."""
    from tack.dataset.amr import _by_device

    groups = []
    for level in amr.levels:
        level = list(level)
        groups += [(device, [level[k] for k in ks]) for device, ks in _by_device(level)]
    return groups


def _stored_groups(amr, field, weights):
    """``(a box, [(device, read, id type)])``: this rank's boxes of each level from the
    hierarchy's table (`_box_store.BoxStore`), ``read()`` giving `_level_arrays` of them
    without making them; the box stands for them all. None where there is no table, a
    level is on several devices, or ``field`` or ``weights`` is not a scalar the table
    holds in stored arrays: the boxes are then read one by one, which refuses what is
    to be refused."""
    from tack.dataset._box_store import store_of
    from tack.dataset.dataset import is_field_key
    from tack.dataset.ghosts import Ghosts
    from tack.lang.array import Array

    store = store_of(amr)
    if store is None or not len(store):
        return None
    box, volume = store.box(0), isinstance(weights, str) and weights == "volume"
    levels = [level for level in range(len(store.level_starts) - 1)
              if store.level_starts[level] < store.level_starts[level + 1]]
    if any(store.part(level) is None for level in levels):
        return None
    held = []
    for key in [field] if weights is None or volume else [field, weights]:
        if not is_field_key(key) or len(box.fields._matches(key)) != 1:
            return None
        found = store.field(key)
        if any(type(v) is not Array or width_of(v) for v in found.values):
            return None
        held.append(found)
    on = held[0].on
    if held[-1].on != on or (volume and on != "cells"):
        return None
    skipped = Ghosts.SKIPPED_CELLS if on == "cells" else Ghosts.SKIPPED_POINTS

    def reader(level):
        def read():
            w = None
            if volume:
                rows = slice(*store.level_starts[level:level + 2])
                w = _image_volumes(store.spacing[rows, :store.d].prod(axis=1),
                                   store.cells[rows].prod(axis=1), store.dtype)
            elif weights is not None:
                w = store.values(held[1], level)
            return store.values(held[0], level), store.marks_of(on, level), skipped, w
        return read

    return box, [(store.devices[store.part(level)], reader(level),
                  tack.i64 if store.wide[store.level_starts[level]] else tack.i32)
                 for level in levels]


def _level_arrays(boxes, given, d):
    """Concatenate the level's values, ghost marks and weights once, using shared
    buffers when possible. Return None for fields requiring box-by-box evaluation."""
    from tack import arrays
    from tack.dataset.algorithms.ghost_cells import _kind
    from tack.dataset.ghosts import Ghosts
    from tack.lang.array import Array

    fields = [given[id(b)][0] for b in boxes]
    weights = given[id(boxes[0])][1]
    kind = _kind(fields[0])
    plain = kind is not None and all(
        type(f.values) is Array and f.values.dtype == fields[0].values.dtype and _kind(f) == kind
        and not b._ghosts_lost and b.ghosts is not None
        and getattr(b.ghosts, kind) is not None for b, f in zip(boxes, fields))
    if weights is not None and plain and not (isinstance(weights, str) and weights == "volume"):
        weight_fields = [_weights(b, f, given[id(b)][1]) for b, f in zip(boxes, fields)]
        plain = all(type(w.values) is Array and w.values.dtype == weight_fields[0].values.dtype
                    for w in weight_fields)
    if not plain:
        return None
    values = arrays._joined([f.values for f in fields])
    if weights is None:
        w = None
    elif isinstance(weights, str) and weights == "volume":
        if kind != "cells":
            raise TypeError("volume weights are a cell's measure: they take a cell field")
        w = _volumes(boxes, d)
    else:
        w = arrays._joined([wf.values for wf in weight_fields])
    marks = arrays._joined([getattr(b.ghosts, kind) for b in boxes])
    skipped = Ghosts.SKIPPED_CELLS if kind == "cells" else Ghosts.SKIPPED_POINTS
    return values, marks, skipped, w


def _owned_arrays(values, marks, skipped, w, id_dtype):
    from tack.dataset.carry import _take
    from tack.dataset.ghosts import owned_ids
    from tack.dataset.ids import at_least

    if marks is None:
        return values, w
    # A box's ids reach its own entries; a level's marks are many boxes' end to end.
    ids = owned_ids(marks, skipped, at_least(id_dtype, marks.shape[0]))
    if ids is not None:
        values = _take(values, ids)
        w = None if w is None else _take(w, ids)
    return values, w


# One pass over a level: each chunk of _MOMENT_CHUNK entries sums the powers of
# its owned values' differences from its first owned one, in f64, and turns them
# into the mean and the moments about it; the chunks are then merged in order,
# _MERGE_GROUP at a time on the device and the last few on the host.
# A device without f64 (Metal) keeps the two passes (`_array_moments`): folding
# thousands of f32 values in order drifts, as adding equal ones does (`_sum`).
_MOMENT_CHUNK = 8192
_MERGE_GROUP = 64
# count, weight, weight squared, mean, m2, m3, m4, min, max, weighted sum, mean and sum residuals
_SLOTS = tack.constant(12, tack.i64)
_F64_EPS = tack.constant(float(np.finfo(np.float64).eps), tack.f64)


@tack.func
def _merge_into(r, s, base):
    """Record ``r`` with the record at ``s[base:base + _SLOTS]`` merged in (`_merged`);
    an empty record changes nothing, and an empty ``r`` takes the other whole."""
    if s[base] < 0.0 or r[0] < 0.0:
        r[0] = -1.0
    elif s[base] > 0.0 and r[0] == 0.0:
        for k in range(_SLOTS):
            r[k] = s[base + k]
    elif s[base] > 0.0:
        _merge_records(r, s, base)


@tack.func
def _merge_records(r, s, base):
    """`_merge_into` of two records with values."""
    r[0] = r[0] + s[base]
    total = r[9] + s[base + 9]
    rest = _device_sum_error(r[9], s[base + 9], total) + (r[11] + s[base + 11])
    r[9] = total + rest
    r[11] = _device_sum_error(total, rest, r[9])
    r[7] = min(r[7], s[base + 7])
    r[8] = max(r[8], s[base + 8])
    na = r[1]
    nb = s[base + 1]
    n = na + nb
    d = (s[base + 3] - r[3]) + (s[base + 10] - r[10])
    m2a, m3a = r[4], r[5]
    m2b, m3b = s[base + 4], s[base + 5]
    fa, fb = na / n, nb / n
    between = min(na, nb) * max(fa, fb) * d * d
    r[6] = (r[6] + s[base + 6] + between * d * d * (fa * fa - fa * fb + fb * fb)
            + 6.0 * d * (d * (fa * fa * m2b + fb * fb * m2a))
            + 4.0 * d * (fa * m3b - fb * m3a))
    r[5] = m3a + m3b + between * d * (fa - fb) + 3.0 * d * (fa * m2b - fb * m2a)
    r[4] = m2a + m2b + between
    step = r[10] + d * fb
    mean = r[3] + step
    r[10] = _device_sum_error(r[3], step, mean)
    if abs(mean) < 1e-8 * max(abs(r[3]), abs(s[base + 3])):
        mean = r[9] / n
        r[10] = r[11] / n
    r[3] = mean
    r[1] = n
    r[2] = r[2] + s[base + 2]


@tack.kernel
def _chunk_moments(values, marks, skipped, use_marks, weights, use_weights, one, top, n,
                   chunk, out):
    # Chunk c's record of the entries in [c * chunk, (c + 1) * chunk) the marks
    # leave: sums of the weighted powers of each value's difference from the
    # chunk's first owned one, turned into the mean and the moments about it at
    # the end. The loop has no branch that depends on what came before: an update
    # of the mean per value waited on its division, and a branch for the first
    # value cost four times the additions. `top` is infinity.
    for c in range(out.shape[0] // _SLOTS):
        first = tack.i64(c) * chunk
        end = min(first + chunk, n)
        j = first
        if use_marks == 1:
            while j < end and (marks[j] & skipped) != 0:
                j += 1
        shift = 0.0 * one
        if j < end:
            shift = values[j] * one
        count = 0.0 * one
        w1 = 0.0 * one
        w2 = 0.0 * one
        total = 0.0 * one
        carry = 0.0 * one
        s1 = 0.0 * one
        s2 = 0.0 * one
        s3 = 0.0 * one
        s4 = 0.0 * one
        low = top
        high = -top
        nan = 0
        for i in range(j, end):
            if use_marks == 0 or (marks[i] & skipped) == 0:
                x = values[i] * one
                w = one
                if use_weights == 1:
                    w = weights[i] * one
                # min and max prefer a number to NaN; a NaN is counted instead.
                low = min(low, x)
                high = max(high, x)
                if x != x:
                    nan = 1
                y = x - shift
                wy = w * y
                wyy = wy * y
                count = count + 1.0
                w1 = w1 + w
                w2 = w2 + w * w
                term = w * x
                updated = total + term
                carry = carry + _device_sum_error(total, term, updated)
                total = updated
                s1 = s1 + wy
                s2 = s2 + wyy
                s3 = s3 + wyy * y
                s4 = s4 + wyy * y * y
        d = 0.0 * one
        if w1 > 0.0:
            d = s1 / w1
        mean = shift + d
        mean_error = _device_sum_error(shift, d, mean)
        rounded = total + carry
        sum_error = _device_sum_error(total, carry, rounded)
        total = rounded
        m2 = s2 - d * s1
        m3 = s3 - 3.0 * d * s2 + 2.0 * w1 * d * d * d
        m4 = s4 - 4.0 * d * s3 + 6.0 * d * d * s2 - 3.0 * w1 * d * d * d * d
        # A nonpositive chunk weight has no mergeable mean. Let the two-pass
        # reduction handle it and preserve IEEE behavior for nonfinite inputs.
        if count > 0.0 and (not (0.0 < w1 < top) or nan == 1 or low == -top or high == top
                            or not (abs(total) < top)):
            count = -1.0
        # A distant shift loses digits when translating powers back to the mean.
        # Recenter just this chunk around the independently accumulated mean.
        elif w1 > 0.0 and (d * s1 > 16.0 * m2 or abs(mean) < 1e-8 * abs(shift)
                           or m2 != m2 or m4 != m4):
            shift = total / w1
            s1 = 0.0 * one
            s2 = 0.0 * one
            s3 = 0.0 * one
            s4 = 0.0 * one
            for i in range(j, end):
                if use_marks == 0 or (marks[i] & skipped) == 0:
                    y = values[i] * one - shift
                    w = one
                    if use_weights == 1:
                        w = weights[i] * one
                    wy = w * y
                    wy2 = wy * y
                    s1 = s1 + wy
                    s2 = s2 + wy2
                    s3 = s3 + wy2 * y
                    s4 = s4 + wy2 * y * y
            # The centered sum resolves sub-ULP differences between nearby
            # values. If it disagrees by more than rounding in the independent
            # mean, cancellation in the centered sum makes the latter preferable.
            d = s1 / w1
            if not (abs(d) <= 4.0 * _F64_EPS * abs(shift)):
                d = sum_error / w1
            mean = shift + d
            mean_error = _device_sum_error(shift, d, mean)
            m2 = s2 - 2.0 * d * s1 + w1 * d * d
            m3 = s3 - 3.0 * d * s2 + d * d * (3.0 * s1 - w1 * d)
            m4 = s4 - 4.0 * d * s3 + d * d * (6.0 * s2 + d * (w1 * d - 4.0 * s1))
        out[c * _SLOTS + 0] = count
        out[c * _SLOTS + 1] = w1
        out[c * _SLOTS + 2] = w2
        out[c * _SLOTS + 3] = mean
        out[c * _SLOTS + 4] = m2
        out[c * _SLOTS + 5] = m3
        out[c * _SLOTS + 6] = m4
        out[c * _SLOTS + 7] = low
        out[c * _SLOTS + 8] = high
        out[c * _SLOTS + 9] = total
        out[c * _SLOTS + 10] = mean_error
        out[c * _SLOTS + 11] = sum_error


@tack.kernel
def _merge_chunks(src, count, group, out):
    # Records [g * group, (g + 1) * group) of src merged, in order, into record g.
    for g in range(out.shape[0] // _SLOTS):
        r = tack.local_array_like(out, _SLOTS)
        first = tack.i64(g) * group
        for k in range(_SLOTS):
            r[k] = src[first * _SLOTS + k]
        for j in range(first + 1, min(first + group, count)):
            _merge_into(r, src, j * _SLOTS)
        for k in range(_SLOTS):
            out[g * _SLOTS + k] = r[k]


def _one_pass_moments(values, marks, skipped, weights, id_dtype=tack.i32):
    """``_moments`` of ``values`` (a level's, end to end), the entries ``marks``
    leave (with ``skipped``; all of them when ``marks`` is None), weighted by
    ``weights`` (None: each 1). Reduce chunks on-device and merge the last
    records on the host. Fall back to a centered two-pass reduction for a
    level with nonfinite data or a nonpositive chunk weight. None if empty."""
    dtype = tack.f64
    n = int(size_of(values))
    if n == 0:
        return None
    chunks = -(-n // _MOMENT_CHUNK)
    records = tack.empty((chunks * _SLOTS,), dtype)
    no_marks = marks is None
    no_weights = weights is None
    _chunk_moments(values, tack.zeros((1,), tack.u8) if no_marks else marks, int(skipped),
                   0 if no_marks else 1,
                   tack.zeros((1,), dtype) if no_weights else weights, 0 if no_weights else 1,
                   1.0, math.inf, n, _MOMENT_CHUNK, records)
    while chunks > _MERGE_GROUP:
        merged = -(-chunks // _MERGE_GROUP)
        out = tack.empty((merged * _SLOTS,), dtype)
        _merge_chunks(records, chunks, _MERGE_GROUP, out)
        records, chunks = out, merged
    parts = records.numpy().reshape(chunks, _SLOTS)
    if not np.any(parts[:, 0] < 0):
        moments = None
        for count, w, w2, mean, m2, m3, m4, low, high, total, mean_error, sum_error in parts:
            if count == 0:
                continue
            part = _Moments(int(count), float(w), float(w2), float(low), float(high), float(total),
                            float(mean), float(m2), float(m3), float(m4), float(mean_error), float(sum_error))
            moments = part if moments is None else _merged(moments, part)
        if moments is None or (math.isfinite(moments.total) and math.isfinite(moments.weight)):
            return moments
    # Finite chunks can still overflow when merged. Use the same IEEE behavior
    # as the two-pass path in that case too.
    owned, w = _owned_arrays(values, marks, skipped, weights, id_dtype)
    return _array_moments(_converted(owned, dtype), None if w is None else _converted(w, dtype))


def _joined_moments(joined, id_dtype):
    """The moments of a level's `_level_arrays`."""
    values = joined[0]
    if values.device._backend.supports_f64 and np.dtype(values.dtype.numpy_dtype).kind == "f":
        return _one_pass_moments(*joined, id_dtype)
    return _array_moments(*_owned_arrays(*joined, id_dtype))


def _level_moments(boxes, given, d):
    """Reduce a level on its device. Integer fields and devices without f64
    gather the owned values. Fields without compatible marks go box by box."""
    if any(width_of(given[id(box)][0].values) for box in boxes):
        raise TypeError("statistics takes a scalar field")
    with boxes[0].device:
        joined = _level_arrays(boxes, given, d)
        if joined is not None:
            return _joined_moments(joined, boxes[0].id_dtype)
    moments = None
    for b in boxes:
        part = _moments(b, *given[id(b)])
        if part is not None:
            moments = part if moments is None else _merged(moments, part)
    return moments


def _volumes(boxes, d):
    """Each cell's measure, the boxes' cells end to end: an image box's cells all
    the product of its spacing (one value a box, read at each of its cells through
    the box set's table of buckets, `box_set._BoxValues`, none stored a cell), any
    other box's from its corners (`cell_geometry`)."""
    from tack import arrays
    from tack.arrays import UniformCoordinates
    from tack.dataset.algorithms.cell_geometry import cell_geometry

    if not all(isinstance(b.geometry.values, UniformCoordinates) for b in boxes):
        return arrays._joined([arrays.materialize(cell_geometry(b).measure.values)
                               for b in boxes])
    measures = np.array([np.prod(np.asarray(b.geometry.values._spacing, np.float64)[:d])
                         for b in boxes])
    return _image_volumes(measures, np.array([b.num_cells for b in boxes], np.int64),
                          boxes[0].dtype)


def _image_volumes(measures, counts, dtype):
    """Each cell's measure of image boxes of ``counts`` cells of ``measures``."""
    from tack.dataset.box_set import _BoxValues, _bucket_shift, _buckets

    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    shift = _bucket_shift(offsets)
    return _BoxValues(tack.array(offsets, tack.i64),
                      tack.array(measures.astype(dtype.numpy_dtype), dtype),
                      tack.array(_buckets(offsets, shift), tack.i64), shift, dtype)


def _summary(moments):
    weight, m2 = moments.weight, moments.m2
    # With weights, W stands for n; the sample variance takes them as
    # reliability weights (NumPy's aweights), m2 / (W - W2 / W), which is
    # m2 / (n - 1) without them.
    # Normalize one order at a time: squaring a small weighted m2 can underflow.
    stddev = math.sqrt(m2) / math.sqrt(weight)
    skewness = (moments.m3 / m2) / stddev if m2 else 0.0
    kurtosis = ((moments.m4 / m2) / stddev) / stddev if m2 else 0.0
    dof = weight - moments.weight2 / weight
    sample = m2 / dof if moments.n > 1 and dof > 0 else 0.0
    return Statistics(n=moments.n, min=moments.low, max=moments.high, sum=moments.total, mean=moments.mean,
                      m2=m2, m3=moments.m3, m4=moments.m4,
                      sample_variance=sample,
                      population_variance=m2 / weight,
                      sample_stddev=math.sqrt(sample),
                      population_stddev=stddev,
                      skewness=skewness, kurtosis=kurtosis, weight=weight)


@on_inputs_device
def statistics(data, field, weights=None, level=None):
    """Computes descriptive statistics of a scalar field's values.

    They are as Viskores' Statistics filter gives them.

    The statistics are ``n``, ``min``, ``max``, ``sum``, ``mean``, the central
    moment sums ``m2``, ``m3``, ``m4``, ``sample_variance`` (``m2 / (n - 1)``),
    ``population_variance`` (``m2 / n``), their standard deviations,
    ``skewness`` (``sqrt(n) m3 / m2^1.5``) and ``kurtosis`` (``n m4 / m2^2``,
    not the excess), the last two 0 for a constant field. Ghosts are left out: cells and points
    ``data.ghosts`` marks a duplicate (another piece owns them) or hidden.

    Over a ``PartitionedDataSet``, each piece's moments, over what it owns,
    are taken on its own device and combined pairwise, in the order of the
    pieces over every rank of ``data.world`` -- the same result however the
    pieces are shared out. Where every shared cell and point has one owner,
    the result is the whole's up to rounding. Over an ``AMRDataSet``, the
    same over every box of every level: refined cells and points are left
    out, so each region of space counts once, at its finest level. Over an
    ``OctreeDataSet``, its leaves (or the nodes of one ``level``), every
    rank's.

    With weights, ``mean`` is ``sum(w x) / W``, ``sum`` is ``sum(w x)``, the
    moments are ``sum(w (x - mean)^k)``, ``weight`` is ``W``, the sum of the
    weights, the population variance ``m2 / W``, the sample variance
    ``m2 / (W - sum(w^2) / W)`` (reliability weights, NumPy's ``aweights``),
    and skewness and kurtosis take ``W`` for ``n``. Cells of different sizes
    -- an AMR hierarchy's levels, an octree's leaves -- then count by their
    size.

    Parameters
    ----------
    data : DataSet, PartitionedDataSet, AMRDataSet or OctreeDataSet
        The data.
    field : Field or str or tuple
        A scalar field, or its key; a name every piece or box has.
    weights : str or Field, optional
        ``"volume"``, each cell's measure (for a cell field), or a scalar
        field on the same entities, by name (a density, for mass-weighted
        moments).
    level : int, optional
        Of an ``OctreeDataSet``, one level's nodes in place of its leaves.

    Returns
    -------
    Statistics
        The statistics, with the field's and the weights' units.

    Raises
    ------
    TypeError
        If the field is not scalar, the weights are not on the field's
        entities (or ``"volume"`` with a point field), or ``level`` is given
        for data that is not an ``OctreeDataSet``.
    ValueError
        If there are no values, or the weights' sum is not positive.
    """
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.octree import OctreeDataSet

    if isinstance(data, OctreeDataSet):
        return data._statistics(field, weights, level)
    if level is not None:
        raise TypeError("level= picks an octree's level; this is not an OctreeDataSet")
    if isinstance(data, AMRDataSet):
        return _amr_statistics(data, field, weights)
    if isinstance(data, PartitionedDataSet):
        from tack.dataset import units

        given = {}

        def units_of():
            given.update(_per_piece(data, field, weights, "statistics"))
            return [_units(piece, *given[id(piece)]) for piece in data]

        # Every rank's pieces' units, so a rank holding none agrees with the rest,
        # and a piece without the field is refused on every rank.
        every = [pair for part in agree(data.world, units_of) for pair in part]
        unit = units.common("statistics' pieces' field", [u for u, _ in every])
        weight_unit = units.common("statistics' pieces' weights", [w for _, w in every])
        moments = None
        for part in _over_pieces(data, lambda piece: _moments(piece, *given[id(piece)])):
            if part is not None:
                moments = part if moments is None else _merged(moments, part)
    else:
        unit, weight_unit = _units(data, field, weights)
        moments = _moments(data, field, weights)
    if moments is None:
        raise ValueError("statistics of no values")
    return _summary(moments)._replace(unit=unit, weight_unit=weight_unit)
