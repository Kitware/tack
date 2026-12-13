# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``statistics``: descriptive statistics of a scalar field's values, as Viskores' Statistics filter gives them: a ``Statistics`` (a NamedTuple) of ``n``, ``min``, ``max``, ``sum``, ``mean``, the central moment sums ``m2``, ``m3``, ``m4``, ``sample_variance`` (``m2 / (n - 1)``), ``population_variance`` (``m2 / n``), their standard deviations, ``skewness`` (``sqrt(n) m3 / m2^1.5``) and ``kurtosis`` (``n m4 / m2^2``, not the excess), the last two 0 for a constant field. Moments are taken about the mean, in a second pass."""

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


@tack.kernel
def _central_powers(values, mean, p2, p3, p4):
    for i in range(p2.shape[0]):
        d = values[i] - mean
        d2 = d * d
        p2[i] = d2
        p3[i] = d2 * d
        p4[i] = d2 * d2


@tack.kernel
def _weighted(values, weights, wx, w2):
    for i in range(wx.shape[0]):
        w = weights[i]
        wx[i] = w * values[i]
        w2[i] = w * w


@tack.kernel
def _weighted_powers(values, weights, mean, p2, p3, p4):
    for i in range(p2.shape[0]):
        w = weights[i]
        d = values[i] - mean
        d2 = d * d
        p2[i] = w * d2
        p3[i] = w * d2 * d
        p4[i] = w * d2 * d2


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
    # The powers of differences from a mean are fractions, whatever the values are.
    p2, p3, p4 = (tack.empty((n,), values.dtype) for _ in range(3))
    _central_powers(values, mean, p2, p3, p4)
    return (n, float(n), float(n), source.min(), source.max(), total, mean, _sum(p2),
            _sum(p3), _sum(p4))


def _weighted_moments(source, weights, n):
    from tack import arrays

    values = _converted(source, _floating_dtype(source))
    weights = _converted(arrays.materialize(weights), values.dtype)
    wx, w2 = tack.empty((n,), values.dtype), tack.empty((n,), values.dtype)
    _weighted(values, weights, wx, w2)
    total_weight = _sum(weights)
    if not total_weight > 0:
        raise ValueError("statistics with weights needs a positive sum of weights")
    total = _sum(wx)
    mean = total / total_weight
    p2, p3, p4 = (tack.empty((n,), values.dtype) for _ in range(3))
    _weighted_powers(values, weights, mean, p2, p3, p4)
    return (n, total_weight, _sum(w2), source.min(), source.max(), total, mean, _sum(p2),
            _sum(p3), _sum(p4))


def _merged(a, b):
    """The moments of two sets of values from each one's (Pebay's pairwise update,
    "Formulas for robust, one-pass parallel computation of covariances and
    arbitrary-order statistical moments", 2008)."""
    count_a, wa, w2a, mina, maxa, suma, meana, m2a, m3a, m4a = a
    count_b, wb, w2b, minb, maxb, sumb, meanb, m2b, m3b, m4b = b
    # Weights stand for counts; without weights they are the counts.
    na, nb = wa, wb
    n = na + nb
    d = meanb - meana
    m2 = m2a + m2b + d * d * na * nb / n
    m3 = (m3a + m3b + d ** 3 * na * nb * (na - nb) / n ** 2
          + 3.0 * d * (na * m2b - nb * m2a) / n)
    m4 = (m4a + m4b + d ** 4 * na * nb * (na * na - na * nb + nb * nb) / n ** 3
          + 6.0 * d * d * (na * na * m2b + nb * nb * m2a) / n ** 2
          + 4.0 * d * (na * m3b - nb * m3a) / n)
    total = suma + sumb
    # NaN propagates through the extrema, as an array's own do.
    return (count_a + count_b, n, w2a + w2b, float(np.min([mina, minb])),
            float(np.max([maxa, maxb])), total, total / n, m2, m3, m4)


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
    from tack import communication as tc
    from tack.dataset import units
    from tack.dataset.algorithms._common import _measure_unit

    pieces = amr._as_pieces()
    given = _per_piece(pieces, field, weights, "statistics")
    # Each box's units from its resolved field (`_units` looks the field up again,
    # 8 us a box); the volume's is the spatial unit, one per hierarchy.
    if weights is None:
        mine = [(f.unit, "dimensionless") for f, _ in given.values()]
    elif isinstance(weights, str) and weights == "volume":
        measure = _measure_unit(pieces[0]) if len(pieces) else None
        mine = [(f.unit, measure) for f, _ in given.values()]
    else:
        mine = [_units(piece, *given[id(piece)]) for piece in pieces]
    every = [pair for part in amr.world._allgather(mine) for pair in part]
    unit = units.common("statistics' boxes' field", [u for u, _ in every])
    weight_unit = units.common("statistics' boxes' weights", [w for _, w in every])
    groups = _level_groups(amr)
    blocks = tc.Blocks([device for device, _ in groups], amr.world)
    moments = None
    for part in blocks.all_gather({g: _level_moments(boxes, given, amr.dimension)
                                   for g, (_, boxes) in zip(blocks.local, groups)}):
        if part is not None:
            moments = part if moments is None else _merged(moments, part)
    if moments is None:
        raise ValueError("statistics of no values")
    return _summary(*moments)._replace(unit=unit, weight_unit=weight_unit)


def _level_groups(amr):
    """``[(device, boxes)]``: this rank's boxes of each level on each device, the
    levels in order, what `_level_values` reduces as one array each."""
    from tack.dataset.amr import _by_device

    groups = []
    for level in amr.levels:
        level = list(level)
        groups += [(device, [level[k] for k in ks]) for device, ks in _by_device(level)]
    return groups


def _level_values(boxes, given, d):
    """One level's boxes on one device as one array: the values the marks leave
    owned and their weights (``None`` without), each taken once (`owned_ids`) from
    the boxes' values, marks and weights end to end (`tack.arrays._joined`: the
    level's own array where the boxes are views of it, as ``vtk_to_dataset`` and
    the sources give them, else a copy). ``None`` for fields the marks do not
    place (not on cells or points) and boxes that lost their marks, which go box
    by box. Called on the boxes' device."""
    from tack import arrays
    from tack.dataset.algorithms.ghost_cells import _kind
    from tack.dataset.carry import _take
    from tack.dataset.ghosts import Ghosts, owned_ids
    from tack.dataset.ids import at_least
    from tack.lang.array import Array

    fields = [given[id(b)][0] for b in boxes]
    weights = given[id(boxes[0])][1]
    kind = _kind(fields[0])
    plain = kind is not None and all(
        type(f.values) is Array and not b._ghosts_lost and b.ghosts is not None
        and getattr(b.ghosts, kind) is not None for b, f in zip(boxes, fields))
    if weights is not None and plain and not (isinstance(weights, str) and weights == "volume"):
        weight_fields = [_weights(b, f, given[id(b)][1]) for b, f in zip(boxes, fields)]
        plain = all(type(w.values) is Array for w in weight_fields)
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
    # A box's ids reach its own entries; a level's marks are many boxes' end to end.
    ids = owned_ids(marks, skipped, at_least(boxes[0].id_dtype, marks.shape[0]))
    if ids is not None:
        values = _take(values, ids)
        w = None if w is None else _take(w, ids)
    return values, w


def _level_moments(boxes, given, d):
    """The moments of one level's boxes on one device, as one array
    (`_level_values`), one `_array_moments`; box by box where `_level_values`
    gives ``None``."""
    with boxes[0].device:
        taken = _level_values(boxes, given, d)
        if taken is not None:
            return _array_moments(*taken)
    moments = None
    for b in boxes:
        part = _moments(b, *given[id(b)])
        if part is not None:
            moments = part if moments is None else _merged(moments, part)
    return moments


def _volumes(boxes, d):
    """Each cell's measure, the boxes' cells end to end: an image box's cells all
    the product of its spacing (one value a box, spread by `segment_broadcast`),
    any other box's from its corners (`cell_geometry`)."""
    from tack import arrays
    from tack.algorithms.segmented import segment_broadcast
    from tack.arrays import UniformCoordinates
    from tack.dataset.algorithms.cell_geometry import cell_geometry

    if not all(isinstance(b.geometry.values, UniformCoordinates) for b in boxes):
        return arrays._joined([arrays.materialize(cell_geometry(b).measure.values)
                               for b in boxes])
    measures = np.array([np.prod(np.asarray(b.geometry.values._spacing, np.float64)[:d])
                         for b in boxes])
    counts = np.array([b.num_cells for b in boxes], np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    dtype = boxes[0].dtype
    return segment_broadcast(tack.array(measures.astype(dtype.numpy_dtype), dtype),
                             tack.array(offsets, tack.i64), int(offsets[-1]))


def _summary(n, weight, weight2, low, high, total, mean, m2, m3, m4):
    # With weights, W stands for n; the sample variance takes them as
    # reliability weights (NumPy's aweights), m2 / (W - W2 / W), which is
    # m2 / (n - 1) without them.
    skewness = math.sqrt(weight) * m3 / m2 ** 1.5 if m2 else 0.0
    kurtosis = weight * m4 / (m2 * m2) if m2 else 0.0
    dof = weight - weight2 / weight
    sample = m2 / dof if n > 1 and dof > 0 else 0.0
    return Statistics(n=n, min=low, max=high, sum=total, mean=mean,
                      m2=m2, m3=m3, m4=m4,
                      sample_variance=sample,
                      population_variance=m2 / weight,
                      sample_stddev=math.sqrt(sample),
                      population_stddev=math.sqrt(m2 / weight),
                      skewness=skewness, kurtosis=kurtosis, weight=weight)


@on_inputs_device
def statistics(data, field, weights=None, level=None):
    """Computes descriptive statistics of a scalar field's values.

    They are as Viskores' Statistics filter gives them.

    The statistics are ``n``, ``min``, ``max``, ``sum``, ``mean``, the central
    moment sums ``m2``, ``m3``, ``m4``, ``sample_variance`` (``m2 / (n - 1)``),
    ``population_variance`` (``m2 / n``), their standard deviations,
    ``skewness`` (``sqrt(n) m3 / m2^1.5``) and ``kurtosis`` (``n m4 / m2^2``,
    not the excess), the last two 0 for a constant field. Moments are taken
    about the mean, in a second pass. Ghosts are left out: cells and points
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
    return _summary(*moments)._replace(unit=unit, weight_unit=weight_unit)
