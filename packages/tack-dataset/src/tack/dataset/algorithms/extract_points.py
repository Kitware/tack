# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_points``: the points inside ``function``'s region (at or below zero), or outside it (above), as vertex cells. Needs an ``H1`` geometry: one position per point."""

import numpy as np

import tack
from tack import arrays
from tack.arrays import _Implicit, _metadata
from tack.dataset.algorithms._extract import _complement, _point_flags, _select_points
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.carry import _point_values
from tack.dataset.spaces import H1
from tack.runtime.dispatch import on_inputs_device

__all__ = ['extract_points']


@on_inputs_device
def extract_points(data, function, inside=True, fields=None, level=None,
                   level_field=False):
    """Extracts the points inside, or outside, an implicit function's region, as vertex cells.

    It is the point twin of ``extract_geometry``: point fields are carried and
    cell fields left behind (a vertex cell has no cell of the input). Of an
    ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or one
    ``level``'s): each box's points, as the boxes give them (a point on a face
    boxes share, each box's).

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset, with an ``H1`` geometry: one position per point.
    function : implicit function
        The region, at or below zero.
    inside : bool, optional
        Whether to keep the points at or below zero (default true), or above.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.
    level_field : bool, optional
        Of an ``AMRDataSet``, whether to give each output vertex the level of
        its source box, a cell field ``level`` (default false).

    Returns
    -------
    DataSet or PartitionedDataSet
        The points kept, as vertex cells. Of an ``AMRDataSet``, one dataset;
        over MPI ranks one a rank.

    Raises
    ------
    TypeError
        If the geometry is not ``H1``.
    ValueError
        If ``level`` or ``level_field`` is given for a dataset that is not an
        ``AMRDataSet``.
    """
    return _select_points(data, _inside, (function, inside), fields, level, level_field)


def _inside(data, function, inside):
    """A flag a point, 1 for those kept, a byte each: the function evaluated at each
    point by one launch (`_InsideF32`, `_InsideF64`), with no value stored a point.
    The flags are then read twice, to count the kept points by chunks and to write
    them: reading them as bytes is quicker than evaluating the function twice (an
    image of 8M points: 10 ms against 19, and 11 for the values stored)."""
    from tack.dataset.implicit import _matched, relative_to

    if not isinstance(data.geometry.space, H1):
        raise TypeError("extract_points needs an H1 geometry: one position per point")
    positions = data.geometry.values             # an image's computed as they are read
    dtype = arrays.dtype_of(positions)
    kind = _BELOW.get(dtype)
    if kind is None:
        return _stored_flags(data, function, inside)
    # As implicit_values evaluates it: relative to the data's origin, at its precision.
    function = _matched(relative_to(function, data.origin), dtype, data.device)
    flags = tack.empty((data.num_points,), tack.u8)
    if data.num_points:
        _store_flags(kind(positions, function, inside, data.num_points, dtype, data.device),
                     flags)
    return flags


@tack.kernel
def _store_flags(flags, out):
    for i in range(out.shape[0]):
        out[i] = tack.u8(flags[i])


@tack.device_class
class _Inside(_Implicit):
    """1 at a point at or below zero (``inside``), or else above it or NaN: the
    function's value at the point, rounded to the positions' type as
    ``implicit_values`` stores it, compared as ``_point_flags`` compares it. An
    implicit array, computed where it is read."""

    def __init__(self, positions, function, inside, n, dtype, device):
        self.positions = positions
        self.function = function
        self.inside = 1 if inside else 0
        # Unread: it makes the kernel's float scalars the positions' type, as
        # implicit_values' output array makes them.
        self.precision = tack.empty((1,), dtype, device=device)
        _metadata(self, n, None, tack.i32)

    @tack.func
    def get(self, i):
        below = self.below(i)
        return below if self.inside == 1 else 1 - below


@tack.device_class
class _InsideF32(_Inside):
    @tack.func
    def below(self, i):
        return 1 if tack.f32(self.function.value(self.positions[i])) <= 0.0 else 0


@tack.device_class
class _InsideF64(_Inside):
    @tack.func
    def below(self, i):
        return 1 if tack.f64(self.function.value(self.positions[i])) <= 0.0 else 0


_BELOW = {tack.f32: _InsideF32, tack.f64: _InsideF64}


def _stored_flags(data, function, inside):
    """``_inside``'s flags stored, from the function's values at the points."""
    values = _point_values(implicit_values(data, function).values, data.num_points)
    # Outside is what is not inside: "above zero" as a range would need a bound
    # between zero and the smallest positive value, which f32 kernels (and GPUs
    # that flush denormals) do not keep.
    flags = _point_flags(data, values, -np.inf, 0.0)
    if not inside:
        _complement(flags)
    return flags
