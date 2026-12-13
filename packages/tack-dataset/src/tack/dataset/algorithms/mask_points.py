# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``mask_points``: every ``stride``-th point (0, stride, 2 * stride, ...) as vertex cells, as Viskores' ``MaskPoints``."""

import tack
from tack.dataset.algorithms._extract import _every, _select_points
from tack.runtime.dispatch import on_inputs_device

__all__ = ['mask_points']


@on_inputs_device
def mask_points(data, stride, fields=None, level=None, level_field=False):
    """Keeps every ``stride``-th point (0, stride, 2 * stride, ...) as vertex cells.

    It is Viskores' ``MaskPoints``.

    It is the point twin of ``mask``: point fields are carried and cell
    fields left behind (a vertex cell has no cell of the input). Of an
    ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or one
    ``level``'s): every ``stride``-th point of the set, its boxes' points end
    to end -- not of each box.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    stride : int
        The step between points kept, at least 1.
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
    ValueError
        If ``stride`` is below 1, or ``level`` or ``level_field`` is given for
        a dataset that is not an ``AMRDataSet``.
    """
    return _select_points(data, _stride_flags, (stride,), fields, level, level_field)


def _stride_flags(data, stride):
    if int(stride) < 1:
        raise ValueError(f"stride must be at least 1, not {stride!r}")
    flags = tack.empty((data.num_points,), tack.i32)
    if data.num_points:
        _every(flags, int(stride))
    return flags
