# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``mask_points``: every ``stride``-th point (0, stride, 2 * stride, ...) as vertex cells, as Viskores' ``MaskPoints``."""

import tack
from tack.dataset.algorithms._extract import _every, _keep_points
from tack.runtime.dispatch import on_inputs_device

__all__ = ['mask_points']


@on_inputs_device
def mask_points(data, stride, fields=None):
    """Keeps every ``stride``-th point (0, stride, 2 * stride, ...) as vertex cells.

    It is Viskores' ``MaskPoints``.

    It is the point twin of ``mask``: point fields are carried and cell
    fields left behind (a vertex cell has no cell of the input).

    Parameters
    ----------
    data : DataSet
        The dataset.
    stride : int
        The step between points kept, at least 1.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.

    Returns
    -------
    DataSet
        The points kept, as vertex cells.

    Raises
    ------
    ValueError
        If ``stride`` is below 1.
    """
    if int(stride) < 1:
        raise ValueError(f"stride must be at least 1, not {stride!r}")
    flags = tack.empty((data.num_points,), tack.i32)
    if data.num_points:
        _every(flags, int(stride))
    return _keep_points(data, flags, fields)
