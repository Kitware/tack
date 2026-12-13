# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``mask``: every ``stride``-th cell (0, stride, 2 * stride, ...), as Viskores' ``Mask``."""

import tack
from tack.dataset.algorithms._extract import _every, _keep_cells
from tack.runtime.dispatch import on_inputs_device

__all__ = ['mask']


@on_inputs_device
def mask(data, stride, fields=None):
    """Keeps every ``stride``-th cell (0, stride, 2 * stride, ...), as Viskores' ``Mask``.

    Only the points they use are kept, and fields carry as ``threshold``
    carries them. ``mask_points`` is its point twin.

    Parameters
    ----------
    data : DataSet
        The dataset.
    stride : int
        The step between cells kept, at least 1.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.

    Returns
    -------
    DataSet
        The cells kept.

    Raises
    ------
    ValueError
        If ``stride`` is below 1.
    """
    if int(stride) < 1:
        raise ValueError(f"stride must be at least 1, not {stride!r}")
    keep = tack.empty((data.num_cells,), tack.i32)
    if data.num_cells:
        _every(keep, int(stride))
    return _keep_cells(data, keep, fields)
