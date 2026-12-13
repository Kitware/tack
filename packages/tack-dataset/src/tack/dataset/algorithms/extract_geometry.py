# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_geometry``: the whole cells inside ``function``'s region (all their points at or below zero), or, with ``inside=False``, outside it (all above); with ``boundary``, also the cells it cuts (some point on the kept side). Cells are not split -- that is clip. Points are compacted and fields carried, as by ``threshold``."""

import numpy as np

from tack.dataset.algorithms._extract import _complement, _keep_cells
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.algorithms.threshold import _threshold_flags, threshold
from tack.runtime.dispatch import on_inputs_device

__all__ = ['extract_geometry']


@on_inputs_device
def extract_geometry(data, function, inside=True, boundary=False, fields=None):
    """Extracts the whole cells inside, or outside, an implicit function's region.

    Cells are not split -- that is clip. Points are compacted and fields
    carried, as by ``threshold``.

    Parameters
    ----------
    data : DataSet
        The dataset.
    function : implicit function
        The region, at or below zero (``tack.dataset.implicit``, or VTK's
        through the interop).
    inside : bool, optional
        Whether to keep the cells with all their points at or below zero
        (default true), or those with all above.
    boundary : bool, optional
        Whether to keep the cells the function cuts too, with some point on
        the kept side (default false).
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.

    Returns
    -------
    DataSet
        The cells kept.
    """

    values = implicit_values(data, function)
    if inside:
        return threshold(data, values, -np.inf, 0.0, all_points=not boundary, fields=fields)
    # Outside is what is not inside, exactly: all points above zero is no point at
    # or below it, and some point above is not all at or below.
    keep = _threshold_flags(data, values, -np.inf, 0.0, all_points=boundary)
    _complement(keep)
    return _keep_cells(data, keep, fields)
