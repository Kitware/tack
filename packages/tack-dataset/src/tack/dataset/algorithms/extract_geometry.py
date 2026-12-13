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
def extract_geometry(data, function, inside=True, boundary=False, fields=None, level=None,
                     level_field=False):
    """Extracts the whole cells inside, or outside, an implicit function's region.

    Cells are not split -- that is clip. Points are compacted and fields
    carried, as by ``threshold``. Of an ``AMRDataSet``, it runs over the box
    set (``amr.box_set()``, or one ``level``'s): the boxes' cells, refined
    cells left out, as each box gives them.

    Parameters
    ----------
    data : DataSet or AMRDataSet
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
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.
    level_field : bool, optional
        Of an ``AMRDataSet``, whether to give each output cell its level, a
        cell field ``level`` (default false).

    Returns
    -------
    DataSet or PartitionedDataSet
        The cells kept. Of an ``AMRDataSet``, one dataset; over MPI ranks one
        a rank.

    Raises
    ------
    ValueError
        If ``level`` or ``level_field`` is given for a dataset that is not an
        ``AMRDataSet``.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(extract_geometry, data, None, (function, inside, boundary), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")

    values = implicit_values(data, function)
    if inside:
        return threshold(data, values, -np.inf, 0.0, all_points=not boundary, fields=fields)
    # Outside is what is not inside, exactly: all points above zero is no point at
    # or below it, and some point above is not all at or below.
    keep = _threshold_flags(data, values, -np.inf, 0.0, all_points=boundary)
    _complement(keep)
    return _keep_cells(data, keep, fields)
