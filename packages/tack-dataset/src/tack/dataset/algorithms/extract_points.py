# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_points``: the points inside ``function``'s region (at or below zero), or outside it (above), as vertex cells. Needs an ``H1`` geometry: one position per point."""

import numpy as np

from tack.dataset.algorithms._extract import _complement, _keep_points, _point_flags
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
        Of an ``AMRDataSet``, whether to give each output point its level, a
        point field ``level`` (default false).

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
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(extract_points, data, None, (function, inside), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")

    if not isinstance(data.geometry.space, H1):
        raise TypeError("extract_points needs an H1 geometry: one position per point")
    values = _point_values(implicit_values(data, function).values, data.num_points)
    # Outside is what is not inside: "above zero" as a range would need a bound
    # between zero and the smallest positive value, which f32 kernels (and GPUs
    # that flush denormals) do not keep.
    flags = _point_flags(data, values, -np.inf, 0.0)
    if not inside:
        _complement(flags)
    return _keep_points(data, flags, fields)
