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
def extract_points(data, function, inside=True, fields=None):
    """Extracts the points inside, or outside, an implicit function's region, as vertex cells.

    It is the point twin of ``extract_geometry``: point fields are carried and
    cell fields left behind (a vertex cell has no cell of the input).

    Parameters
    ----------
    data : DataSet
        The dataset, with an ``H1`` geometry: one position per point.
    function : implicit function
        The region, at or below zero.
    inside : bool, optional
        Whether to keep the points at or below zero (default true), or above.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.

    Returns
    -------
    DataSet
        The points kept, as vertex cells.

    Raises
    ------
    TypeError
        If the geometry is not ``H1``.
    """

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
