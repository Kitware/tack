# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_points``: the points inside ``function``'s region (at or below zero), or outside it (above), as vertex cells. Needs an ``H1`` geometry: one position per point."""

import numpy as np

from tack.dataset.algorithms._extract import _complement, _point_flags, _select_points
from tack.dataset.algorithms.implicit_values import implicit_values
from tack.dataset.carry import _point_values
from tack.dataset.spaces import H1
from tack.runtime.dispatch import on_inputs_device

__all__ = ['extract_points']


@on_inputs_device
def extract_points(data, function, inside=True, fields=None, level=None,
                   level_field=False):
    """The points inside ``function``'s region (at or below zero), or outside it
    (above), as vertex cells. Needs an ``H1`` geometry: one position per point.

    The point twin of ``extract_geometry``: the points as vertex cells, with point fields
    carried and cell fields left behind (a vertex cell has no cell of the input).

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s): each
    box's points, as the boxes give them (a point on a face boxes share, each box's);
    one dataset (one a rank over MPI). With ``level_field=True``, the cell field
    ``level`` gives each output vertex the level of its source box.
    """
    return _select_points(data, _inside, (function, inside), fields, level, level_field)


def _inside(data, function, inside):
    if not isinstance(data.geometry.space, H1):
        raise TypeError("extract_points needs an H1 geometry: one position per point")
    values = _point_values(implicit_values(data, function).values, data.num_points)
    # Outside is what is not inside: "above zero" as a range would need a bound
    # between zero and the smallest positive value, which f32 kernels (and GPUs
    # that flush denormals) do not keep.
    flags = _point_flags(data, values, -np.inf, 0.0)
    if not inside:
        _complement(flags)
    return flags
