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
    """The points inside ``function``'s region (at or below zero), or outside it
    (above), as vertex cells. Needs an ``H1`` geometry: one position per point.

    The point twin of ``extract_geometry``: the points as vertex cells, with point fields
    carried and cell fields left behind (a vertex cell has no cell of the input).

    Of an ``AMRDataSet``, over its box set (``amr.box_set()``, or one ``level``'s): each
    box's points, as the boxes give them (a point on a face boxes share, each box's);
    one dataset (one a rank over MPI), each point's level on request
    (``level_field=True``).
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.contour import _of_hierarchy

        return _of_hierarchy(_with_levels if level_field else extract_points, data, None,
                             (function, inside), fields, level, level_field)
    if level is not None or level_field:
        raise ValueError("level and level_field are for an AMRDataSet")
    return _extracted(data, function, inside, fields)


def _with_levels(data, function, inside=True, fields=None):
    """``extract_points`` of a hierarchy's box set ``data`` (``level_field``): each
    vertex's level a cell field ``level``, its point's box's."""
    return _extracted(data, function, inside, fields, levels=True)


def _extracted(data, function, inside, fields, levels=False):
    if not isinstance(data.geometry.space, H1):
        raise TypeError("extract_points needs an H1 geometry: one position per point")
    values = _point_values(implicit_values(data, function).values, data.num_points)
    # Outside is what is not inside: "above zero" as a range would need a bound
    # between zero and the smallest positive value, which f32 kernels (and GPUs
    # that flush denormals) do not keep.
    flags = _point_flags(data, values, -np.inf, 0.0)
    if not inside:
        _complement(flags)
    return _keep_points(data, flags, fields, levels)
