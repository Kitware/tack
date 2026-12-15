# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``implicit_values``: an implicit function (``tack.dataset.implicit``) at the geometry's values: a field in the geometry's space, negative inside the function's region. On an ``H1`` geometry that is one value per point."""

import tack
from tack import arrays
from tack.arrays import size_of
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['implicit_values']


@tack.kernel
def _implicit_values(positions, function, out):
    for i in range(out.shape[0]):
        out[i] = function.value(positions[i])


@on_inputs_device
def implicit_values(data, function, level=None):
    """Evaluates an implicit function at the geometry's values.

    The function is in world positions, taken relative to the dataset's
    origin in double precision.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    function : implicit function
        ``tack.dataset.implicit``'s (``Plane``, ``Sphere``, ``Box``, ...).
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Field
        A field in the geometry's space and type, negative inside the
        function's region; on an ``H1`` geometry one value per point.

    Raises
    ------
    ValueError
        If ``level`` is given for a dataset that is not an ``AMRDataSet``.

    Notes
    -----
    Of an ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or
    one ``level``'s): every box at once, each box's own, bit for bit; a field
    result is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [], level)
    from tack.dataset.implicit import _value_unit, relative_to

    # A plane may measure just one axis of a space-time geometry.
    unit = _value_unit(function, data.unit) if isinstance(data.unit, tuple) else None
    positions = data.geometry.values             # an image's computed as they are read
    n = size_of(data.geometry.values)
    dtype = arrays.dtype_of(data.geometry.values)
    out = tack.empty((n,), dtype)
    # A function holding arrays (Planes) gives a copy at the data's precision and
    # on its device; the others hold Python numbers, which take it anyway.
    function = relative_to(function, data.origin)    # the geometry's values are relative
    matching = getattr(type(function), "_matching", None)
    if matching is not None:
        function = matching(function, dtype, data.device)
    if n:
        _implicit_values(positions, function, out)
    return Field(data.geometry.space, out, unit)
