# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``magnitude``: each vector's length (Viskores' VectorMagnitude)."""

import tack
from tack.arrays import size_of, width_of
from tack.dataset.algorithms._common import _converted, _field, _floating_dtype, _scalars
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['magnitude']


@tack.kernel
def _magnitudes(values, out):
    for i in range(out.shape[0]):
        out[i] = values[i].norm()


@on_inputs_device
def magnitude(data, field, level=None):
    """Computes each vector's length, as Viskores' VectorMagnitude.

    The values convert to f32 first, or stay f64, so integer vectors give
    floating-point lengths.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    field : Field or str or tuple
        A vector field, or its key (by name on an ``AMRDataSet``).
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Field
        A scalar field in the space and unit of ``field``.

    Raises
    ------
    TypeError
        If the field is not a vector field.
    ValueError
        If ``level`` is given for a dataset that is not an ``AMRDataSet``.

    Notes
    -----
    Of an ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or
    one ``level``'s): every box at once, each box's own, bit for bit; a field
    result is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [field] if isinstance(field, str) else [], level)
    field = _field(data, field, uniform_for="magnitude")
    if not width_of(field.values):
        raise TypeError("magnitude takes a vector field")
    n = size_of(field.values)
    dtype = _floating_dtype(field.values)
    out = _scalars(n, dtype)
    if n:
        _magnitudes(_converted(field.values, dtype), out)
    return Field(field.space, out, field.unit)
