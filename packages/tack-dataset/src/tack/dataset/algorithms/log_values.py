# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``log_values``: the logarithm of a scalar field in ``base`` (e, 2, 10, or any), values below ``min_value`` -- by default the smallest positive normal float, as in Viskores' LogValues -- taken as ``min_value``."""

import math

import numpy as np

import tack
from tack.arrays import size_of, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _converted, _field, _floating_dtype, _scalars
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['log_values']


@tack.kernel
def _logs(values, scale, smallest, out):
    for i in range(out.shape[0]):
        out[i] = log(max(values[i], smallest)) * scale


@on_inputs_device
def log_values(data, field, base=math.e, min_value=None, level=None):
    """Computes the logarithm of a scalar field, as Viskores' LogValues.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    field : Field or str or tuple
        A scalar field, or its key (by name on an ``AMRDataSet``): a pure
        number (``"dimensionless"``) or of unknown unit.
    base : float, optional
        The base (default e): 2, 10, or any positive number but 1.
    min_value : float, optional
        The least value taken: values below it are taken as it. By default the
        smallest positive normal float, as in Viskores.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Field
        The logarithms, floating-point, in the field's space.

    Raises
    ------
    TypeError
        If the field is not scalar.
    ValueError
        If the field has a unit with dimensions or a scale (a logarithm of
        metres is refused), the base is not positive or is 1, or
        ``level`` is given for a dataset that is not an ``AMRDataSet``.

    Notes
    -----
    Of an ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or
    one ``level``'s): every box at once, each box's own, bit for bit; a field
    result is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [field] if isinstance(field, str) else [], level)
    field = _field(data, field)
    if width_of(field.values):
        raise TypeError("log_values takes a scalar field")
    unit = units.dimensionless_or_none("log_values", field.unit)
    if not base > 0 or base == 1:
        raise ValueError(f"no logarithm in base {base}")
    dtype = _floating_dtype(field.values)
    if min_value is None:
        min_value = float(np.finfo(dtype.numpy_dtype).tiny)
    n = size_of(field.values)
    out = _scalars(n, dtype)
    if n:
        _logs(_converted(field.values, dtype), 1.0 / math.log(base), float(min_value), out)
    return Field(field.space, out, unit)
