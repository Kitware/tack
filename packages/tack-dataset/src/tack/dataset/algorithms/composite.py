# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``composite``: scalar fields of one space as the components of one vector field (Viskores' CompositeVectors), in the order given."""

import tack
from tack import arrays
from tack.arrays import width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field, _same_dtype, _same_space, _vectors
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['composite']


@tack.kernel
def _set_component(values, component, out):
    for i in range(len(values)):
        out[i][component] = values[i]


@on_inputs_device
def composite(data, *fields):
    """Makes scalar fields of one space the components of one vector field.

    It is Viskores' CompositeVectors.

    Parameters
    ----------
    data : DataSet
        The dataset.
    *fields : Field or str or tuple
        The scalar fields, at least two, in component order, all in one
        space and one unit (an unknown one is not checked).

    Returns
    -------
    Field
        The vector field, in the fields' space and unit.

    Raises
    ------
    ValueError
        If fewer than two fields are given, or they are in different spaces
        or known units.
    TypeError
        If a field is not scalar, or their types differ.
    """
    fields = [_field(data, f) for f in fields]
    if len(fields) < 2:
        raise ValueError("composite takes at least two scalar fields")
    space, n = _same_space(*fields)
    if any(width_of(f.values) for f in fields):
        raise TypeError("composite takes scalar fields")
    _same_dtype("composite", *fields)
    unit = units.common("composite's fields", [f.unit for f in fields])
    out = _vectors(n, arrays.dtype_of(fields[0].values), len(fields))
    for k, f in enumerate(fields):
        if n:
            _set_component(f.values, k, out)
    return Field(space, out, unit)
