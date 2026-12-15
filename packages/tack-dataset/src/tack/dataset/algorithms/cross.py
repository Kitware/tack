# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``cross``: ``a x b`` at every value of two 3-vector fields in one space."""

import tack
from tack import arrays
from tack.arrays import materialize, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field, _same_dtype, _same_space, _vectors
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['cross']


@tack.kernel
def _crosses(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i].cross(b[i])


@on_inputs_device
def cross(data, a, b, level=None):
    """Computes ``a x b`` at every value of two 3-vector fields.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    a : Field or str or tuple
        The first field, or its key (by name on an ``AMRDataSet``).
    b : Field or str or tuple
        The second field, of ``a``'s dtype and space (``tack.arrays.Cast``
        converts one first).
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Field
        A 3-vector field in the fields' space and dtype, its unit the product
        of theirs, by its SI name where it has one.

    Raises
    ------
    TypeError
        If a field is not of 3-vectors, or the two differ in type.
    ValueError
        If the fields are in different spaces, or ``level`` is given
        for a dataset that is not an ``AMRDataSet``.

    Notes
    -----
    Of an ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or
    one ``level``'s): every box at once, each box's own, bit for bit; a field
    result is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [n for n in (a, b) if isinstance(n, str)], level)
    a = _field(data, a, uniform_for="cross")
    b = _field(data, b, uniform_for="cross")
    space, n = _same_space(a, b)
    if width_of(a.values) != 3 or width_of(b.values) != 3:
        raise TypeError("cross takes two 3-vector fields")
    _same_dtype("cross", a, b)
    out = _vectors(n, arrays.dtype_of(a.values))
    if n:
        _crosses(materialize(a.values), materialize(b.values), out)
    return Field(space, out, units.named(units.derived(a.unit, b.unit)))
