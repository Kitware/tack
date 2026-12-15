# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``dot``: ``a . b`` at every value of two vector fields of one width and space."""

import tack
from tack import arrays
from tack.arrays import materialize, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field, _same_dtype, _same_space, _scalars
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['dot']


@tack.kernel
def _dots(a, b, out):
    for i in range(out.shape[0]):
        out[i] = a[i].dot(b[i])


@on_inputs_device
def dot(data, a, b, level=None):
    """Computes ``a . b`` at every value of two vector fields.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    a : Field or str or tuple
        The first field, or its key (by name on an ``AMRDataSet``).
    b : Field or str or tuple
        The second field, of ``a``'s width, dtype and space
        (``tack.arrays.Cast`` converts one first).
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Field
        A scalar field in the fields' space and dtype, its unit the product of
        theirs, by its SI name where it has one (``"N"`` times ``"m"`` is
        ``"J"``).

    Raises
    ------
    TypeError
        If the fields are not vectors of one width, or differ in type.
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
    a = _field(data, a, uniform_for="dot")
    b = _field(data, b, uniform_for="dot")
    space, n = _same_space(a, b)
    if not width_of(a.values) or width_of(a.values) != width_of(b.values):
        raise TypeError("dot takes two vector fields of one width")
    _same_dtype("dot", a, b)
    out = _scalars(n, arrays.dtype_of(a.values))
    if n:
        _dots(materialize(a.values), materialize(b.values), out)
    return Field(space, out, units.named(units.derived(a.unit, b.unit)))
