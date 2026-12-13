# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``flow_quantities``: divergence, vorticity and the Q-criterion from the gradient of a 3-vector field (``gradients`` of it: 9 values per entity), in the gradient's space, as VTK's vtkGradientFilter and Viskores' Gradient compute them: a ``FlowQuantities`` of the three fields."""

from typing import NamedTuple

import tack
from tack import arrays
from tack.arrays import materialize, size_of, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field
from tack.dataset.dataset import Field
from tack.runtime.dispatch import on_inputs_device

__all__ = ['FlowQuantities', 'flow_quantities']


@tack.kernel
def _flow_quantities(g, divergence, vorticity, q):
    for i in range(divergence.shape[0]):
        J = g[i]
        divergence[i] = J[0] + J[4] + J[8]
        vorticity[i] = [J[7] - J[5], J[2] - J[6], J[3] - J[1]]
        # Q = (|rotation|^2 - |strain|^2) / 2 = -tr(J J) / 2, as VTK computes it.
        q[i] = (-0.5 * (J[0] * J[0] + J[4] * J[4] + J[8] * J[8])
                - (J[1] * J[3] + J[2] * J[6] + J[5] * J[7]))


class FlowQuantities(NamedTuple):
    """Holds ``flow_quantities``' fields, each in the gradient's space.

    Parameters
    ----------
    divergence : Field
        The divergence, a scalar.
    vorticity : Field
        The vorticity, a 3-vector.
    q_criterion : Field
        The Q-criterion, a scalar.
    """

    divergence: Field
    vorticity: Field
    q_criterion: Field


@on_inputs_device
def flow_quantities(data, gradient, level=None):
    """Computes divergence, vorticity and the Q-criterion from a 3-vector field's gradient.

    They are computed as VTK's vtkGradientFilter and Viskores' Gradient
    compute them.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    gradient : Field or str or tuple
        The gradient (``gradients`` of a 3-vector field: 9 values per entity),
        or its key; by name on an ``AMRDataSet``, one ``with_field`` put there.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    FlowQuantities
        ``(divergence, vorticity, q_criterion)``, in the gradient's space.

    Raises
    ------
    TypeError
        If the gradient does not have 9 values per entity.
    ValueError
        If ``level`` is given for a dataset that is not an ``AMRDataSet``.

    Notes
    -----
    Of an ``AMRDataSet``, it runs over the box set (``amr.box_set()``, or
    one ``level``'s): every box at once, each box's own, bit for bit; a field
    result is on the set, which ``amr.with_field`` puts on the boxes.
    """
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [gradient] if isinstance(gradient, str) else [], level)
    gradient = _field(data, gradient)
    if width_of(gradient.values) != 9:
        raise TypeError("flow_quantities takes the gradient of a 3-vector field (9 values)")
    n = size_of(gradient.values)
    dtype = arrays.dtype_of(gradient.values)
    divergence = tack.empty((n,), dtype)
    vorticity = tack.empty((n,), tack.vec(3, dtype))
    q = tack.empty((n,), dtype)
    if n:
        _flow_quantities(materialize(gradient.values), divergence, vorticity, q)
    unit = gradient.unit
    return FlowQuantities(Field(gradient.space, divergence, unit),
                          Field(gradient.space, vorticity, unit),
                          Field(gradient.space, q, units.derived((unit, 2))))
