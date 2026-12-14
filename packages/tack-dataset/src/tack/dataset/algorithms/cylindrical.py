# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``cylindrical``: the geometry's Cartesian positions as cylindrical ``(r, theta, z)``, or back with ``inverse`` -- Viskores' CylindricalCoordinateTransform: ``theta`` from ``asin(y / r)``, in ``[-pi/2, 3pi/2)``."""

from tack.dataset.algorithms._moving import _from_cylindrical, _recoordinate, _to_cylindrical
from tack.runtime.dispatch import on_inputs_device

__all__ = ['cylindrical']


@on_inputs_device
def cylindrical(data, inverse=False, fields=None):
    """Gives the geometry's Cartesian positions as cylindrical ``(r, theta, z)``, or back.

    It is Viskores' CylindricalCoordinateTransform.

    ``theta`` is from ``asin(y / r)``, in ``[-pi/2, 3pi/2)``. The positions
    are the world's (the origin added).

    Parameters
    ----------
    data : DataSet
        The dataset.
    inverse : bool, optional
        Whether to convert cylindrical positions back to Cartesian (default
        false).
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.

    Returns
    -------
    DataSet
        The dataset on the new positions, its origin zero and its spatial
        unit unknown, an angle and lengths being no one unit.
    """
    return _recoordinate(data, _from_cylindrical if inverse else _to_cylindrical, fields)
