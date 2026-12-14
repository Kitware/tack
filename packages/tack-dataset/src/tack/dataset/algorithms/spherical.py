# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``spherical``: the geometry's Cartesian positions as spherical ``(r, theta, phi)`` -- ``theta`` from the z axis, ``phi`` in ``[0, 2pi)`` -- or back with ``inverse``, as Viskores' SphericalCoordinateTransform."""

from tack.dataset.algorithms._moving import _from_spherical, _recoordinate, _to_spherical
from tack.runtime.dispatch import on_inputs_device

__all__ = ['spherical']


@on_inputs_device
def spherical(data, inverse=False, fields=None):
    """Gives the geometry's Cartesian positions as spherical ``(r, theta, phi)``, or back.

    It is Viskores' SphericalCoordinateTransform.

    ``theta`` is from the z axis, ``phi`` in ``[0, 2pi)``. The positions are
    the world's (the origin added).

    Parameters
    ----------
    data : DataSet
        The dataset.
    inverse : bool, optional
        Whether to convert spherical positions back to Cartesian (default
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
    return _recoordinate(data, _from_spherical if inverse else _to_spherical, fields)
