# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``convert``: a field, or a dataset's field or geometry, in another unit."""

import numpy as np

import tack
from tack import arrays
from tack.arrays import CartesianProduct, UniformCoordinates
from tack.dataset import units
from tack.dataset.dataset import DataSet, Field, is_field_key
from tack.runtime.dispatch import on_inputs_device

__all__ = ['convert']


@tack.kernel
def _scaled(values, out, factor, offset):
    for i in range(out.shape[0]):
        out[i] = values[i] * factor + offset


@tack.kernel
def _scaled_columns(values, out, factors, offsets):
    for i in range(len(out)):
        c = i % len(factors)
        out[i] = values[i] * factors[c] + offsets[c]


def _conversion(field, target):
    if not isinstance(field.unit, tuple) and not isinstance(target, tuple):
        return units.conversion(field.unit, target)
    source = field.component_units
    targets = target if isinstance(target, tuple) else (target,) * len(source)
    return np.asarray([units.conversion(a, b) for a, b in zip(source, targets, strict=True)]).T


def _times(values, factor, offset):
    """``values`` (any array of floating scalars or vectors) times ``factor`` plus
    ``offset``, a new array of the same element type."""
    values = arrays.materialize(values)
    out = tack.empty_like(values)
    if arrays.size_of(values):
        if np.ndim(factor) and values.layout == "soa":
            for src, dst, scale, shift in zip(values.components, out.components, factor, offset,
                                              strict=True):
                _scaled(src, dst, float(scale), float(shift))
        elif np.ndim(factor):
            dtype = arrays.dtype_of(values)
            _scaled_columns(values._scalar_view(), out._scalar_view(),
                            tack.array(factor, dtype), tack.array(offset, dtype))
        else:
            _scaled(values, out, factor, offset)
    return out


def _converted(given, target, what):
    """``given`` in ``target`` (canonical): its values scaled and offset on the
    device, or as they are where the conversion is a relabelling."""
    target = units.for_components(target, arrays.width_of(given.values) or 1)
    factor, offset = _conversion(given, target)
    return _converted_field(given, target, factor, offset, what)


def _converted_field(given, target, factor, offset, what):
    if np.all(factor == 1.0) and np.all(offset == 0.0):
        values = given.values
    elif arrays.dtype_of(given.values).numpy_dtype.kind != "f":
        raise TypeError(f"{what} holds integers, which cannot hold its values in "
                        f"{target!r}: give it floating-point values first")
    else:
        values = _times(given.values, factor, offset)
    gradient = given.gradient
    if gradient is not None and not np.all(factor == 1.0):
        sources = given.component_units
        targets = target if isinstance(target, tuple) else (target,) * len(sources)
        scales = np.broadcast_to(factor, (len(sources),))
        labels = []
        for i, label in enumerate(gradient.component_units):
            row = i // 3
            if label is not None and scales[row] != 1.0:
                old, new = units.delta(sources[row]), units.delta(targets[row])
                # Relabel an already supplied derivative by the conversion ratio.
                # Multiplying by the numerator alone is undefined for decibels.
                label = None if old is None or new is None else f"({label})*({new})/({old})"
            labels.append(label)
        # A constant offset disappears on differentiation. Each row has one
        # derivative per world axis and uses its field component's scale.
        scale = scales.repeat(3)
        gradient = _converted_field(gradient, units.for_components(labels, len(labels)),
                                    scale, np.zeros_like(scale), "the field's gradient")
    return Field(given.space, values, target, gradient=gradient, kind=given.kind)


@on_inputs_device
def convert(data, unit, field=None):
    """Converts a field, or a dataset's field or geometry, to another unit.

    A field gives a new field in the same space, its values scaled (and
    offset, as from degrees Celsius to kelvin) on the device. A supplied
    gradient scales with its field's components. A dataset gives
    a new dataset with ``field`` in ``unit``, or its geometry when ``field``
    is ``None``, the topology, sets, marks and other fields kept. Converting
    the geometry scales the origin too, in double precision on the host, so
    survey coordinates in US survey feet become metres without losing
    digits; an image stays an image and a rectilinear grid keeps its axes.

    Parameters
    ----------
    data : Field or DataSet
        The field, or the dataset.
    unit : str or sequence of str
        The unit, of the same dimensions as the field's (or the spatial
        unit), or one target unit per component in storage order.
    field : str or tuple, optional
        A dataset's field to convert, by key; the geometry by default. Not
        with a field.

    Returns
    -------
    Field or DataSet
        The converted field, or the dataset with it.

    Raises
    ------
    TypeError
        If ``field`` is given with a field, or is not a field's key; or an
        integer field's conversion is not a relabelling (``"1000*m"`` to
        ``"km"``).
    ValueError
        If ``unit`` is ``None`` or not a unit, the field's (or the positions')
        unit is unknown or of another dimension than ``unit``, or the
        positions' unit is not a length with a zero.
    KeyError
        If the dataset has no such field.

    Notes
    -----
    Positions are the dataset's to convert: converting the geometry field
    alone would leave the origin in the old unit.
    """
    from tack.dataset.algorithms._moving import _moved

    if isinstance(data, Field):
        if field is not None:
            raise TypeError("convert of a field takes no field name: give the dataset and "
                            "the name, or the field alone")
        return _converted(data, unit, "the field")
    if field is None:
        target = units.for_components(unit, 3)
        factor, offset = _conversion(data.geometry, target)
        if np.any(offset):
            raise ValueError(f"positions in {data.unit!r} are not lengths with a zero")
        values = data.geometry.values
        if isinstance(values, UniformCoordinates):
            direction = values._matrix if values.ORIENTED else None
            spacing = np.asarray(values._spacing)
            if direction is not None and np.ndim(factor):
                direction = factor[:, None] * direction
            else:
                spacing = spacing * factor
            moved = UniformCoordinates(values.dims, np.asarray(values._origin) * factor,
                                       spacing, direction,
                                       dtype=values.scalar_dtype, device=data.device)
        elif isinstance(values, CartesianProduct):
            axes = [arrays.to_host(axis).astype(np.float64).reshape(-1) * scale for axis, scale
                    in zip((values.xs, values.ys, values.zs), np.broadcast_to(factor, (3,)))]
            moved = CartesianProduct(*axes, dtype=values.scalar_dtype, device=data.device)
        else:
            moved = _times(values, factor, offset)
        out = _moved(data, moved)
        out._geometry = Field(out.geometry.space, out.geometry.values, target)
        out.origin = np.asarray(data.origin) * factor
        return out
    if not is_field_key(field):
        raise TypeError(f"convert takes a field's name (or name and space), not {field!r}")
    if field not in data.fields:
        raise KeyError(f"no field {field!r}: the dataset has "
                       f"{', '.join(map(repr, data.fields)) or 'none'}")
    fields = dict(data.fields)
    fields[data.fields.key_of(field)] = _converted(data.fields[field], unit,
                                                   f"field {field!r}")
    from tack.dataset.ghosts import keep_marks

    return keep_marks(data, DataSet(data.topology, data.geometry, fields=fields,
                                    sets=dict(data.sets)))
