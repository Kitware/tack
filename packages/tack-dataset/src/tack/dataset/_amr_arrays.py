# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A hierarchy from its boxes' indices and one array a field (``AMRDataSet.from_arrays``).

A reader or a simulation that has arrays needs no ``DataSet`` a box: what it gives is
nearly the table a hierarchy is kept as (``_box_store``), which is made here directly.
With ``leaves``, the boxes missing under them are added as ``from_leaves`` adds them
(``_amr_leaves``), which takes room between the levels' values, so the arrays are copied."""

import math

import numpy as np

import tack
from tack import arrays
from tack.dataset import ids, views
from tack.dataset import kinds as _kinds
from tack.dataset import units as _units
from tack.dataset._box_store import BoxStore, StoredField
from tack.dataset.dataset import DataSet, _kind_problem, _split_key, field_label
from tack.dataset.spaces import H1, Constant
from tack.runtime.dispatch import as_device, backend_of, same_device

__all__ = ["build"]

_ON = {Constant: "cells", H1: "points"}


def _numbers(what, given, d):
    """``given``, ``d`` or three finite numbers, as an array of three; axes past ``d`` 0."""
    try:
        values = np.asarray(given, np.float64).reshape(-1)
    except (TypeError, ValueError):
        values = np.zeros(0)
    if values.size not in (d, 3) or not np.isfinite(values).all():
        raise ValueError(f"{what} is a finite number per axis ({d}), not {given!r}")
    out = np.zeros(3)
    out[:values.size] = values
    return out


def _level_boxes(level, given, d):
    """A level's boxes, ``(n, 2, 3)`` with ``[0, 1)`` on the axes past ``d``."""
    boxes = np.asarray(given)
    if boxes.size == 0:
        return np.zeros((0, 2, 3), np.int64)
    if boxes.ndim != 3 or boxes.shape[1] != 2 or boxes.shape[2] not in (d, 3) or \
            boxes.dtype.kind not in "iu":
        raise ValueError(f"level {level}'s boxes are an (n, 2, {d}) integer array of cell-index "
                         f"boxes [lo, hi), not {boxes.dtype} of shape {boxes.shape}")
    out = np.zeros((len(boxes), 2, 3), np.int64)
    out[:, 1] = 1
    out[:, :, :boxes.shape[2]] = boxes
    if (out[:, 0, d:] != 0).any() or (out[:, 1, d:] != 1).any():
        raise ValueError(f"level {level}'s boxes extend along an axis the spacing does not have: "
                         f"give a spacing per axis, or [0, 1) on the others")
    empty = (out[:, 0] >= out[:, 1]).any(axis=1)
    if empty.any():
        k = int(np.flatnonzero(empty)[0])
        raise ValueError(f"box {k} of level {level} has no cells: "
                         f"{boxes[k].tolist()} is not [lo, hi) with lo < hi")
    return out


def _by_field(what, given, stored):
    """``given`` (``units`` or ``kinds``), by a field's key, as a list for the fields
    ``(name, space)`` in ``stored``; a name alone is every field of that name."""
    out = [None] * len(stored)
    for key, value in (given or {}).items():
        name, space = _split_key(key)
        found = [i for i, (n, s) in enumerate(stored) if n == name and space in (None, s)]
        if not found:
            raise KeyError(f"{what} names {field_label(key)!r}, which is no field given: "
                           f"{', '.join(repr(n) for n, _ in stored) or 'none'}")
        for i in found:
            out[i] = value
    return out


def _one_array(values):
    """``values`` as one stored 1-D array of elements: itself (a view of it) where it is
    stored so, else a copy."""
    if not isinstance(values, tack.Array):
        values = arrays._computed(values)
    if values.layout != "aos":
        values = tack.array(values, layout="aos")
    return values if values.ndim == 1 else values.reshape(-1)


def _stored_fields(fields, counts, units, kinds):
    """The table's fields, of the arrays given; ``counts`` this rank's cells and points."""
    given = []
    for key, values in (fields or {}).items():
        name, space = _split_key(key)
        space = Constant if space is None else space
        if space not in _ON:
            raise TypeError(f"from_arrays takes fields on cells (a name, or (name, td.Constant)) "
                            f"and points ((name, td.H1)), not {field_label(key)!r}")
        if (name, space) in [entry[:2] for entry in given]:
            raise ValueError(f"two fields {name!r} would be on {_ON[space]}")
        views.storage(values)                       # refuses what is not an array
        given.append((name, space, values))
    stored = [entry[:2] for entry in given]
    units, kinds = _by_field("units", units, stored), _by_field("kinds", kinds, stored)
    out = []
    for (name, space, values), unit, kind in zip(given, units, kinds):
        on = _ON[space]
        if arrays.size_of(values) != counts[on]:
            other = "points" if on == "cells" else "cells"
            hint = ""
            if arrays.size_of(values) == counts[other]:
                hint = (f", and {counts[other]} {other}: give the field as "
                        f"({name!r}, td.{'H1' if other == 'points' else 'Constant'})")
            raise ValueError(f"field {name!r} has {arrays.size_of(values)} values; this rank's "
                             f"boxes have {counts[on]} {on}{hint}")
        unit = _units.for_components(unit, arrays.width_of(values) or 1)
        kind = _kinds.coerce(kind)
        problem = _kind_problem(kind, space.__name__, values, unit)
        if problem is not None:
            raise ValueError(f"field {name!r}: {problem}")
        out.append(StoredField(name, space, on, unit, kind, [_one_array(values)]))
    return out


def _target(fields, device):
    """The device of the arrays given, which is ``device`` if that is given."""
    found = same_device("AMRDataSet.from_arrays()", list((fields or {}).values()))
    target = as_device(found if device is None and found is not None else backend_of(device))
    if found is not None and found.memory_domain != target._backend.memory_domain:
        raise ValueError(f"from_arrays was asked for device {target} and given arrays on "
                         f"{as_device(found)}: copy them there first (a.to_device(...))")
    return target


def _frame(origin, unit, time, time_unit):
    """The boxes' ``DataSet._frame``, checked as a ``DataSet`` checks it."""
    checked = DataSet.__new__(DataSet)
    checked.origin, checked.time, checked.time_unit = origin, time, time_unit
    return {"origin": checked.origin, "unit": _units.for_components(unit, 3),
            "time": checked.time, "time_unit": checked.time_unit}


def _with_room(values, sizes, starts, total):
    """A new array of ``total`` elements with ``values``' stretches of ``sizes`` from
    ``starts``: each level's, with room after it for the boxes added."""
    whole = tack.empty((total,), values.dtype)
    ends = np.cumsum(sizes).tolist()
    parts = [(values[end - n:end], at) for n, end, at in zip(sizes, ends, starts) if n]
    arrays._copy_runs([part for part, _ in parts], [at for _, at in parts], whole)
    return whole


def build(cls, boxes, fields, spacing, origin, ratios, domain, leaves, world, units, kinds,
          unit, time, time_unit, dtype, device, start=(0.0, 0.0, 0.0)):
    """``AMRDataSet.from_arrays``; ``start``: where index 0 is, relative to ``origin``."""
    from tack.dataset.partitioned import agree

    amr = cls.__new__(cls)
    amr.world = world
    made = {}

    def mine():                             # refused on every rank, not only this one
        d = np.size(spacing)
        if d not in (1, 2, 3):
            raise ValueError(f"spacing is level 0's cell size, one to three numbers (the "
                             f"hierarchy's dimension), not {spacing!r}")
        size = _numbers("spacing", spacing, d)
        if (size[:d] <= 0).any():
            raise ValueError(f"spacing is positive, not {spacing!r}")
        given = [_level_boxes(level, b, d) for level, b in enumerate(boxes)]
        if not given:
            raise ValueError("an AMRDataSet has at least one level")
        amr.dimension = d
        amr.ratios = amr._ratios(ratios, len(given))
        target = _target(fields, device)
        kind = tack.get_default_float() if dtype is None else dtype
        if kind not in target._backend.supported_dtypes:
            raise TypeError(f"the {target} device has no {kind} arrays")
        frame = _frame(_numbers("origin", origin, d), unit, time, time_unit)
        span = np.concatenate([b[:, 1] - b[:, 0] for b in given])
        counts = {"cells": int(span.prod(axis=1).sum()),
                  "points": int((span[:, :d] + 1).prod(axis=1).sum())}
        stored = _stored_fields(fields, counts, units, kinds)
        made.update(start=np.asarray(start, np.float64), boxes=given, size=size,
                    device=target, dtype=kind, frame=frame, fields=stored)
        # What every rank says alike; its arrays' element types as text.
        return (len(given), d, tuple(size.tolist()), amr.ratios, tuple(frame.items()), str(kind),
                bool(leaves), tuple((f.name, f.on, str(f.values[0].dtype), f.unit, f.kind)
                                    for f in stored))

    said = agree(world, mine)
    for rank, other in enumerate(said):
        for a, b, what in zip(said[0], other, (
                "number of levels", "dimension", "spacing", "ratios", "origin, unit or time",
                "dtype", "leaves", "fields (names, element types, units and kinds)")):
            if a != b:
                raise ValueError(f"from_arrays takes the same {what} on every rank: rank 0 gave "
                                 f"{a!r} and rank {rank} {b!r}")
    with made["device"]:
        return _build(amr, made, domain, leaves)


def _build(amr, made, domain, leaves):
    from tack.dataset._amr_leaves import _average, completed
    from tack.dataset.partitioned import PartitionedDataSet

    given, fields, d, world = made["boxes"], made["fields"], amr.dimension, amr.world
    counts = amr._gather(given)
    if not any(len(b) for b in amr._boxes):
        raise ValueError("an AMRDataSet needs a box somewhere")
    added, mine, filled = None, given, False
    if leaves:
        amr._check_overlaps()
        levels = completed(amr._boxes, [np.repeat(np.arange(len(n)), n) for n in counts],
                           amr.ratios, d)
        added = [level.added for level in levels]
        filled = any(a.any() for a in added)
    if filled:
        for field in fields:
            if field.on == "points" and field.kind is not None \
                    and field.kind.extent == "extensive":
                raise ValueError(f"from_arrays does not coarsen an extensive point field, as "
                                 f"{field.name!r} is: give it as a density, or on cells")
        amr._boxes = [level.boxes for level in levels]
        amr._first = [int(np.searchsorted(level.rank, world.rank)) for level in levels]
        # A rank's boxes are together in a level's order: those given, then those added.
        mine = [level.boxes[level.rank == world.rank] for level in levels]

    starts = np.concatenate([[0], np.cumsum([len(b) for b in mine])])
    every = np.concatenate(mine)
    step = np.repeat(np.array([made["size"] / np.array([
        math.prod(r[a] for r in amr.ratios[:level]) for a in range(3)])
        for level in range(len(mine))]), np.diff(starts), axis=0)
    # An image's spacing on an axis it lacks is 1, as ``uniform_grid``'s.
    step[:, d:] = 1.0
    span = every[:, 1, :d] - every[:, 0, :d]
    reach = np.maximum((span + 1).prod(axis=1), 12 * span.prod(axis=1))
    wide = (reach > ids.LIMIT) | (ids.choose() == tack.i64)
    store = BoxStore(every, starts, d, made["start"] + every[:, 0] * step, step, made["dtype"],
                     made["frame"], wide, [made["device"]], np.zeros(len(every), np.int64))
    store.fields = fields
    if filled:
        sizes = {on: [int(n) for n in (
            (b[:, 1, :d] - b[:, 0, :d] + (on == "points")).prod(axis=1).sum() for b in given)]
            for on in ("cells", "points")}
        for field in fields:
            at = store.starts[field.on][0]
            field.values = [_with_room(field.values[0], sizes[field.on],
                                       at[starts[:-1]].tolist(), int(at[-1]))]
    none = [[] for _ in mine]
    if len(every):
        amr._made_of(store, none, domain, added, nested=leaves)
    else:                                   # as every rank without boxes
        amr._made(none, domain, added, nested=leaves)
        amr.levels = tuple(PartitionedDataSet([], world) for _ in mine)
    if filled:
        schema = [(f.name, f.on, None, arrays.dtype_of(f.values[0]).numpy_dtype.str, None,
                   f.kind is not None and f.kind.extent == "extensive") for f in fields]
        if len(every):
            _average(amr, schema, fields, store)
        else:
            _average(amr, schema, [[] for _ in fields])
    return amr
