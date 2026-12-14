# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Selections and native particle output shared by the file readers."""

from tack.dataset import PartitionedDataSet, point_cloud


def selected(requested, available, kind):
    if requested is None:
        return list(available)
    names = [requested] if isinstance(requested, str) else list(dict.fromkeys(requested))
    missing = set(names).difference(available)
    if missing:
        raise KeyError(f"unknown {kind}: {sorted(missing)} (available: {list(available)})")
    return names


def clouds(positions, fields, time, world, dtype, device, *, unit=None, time_unit=None, units=None):
    pieces = []
    if len(positions):
        data = point_cloud(positions, fields, dtype=dtype, device=device, unit=unit, units=units)
        data.time = time
        data.time_unit = time_unit
        pieces.append(data)
    return PartitionedDataSet(pieces, world)
