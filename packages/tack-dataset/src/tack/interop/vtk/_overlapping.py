# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A ``vtkOverlappingAMR``'s blocks as the table of an `AMRDataSet` (``_box_store``).

Blocks that are images with the same arrays need no `DataSet` each: their boxes, corners
and spacings are the table's rows, and their arrays, end to end, its fields
(``docs/design/plans/amr-box-store.md``, D2). With ``copy=False`` that takes blocks whose
arrays lie end to end in memory. Anything else is converted block by block
(``_amr_to_dataset``), which also gives the reason where a hierarchy is refused."""

import numpy as np

import tack
from tack.dataset import Ghosts, ids


class _Rows:
    """This rank's blocks: ``d``, their ``boxes`` (``(n, 2, 3)`` cell indices), ``corners``,
    ``spacing`` and ``levels``, their ``time``, ``fields`` and those' ``held`` VTK arrays
    (`_nonoverlapping.values_of`), and their ghost ``marks``, host arrays or None."""


def _rows(grid, blocks, options):
    """`_Rows` of ``blocks``, ``(level, index, block)`` each; None where a table does not
    hold them."""
    from vtkmodules.vtkCommonDataModel import vtkImageData

    from tack.interop.vtk._nonoverlapping import times_of, values_of

    lows, highs, dims, extents, origins, spacings = [], [], [], [], [], []
    for level, index, block in blocks:
        if not isinstance(block, vtkImageData):
            return None
        lo, hi = [0, 0, 0], [0, 0, 0]
        grid.GetAMRBox(level, index).GetDimensions(lo, hi)      # cells, hi inclusive
        lows.append(lo)
        highs.append(hi)
        dims.append(block.GetDimensions())
        extents.append(block.GetExtent())
        origins.append(block.GetOrigin())
        spacings.append(block.GetSpacing())
    out, dims = _Rows(), np.array(dims, np.int64)
    d = out.d = int((dims[0] > 1).sum())
    # Cells along the first d axes and no others, as many as the block's AMR box has.
    if d == 0 or (dims[:, :d] < 2).any() or (dims[:, d:] != 1).any():
        return None
    lows, highs = np.array(lows, np.int64), np.array(highs, np.int64)
    if (highs[:, :d] - lows[:, :d] + 1 != dims[:, :d] - 1).any() or \
            (highs[:, d:] > lows[:, d:]).any():
        return None
    out.boxes = np.zeros((len(blocks), 2, 3), np.int64)
    out.boxes[:, 1] = 1
    out.boxes[:, 0, :d] = lows[:, :d]
    out.boxes[:, 1, :d] = highs[:, :d] + 1
    out.spacing = np.array(spacings, np.float64)
    out.corners = np.array(origins, np.float64) + \
        np.array(extents, np.float64)[:, 0::2] * out.spacing
    out.levels = np.array([level for level, _, _ in blocks], np.int64)
    times = set(times_of(grid, blocks))
    if len(times) > 1:
        return None
    out.time, = times
    marks = {}
    found = values_of(blocks, options["dtype"], not options["copy"], marks)
    if found is None:
        return None
    out.fields, out.held = found
    counts = {"cells": (dims[:, :d] - 1).prod(axis=1), "points": dims.prod(axis=1)}
    out.marks = {on: _marks(marks[on], counts[on]) for on in counts}
    cells, points = out.marks["cells"], out.marks["points"]
    # Ghost cells are refused, and a hidden point hides the cells around it.
    if (cells is not None and (cells & Ghosts.DUPLICATECELL).any()) or \
            (points is not None and (points & Ghosts.HIDDENPOINT).any()):
        return None
    return out


def _marks(arrays, counts):
    """The blocks' marks end to end, zeros for a block without; None where none has any."""
    if all(a is None for a in arrays):
        return None
    out = np.zeros(int(counts.sum()), np.uint8)
    ends = np.cumsum(counts).tolist()
    for array, count, end in zip(arrays, counts.tolist(), ends):
        if array is not None:
            out[end - count:end] = np.asarray(array).reshape(-1)
    return out


def to_dataset(grid, blocks, options, ratios, world):
    """The ``AMRDataSet`` of ``blocks``, ``(level, index, block)`` each, this rank's of
    ``grid``; None on every rank where a rank's are to be converted one by one."""
    from tack.dataset import H1, AMRDataSet, Constant
    from tack.dataset._box_store import BoxStore, StoredField
    from tack.dataset.dataset import as_origin
    from tack.dataset.partitioned import PartitionedDataSet, agree
    from tack.interop.vtk import _SharedSpans
    from tack.interop.vtk._nonoverlapping import one_array

    share, device = not options["copy"], tack.get_default_device()
    rows, spans = None, []

    def mine():
        nonlocal rows
        if not blocks:
            return None
        if share and device.type != "cpu":
            return 0
        rows = _rows(grid, blocks, options)
        if rows is None:
            return 0
        if share:
            for arrays in rows.held:
                spans.append(_SharedSpans._spanned(list(enumerate(arrays)), options["dtype"]))
                if spans[-1] is None:
                    return 0
        return rows.d

    said = {d for d in agree(world, mine) if d is not None}
    if len(said) != 1 or said == {0}:
        return None
    amr = AMRDataSet.__new__(AMRDataSet)
    amr.world, (amr.dimension,), count = world, said, grid.GetNumberOfLevels()
    amr.ratios = amr._ratios(ratios, count)
    d, none = amr.dimension, [[] for _ in range(count)]
    if rows is None:
        amr._gather([np.zeros((0, 2, 3), np.int64)] * count)
        amr._made(none, None)
        amr.levels = tuple(PartitionedDataSet([], world) for _ in none)
        return amr
    amr._gather([rows.boxes[rows.levels == level] for level in range(count)])
    origin = as_origin(options["origin"])
    span = rows.boxes[:, 1, :d] - rows.boxes[:, 0, :d]
    reach = np.maximum((span + 1).prod(axis=1), 12 * span.prod(axis=1))
    if options["id_dtype"] is None:
        wide = (reach > ids.LIMIT) | (ids.choose() == tack.i64)
    else:
        wide = np.full(len(reach), ids.choose(options["id_dtype"], int(reach.max())) == tack.i64)
    store = BoxStore(
        rows.boxes, np.searchsorted(rows.levels, np.arange(count + 1)), d,
        rows.corners - np.asarray(origin), rows.spacing,
        tack.f64 if options["dtype"] is None else options["dtype"],
        {"origin": origin, "unit": None, "time": rows.time, "time_unit": None}, wide, [device],
        np.zeros(len(rows.boxes), np.int64))
    for k, (name, on, scalar, width, unit) in enumerate(rows.fields):
        values = spans[k] if share else one_array([np.asarray(a) for a in rows.held[k]],
                                                  scalar, width)
        store.fields.append(StoredField(name, H1 if on == "points" else Constant, on, unit,
                                        None, [values]))
    given = {on: None if marks is None else [tack.array(marks)]
             for on, marks in rows.marks.items()}
    amr._made_of(store, none, None, None, marks=given)
    return amr
