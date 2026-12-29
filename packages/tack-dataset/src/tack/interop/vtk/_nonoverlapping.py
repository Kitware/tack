# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``vtkNonOverlappingAMR``, an AMR hierarchy of leaves alone, to and from `AMRDataSet`
(``docs/design/plans/non-overlapping-amr.md``, D8 and D9).

VTK keeps nothing of such a hierarchy but its blocks by level: no boxes, no refinement
ratios, no origin. They come from the blocks' images here (`_placed`), and
``AMRDataSet.from_leaves`` adds the coarser boxes the algorithms need. Blocks that are
alike (`values_of`) become one array a field, with no `DataSet` made for any
(``AMRDataSet.from_arrays``); others are converted one by one."""

import itertools

import numpy as np

import tack
from tack.dataset import Ghosts

#: How far a block's corner may be from its level's lattice, in cells: blocks placed in
#: single precision are thousandths of a cell off, thousands of cells from the origin.
_OFF_LATTICE = 1e-3

#: How far, relatively, a level's spacings may differ, and a ratio be from a whole number.
_OFF_RATIO = 1e-6


def _blocks(amr):
    """This rank's ``(level, index, block)``."""
    out = ((level, index, amr.GetDataSetAsCartesianGrid(level, index))
           for level in range(amr.GetNumberOfLevels())
           for index in range(amr.GetNumberOfBlocks(level)))
    return [entry for entry in out if entry[2] is not None]


def _images(blocks):
    """Each block's level, points an axis, corner and spacing, a row a block; refuses what
    cannot be placed."""
    from vtkmodules.vtkCommonDataModel import vtkImageData

    from tack.interop.vtk import _GHOST_ARRAY

    levels, dims, corners, spacings = [], [], [], []
    for level, index, block in blocks:
        what = f"block {index} of level {level}"
        if not isinstance(block, vtkImageData):
            raise ValueError(f"{what} is a {block.GetClassName()}: a vtkNonOverlappingAMR says "
                             "nowhere where its blocks are in their level, and only an image's "
                             "origin and spacing do. Give AMRDataSet.from_leaves the boxes, "
                             "each with its topology's offset")
        if not block.GetDirectionMatrix().IsIdentity():
            raise ValueError(f"{what} is not axis-aligned: its direction matrix is not the "
                             "identity")
        n = block.GetDimensions()
        if min(n) < 1 or max(n) < 2:
            raise ValueError(f"{what} has no cells: its dimensions are {tuple(n)}")
        cell_data = block.GetCellData()
        marks = cell_data.GetAbstractArray(_GHOST_ARRAY)
        if marks is not None and (np.asarray(marks) & Ghosts.DUPLICATECELL).any():
            raise ValueError(f"{what} has ghost cells: blocks with ghost layers are not taken "
                             "yet")
        extent, origin, spacing = block.GetExtent(), block.GetOrigin(), block.GetSpacing()
        levels.append(level)
        dims.append(n)
        corners.append([origin[a] + extent[2 * a] * spacing[a] for a in range(3)])
        spacings.append(spacing)
    return (np.array(levels, np.int64), np.array(dims, np.int64).reshape(-1, 3),
            np.array(corners, np.float64).reshape(-1, 3),
            np.array(spacings, np.float64).reshape(-1, 3))


class _Placed:
    """Where the blocks are: ``d``, each of this rank's ``boxes``, the levels' ``ratios``,
    each level's ``spacing``, index 0's place (``start``) and the blocks' ``bounds``."""


def _root(whole, k):
    """The ``k``-th root of a whole number, or None if that is not one."""
    root = round(whole ** (1.0 / k))
    return root if root ** k == whole else None


def _ratios(known, count, d):
    """The ratios between ``count`` levels, from ``known``: the spacing of each level that
    has blocks. Levels without blocks between two with them share the ratio of the two
    alike; those before the first and after the last take the nearest ratio there is, or
    2 if there is none."""
    ratios, levels = [None] * (count - 1), sorted(known)
    for a, b in itertools.pairwise(levels):
        apart = known[a][:d] / known[b][:d]
        whole = np.rint(apart).astype(np.int64)
        if (whole < 1).any() or (np.abs(apart - whole) > _OFF_RATIO * whole).any():
            raise ValueError(f"level {a}'s spacing is {tuple(apart.tolist())} times level {b}'s, "
                             "not a whole number of times")
        roots = [_root(int(n), b - a) for n in whole]
        if None in roots:
            raise ValueError(f"no whole refinement ratio takes level {a} to level {b}, whose "
                             f"spacing is {tuple(whole.tolist())} times finer, through the "
                             f"{b - a - 1} levels without blocks between them")
        ratios[a:b] = [tuple(roots)] * (b - a)
    found = [r for r in ratios if r is not None] or [(2,) * d]
    first, last = levels[0], levels[-1]
    ratios[:first] = [found[0]] * first
    ratios[last:] = [found[-1]] * (count - 1 - last)
    return ratios


def _placed(every, mine, count):
    """Place the blocks of all ranks (``every``, `_images` of each, one after another);
    ``mine`` the slice of this rank's; ``count`` levels."""
    levels, dims, corners, spacings = every
    if not len(levels):
        raise ValueError("a vtkNonOverlappingAMR needs a block somewhere")
    axes = dims > 1
    d = int(axes[0].sum())
    if (axes != axes[0]).any():
        raise ValueError("a vtkNonOverlappingAMR's blocks have cells along the same axes, not "
                         f"{sorted(set(map(tuple, dims.tolist())))[:2]} points")
    if not axes[0, :d].all():
        raise ValueError(f"a {d}D hierarchy's blocks have cells along the first {d} axes, not "
                         f"{tuple(dims[0].tolist())} points")
    known = {}
    for level in np.unique(levels).tolist():
        here = spacings[levels == level]
        if (here[:, :d] <= 0).any():
            raise ValueError(f"a block of level {level} has no positive spacing: "
                             f"{tuple(here[(here[:, :d] <= 0).any(axis=1)][0].tolist())}")
        far = (np.abs(here - here[0])[:, :d] > _OFF_RATIO * here[0, :d]).any(axis=1)
        if far.any():
            raise ValueError(f"level {level}'s blocks have different spacings: "
                             f"{tuple(here[0, :d].tolist())} and "
                             f"{tuple(here[far][0, :d].tolist())}")
        known[level] = here[0]
    out = _Placed()
    out.d, out.ratios = d, _ratios(known, count, d)
    # Every level's spacing from the coarsest known one's, so that levels line up.
    finer = np.ones((count, 3))
    for level, ratio in enumerate(out.ratios):
        finer[level + 1] = finer[level]
        finer[level + 1, :d] *= ratio
    first = min(known)
    out.spacing = known[first] * finer[first] / finer
    out.spacing[:, d:] = 1.0
    out.start = corners.min(axis=0)
    step = out.spacing[levels]
    at = (corners - out.start) / step
    lo = np.rint(at)
    if (at[:, d:] != 0).any():
        raise ValueError(f"a {d}D hierarchy's blocks are in one plane, or on one line")
    off = np.abs(at - lo)[:, :d].max(axis=1)
    if (off > _OFF_LATTICE).any():
        k = int(np.argmax(off))
        raise ValueError(f"a block of level {int(levels[k])} is off its level's lattice: its "
                         f"corner {tuple(corners[k, :d].tolist())} is {off[k]:.3g} of a cell "
                         f"from a multiple of the spacing {tuple(step[k, :d].tolist())} from "
                         f"{tuple(out.start[:d].tolist())}")
    cells = np.maximum(dims - 1, 1)
    lo = lo.astype(np.int64)
    out.boxes = np.stack([lo, lo + cells], axis=1)[mine]
    out.levels = levels[mine]
    out.bounds = out.start, (corners + (dims - 1) * spacings).max(axis=0)
    return out


def values_of(blocks, float_dtype, share, marks=None):
    """``[(name, on, NumPy type, width, unit)]``, the fields of ``blocks``, and each one's
    VTK arrays, a block's each; or None where one array a field would not say all the
    blocks do: arrays that differ from block to block, are implicit, on a device to be
    shared there, or marks or global ids. ``marks``: a dict that takes the blocks' ghost
    marks, ``{"cells", "points"}``, a VTK array or None a block, which are then no
    reason for None."""
    from vtkmodules.vtkCommonCore import vtkDataArray

    from tack.interop.vtk import (
        _GHOST_ARRAY,
        _arrays_of,
        _device_type,
        _stage_type,
        _units_label,
    )

    label, fields, held = vtkDataArray.UNITS_LABEL(), None, []
    for _, _, block in blocks:
        here, arrays = [], []
        for on, size, attributes in (
                ("points", block.GetNumberOfPoints(), block.GetPointData()),
                ("cells", block.GetNumberOfCells(), block.GetCellData())):
            if attributes.GetGlobalIds() is not None:
                return None
            if marks is not None:
                marks.setdefault(on, []).append(None)
            for name, array in _arrays_of(attributes):
                if name == _GHOST_ARRAY:
                    if marks is None or _stage_type(array, None) != (tack.u8, 1) or \
                            array.GetNumberOfTuples() != size or \
                            (share and _device_type(array) is not None):
                        return None
                    marks[on][-1] = array
                    continue
                if not isinstance(array, vtkDataArray):
                    continue                    # strings: no values to compute on
                kind = _stage_type(array, float_dtype)
                if kind is None or array.GetNumberOfTuples() != size or \
                        (share and _device_type(array) is not None):
                    return None
                # GetInformation makes an array an information object it lacks.
                named = array.HasInformation() and label.Has(array.GetInformation())
                here.append((name, on, kind[0].numpy_dtype.str, kind[1],
                             _units_label(array) if named else None))
                arrays.append(array)
        if fields is None:
            fields, held = here, [[] for _ in here]
        if here != fields:
            return None
        for parts, array in zip(held, arrays):
            parts.append(array)
    return fields or [], held


def one_array(arrays, scalar, width):
    """The host ``arrays``, end to end in one new array on the current device, of NumPy
    type ``scalar`` or vectors of ``width`` of them."""
    from tack.lang.types import from_numpy_dtype

    kind = from_numpy_dtype(np.dtype(scalar))
    whole = tack.empty((sum(len(a) for a in arrays),),
                       kind if width == 1 else tack.vec(width, kind))
    if whole.shape[0]:
        shape = (-1,) if width == 1 else (-1, width)
        arrays = [a.reshape(shape) for a in arrays]
        if whole.device.type == "cpu":      # into its memory, with no array between
            np.concatenate(arrays, out=np.from_dlpack(whole), casting="unsafe")
        else:
            tack.copyto(whole, np.concatenate(arrays, dtype=scalar, casting="unsafe"))
    return whole


def times_of(grid, blocks):
    """The times the blocks say, or the hierarchy says for those that say none."""
    from tack.interop.vtk import _time_key

    key = _time_key()
    whole = key.Get(grid.GetInformation()) if key.Has(grid.GetInformation()) else None
    times = []
    for _, _, block in blocks:
        information = block.GetInformation()
        times.append(key.Get(information) if key.Has(information) else whole)
    return times


def to_dataset(grid, options, world):
    """``vtk_to_dataset`` of a ``vtkNonOverlappingAMR``; ``world`` a World."""
    from tack.dataset import H1, AMRDataSet, Constant
    from tack.dataset._amr_arrays import build
    from tack.dataset.dataset import as_origin, automatic_origin
    from tack.dataset.partitioned import agree

    share, blocks = not options["copy"], _blocks(grid)
    times, held = times_of(grid, blocks), []

    def mine():                             # refused on every rank, not only this one
        images = _images(blocks)
        # Ids of a width asked for are the DataSets' to take.
        found = None if options["id_dtype"] is not None else \
            values_of(blocks, options["dtype"], share)
        fields = None
        if found is not None:
            fields = found[0]
            held.extend([np.asarray(a) for a in parts] for parts in found[1])
        return images, fields, sorted(set(times), key=repr), grid.GetNumberOfLevels()

    every = agree(world, mine)
    before = sum(len(images[0]) for images, *_ in every[:world.rank])
    count = max(n for *_, n in every)
    # Of every rank's blocks, so alike on each.
    placed = _placed([np.concatenate(part) for part in zip(*(images for images, *_ in every))],
                     slice(before, before + len(blocks)), count)
    dtype, origin = options["dtype"], options["origin"]
    if origin is None and dtype == tack.f32:
        origin = automatic_origin(*placed.bounds)
    origin = as_origin(origin)

    # The fields and the times of the ranks with blocks.
    fields = [found for images, found, *_ in every if len(images[0])]
    time = sorted({t for *_, said, _ in every for t in said}, key=repr)
    if fields[0] is None or any(found != fields[0] for found in fields) or len(time) > 1:
        return _one_by_one(blocks, times, placed, {**options, "origin": origin}, count, world)
    default = tack.get_default_device()
    device = default if not share or default.type == "metal" else tack.device("cpu")
    arrays, units = {}, {}
    with device:
        for (name, on, scalar, width, unit), parts in zip(
                fields[0], held if blocks else [[] for _ in fields[0]]):
            key = name, H1 if on == "points" else Constant
            arrays[key] = one_array(parts, scalar, width)
            if unit is not None:
                units[key] = unit
    return build(AMRDataSet, [placed.boxes[placed.levels == level] for level in range(count)],
                 arrays, placed.spacing[0, :placed.d], origin, placed.ratios, None, True, world,
                 units, None, None, time[0], None, tack.f64 if dtype is None else dtype, device,
                 start=placed.start - np.asarray(origin))


def _one_by_one(blocks, times, placed, options, count, world):
    """The hierarchy with a `DataSet` made for each block, on its level's lattice."""
    from tack.dataset import AMRDataSet
    from tack.interop.vtk import _stamp, _vtk_to_dataset

    levels = [[] for _ in range(count)]
    for (level, _, block), time, box in zip(blocks, times, placed.boxes):
        spacing = placed.spacing[level]
        image = block.NewInstance()
        image.ShallowCopy(block)
        image.SetExtent(*[v for n in block.GetDimensions() for v in (0, n - 1)])
        image.SetOrigin(*(placed.start + box[0] * spacing).tolist())
        image.SetSpacing(*spacing.tolist())
        data = _vtk_to_dataset(image, **options, placement=box[0].tolist())
        if time is not None:
            _stamp(data, time)
        levels[level].append(data)
    return AMRDataSet.from_leaves(levels, placed.ratios, world=world)


# -- back to VTK ------------------------------------------------------------------------

def leaves(amr, level):
    """This rank's boxes of ``level`` that ``from_leaves`` did not add, by their place among
    the rank's boxes of the level."""
    first = amr._first[level]
    return np.flatnonzero(~amr._added[level][first:first + len(amr.levels[level])])


def empty(amr):
    """A ``vtkNonOverlappingAMR`` with room for every rank's leaves of ``amr``."""
    from vtkmodules.vtkCommonDataModel import vtkNonOverlappingAMR

    out = vtkNonOverlappingAMR()
    out.Initialize([int((~added).sum()) for added in amr._added])
    return out


def _refuse_covered(amr):
    """Refuse a hierarchy whose own boxes lie under finer ones."""
    from tack.dataset._amr_leaves import _meeting

    for level, ratio in enumerate(amr.ratios):
        ratio = np.asarray(ratio, np.int64)
        own, finer = amr._boxes[level], amr._boxes[level + 1]
        own_at = np.flatnonzero(~amr._added[level])
        over = np.stack([finer[:, 0] // ratio, -(-finer[:, 1] // ratio)], axis=1)
        found, _, _ = _meeting(own[own_at], over, amr.dimension)
        if len(found):
            raise ValueError(f"box {int(own_at[found.min()])} of level {level} lies under finer "
                             "boxes, and a vtkNonOverlappingAMR holds leaves alone: leaves=True "
                             "takes a hierarchy made from its leaves (from_leaves, or "
                             "vtk_to_dataset of a vtkNonOverlappingAMR)")


#: The marks a hierarchy makes: what a finer or a sibling box holds.
_MADE = {"cells": Ghosts.REFINEDCELL, "points": Ghosts.REFINEDPOINT | Ghosts.DUPLICATEPOINT}


def _own_marks(amr, box):
    """``box`` with the marks that are its own: those of the hierarchy's making mean
    nothing to blocks apart; none if none are left. A box with ghost layers keeps the
    marks that say which points they are."""
    if box.ghosts is None:
        return box
    kept = {}
    for on, bits in _MADE.items():
        marks = getattr(box.ghosts, on)
        if marks is not None:
            if amr.layers and on == "points":
                bits = Ghosts.REFINEDPOINT
            left = marks.numpy() & np.uint8(~bits & 0xFF)
            if left.any():
                kept[on] = tack.array(left, tack.u8, device=marks.device)
    return box._with_ghosts(Ghosts(**kept) if kept else None, check=False)


def _bulk(amr, copy):
    """The hierarchy's table and each field's values in host memory, to make its blocks
    from without a `DataSet` for each; None where they are not to be made so: boxes kept
    one by one, with marks of their own, or on a device to be shared there."""
    from tack.dataset._box_store import store_of
    from tack.interop.vtk import _host_values, _stored_on_host

    store = store_of(amr)
    if store is None or amr.layers:
        return None
    for on, bits in _MADE.items():
        if any((marks.numpy() & np.uint8(~bits & 0xFF)).any() for marks in store.marks[on]):
            return None
    held = [field.values for field in store.fields]
    if not copy and not all(_stored_on_host(whole) for parts in held for whole in parts):
        return None
    return store, [[whole.numpy() if copy else _host_values(whole)
                    for whole in parts] for parts in held]


def _block_maker(store, held):
    """``block(k)``: box ``k`` of the table as a ``vtkImageData``, as `dataset_to_vtk` makes
    it, its arrays views of the ``held`` ones."""
    from vtkmodules.util.numpy_support import get_vtk_array_type
    from vtkmodules.vtkCommonCore import vtkDataArray
    from vtkmodules.vtkCommonDataModel import vtkImageData

    from tack.interop.vtk import _CELL_NORMALS, _POINT_NORMALS, _label

    corners = (store.corners + np.asarray(store.frame["origin"])).tolist()
    spacing, dims = store.spacing.tolist(), store.point_dims.tolist()
    first = {on: at.tolist() for on, at in store.base.items()}
    size = {"cells": store.cells.prod(axis=1).tolist(),
            "points": store.point_dims.prod(axis=1).tolist()}
    fields, normals = [], {}
    for field, parts in zip(store.fields, held):
        kind = type(vtkDataArray.CreateDataArray(get_vtk_array_type(parts[0].dtype)))
        fields.append((field.name, field.on, field.unit, kind, parts))
        if parts[0].ndim == 2 and parts[0].shape[1] == 3 and parts[0].dtype.kind == "f":
            normals.setdefault(field.on, set()).add(field.name)
    active = {on: next((name for name in names if name in normals.get(on, ())), None)
              for on, names in (("points", _POINT_NORMALS), ("cells", _CELL_NORMALS))}

    def block(k):
        out = vtkImageData()
        out.SetDimensions(*dims[k])
        out.SetOrigin(*corners[k])
        out.SetSpacing(*spacing[k])
        attributes = {"cells": out.GetCellData(), "points": out.GetPointData()}
        for name, on, unit, kind, parts in fields:
            at = first[on][k]
            array = kind(parts[store.part_of[k]][at:at + size[on][k]])
            array.SetName(name)
            attributes[on].AddArray(_label(array, unit))
        for on, name in active.items():
            if name is not None:
                attributes[on].SetActiveNormals(name)
        return out

    return block


def to_vtk(amr, copy=True):
    """``dataset_to_vtk(amr, leaves=True)``."""
    from tack.arrays import CartesianProduct, UniformCoordinates
    from tack.dataset.partitioned import agree
    from tack.interop.vtk import _from_zero, dataset_to_vtk

    _refuse_covered(amr)
    bulk = _bulk(amr, copy)

    def check():
        if bulk is not None:                # a table's boxes are images
            return
        for level in range(amr.num_levels):
            for k in leaves(amr, level).tolist():
                kind = type(amr.levels[level][k].geometry.values)
                if kind not in (UniformCoordinates, CartesianProduct):
                    raise ValueError(f"box {amr._first[level] + k} of level {level} is neither "
                                     "an image nor a rectilinear grid, as a "
                                     "vtkNonOverlappingAMR's blocks are")

    agree(amr.world, check)
    out = empty(amr)
    made = None if bulk is None else _block_maker(*bulk)
    for level, pieces in enumerate(amr.levels):
        at = int((~amr._added[level][:amr._first[level]]).sum())
        for index, k in enumerate(leaves(amr, level).tolist(), at):
            out.SetDataSet(level, index, _from_zero(
                dataset_to_vtk(_own_marks(amr, pieces[k]), copy=copy)) if made is None
                else made(int(bulk[0].level_starts[level]) + k))
    return out
