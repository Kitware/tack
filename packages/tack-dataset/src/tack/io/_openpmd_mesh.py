# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Mesh geometry and field layout adapted from VTK's vtkmodules.io.openpmd.

Reference: VTK openpmd-reader, commit 701dc1a964, based on work by Berk Geveci,
Axel Huebl, Utkarsh Ayachit and Abhishek Yenpure.
"""

import itertools
import operator
import re
import warnings
from dataclasses import dataclass

import numpy as np

import tack
from tack.arrays import UniformCoordinates
from tack.dataset import H1, Constant, DataSet, Field, StructuredTopology, units
from tack.io._particles import selected
from tack.io.openpmd import _record_unit
from tack.lang.types import from_numpy_dtype


def split_level(name):
    match = re.fullmatch(r"(.+)_lvl(\d+)", name)
    return (match[1], int(match[2])) if match else (name, 0)


def _text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


@dataclass
class Grid:
    shape: tuple
    axes: tuple
    order: tuple
    origin: np.ndarray
    spacing: np.ndarray
    modes: int
    sign: int


def _grid(mesh):
    import openpmd_api as io

    shape = tuple(next(iter(mesh.items()))[1].shape)
    if any(tuple(c.shape) != shape for _, c in mesh.items()):
        raise ValueError("openPMD components have different shapes")
    reverse = slice(None, None, -1 if mesh.data_order == "F" else 1)
    labels = [_text(x) for x in mesh.axis_labels][reverse]
    spacing = np.array(mesh.grid_spacing, dtype=float)[reverse] * mesh.grid_unit_SI
    origin = np.array(mesh.grid_global_offset, dtype=float)[reverse] * mesh.grid_unit_SI
    modes, sign = 0, 1
    if mesh.geometry == io.Geometry.thetaMode:
        if sorted(labels) != ["r", "z"] or len(shape) != 3:
            raise ValueError(f"invalid thetaMode axes {labels} or shape {shape}")
        modes, *shape = shape
        params = {}
        if "geometryParameters" in mesh.attributes:
            params = dict(item.split("=", 1) for item in _text(mesh.geometry_parameters).split(";") if "=" in item)
        if modes != int(params.get("m", (modes + 1) // 2)) * 2 - 1:
            raise ValueError(f"inconsistent thetaMode mode count {modes}")
        sign = {"+": 1, "-": -1}[params.get("imag", "+")]
        axes = tuple(labels.index(k) for k in ("r", "z"))
        order = axes
    elif mesh.geometry == io.Geometry.cartesian:
        axes = (tuple("xyz".index(k) for k in labels) if all(k in ("x", "y", "z") for k in labels)
                else tuple(reversed(range(len(labels)))))
        order = tuple(sorted(range(len(axes)), key=axes.__getitem__))
    else:
        raise ValueError(f"unsupported openPMD mesh geometry {mesh.geometry}")
    if len(shape) != len(labels) or len(set(axes)) != len(labels) or np.any(spacing <= 0):
        raise ValueError("invalid openPMD mesh geometry")
    return Grid(tuple(shape), axes, order, origin, spacing, modes, sign)


def needs_collection(meshes):
    """Whether any mesh needs VTK structured grids or per-axis refinement ratios."""
    import openpmd_api as io

    for name, mesh in meshes.items():
        if mesh.geometry != io.Geometry.cartesian:
            return True
        axes = sorted(_text(a) for a in mesh.axis_labels)
        if all(a in ("x", "y", "z") for a in axes):
            shape = next(iter(mesh.items()))[1].shape
            labels = list(mesh.axis_labels)
            if mesh.data_order == "F":
                labels.reverse()
            active = sorted(_text(a) for a, n in zip(labels, shape) if n > 1)
            if active != list("xyz"[:len(active)]):
                return True
        if all(a in ("x", "y", "z") for a in axes) and axes != list("xyz"[:len(axes)]):
            return True
        base, level = split_level(name)
        if level and base in meshes:
            coarse = meshes[base]
            ratio = (np.array(coarse.grid_spacing) * coarse.grid_unit_SI /
                     (np.array(mesh.grid_spacing) * mesh.grid_unit_SI))
            if not np.allclose(ratio, ratio[0]):
                return True
    return False


def _position(mesh, c):
    pos = list(c.position)
    d = len(mesh.axis_labels)
    pos = (pos + [0.] * d)[:d]
    return tuple(reversed(pos)) if mesh.data_order == "F" else tuple(pos)


def _chunks(component, g):
    boxes = {}
    for c in component.available_chunks():
        off, size = tuple(c.offset), tuple(c.extent)
        if g.modes:
            key = off[1:], size[1:]
            boxes.setdefault(key, set()).update(range(off[0], off[0] + size[0]))
        else:
            boxes[off, size] = None
    if g.modes and any(v != set(range(g.modes)) for v in boxes.values()):
        raise ValueError("a thetaMode refinement block is missing Fourier planes")
    return sorted(boxes)


def _interpolate(a, below, position):
    for k, fraction in enumerate(position):
        if fraction:
            axis = a.ndim - len(position) + k
            # At the dataset boundary extend the first sample. Interior blocks
            # read the preceding sample before interpolation.
            prev = np.maximum(np.arange(a.shape[axis]) - 1, 0)
            a = (1 - fraction) * a + fraction * np.take(a, prev, axis)
    return a[(..., *(slice(b, None) for b in below))]


def _theta_values(a, grid, angles):
    # Work in (z, r, theta), the x-fastest storage of the logical (theta,r,z) grid.
    modes = a.transpose(0, 1 + grid.order[1], 1 + grid.order[0])
    val = np.repeat(modes[0, :, :, None], len(angles), axis=2)
    for m in range(1, (grid.modes + 1) // 2):
        val += modes[2*m-1, :, :, None] * np.cos(m * angles)
        val += grid.sign * modes[2*m, :, :, None] * np.sin(m * angles)
    return val


def _box(g, off, size, shift, cell, pos, planes, dtype, time):
    order = list(g.order)
    dims = np.array(size)[order] + int(cell)
    lo = tuple((np.array(off) + shift)[order])
    local = (np.array(off) + pos) * g.spacing
    # Keep large physical offsets in the dataset's f64 world origin, even
    # when local coordinates are stored as f32.
    origin = np.zeros(3)
    if g.modes:
        ri, zi = order
        r = g.origin[ri] + local[ri] + np.arange(dims[0]) * g.spacing[ri]
        z = local[zi] + np.arange(dims[1]) * g.spacing[zi]
        origin[2] = g.origin[zi]
        zz, rr, theta = np.meshgrid(z, r, planes, indexing="ij")
        coords = np.column_stack(((rr * np.cos(theta)).ravel(), (rr * np.sin(theta)).ravel(), zz.ravel()))
        dims, lo = (len(planes), *dims), (0, *lo)
    else:
        axes = [g.axes[i] for i in order]
        origin[axes] = g.origin[order]
        active = [axis for axis, n in zip(axes, dims) if n > 1]
        if active == list(range(len(active))):
            corner, spacing = np.zeros(3), np.ones(3)
            corner[axes], spacing[axes] = local[order], g.spacing[order]
            coords = UniformCoordinates(tuple(n for n in dims if n > 1), corner, spacing, dtype=dtype)
        else:
            # E.g. WarpX's 2D xz grid: indices are logical (x,z), positions are XYZ.
            xyz = np.zeros((int(np.prod(dims)), 3))
            ijk = np.indices(dims)
            for j, k in enumerate(order):
                xyz[:, g.axes[k]] = local[k] + ijk[j].ravel(order="F") * g.spacing[k]
            coords = xyz
    live = [(n, off) for n, off in zip(dims, lo) if n > 1]
    topology = StructuredTopology([n for n, _ in live], offset=[off for _, off in live])
    return DataSet(topology, coords, origin=origin, dtype=dtype, unit="m", time=time, time_unit="s")


def _piece(shape, world):
    """This rank's block of one level's points, ``[(offset, size)]`` (storage order),
    by a kd-tree of its cells (``tack.dataset._kd``), blocks sharing their faces'
    points; a slab of the longest axis where the grid has fewer cells than ranks."""
    from tack.dataset._kd import kd_regions

    cells = np.maximum(np.asarray(shape, np.int64) - 1, 1)
    if world.size > 1 and np.prod(cells) >= world.size:
        regions, _ = kd_regions(np.zeros(len(shape), np.int64), cells,
                                np.stack([np.zeros(len(shape)), cells.astype(float)])[None],
                                [1.0], world.size)
        lo, hi = regions[world.rank]
        off = [int(a) for a in lo]
        size = [min(int(b) - int(a) + 1, n) for a, b, n in zip(lo, hi, shape)]
        return [(off, size)]
    axis = int(np.argmax(shape))
    count = shape[axis] - 1
    a, b = (count * r // world.size for r in (world.rank, world.rank + 1))
    off, size = [0] * len(shape), list(shape)
    off[axis], size[axis] = a, b - a + 1
    return [(off, size)] if b > a else []


def _space_deal(levels, ratios, world, cuts=None):
    """Each level's chunk indices this rank reads, ``[[k, ...] a level]``: the chunks of
    every level dealt together by space (``tack.dataset._kd.deal``), each weighing its
    cells, so a rank's coarse and fine chunks cover one region, the region the volume
    renderer cuts from the same boxes. ``levels`` is ``(grid, chunks, shift)`` a level,
    a chunk ``(offset, size)`` in its grid's storage order, ``ratios`` the levels'.
    With ``cuts`` (a ``tack.dataset.Cuts``), each chunk goes to the rank of the region
    its centre is in, in world coordinates, as ``tack.dataset.redistribute`` deals a
    hierarchy's boxes."""
    from tack.dataset._kd import deal, level0_extents

    by_level = []
    for g, blocks, shift in levels:
        order = list(g.order)
        rows = []
        for off, size in blocks:
            lo = (np.asarray(off) + shift)[order]
            hi = lo + np.asarray(size)[order]
            rows.append((tuple(lo) + (0,) * (3 - len(lo)), tuple(hi) + (1,) * (3 - len(hi))))
        by_level.append(np.array(rows, np.int64).reshape(-1, 2, 3))
    if world.size == 1 and cuts is None:
        return [list(range(len(b))) for b in by_level]
    spatial = [r[-len(levels[0][0].order):] if levels[0][0].modes else r for r in ratios]
    padded = [tuple(r) + (1,) * (3 - len(r)) for r in spatial]
    extents = level0_extents(by_level, padded)
    every = np.concatenate(by_level)
    cells = np.prod(every[:, 1] - every[:, 0], axis=1)
    g0 = levels[0][0]
    dims = np.array(g0.shape)[list(g0.order)]
    if cuts is not None:
        owner = _cuts_owner(g0, extents, cuts, world.size)
    else:
        owner = deal((0, 0, 0), tuple(dims) + (1,) * (3 - len(dims)), extents, cells,
                     world.size)
    starts = np.cumsum([0] + [len(b) for b in by_level])
    return [list(np.flatnonzero(owner[starts[l]:starts[l + 1]] == world.rank))
            for l in range(len(by_level))]


def _cuts_owner(g0, extents, cuts, ranks):
    """Each chunk's rank by ``cuts``: the region its centre is in, its level-0 cell
    coordinates (``extents``, in ``g0.order``) placed in the world as ``_box`` places
    a box, the regions shared out to the ranks in order."""
    centres = extents.mean(axis=1)
    world = np.zeros((len(centres), 3))
    used = set()
    for k, storage in enumerate(g0.order):
        axis = g0.axes[k]
        world[:, axis] = g0.origin[storage] + centres[:, k] * g0.spacing[storage]
        used.add(axis)
    spare = [axis for axis in range(3) if axis not in used]
    for k, axis in zip(range(len(g0.order), 3), spare):
        world[:, axis] = centres[:, k]
    region = np.asarray(cuts.region_of(world), np.int64)
    if (region < 0).any():
        raise ValueError("a chunk's centre is in no region of the cuts given as partition")
    parts = len(cuts.regions)
    if parts < ranks:
        raise ValueError(f"partition's cuts have {parts} regions for {ranks} ranks; every "
                         f"rank needs one")
    rank_of = np.empty(parts, np.int64)
    for rank, share in enumerate(np.array_split(np.arange(parts), ranks)):
        rank_of[share] = rank
    return rank_of[region]


def _cartesian_values(series, layouts, name, offsets, dtype):
    """Batch Cartesian mesh chunks into shared columns and interleave once for the whole rank."""
    components = [dict(meshes[name].items()) for _, meshes, _, _ in layouts]
    keys = list(components[0])
    if any(set(record) != set(keys) for record in components):
        raise ValueError(f"components of {name} differ between refinement levels")
    columns = []
    for key in keys:
        raw_type = np.dtype(components[0][key].dtype)
        raw = np.empty(offsets[-1], raw_type)
        row = 0
        for record, (_, _, blocks, _) in zip(components, layouts):
            comp = record[key]
            if comp.dtype != raw_type:
                raise ValueError(f"storage type of {name}/{key} differs between levels")
            for off, size in blocks:
                dst = raw[offsets[row]:offsets[row + 1]].reshape(size)
                comp.load_chunk(dst, list(off), list(size))
                row += 1
        columns.append(raw)
    series.flush()
    input_type = np.result_type(*columns)
    integer = input_type.kind in "iu" and all(c.unit_SI == 1 for r in components for c in r.values())
    out = np.empty((offsets[-1], len(keys)), input_type if integer else dtype.numpy_dtype)
    for j, (key, raw) in enumerate(zip(keys, columns)):
        row = 0
        for record, (grid, _, blocks, _) in zip(components, layouts):
            start = offsets[row]
            for _, shape in blocks:
                a, b = offsets[row:row + 2]
                if grid.order != tuple(reversed(range(len(shape)))):
                    raw[a:b] = raw[a:b].reshape(shape).transpose(grid.order).ravel(order="F").copy()
                row += 1
            stop = offsets[row]
            unit = record[key].unit_SI
            if unit == 1:
                out[start:stop, j] = raw[start:stop]
            else:
                np.multiply(raw[start:stop], unit, out=out[start:stop, j], casting="unsafe")
    return out[:, 0] if len(keys) == 1 else out


def _reconstructed(series, mesh, g, blocks, staggered, angles):
    """Queue the neighboring samples or Fourier planes needed by each local box."""
    pending = []
    for off, size in blocks:
        columns = []
        for key, c in mesh.items():
            position = _position(mesh, c)
            below = np.array([int(staggered and p != 0 and i > 0) for p, i in zip(position, off)])
            start, extent = list(np.array(off) - below), list(np.array(size) + below)
            if g.modes:
                start, extent = [0, *start], [g.modes, *extent]
            columns.append((key, c.load_chunk(start, extent), c.unit_SI, below, position))
        pending.append(columns)
    series.flush()
    arrays = []
    for columns in pending:
        vals = {}
        for key, raw, unit, below, position in columns:
            a = raw if unit == 1 else raw * unit
            if staggered:
                a = _interpolate(a, below, position)
            vals[key] = (_theta_values(a, g, angles) if g.modes else
                         a.transpose(g.order).ravel(order="F"))
        if g.modes and {"r", "t", "z"} <= vals.keys():
            radial, tang = vals["r"], vals["t"]
            vals = {"x": radial*np.cos(angles) - tang*np.sin(angles),
                    "y": radial*np.sin(angles) + tang*np.cos(angles), "z": vals["z"]}
        cols = [a.ravel() for a in vals.values()]
        arrays.append(cols[0] if len(cols) == 1 else np.column_stack(cols))
    return arrays


def mesh_levels(series, it, fields, max_level, ntheta, world, dtype, cuts=None):
    base = [n for n in it.meshes if split_level(n)[1] == 0]
    if not base:
        raise ValueError("this openPMD iteration has no mesh records")
    names = selected(fields, base, "mesh records")
    geometry = names or base[:1]
    top = 0
    while all(f"{n}_lvl{top + 1}" in it.meshes for n in geometry):
        top += 1
    if top and "HDF5" in series.backend:
        if max_level != 0:
            warnings.warn("openPMD HDF5 lacks written refinement block extents; reading level 0",
                          RuntimeWarning, stacklevel=3)
        top = 0
    refined = top > 0
    if max_level is not None:
        if operator.index(max_level) < 0:
            raise ValueError("max_level must be nonnegative")
        top = min(top, max_level)
    planes = np.linspace(0, 2*np.pi, operator.index(ntheta))
    if len(planes) < 2:
        raise ValueError("number_of_thetas must be at least two")
    levels, ratios, layouts, found = [], [], [], []
    for level in range(top + 1):
        meshes = {n: it.meshes[f"{n}_lvl{level}" if level else n] for n in geometry}
        first = meshes[geometry[0]]
        g = _grid(first)
        for mesh in list(meshes.values())[1:]:
            other = _grid(mesh)
            if (other.shape != g.shape or other.axes != g.axes or other.modes != g.modes
                    or other.sign != g.sign or not np.array_equal(g.spacing, other.spacing)
                    or not np.array_equal(g.origin, other.origin)):
                raise ValueError("selected openPMD mesh records have different grids")
        positions = {_position(m, c) for m in meshes.values() for _, c in m.items()}
        staggered = len(positions) != 1
        pos = np.zeros(len(g.shape)) if staggered else np.array(next(iter(positions)))
        if refined and (staggered or not np.allclose(pos, 0.5)):
            raise ValueError("openPMD mesh refinement requires cell-centered components")
        if refined:
            pos = np.zeros(len(g.shape))
        if level == 0:
            origin = g.origin
            base_axes = g.axes
            dims = np.array(g.shape)[list(g.order)] - int(not refined)
            if g.modes:
                dims = (len(planes) - 1, *dims)
            dims = tuple(n for n in dims if n)
            if not dims:
                raise ValueError("an openPMD AMR mesh needs at least one logical cell")
            domain = ((0,) * len(dims), dims)
        else:
            if base_axes != g.axes:
                raise ValueError("openPMD mesh axes differ across levels")
            ratio = (previous_spacing / g.spacing)[list(g.order)]
            if not np.allclose(ratio, np.rint(ratio)) or np.any(ratio < 1):
                raise ValueError("non-integral openPMD refinement ratio")
            r = tuple(np.rint(ratio).astype(int))
            ratios.append((1, *r) if g.modes else r)
        previous_spacing = g.spacing
        shift = (g.origin - origin) / g.spacing
        if not np.allclose(shift, np.rint(shift), rtol=0, atol=1e-6):
            raise ValueError("openPMD refinement origin is off the coarse lattice")
        shift = np.rint(shift).astype(int)
        blocks = _chunks(next(iter(first.items()))[1], g) if refined else None
        found.append((g, meshes, blocks, shift, pos, staggered))
    if cuts is not None and (not refined or found[0][0].modes):
        raise NotImplementedError("openPMD's partition takes a Cuts for a refined Cartesian "
                                  "mesh; a single level or a thetaMode mesh is cut into "
                                  "blocks by space (#707)")
    if refined:
        mine = _space_deal([(g, blocks, shift) for g, _, blocks, shift, _, _ in found],
                           ratios, world, cuts)
    for level, (g, meshes, blocks, shift, pos, staggered) in enumerate(found):
        blocks = [blocks[k] for k in mine[level]] if refined else _piece(g.shape, world)
        pieces = [_box(g, off, size, shift, refined, pos, planes, dtype, it.time * it.time_unit_SI)
                  for off, size in blocks]
        layouts.append((g, meshes, blocks, staggered))
        levels.append(pieces)
    pieces = list(itertools.chain.from_iterable(levels))
    if pieces:
        counts = (b.num_cells if refined else b.num_points for b in pieces)
        offsets = list(itertools.accumulate(counts, initial=0))
        angles = (planes[:-1] + planes[1:]) / 2 if refined else planes
        for name in names:
            unit = units.common(f"openPMD mesh {name!r} across levels",
                                (_record_unit(meshes[name]) for _, meshes, _, _ in layouts))
            if all(not grid.modes and not staggered for grid, _, _, staggered in layouts):
                host = _cartesian_values(series, layouts, name, offsets, dtype)
            else:
                arrays = []
                for grid, meshes, blocks, staggered in layouts:
                    arrays.extend(_reconstructed(series, meshes[name], grid, blocks, staggered, angles))
                host = np.concatenate(arrays).astype(dtype.numpy_dtype, copy=False)
            typ = from_numpy_dtype(host.dtype)
            values = tack.array(host, tack.vec(host.shape[1], typ) if host.ndim == 2 else typ)
            for box, v in zip(pieces, values._row_views(offsets)):
                box.fields[name] = Field(Constant(box) if refined else H1(box), v, unit=unit)
    # Chunks dealt by space are in the hierarchy's own kd cuts; a single level's
    # blocks, cut by points, and a thetaMode mesh's are not.
    by_space = refined and not found[0][0].modes
    return levels, ratios, domain, by_space
