# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``isovolume`` of hexahedra (or quads) numbered along the axes -- a structured
grid's, an AMR box set's -- in one pass over the cells, where it clipped twice
(``docs/design/plans/structured-clip.md``, D5; #573).

Isovolume is a clip at the range's lower end and then, of what that keeps, a clip
below its upper end. Per cell, one of the two does all the work:

- **Every corner clear below the upper end:** the upper clip keeps every piece of
  the lower one whole, so the cell's part is the lower clip's (mode 0).
- **Every corner at or above the lower end:** the lower clip keeps the cell whole,
  so its part is the upper clip's (mode 1).
- **Neither** (corners below the lower end and above, or near, the upper; or a
  NaN): the lower clip's pieces, clipped at the upper end afterwards (mode 2).

So one structured pass (``_clip_structured.structured_parts`` with ``upper``)
clips each cell at its end, through both ends' tables, and numbers the crossings
by their edges' slots: a slot's crossing is at the upper end where both its edge's
ends are at or above the lower end, since only an upper clip cuts such an edge,
and at the lower otherwise. Only the pieces of mode-2 cells, a thin layer where the
field crosses the whole range within a cell, go through ``clip``'s general path at
the upper end. Its crossings on a grid edge between two grid points are the slots a
mode-1 neighbour may have made already, which they become (``_edge_slots``); the
others lie on edges only mode-2 cells hold, and merge among themselves. Each cell's
part is the two clips', point for point; the cells and points are in another
order."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids
from tack.dataset.algorithms._clip_structured import (
    steps_of,
    structured_parts,
)
from tack.dataset.algorithms._common import _close, _converted, _floating_dtype
from tack.dataset.algorithms._refine import _masks
from tack.dataset.carry import Interpolate, Pieces, _point_values, carry
from tack.dataset.spaces import H1, Values
from tack.dataset.topology import UnstructuredTopology

__all__ = ["isovolume_structured"]


@tack.kernel
def _of_mode(sources, modes, flags):
    # 1 for an output cell whose input cell's mode is 2: a piece the upper clip is to cut.
    for i in range(flags.shape[0]):
        flags[i] = 1 if modes[sources[i]] == 2 else 0


@tack.kernel
def _compact(flags, slots, out):
    for i in range(flags.shape[0]):
        if flags[i] == 1:
            out[slots[i]] = i


@tack.kernel
def _taken_sizes(cells, offsets, sizes):
    for i in range(cells.shape[0]):
        sizes[i] = offsets[cells[i] + 1] - offsets[cells[i]]


@tack.kernel
def _taken(cells, types, offsets, connectivity, starts, out_types, out_connectivity):
    for i in range(cells.shape[0]):
        c = cells[i]
        out_types[i] = types[c]
        first = offsets[c]
        for k in range(offsets[c + 1] - first):
            out_connectivity[starts[i] + k] = connectivity[first + k]


@tack.kernel
def _stay_sizes(flags, offsets, sizes):
    # The first pass's cells that stay (not cut again): their point counts.
    for i in range(flags.shape[0]):
        sizes[i] = 0 if flags[i] == 1 else offsets[i + 1] - offsets[i]


@tack.kernel
def _stay_cells(flags, types, offsets, connectivity, before, starts, out_types, out_offsets,
                out_connectivity, out_sources, used):
    # The cells that stay, in order, ahead of the second stage's, their points marked.
    for i in range(flags.shape[0]):
        if flags[i] == 0:
            j = i - before[i]
            out_types[j] = types[i]
            out_offsets[j] = starts[i]
            out_sources[j] = i
            first = offsets[i]
            for k in range(offsets[i + 1] - first):
                p = connectivity[first + k]
                out_connectivity[starts[i] + k] = p
                used[p] = 1


@tack.kernel
def _renumber_below(values, number, n, count):
    # The first pass's points (below ``n``) to their places among those kept.
    for i in range(count):
        if values[i] < n:
            values[i] = number[values[i]]


@tack.kernel
def _identity_rows(number, ends, weights, n):
    # A first-pass point kept: itself.
    for p in range(n):
        if number[p + 1] > number[p]:
            r = number[p]
            ends[r] = [p, p]
            weights[r] = 0.0


@tack.kernel
def _targets(ends2, ends1, count1, flags, starts, box_start, box_dims, target, fresh):
    # Each second-stage point's first-pass point, or -1 (and fresh 1) for a new one:
    # one point itself; a crossing between two grid points along an axis of their
    # box, the first pass's slot on that edge if it made one.
    for r in range(target.shape[0]):
        ab = ends2[r]
        t = -1
        if ab[0] == ab[1]:
            t = ab[0]
        elif ab[0] < count1 and ab[1] < count1:
            ea = ends1[ab[0]]
            eb = ends1[ab[1]]
            if ea[0] == ea[1] and eb[0] == eb[1]:
                p = min(ea[0], eb[0])
                d = max(ea[0], eb[0]) - p
                # p's box: the last whose first point is at most p.
                lo = 0
                hi = box_start.shape[0]
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if box_start[mid] <= p:
                        lo = mid
                    else:
                        hi = mid
                dims = box_dims[lo]
                local = p - box_start[lo]
                i = local % dims[0]
                j = (local // dims[0]) % dims[1]
                k = local // (dims[0] * dims[1])
                # Along an axis, and p not on the box's far side of it (a face's
                # other diagonal in a box one cell thick is a step of 1 or nx).
                axis = -1
                if d == 1 and i < dims[0] - 1:
                    axis = 0
                elif d == dims[0] and j < dims[1] - 1:
                    axis = 1
                elif d == dims[0] * dims[1] and k < dims[2] - 1:
                    axis = 2
                if axis >= 0:
                    mask = tack.i32(flags[p])
                    if (mask >> (axis + 1)) & 1:
                        t = starts[p]
                        for u in range(axis + 1):
                            t += (mask >> u) & 1
        target[r] = t
        fresh[r] = 1 if t < 0 else 0


def _boxes(topology):
    """Each grid's (or box's) first point and point counts along the axes,
    ``(starts, dims)`` (a vector of three per box), from ``point_grids``."""
    grids = topology.point_grids()
    starts = grids[0][8]
    dims = np.ones((arrays.size_of(starts), 3), np.int64)
    for _, _, _, nx, ny, nz, boxes, _, _ in grids:
        dims[boxes.numpy().astype(np.int64)] = (nx, ny, nz)
    return starts, tack.array(dims, tack.vec3(tack.i64))


@tack.kernel
def _mark_targets(target, used):
    for r in range(target.shape[0]):
        if target[r] >= 0:
            used[target[r]] = 1


@tack.kernel
def _joined_numbers(target, fresh_index, number, base, n_fresh, count2, out):
    # The second stage's points and then its centroids, at their joined numbers.
    for r in range(out.shape[0] - 1):
        if r < count2:
            t = target[r]
            out[r] = number[t] if t >= 0 else base + fresh_index[r]
        else:
            out[r] = base + n_fresh + (r - count2)


@tack.kernel
def _fresh_rows(target, fresh_index, ends2, weights2, base, ends, weights):
    for r in range(target.shape[0]):
        if target[r] < 0:
            ends[base + fresh_index[r]] = ends2[r]
            weights[base + fresh_index[r]] = weights2[r]


@tack.kernel
def _mapped(values, table, out):
    for i in range(out.shape[0]):
        out[i] = table[values[i]]


@tack.kernel
def _append_cells(types2, offsets2, connectivity2, sources2, taken, cell_base, conn_base,
                  types, offsets, connectivity, sources):
    for i in range(types2.shape[0]):
        types[cell_base + i] = types2[i]
        offsets[cell_base + i] = conn_base + offsets2[i]
        sources[cell_base + i] = taken[sources2[i]]
        for k in range(offsets2[i + 1] - offsets2[i]):
            connectivity[conn_base + offsets2[i] + k] = connectivity2[offsets2[i] + k]


def isovolume_structured(data, name, lower, upper, with_range, kept):
    """``isovolume``'s two clips of ``data`` at ``lower`` and below ``upper`` (by its
    field ``name``) in one pass, carrying ``kept`` (the first clip carries
    ``with_range``); None where the structured path does not apply (cells that are
    not hexahedra or quads numbered along the axes, a field or geometry off the
    points, ids too wide), for the two clips."""
    import importlib

    general = importlib.import_module("tack.dataset.algorithms.clip")
    field = data.fields[name]
    if not isinstance(data.geometry.space, H1) or not (
            isinstance(field.space, H1) or (isinstance(field.space, Values)
                                            and field.space.on == "points")):
        return None
    n = data.num_cells
    if not general._STRUCTURED or not n:
        return None
    groups = []
    for group in data.topology.groups():
        if group.count:
            t = general._shape_tables(int(group.shape.ID), False)
            if t is None:
                return None
            groups.append((group, t))
    idt = data.id_dtype
    odt = ids.for_output(data, general._MOST * n)
    if not (n <= ids.LIMIT and (odt == tack.i64
                                or 4 * (data.num_points + 1) + n <= ids.LIMIT)):
        return None
    steps = steps_of(data, groups)
    if steps is None:
        return None
    precision = _floating_dtype(field.values)
    values = _converted(_point_values(field.values, data.num_points), precision)
    marks, hidden = _masks(data)
    out, points, sources, modes, slots = structured_parts(
        data, groups, values, float(lower), 0, marks, hidden, idt, odt, precision, steps,
        upper=float(upper))
    cells = out.num_cells
    flags = tack.empty((max(cells, 1),), odt)
    if cells:
        _of_mode(sources, modes, flags)
    before = tack.empty((cells + 1,), odt)
    again = int(exclusive_scan(flags, before, cells, close=True)) if cells else 0
    if not again:
        return carry(data, out, points=points, cells=Pieces(sources), fields=kept)
    return _second_stage(data, out, points, sources, modes, slots, flags, before, again, name,
                         upper, precision, with_range, kept)


def _second_stage(data, out, points, sources, modes, slots, flags, before, again, name,
                  upper, precision, with_range, kept):
    """The upper clip of the first pass's pieces of mode-2 cells (``again`` of them,
    ``flags`` 1), through ``clip``'s general path, joined to the cells that stay:
    the first pass's points still used, then the second stage's crossings that are
    no first-pass slot, then its centroids; carried from the first pass's output as
    the two clips carry. Every pass over the first pass's cells and points is a
    kernel; only the second stage's few points are handled on the host."""
    import importlib

    general = importlib.import_module("tack.dataset.algorithms.clip")
    from tack.dataset import DataSet, Field

    first = carry(data, out, points=points, cells=Pieces(sources), fields=with_range)
    odt = out.connectivity.dtype
    cells = out.num_cells
    n1 = first.num_points
    count1 = arrays.size_of(points.weights)          # the first pass's non-centroid points

    # The pieces to cut again, as a topology over all of the first pass's points.
    taken = tack.empty((again,), odt)
    _compact(flags, before, taken)
    sizes = tack.empty((again,), odt)
    _taken_sizes(taken, out.offsets, sizes)
    b_offsets = tack.empty((again + 1,), odt)
    total = int(exclusive_scan(sizes, b_offsets, again, close=True))
    del sizes
    b_types = tack.empty((again,), tack.u8)
    b_connectivity = tack.empty((total,), odt)
    _taken(taken, out.types, out.offsets, out.connectivity, b_offsets, b_types, b_connectivity)
    sub = UnstructuredTopology(b_types, b_offsets, b_connectivity, num_points=n1)
    part = DataSet(sub, first.geometry.values,
                   fields={name: Field(H1(sub), first.fields[name].values)})
    groups2 = [(g, general._shape_tables(int(g.shape.ID), True)) for g in sub.groups()
               if g.count]
    values2 = _converted(_point_values(part.fields[name].values, n1), precision)
    marks2, hidden2 = _masks(part)
    out2, points2, sources2 = general._clip_parts(
        part, groups2, values2, float(upper), 1, marks2, hidden2, sub.id_dtype,
        ids.for_output(part, general._MOST * again), precision)

    # The second stage's points: a first-pass point (its ends one point), a crossing,
    # or a centroid. A crossing between two grid points on a grid edge may be a slot
    # the first pass made for a mode-1 neighbour, which it becomes: found from the
    # edge's low end's box, the axis its other end lies along, and the low end's slot
    # flags (_targets). All by kernels: most of a spiky field's output can be the
    # second stage's.
    count2 = arrays.size_of(points2.weights)
    flags1, starts1 = slots[:2]
    box_start, box_dims = _boxes(data.topology)
    target = tack.empty((max(count2, 1),), odt)
    fresh_flags = tack.empty((max(count2, 1),), odt)
    if count2:
        _targets(points2.ends, points.ends, count1, flags1, starts1, box_start, box_dims,
                 target, fresh_flags)
    fresh_index = tack.empty((count2 + 1,), odt)
    n_fresh = int(exclusive_scan(fresh_flags, fresh_index, count2, close=True)) if count2 else 0
    del fresh_flags
    n_avg = 0 if points2.averages is None else arrays.size_of(points2.averages[0]) - 1

    # The joined cells: those that stay, in order, then the second stage's. The
    # first pass's points no cell uses any more (above the upper end) are dropped.
    stay = cells - again
    stay_sizes = tack.empty((max(cells, 1),), odt)
    _stay_sizes(flags, out.offsets, stay_sizes)
    stay_starts = tack.empty((cells + 1,), odt)
    stay_conn = int(exclusive_scan(stay_sizes, stay_starts, cells, close=True))
    del stay_sizes
    n2 = out2.num_cells
    c2 = arrays.size_of(out2.connectivity)
    types = tack.empty((stay + n2,), tack.u8)
    offsets = tack.empty((stay + n2 + 1,), odt)
    connectivity = tack.empty((stay_conn + c2,), odt)
    cell_sources = tack.empty((stay + n2,), odt)
    used = tack.zeros((n1 + 1,), odt)
    _stay_cells(flags, out.types, out.offsets, out.connectivity, before, stay_starts, types,
                offsets, connectivity, cell_sources, used)
    del stay_starts
    if count2:
        _mark_targets(target, used)
    number = used                                    # scanned in place
    base = int(exclusive_scan(used, number, n1, close=True))
    _renumber_below(connectivity, number, n1, stay_conn)
    # The second stage's numbering (its points, then its centroids) to the joined one.
    to_joined = tack.empty((count2 + n_avg + 1,), odt)
    _joined_numbers(target, fresh_index, number, base, n_fresh, count2, to_joined)
    if n2:
        conn2 = tack.empty((c2,), odt)
        _mapped(out2.connectivity, to_joined, conn2)
        _append_cells(out2.types, out2.offsets, conn2, sources2, taken, stay, stay_conn, types,
                      offsets, connectivity, cell_sources)
        del conn2
    _close(offsets, stay + n2, stay_conn + c2)

    # The joined points from the first pass's output: a kept first-pass point itself,
    # a fresh crossing its ends there, then the centroids, averages of joined points.
    rows = base + n_fresh
    ends = tack.empty((max(rows, 1),), tack.vec(2, data.id_dtype))
    weights = tack.empty((max(rows, 1),), precision)
    _identity_rows(number, ends, weights, n1)
    if n_fresh:
        _fresh_rows(target, fresh_index, points2.ends, points2.weights, base, ends, weights)
    averages = average_cells = None
    if n_avg:
        members = tack.empty((arrays.size_of(points2.averages[1]),), odt)
        _mapped(points2.averages[1], to_joined, members)
        averages = (points2.averages[0], members)
        average_cells = tack.empty((n_avg,), odt)
        _mapped(points2.average_cells, taken, average_cells)
    joined_points = Interpolate(ends if rows else tack.empty((0,), ends.dtype),
                                weights if rows else tack.empty((0,), precision),
                                averages=averages, average_cells=average_cells)
    topology = UnstructuredTopology(types, offsets, connectivity, num_points=rows + n_avg)
    return carry(first, topology, points=joined_points, cells=Pieces(cell_sources),
                 fields=kept)
