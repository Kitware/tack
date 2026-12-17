# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Redistributing a mesh's cells into kd regions, one or more a rank.

A solver's partition is the one it computed in: its pieces interleave, and a
curvilinear grid's pieces, cut by index ranges, overlap in space. Work that wants
pieces planes can order -- volume rendering composited in order, as ParaView's
``vtkRedistributeDataSetFilter`` serves -- redistributes them first.

- ``kd_cuts`` cuts the cells' box centres into ``parts`` regions by a kd tree, each
  split along its region's longest axis at the quantile that shares the cells out
  as the parts are shared (half and half for an even count). Each split is found
  from a sample of each rank's centres, gathered on every rank, so every rank
  holds the same tree, as VTK's ``vtkDIYKdTreeUtilities::GenerateCuts`` finds its
  cuts; no rank gathers every centre.
- ``redistribute`` sends each cell to every region its box meets, with the points
  it uses and its point and cell fields. A cell belongs to the region its box's
  centre lies in; in the others it meets it is marked ``DUPLICATECELL``, as a ghost
  layer is. Nothing is split: a renderer that clips its rays to its region samples
  a copy only on its own side. The cells a region receives are one unstructured
  mesh, its points not merged (a point several cells share across pieces is
  several points at one position, with one value).

The selection and the assembly run on the host, and the exchange on the pieces'
devices: it is set-up work, done once a dataset or time step.
"""

from typing import NamedTuple

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.dataset.dataset import DataSet, Field
from tack.dataset.ghosts import Ghosts
from tack.dataset.partitioned import PartitionedDataSet, common_origin
from tack.dataset.spaces import H1, Constant, Values
from tack.dataset.topology import StructuredTopology, UnstructuredTopology

__all__ = ["Cuts", "kd_cuts", "redistribute"]

#: Each rank's centres a split samples, at most.
SAMPLE = 4096
#: How far, of the domain's extent, a cell's box may reach past a region and still
#: be sent to it: a cell whose face lies on a cut goes to both sides.
_REACH = 1e-7


class Cuts(NamedTuple):
    """Planes that cut a domain into regions, and the regions.

    Attributes
    ----------
    tree : list of tuple
        ``(axis, position, below, above)`` a node, node 0 the root: a child is
        another node's index, or ``-1 - region`` for a leaf. ``position`` is in
        world coordinates. A point at ``position`` is ``above``.
    regions : list of tuple
        Each region's box, ``(x0, x1, y0, y1, z0, z1)``, in world coordinates.
    """

    tree: list
    regions: list

    def region_of(self, points):
        """The region holding each point.

        Parameters
        ----------
        points : numpy.ndarray
            ``(n, 3)`` world positions.

        Returns
        -------
        numpy.ndarray
            ``(n,)`` region indices (i64).
        """
        points = np.asarray(points, np.float64).reshape(-1, 3)
        out = np.zeros(len(points), np.int64)
        if not self.tree:
            return out

        def walk(node, which):
            axis, position, below, above = self.tree[node]
            lower = points[which, axis] < position
            for child, chosen in ((below, which[lower]), (above, which[~lower])):
                if not len(chosen):
                    continue
                if child < 0:
                    out[chosen] = -1 - child
                else:
                    walk(child, chosen)

        walk(0, np.arange(len(points)))
        return out


def _field_kind(field):
    """``"points"`` or ``"cells"`` for a field ``redistribute`` carries, else None."""
    space = field.space
    if isinstance(space, H1) and space.order == 1:
        return "points"
    if isinstance(space, Constant):
        return "cells"
    if isinstance(space, Values) and getattr(space, "on", None) in ("points", "cells"):
        return space.on
    return None


def _carried(piece, fields):
    """The names of ``piece``'s fields to carry: ``fields``, or every one it can."""
    if fields is not None:
        for name in fields:
            if name not in piece.fields:
                raise KeyError(f"redistribute: the pieces have no field {name!r}")
            if _field_kind(piece.fields[name]) is None:
                raise NotImplementedError(
                    f"redistribute carries point and cell fields of order 1, not "
                    f"{name!r} (#700)")
        return list(fields)
    return [name for name in piece.fields if _field_kind(piece.fields[name]) is not None]


class _Host(NamedTuple):
    """A piece's cells on the host, in world coordinates less the common origin."""

    types: np.ndarray
    offsets: np.ndarray
    connectivity: np.ndarray
    points: np.ndarray
    fields: dict          # name -> (kind, values, dtype, unit)
    marks: np.ndarray
    lo: np.ndarray        # each cell's box
    hi: np.ndarray


def _host(piece, names, origin):
    """``piece``'s own cells (not ``DUPLICATECELL``) on the host; a structured grid's
    listed as hexahedra."""
    from tack.dataset.algorithms.extract_cells import extract_cells

    if isinstance(piece.topology, StructuredTopology):
        piece = extract_cells(piece, np.arange(piece.num_cells), fields=names)
    topology = piece.topology
    geometry = piece.geometry
    if (not isinstance(topology, UnstructuredTopology) or topology.has_polyhedra
            or not isinstance(geometry.space, H1) or geometry.space.order != 1
            or (topology.dimension != 3 and piece.num_cells)):
        raise NotImplementedError("redistribute takes solid shaped cells of straight "
                                  "geometry, and structured grids (#700)")
    types = arrays.materialize(topology.types).numpy().astype(np.uint8)
    offsets = arrays.materialize(topology.offsets).numpy().astype(np.int64)
    connectivity = arrays.materialize(topology.connectivity).numpy().astype(np.int64)
    points = piece.positions().astype(np.float64).reshape(-1, 3) \
        + (np.asarray(piece.origin, np.float64) - origin)
    fields = {}
    for name in names:
        field = piece.fields[name]
        values = arrays.materialize(field.values).numpy()
        fields[name] = (_field_kind(field), values, field.unit)
    marks = np.zeros(piece.num_cells, np.uint8)
    if piece.ghosts is not None and piece.ghosts.cells is not None:
        marks = piece.ghosts.cells.numpy().astype(np.uint8)
    own = (marks & int(Ghosts.DUPLICATECELL)) == 0
    counts = np.diff(offsets)
    if piece.num_cells and (counts == 0).any():
        raise ValueError("redistribute: a cell without points has no box")
    if piece.num_cells:
        at = points[connectivity]
        starts = offsets[:-1]
        lo = np.minimum.reduceat(at, starts, axis=0)
        hi = np.maximum.reduceat(at, starts, axis=0)
    else:
        lo = hi = np.zeros((0, 3))
    if not own.all():
        keep = np.flatnonzero(own)
        types, offsets, connectivity, used, cells = _subset(types, offsets, connectivity,
                                                            keep)
        points = points[used]
        fields = {name: (kind, values[used] if kind == "points" else values[keep], unit)
                  for name, (kind, values, unit) in fields.items()}
        marks, lo, hi = marks[keep], lo[keep], hi[keep]
    return _Host(types, offsets, connectivity, points, fields, marks, lo, hi)


def _subset(types, offsets, connectivity, cells):
    """The cells ``cells`` alone, their points renumbered in order of first id:
    ``(types, offsets, connectivity, used points, cells)``."""
    counts = offsets[cells + 1] - offsets[cells]
    starts = offsets[cells]
    take = np.repeat(starts - np.concatenate(([0], np.cumsum(counts)[:-1])), counts) \
        + np.arange(int(counts.sum()))
    ids = connectivity[take]
    used, inverse = np.unique(ids, return_inverse=True)
    out_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return types[cells], out_offsets, inverse.astype(np.int64), used, cells


def _gatherer(data, device):
    """Blocks of one block a rank, for gathering small values on every rank."""
    return tc.Blocks([device], data.world)


def _device(data):
    first = next(iter(data), None)
    return first.device if first is not None else tack.get_default_device()


def kd_cuts(data, parts=None, fields=None, sample=SAMPLE):
    """Cuts a partitioned mesh's domain into regions of about as many cells each.

    Parameters
    ----------
    data : PartitionedDataSet
        The pieces, in one process or over MPI ranks (collective).
    parts : int, optional
        How many regions (default the world's ranks).
    fields : sequence of str, optional
        Unused by the cuts; accepted so that ``kd_cuts`` and ``redistribute``
        take the same pieces alike.
    sample : int, optional
        Each rank's centres a split samples, at most (default 4096).

    Returns
    -------
    Cuts
        The planes and the regions, the same on every rank.

    Raises
    ------
    ValueError
        If ``parts`` is below 1, or no rank has a cell.
    NotImplementedError
        As ``redistribute``.

    Notes
    -----
    A cell counts at its box's centre; ``DUPLICATECELL`` cells (a ghost layer)
    count where they are owned. Each split goes along its region's longest
    axis, at the quantile of the sampled centres that shares the cells as the
    parts are shared: ``parts // 2`` regions below, the rest above.
    """
    parts = data.world.size if parts is None else int(parts)
    if parts < 1:
        raise ValueError(f"kd_cuts makes at least one region, not {parts}")
    origin = np.asarray(common_origin(data, "kd_cuts"), np.float64)
    centres, lows, highs = [], [], []
    for piece in data:
        if piece.num_cells:
            host = _host(piece, [], origin)
            centres.append((host.lo + host.hi) / 2 + origin)
            lows.append(host.lo.min(axis=0) + origin)
            highs.append(host.hi.max(axis=0) + origin)
    centres = np.concatenate(centres) if centres else np.zeros((0, 3))
    blocks = _gatherer(data, _device(data))
    me = blocks.local.start
    # The regions together are the cells' box, not their centres': a renderer clips
    # its rays to its region.
    bounds = blocks.all_gather({me: (np.min(lows, axis=0) if lows else None,
                                     np.max(highs, axis=0) if highs else None)})
    lows = [b[0] for b in bounds if b[0] is not None]
    if not lows:
        raise ValueError("kd_cuts: no rank has a cell")
    whole_lo = np.min(lows, axis=0)
    whole_hi = np.max([b[1] for b in bounds if b[1] is not None], axis=0)
    tree = []
    regions = [None] * parts

    def cut(lo, hi, first, n, which):
        if n == 1:
            regions[first] = tuple(float(v) for pair in zip(lo, hi) for v in pair)
            return -1 - first
        axis = int(np.argmax(hi - lo))
        values = np.sort(centres[which, axis])
        picked = values[np.linspace(0, len(values) - 1, min(sample, len(values))).astype(int)] \
            if len(values) else values
        pooled = blocks.all_gather({me: (picked, len(values))})
        samples = np.concatenate([p for p, _ in pooled]) if pooled else np.zeros(0)
        weights = np.concatenate([np.full(len(p), count / len(p)) for p, count in pooled
                                  if len(p)]) if len(samples) else np.zeros(0)
        below_parts = n // 2
        position = 0.5 * (lo[axis] + hi[axis])
        if len(samples):
            order = np.argsort(samples, kind="stable")
            cumulative = np.cumsum(weights[order])
            target = cumulative[-1] * below_parts / n
            k = int(np.searchsorted(cumulative, target))
            k = min(max(k, 0), len(samples) - 1)
            ordered = samples[order]
            # Between the k-th centre and the next larger one, so the k-th goes below
            # and the cut runs between centres, not through a layer of them.
            larger = ordered[ordered > ordered[k]]
            position = float(0.5 * (ordered[k] + larger[0])) if len(larger) \
                else float(ordered[k])
            # Strictly inside, so both sides have a region's volume.
            if not lo[axis] < position < hi[axis]:
                position = 0.5 * (lo[axis] + hi[axis])
        node = len(tree)
        tree.append(None)
        upper = hi.copy()
        upper[axis] = position
        lower = lo.copy()
        lower[axis] = position
        mine = centres[which, axis] < position
        below = cut(lo, upper, first, below_parts, which[mine])
        above = cut(lower, hi, first + below_parts, n - below_parts, which[~mine])
        tree[node] = (axis, position, below, above)
        return node

    cut(whole_lo.astype(np.float64), whole_hi.astype(np.float64), 0, parts,
        np.arange(len(centres)))
    return Cuts(tree, regions)


def redistribute(data, cuts=None, fields=None):
    """Moves a partitioned mesh's cells into regions, each cell to every region it meets.

    It is VTK's ``vtkRedistributeDataSetFilter`` with
    ``ASSIGN_TO_ALL_INTERSECTING_REGIONS``.

    Parameters
    ----------
    data : PartitionedDataSet
        The pieces, in one process or over MPI ranks (collective): unstructured
        solid cells of straight geometry, or structured grids (listed as
        hexahedra).
    cuts : Cuts, optional
        The regions (``kd_cuts``'s, by default ``kd_cuts(data)``): region ``k``
        is the ``k``-th of the result's pieces, over every rank, the regions
        shared out to the ranks in order as evenly as they go.
    fields : sequence of str, optional
        The point and cell fields to carry (fields of order 1, or values on
        points or cells); every such field by default.

    Returns
    -------
    PartitionedDataSet
        One piece a region of this rank's, in ``data``'s world: an unstructured
        mesh of the cells whose boxes meet the region, ``DUPLICATECELL`` where
        the region does not hold the box's centre (``Cuts.region_of``), other
        marks as they came; its points those its cells use, on the common
        origin of the pieces.

    Raises
    ------
    ValueError
        If there are fewer regions than ranks.
    NotImplementedError
        For polyhedra, curved geometry, cells that are not solids, or fields of
        a higher order (#700).
    KeyError
        If a field asked for is not on the pieces.

    Notes
    -----
    ``DUPLICATECELL`` cells of the input (a ghost layer) are left behind: each
    cell is sent by the piece that owns it. Nothing is split at the cuts; a
    region's cells reach past its box by up to a cell.
    """
    world = data.world
    cuts = kd_cuts(data) if cuts is None else cuts
    parts = len(cuts.regions)
    if parts < world.size:
        raise ValueError(f"redistribute: {parts} regions for {world.size} ranks; every "
                         f"rank needs one")
    origin = np.asarray(common_origin(data, "redistribute"), np.float64)
    device = _device(data)
    shares = np.array_split(np.arange(parts), world.size)
    mine = shares[world.rank]
    blocks = tc.Blocks([device] * len(mine), world)
    if list(blocks.local) != [int(k) for k in mine]:
        raise RuntimeError("redistribute: the regions' blocks are not in rank order")
    pieces = [piece for piece in data if piece.num_cells]
    names = _carried(pieces[0], fields) if pieces else (list(fields) if fields else [])
    hosts = [_host(piece, names, origin) for piece in pieces]
    # Every rank's fields, kinds, types and units, for regions that receive nothing.
    schema = {name: (kind, values.dtype.str, values.shape[1:], unit)
              for name, (kind, values, unit) in (hosts[0].fields.items() if hosts else ())}
    schemas = blocks.all_gather(dict.fromkeys(blocks.local, schema)) if len(mine) else []
    schema = next((s for s in schemas if s), schema)
    boxes = np.array([[r[0], r[2], r[4], r[1], r[3], r[5]] for r in cuts.regions])
    span = float(np.max(boxes[:, 3:] - boxes[:, :3])) if len(boxes) else 1.0
    reach = _REACH * span
    dtype = pieces[0].dtype if pieces else tack.f32
    outgoing = {int(mine[0]): {}} if len(mine) else {}
    with device:
        for p, host in enumerate(hosts):
            lo = host.lo + origin
            hi = host.hi + origin
            owner = cuts.region_of((lo + hi) / 2)
            for k, region in enumerate(boxes):
                meets = np.flatnonzero(np.all(lo <= region[3:] + reach, axis=1)
                                       & np.all(hi >= region[:3] - reach, axis=1))
                if not len(meets):
                    continue
                types, offsets, connectivity, used, cells = _subset(
                    host.types, host.offsets, host.connectivity, meets)
                marks = host.marks[cells].copy()
                marks[owner[cells] != k] |= int(Ghosts.DUPLICATECELL)
                message = outgoing[int(mine[0])].setdefault(k, {})
                prefix = f"{world.rank}.{p}."
                message[prefix + "types"] = tack.array(types, tack.u8)
                message[prefix + "offsets"] = tack.array(offsets, tack.i64)
                message[prefix + "connectivity"] = tack.array(connectivity, tack.i64)
                message[prefix + "points"] = tack.array(
                    np.ascontiguousarray(host.points[used], dtype.numpy_dtype),
                    tack.vec(3, dtype))
                message[prefix + "marks"] = tack.array(marks, tack.u8)
                for name, (kind, values, _) in host.fields.items():
                    chosen = values[used] if kind == "points" else values[cells]
                    message[prefix + "f:" + name] = _sent(chosen)
    if hosts and not len(mine):
        raise ValueError("redistribute: a rank with cells has no region to send from")
    received = blocks.exchange(outgoing) if len(mine) else {}
    out = []
    for k in mine:
        out.append(_assembled(received.get(int(k), {}), schema, dtype, origin, device,
                              data))
    return PartitionedDataSet(out, world)


def _sent(values):
    """Field values as a Tack array, a vector field's as vectors."""
    values = np.ascontiguousarray(values)
    if values.ndim == 2:
        return tack.array(values, tack.vec(values.shape[1], _element(values.dtype)))
    return tack.array(values, _element(values.dtype))


def _element(dtype):
    return {np.dtype(np.float32): tack.f32, np.dtype(np.float64): tack.f64,
            np.dtype(np.int32): tack.i32, np.dtype(np.int64): tack.i64,
            np.dtype(np.uint8): tack.u8, np.dtype(np.uint32): tack.u32,
            np.dtype(np.int8): tack.i8, np.dtype(np.uint16): tack.u16,
            np.dtype(np.int16): tack.i16, np.dtype(np.uint64): tack.u64}[np.dtype(dtype)]


def _assembled(messages, schema, dtype, origin, device, data):
    """One region's mesh from what it received, pieces end to end in order of source."""
    parts = {}
    for source in sorted(messages):
        for key, array in messages[source].items():
            # "rank.piece.name": a field's name, after "f:", may hold dots itself.
            rank, piece, name = key.split(".", 2)
            parts.setdefault((source, int(rank), int(piece)), {})[name] = array.numpy()
    types, offsets, connectivity, points, marks = [], [np.zeros(1, np.int64)], [], [], []
    values = {name: [] for name in schema}
    base = 0
    entries = 0
    for key in sorted(parts):
        part = parts[key]
        types.append(part["types"])
        offsets.append(part["offsets"][1:] + entries)
        entries += int(part["offsets"][-1])
        connectivity.append(part["connectivity"] + base)
        points.append(part["points"].reshape(-1, 3))
        marks.append(part["marks"])
        for name in schema:
            values[name].append(part["f:" + name])
        base += len(points[-1])
    offsets = np.concatenate(offsets).astype(np.int64)
    with device:
        n = len(offsets) - 1
        cat = (lambda xs, empty: np.concatenate(xs) if xs else empty)
        topology = UnstructuredTopology(
            tack.array(cat(types, np.zeros(0, np.uint8)), tack.u8),
            tack.array(offsets, tack.i64),
            tack.array(cat(connectivity, np.zeros(0, np.int64)), tack.i64),
            num_points=base)
        positions = np.ascontiguousarray(cat(points, np.zeros((0, 3))), dtype.numpy_dtype)
        cell_marks = cat(marks, np.zeros(0, np.uint8))
        out = DataSet(topology, tack.array(positions, tack.vec(3, dtype)), dtype=dtype,
                      ghosts=Ghosts(cells=tack.array(cell_marks, tack.u8),
                                    points=tack.zeros((base,), tack.u8)),
                      origin=tuple(float(v) for v in origin), unit=_unit(data))
        for name, (kind, typestr, shape, unit) in schema.items():
            empty = np.zeros((0, *shape), np.dtype(typestr))
            joined = cat(values[name], empty)
            space = H1(out, 1) if kind == "points" else Constant(out)
            out.fields[name] = Field(space, _sent(joined), unit)
    assert n == out.num_cells
    return out


def _unit(data):
    first = next(iter(data), None)
    return first.unit if first is not None else None
