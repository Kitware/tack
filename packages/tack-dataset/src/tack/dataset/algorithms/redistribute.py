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
  it uses and its point and cell fields. By default (``boundary="duplicate"``) a
  cell belongs to the region its box's centre lies in, and in the others it meets
  it is marked ``DUPLICATECELL``, as a ghost layer is; nothing is split, so a
  renderer that clips its rays to its region samples a copy only on its own side.
  With ``boundary="split"`` a cell is clipped at the cut planes instead
  (``clip`` by the region's box), so each region holds only what lies in it: for
  geometry drawn rather than marched, which nothing else confines to a region
  (or draw the duplicates with ``Cuts.clipping_planes``). The cells a region
  receives are one unstructured mesh, its points not merged (a point several cells
  share across pieces is several points at one position, with one value).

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
from tack.dataset.spaces import H1, L2, Constant
from tack.dataset.topology import StructuredTopology, UnstructuredTopology

__all__ = ["Cuts", "kd_cuts", "redistribute"]

#: How far past the box of a curved cell's nodes its box is taken to reach, of the
#: box's extent on each side: a quadratic between its nodes bulges past them.
_BULGE = 0.25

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

    def clipping_planes(self, region):
        """The planes that bound a region where it meets another.

        Parameters
        ----------
        region : int
            The region.

        Returns
        -------
        list of tuple
            ``(origin, normal)`` a face of the region's box that lies inside the
            domain (the regions' whole box), its normal pointing into the region:
            at most six. A mapper that keeps the side its clipping planes'
            normals point to (VTK's ``vtkMapper::AddClippingPlane``) then draws
            only the region's part of geometry redistributed with
            ``boundary="duplicate"``.
        """
        box = np.asarray(self.regions[region], np.float64)
        whole = np.asarray(self.regions, np.float64)
        low, high = whole[:, ::2].min(axis=0), whole[:, 1::2].max(axis=0)
        planes = []
        for axis in range(3):
            if box[2 * axis] > low[axis]:
                origin = np.zeros(3)
                origin[axis] = box[2 * axis]
                normal = np.zeros(3)
                normal[axis] = 1.0
                planes.append((origin, normal))
            if box[2 * axis + 1] < high[axis]:
                origin = np.zeros(3)
                origin[axis] = box[2 * axis + 1]
                normal = np.zeros(3)
                normal[axis] = -1.0
                planes.append((origin, normal))
        return planes


def _kind(field):
    """How a field travels (``_cell_nodes.field_kind``): ``"points"``, ``"cells"``,
    ``"nodes"`` (``H1`` above order 1) or ``"blocks"`` (``L2``); ``None`` for one
    ``redistribute`` does not carry (an ``L2`` field whose order varies by cell)."""
    from tack.dataset.algorithms._cell_nodes import field_kind

    kind = field_kind(field)
    if kind == "blocks" and field.space.varies:
        return None
    return kind


def _carried(piece, fields):
    """The names of ``piece``'s fields to carry: ``fields``, or every one it can."""
    if fields is not None:
        for name in fields:
            if name not in piece.fields:
                raise KeyError(f"redistribute: the pieces have no field {name!r}")
            if _kind(piece.fields[name]) is None:
                raise NotImplementedError(
                    f"redistribute does not carry {name!r}: an L2 field whose order "
                    f"varies by cell, or a field of another space (#700)")
        return list(fields)
    return [name for name in piece.fields if _kind(piece.fields[name]) is not None]


class _Host(NamedTuple):
    """A piece's cells on the host, in world coordinates less the common origin."""

    types: np.ndarray
    offsets: np.ndarray
    connectivity: np.ndarray
    points: np.ndarray
    fields: dict          # name -> (kind, host values, unit): an H1 field's at the
    #                       points, an L2 field's None
    marks: np.ndarray
    lo: np.ndarray        # each cell's box
    hi: np.ndarray
    own: np.ndarray       # each cell's id in ``piece``
    piece: object         # for its fields' and its geometry's nodes, cell by cell
    curved: bool          # whether its geometry is above order 1


def _host(piece, names, origin):
    """``piece``'s own cells (not ``DUPLICATECELL``) on the host; a structured grid's
    listed as hexahedra."""
    from tack.dataset.algorithms.extract_cells import extract_cells

    if isinstance(piece.topology, StructuredTopology):
        piece = extract_cells(piece, np.arange(piece.num_cells), fields=names)
    topology = piece.topology
    geometry = piece.geometry
    if (not isinstance(topology, UnstructuredTopology) or topology.has_polyhedra
            or not isinstance(geometry.space, H1)):
        raise NotImplementedError("redistribute takes shaped cells of an H1 geometry, "
                                  "and structured grids (#700)")
    curved = geometry.space.order > 1
    types = arrays.materialize(topology.types).numpy().astype(np.uint8)
    offsets = arrays.materialize(topology.offsets).numpy().astype(np.int64)
    connectivity = arrays.materialize(topology.connectivity).numpy().astype(np.int64)
    points = piece.positions().astype(np.float64).reshape(-1, 3) \
        + (np.asarray(piece.origin, np.float64) - origin)
    fields = {}
    for name in names:
        field = piece.fields[name]
        kind = _kind(field)
        values = None
        if kind != "blocks":
            values = arrays.materialize(field.values).numpy()
            if kind == "nodes":
                # The points' values come first among an H1 field's.
                values = values[:piece.num_points]
        fields[name] = (kind, values, field.unit)
    marks = np.zeros(piece.num_cells, np.uint8)
    if piece.ghosts is not None and piece.ghosts.cells is not None:
        marks = piece.ghosts.cells.numpy().astype(np.uint8)
    own = (marks & int(Ghosts.DUPLICATECELL)) == 0
    counts = np.diff(offsets)
    if piece.num_cells and (counts == 0).any():
        raise ValueError("redistribute: a cell without points has no box")
    if piece.num_cells and curved:
        lo, hi = _curved_boxes(piece, origin)
    elif piece.num_cells:
        at = points[connectivity]
        starts = offsets[:-1]
        lo = np.minimum.reduceat(at, starts, axis=0)
        hi = np.maximum.reduceat(at, starts, axis=0)
    else:
        lo = hi = np.zeros((0, 3))
    keep = np.arange(piece.num_cells)
    if not own.all():
        keep = np.flatnonzero(own)
        types, offsets, connectivity, used, cells = _subset(types, offsets, connectivity,
                                                            keep)
        points = points[used]
        fields = {name: (kind, None if values is None else
                         values[used] if kind in ("points", "nodes") else values[keep], unit)
                  for name, (kind, values, unit) in fields.items()}
        marks, lo, hi = marks[keep], lo[keep], hi[keep]
    return _Host(types, offsets, connectivity, points, fields, marks, lo, hi, keep, piece,
                 curved)


def _curved_boxes(piece, origin):
    """Each curved cell's box: its geometry's nodes', widened by ``_BULGE`` of it."""
    from tack.dataset.algorithms._cell_nodes import _ramp, value_places

    geometry = piece.geometry
    values = arrays.materialize(geometry.values)
    sizes, starts, places = value_places(geometry.space, values)
    nodes = values.numpy().astype(np.float64).reshape(-1, 3) \
        + (np.asarray(piece.origin, np.float64) - origin)
    # Cell c's node n at places[starts[c] + n]; a node the space does not keep (an
    # order-2 pyramid's face centre) is at its size, and its neighbours bound it.
    at = nodes[np.minimum(places[np.repeat(starts, sizes) + _ramp(sizes)], len(nodes) - 1)]
    first = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    lo = np.minimum.reduceat(at, first, axis=0)
    hi = np.maximum.reduceat(at, first, axis=0)
    pad = _BULGE * (hi - lo)
    return lo - pad, hi + pad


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


def kd_cuts(data, parts=None, fields=None, sample=SAMPLE, level=None):
    """Cuts a partitioned mesh's domain into regions of about as many cells each.

    Parameters
    ----------
    data : PartitionedDataSet or OctreeDataSet
        The pieces, in one process or over MPI ranks (collective); or a rank's
        part of an octree (its own leaves; a ghost ring is left out).
    parts : int, optional
        How many regions (default the world's ranks).
    fields : sequence of str, optional
        Unused by the cuts; accepted so that ``kd_cuts`` and ``redistribute``
        take the same pieces alike.
    sample : int, optional
        Each rank's centres a split samples, at most (default 4096).
    level : int, optional
        For an octree, the level whose lattice the planes lie on (default
        ``min(2, finest)``, a quarter root): a leaf that fine or finer never
        crosses a plane. Unused for meshes.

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
    from tack.dataset.octree import OctreeDataSet

    if isinstance(data, OctreeDataSet):
        from tack.dataset.algorithms._octree_redistribute import octree_kd_cuts

        # Planes on a lattice, shared by leaf counts from every rank's histograms
        # (plan octree-redistribution.md, D2).
        return octree_kd_cuts(data, parts, level)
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


def redistribute(data, cuts=None, fields=None, boundary="duplicate"):
    """Moves a partitioned mesh's cells into regions, each cell to every region it meets.

    It is VTK's ``vtkRedistributeDataSetFilter``, with
    ``ASSIGN_TO_ALL_INTERSECTING_REGIONS`` (``"duplicate"``) or
    ``SPLIT_BOUNDARY_CELLS`` (``"split"``).

    Parameters
    ----------
    data : PartitionedDataSet or OctreeDataSet
        The pieces, in one process or over MPI ranks (collective): unstructured
        shaped cells (solids, surfaces, lines) of an ``H1`` geometry of any order,
        or structured grids (listed as hexahedra). Or a rank's part of an octree,
        without its ghost ring: its leaves go whole to every region they meet,
        and the result is the rank's regions as one local forest with its ring
        (see Notes).
    cuts : Cuts, optional
        The regions (``kd_cuts``'s, by default ``kd_cuts(data)``): region ``k``
        is the ``k``-th of the result's pieces, over every rank, the regions
        shared out to the ranks in order as evenly as they go.
    fields : sequence of str, optional
        The fields to carry: point and cell fields, ``H1`` fields of any order and
        ``L2`` fields of one order; every such field by default. A field above
        order 1, and a curved geometry, travel cell by cell with their nodes and
        are numbered again by each region (``_cell_nodes``, as ``ghost_cells``
        and ``merge_pieces`` move them).
    boundary : {"duplicate", "split"}, optional
        What a cell that crosses a cut becomes: copied whole into every region
        it meets, ``DUPLICATECELL`` where the region does not hold its box's
        centre (default); or clipped at the cut planes (``clip`` by each
        region's box), its parts in the regions that hold them, point fields
        interpolated onto the new points.

    Returns
    -------
    PartitionedDataSet
        One piece a region of this rank's, in ``data``'s world: an unstructured
        mesh of the cells whose boxes meet the region, ``DUPLICATECELL`` where
        the region does not hold the box's centre (``Cuts.region_of``), or their
        parts in the region (``"split"``), other marks as they came; its points
        those its cells use, on the common origin of the pieces.

    Raises
    ------
    ValueError
        If there are fewer regions than ranks, or ``boundary`` is neither.
    NotImplementedError
        For polyhedra, an ``L2`` field whose order varies by cell, or a split of
        a curved geometry or of fields above order 1 (#700).
    KeyError
        If a field asked for is not on the pieces.

    Notes
    -----
    ``DUPLICATECELL`` cells of the input (a ghost layer) are left behind: each
    cell is sent by the piece that owns it. A curved cell counts by the box of its
    geometry's nodes, widened by a quarter of it on each side for its bulge.
    With ``"duplicate"`` nothing is
    split at the cuts and a region's cells reach past its box by up to a cell;
    with ``"split"``, a cell lying in a cut plane (a face of a surface) is in
    both regions it bounds.

    An octree (plan ``octree-redistribution.md``) gives an ``OctreeDataSet``: the
    leaves whose boxes meet this rank's regions, made a local forest (its
    placeholders ``REMOTECELL``), grown by its one-leaf ghost ring
    (``ghost_cells``). A leaf belongs to the region its centre lies in; a copy of
    it in another region is ``DUPLICATECELL``, as the ring's leaves are. Its
    ``cuts`` are the cuts it was given, any ``Cuts`` (a leaf's centre decides
    where it belongs, on a lattice or off it); ``OctreeRenderer`` renders this
    rank's regions of them as its fragments. Only ``"duplicate"``: a leaf is never
    split.
    """
    from tack.dataset.algorithms._cell_nodes import add_nodes
    from tack.dataset.octree import OctreeDataSet

    if isinstance(data, OctreeDataSet):
        from tack.dataset.algorithms._octree_redistribute import octree_redistribute
        from tack.dataset.algorithms.octrees import _names

        if boundary != "duplicate":
            raise ValueError("an octree's leaves are never split: redistribute takes "
                             "boundary='duplicate' for an octree")
        return octree_redistribute(data, kd_cuts(data) if cuts is None else cuts,
                                   _names(data, fields))
    if boundary not in ("duplicate", "split"):
        raise ValueError(f"redistribute's boundary is 'duplicate' or 'split', not "
                         f"{boundary!r}")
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
    if boundary == "split" and any(h.curved or any(kind in ("nodes", "blocks")
                                                   for kind, _, _ in h.fields.values())
                                   for h in hosts):
        raise NotImplementedError("redistribute's split takes a straight geometry and "
                                  "fields of order 1 (#700)")
    # Every rank's fields (kinds, types, units, spaces) and geometry's space, for
    # regions that receive nothing and for the spaces of higher orders.
    schema = _schema(hosts[0]) if hosts else None
    schemas = blocks.all_gather(dict.fromkeys(blocks.local, schema)) if len(mine) else []
    schema = next((s for s in schemas if s is not None), schema)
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
                points = host.points[used]
                marks = host.marks[cells].copy()
                values = {name: (kind, values[used] if kind in ("points", "nodes")
                                 else values[cells])
                          for name, (kind, values, _) in host.fields.items()
                          if kind != "blocks"}
                if boundary == "split":
                    clipped = _clipped(types, offsets, connectivity, points, marks, values,
                                       [(o - origin, n) for o, n in cuts.clipping_planes(k)],
                                       dtype)
                    if clipped is None:
                        continue
                    types, offsets, connectivity, points, marks, values = clipped
                else:
                    marks[owner[cells] != k] |= int(Ghosts.DUPLICATECELL)
                message = outgoing[int(mine[0])].setdefault(k, {})
                prefix = f"{world.rank}.{p}."
                message[prefix + "types"] = tack.array(types, tack.u8)
                message[prefix + "offsets"] = tack.array(offsets, tack.i64)
                message[prefix + "connectivity"] = tack.array(connectivity, tack.i64)
                message[prefix + "points"] = tack.array(
                    np.ascontiguousarray(points, dtype.numpy_dtype), tack.vec(3, dtype))
                message[prefix + "marks"] = tack.array(marks, tack.u8)
                for name, (kind, chosen) in values.items():
                    message[prefix + "f:" + name] = _sent(chosen)
                # Higher orders, cell by cell: each cell's nodes in its order.
                original = host.own[cells]
                nodal = [(name, host.piece.fields[name]) for name, (kind, _, _)
                         in host.fields.items() if kind in ("nodes", "blocks")]
                if host.curved:
                    nodal.append(("\0geometry", host.piece.geometry))
                for name, field in nodal:
                    sent = {}
                    add_nodes(sent, name, field, original, device)
                    message[prefix + "n:" + name] = sent[f"\0nodes {name}"]
                    message[prefix + "s:" + name] = sent[f"\0sizes {name}"]
    if hosts and not len(mine):
        raise ValueError("redistribute: a rank with cells has no region to send from")
    received = blocks.exchange(outgoing) if len(mine) else {}
    out = []
    for k in mine:
        out.append(_assembled(received.get(int(k), {}), schema, dtype, origin, device,
                              data))
    return PartitionedDataSet(out, world)


def _schema(host):
    """What every region needs to know of the fields and the geometry: ``{"fields":
    {name: (kind, element type, unit, space)}, "geometry": space or None}``, a space
    ``_cell_nodes.space_spec``'s parameters (``None`` at order 1)."""
    from tack.dataset.algorithms._cell_nodes import space_spec

    def no_arrays(values):
        raise NotImplementedError("an L2 field whose order varies by cell (#700)")

    piece = host.piece
    fields = {}
    for name, (kind, _, unit) in host.fields.items():
        field = piece.fields[name]
        spec = space_spec(field.space, no_arrays) if kind in ("nodes", "blocks") else None
        fields[name] = (kind, arrays.element_type(field.values), unit, spec)
    geometry = space_spec(piece.geometry.space, None) if host.curved else None
    return {"fields": fields, "geometry": geometry}


#: The name a cell's marks travel under through ``clip``, which keeps no ghost marks.
_MARKS = "__redistribute_marks__"


def _clipped(types, offsets, connectivity, points, marks, values, planes, dtype):
    """Cells clipped to the inner side of each of ``planes`` (``(origin, normal)``, in the
    points' frame), one plane at a time: ``(types, offsets, connectivity, points,
    marks, values)`` of what is left, or ``None`` for nothing. A box's function (the
    greatest of its faces' distances) is not linear along an edge near its corner,
    and a clip by it placed crossings there wrongly: a surface lost a quad's area at
    each corner of a region."""
    from tack.dataset.algorithms.clip import clip
    from tack.dataset.implicit import Plane

    topology = UnstructuredTopology(tack.array(types, tack.u8), tack.array(offsets, tack.i64),
                                    tack.array(connectivity, tack.i64),
                                    num_points=len(points))
    mesh = DataSet(topology, tack.array(np.ascontiguousarray(points, dtype.numpy_dtype),
                                        tack.vec(3, dtype)), dtype=dtype)
    for name, (kind, chosen) in values.items():
        mesh.fields[name] = Field(H1(mesh, 1) if kind == "points" else Constant(mesh),
                                  _sent(chosen))
    mesh.fields[_MARKS] = Field(Constant(mesh), tack.array(marks.astype(np.int32), tack.i32))
    out = mesh
    for origin, normal in planes:
        # The plane's function is positive on its normal's side, into the region.
        out = clip(out, Plane(tuple(origin), tuple(normal)))
        if not out.num_cells:
            return None
    if not isinstance(out.topology, UnstructuredTopology) or out.topology.has_polyhedra:
        raise NotImplementedError("redistribute's split made polyhedra, which it does "
                                  "not carry yet (#700)")
    t = out.topology
    return (arrays.materialize(t.types).numpy().astype(np.uint8),
            arrays.materialize(t.offsets).numpy().astype(np.int64),
            arrays.materialize(t.connectivity).numpy().astype(np.int64),
            out.positions().astype(np.float64).reshape(-1, 3),
            arrays.materialize(out.fields[_MARKS].values).numpy().astype(np.uint8),
            {name: (kind, arrays.materialize(out.fields[name].values).numpy())
             for name, (kind, _) in values.items()})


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
    """One region's mesh from what it received, pieces end to end in order of source:
    its corners as points, then a curved geometry's and the higher-order fields'
    nodes placed through the region's own spaces (``_cell_nodes.nodes_placed``)."""
    from tack.dataset.algorithms._cell_nodes import nodes_placed

    schema = schema or {"fields": {}, "geometry": None}
    fields = schema["fields"]
    parts = {}
    for source in sorted(messages):
        for key, array in messages[source].items():
            # "rank.piece.name": a field's name, after "f:" or "n:", may hold dots.
            rank, piece, name = key.split(".", 2)
            parts.setdefault((source, int(rank), int(piece)), {})[name] = array
    types, offsets, connectivity, points, marks = [], [np.zeros(1, np.int64)], [], [], []
    values = {name: [] for name, (kind, *_) in fields.items() if kind != "blocks"}
    nodal = []          # each part's nodes and sizes, and where its cells start
    base = 0
    entries = 0
    cells = 0
    for key in sorted(parts):
        part = parts[key]
        part_offsets = part["offsets"].numpy()
        types.append(part["types"].numpy())
        offsets.append(part_offsets[1:] + entries)
        entries += int(part_offsets[-1])
        connectivity.append(part["connectivity"].numpy() + base)
        points.append(part["points"].numpy().reshape(-1, 3))
        marks.append(part["marks"].numpy())
        for name in values:
            values[name].append(part["f:" + name].numpy())
        count = len(part_offsets) - 1
        nodal.append((part, cells, count))
        base += len(points[-1])
        cells += count
    offsets = np.concatenate(offsets).astype(np.int64)
    with device:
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

        def nodes(name):
            return [{"cell_at": tack.array(np.arange(start, start + count, dtype=np.int64),
                                           tack.i64),
                     f"\0nodes {name}": part["n:" + name],
                     f"\0sizes {name}": part["s:" + name]}
                    for part, start, count in nodal if count]

        if schema["geometry"] is not None:
            space = H1(out, **schema["geometry"])
            corners = out.geometry.values
            out.geometry = Field(space, nodes_placed(space, corners, nodes("\0geometry"),
                                                     "\0geometry", corners))
        for name, (kind, element, unit, spec) in fields.items():
            if kind == "blocks":
                made = L2(out, **spec)
                like = next((part["n:" + name] for part, _, count in nodal if count),
                            tack.zeros((0,), element))
                out.fields[name] = Field(made, nodes_placed(made, like, nodes(name), name),
                                         unit)
                continue
            joined = _sent(np.concatenate(values[name])) if values[name] else \
                tack.zeros((0,), element)
            if kind == "nodes":
                made = H1(out, **spec)
                out.fields[name] = Field(made, nodes_placed(made, joined, nodes(name), name,
                                                            joined), unit)
            else:
                space = H1(out, 1) if kind == "points" else Constant(out)
                out.fields[name] = Field(space, joined, unit)
    assert cells == out.num_cells
    return out


def _unit(data):
    first = next(iter(data), None)
    return first.unit if first is not None else None
