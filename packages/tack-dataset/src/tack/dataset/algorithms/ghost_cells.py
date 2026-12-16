# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Ghost cells for the pieces of a partitioned dataset, and refreshing their values.

``ghost_cells`` gives each piece a layer of its neighbours' cells, as VTK's
``vtkGhostCellsGenerator`` does, through ``tack.communication``: the same code
in one process (pieces on any devices) and across MPI ranks.

1. Each piece keys its boundary points by their exact position (a hash of
   the coordinates' bits) and the keys are sorted over every block
   (``tack.communication.sort_by_key``), which brings every copy of a point
   to one block.
2. There, points at one position on several pieces are matched, and each
   piece hears which other pieces hold each of its boundary points, and at
   which index. A point's owner is the lowest piece holding it, as ``split``
   decides; the point's identity everywhere is (owner, index there).
3. Each piece sends each neighbour its cells that use a point they share,
   with those cells' points (their identities, positions and point fields)
   and cell fields.
4. Each piece appends what it received: the cells as ``DUPLICATECELL``,
   points it has not already got -- one per identity, wherever it came from
   -- as ``DUPLICATEPOINT``, as are its own shared points another piece owns.

The result keeps the two exchanges a refresh needs (each ghost cell from the
piece that sent it, each ghost point from its owner) as ``Plan``s, which
``update_ghosts`` runs for named fields, and its points' and cells' identities,
from which it makes a plan per space of higher order (``_node_plans``).

The matching and assembly run on the host, and the exchanges on the pieces'
devices: ghost generation is set-up work, done once per decomposition.
"""

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.dataset import _matching
from tack.dataset._matching import INDEX_BITS, INDEX_MASK
from tack.dataset.algorithms._cell_nodes import add_nodes, field_kind, nodes_placed, space_spec
from tack.dataset.algorithms._common import _csr_rows, _device_rows, _tolerance
from tack.dataset.algorithms._node_plans import refresh
from tack.dataset.algorithms._structured_ghosts import structured_ghost_cells
from tack.dataset.carry import _take
from tack.dataset.dataset import DataSet, Field, field_label, is_field_key
from tack.dataset.ghosts import Ghosts
from tack.dataset.global_ids import GlobalIds
from tack.dataset.partitioned import PartitionedDataSet, agree, common_origin, field_units
from tack.dataset.sets import Set
from tack.dataset.spaces import H1, L2, Constant, Values
from tack.dataset.topology import StructuredTopology, UnstructuredTopology


def _polyhedral(topology):
    """Whether ``topology`` is a polyhedral one (not polygons or polylines)."""
    from tack.dataset.polyhedra import PolygonalTopology, PolyhedralTopology, PolylineTopology

    return isinstance(topology, PolyhedralTopology) and not isinstance(
        topology, (PolygonalTopology, PolylineTopology))

__all__ = ["ghost_cells", "update_ghosts"]


def ghost_cells(data, layers=1, world=None, fields=None, tolerance=0.0):
    """Grows each piece by layers of its neighbours' cells, marked as ghosts.

    It is VTK's ``vtkGhostCellsGenerator``.

    Each piece gains the cells of other pieces that use a point it shares with
    them (``DUPLICATECELL``), and their points it lacks (``DUPLICATEPOINT``); a
    point several pieces share belongs to the lowest of them, and is
    ``DUPLICATEPOINT`` in the others. Input marks come along: ``HIDDENCELL``
    and the other bits are copied with each cell. Pieces neighbour where they
    share points at the same position. A polyhedron is sent with its faces,
    wound out of it, and the piece's faces are matched again, so a face a
    ghost shares with the piece's own cell is one face.

    Point and cell fields (``H1`` of order 1, ``Constant``, values on points
    or cells) are carried, and fields of higher order and a curved geometry
    too (``H1`` above order 1, ``L2`` of any order or an order per cell): each
    ghost cell with its nodes, placed through the grown piece's own numbering,
    so a node it shares with the piece's cells is one value (on structured
    pieces the owner's, as their points take). Point and cell sets keep their
    members, and global ids come along where every piece has them, points then
    matched by their ids rather than their positions. ``update_ghosts``
    refreshes a field's ghost values from their owners afterwards, after a
    filter that is right only where it sees every neighbour.

    Structured pieces (``StructuredTopology``, each placed by its ``offset``,
    together tiling a box of cells, as ``split``'s and VTK's image pieces do)
    stay structured: each becomes its block grown by ``layers`` cells, as far
    as the box goes, with its values from the pieces that own them, and its
    implicit coordinates grown with it; fields of higher order and a curved
    geometry are remade on the grown block.

    An ``AMRDataSet``'s boxes each grow by ``layers`` cells within their
    level's domain, the ghosts marked ``DUPLICATECELL`` and
    ``DUPLICATEPOINT``: a ghost a sibling box holds is its value, copied
    (AMReX's ``FillBoundary``); one no sibling holds takes the coarser level's
    -- the coarse cell's value for a cell, the coarse cell's corners' by
    linear weights for a point (``FillPatchTwoLevels``) -- and one neither
    holds is hidden. A grid's ghost positions are filled the same way, so
    rectilinear and curvilinear boxes grow too. Ghosts a finer box covers are
    marked refined. ``update_ghosts`` refreshes them, ``average_down`` puts
    fine data into coarse cells.

    An ``OctreeDataSet`` (a rank's part of a forest, ``partial=True``, over its
    ``world``) gains a ring one leaf deep: every leaf of another rank that touches
    one of its own by a face, an edge or a corner, with its owner's values and
    marks, as a ``DUPLICATECELL`` leaf, so every dual cell around the rank's leaves
    (a contour's, a gradient's) is whole on it. Each leaf at the region's edge
    probes the cells a level finer around it, ``Routing`` takes each to the rank
    whose leaf holds it, and a cell refined further there is probed again a level
    finer, so octrees without 2:1 balance get their ring too. Reductions skip the
    ghosts, which their owners count.

    Parameters
    ----------
    data : PartitionedDataSet, AMRDataSet or OctreeDataSet
        This rank's pieces, without ghost cells, on any devices: all
        unstructured (``UnstructuredTopology``, polyhedra or polygons beside
        shapes too), all polyhedral (``PolyhedralTopology``) or all
        structured. Or a hierarchy, or a rank's part of an octree.
    layers : int, optional
        The layers, at least 1 (default 1): the first, every filter's need,
        is the cells that use a point a piece shares; each further layer the
        cells, of any piece, that use a point of the layer before (a corner's
        diagonal neighbours included), as ``split``'s ghost layers and
        ``vtkGhostCellsGenerator``'s grow. Pieces thinner than ``layers``
        cells are fine: a layer reaches past them to the pieces beyond.
    world : tack.communication.World, optional
        The world the pieces live in; ``data.world`` (this process alone) by
        default.
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none.
    tolerance : float or quantity, optional
        The farthest apart, in the spatial unit, two copies of a shared point
        may be (chains of them too), for pieces whose copies differ in their
        last bits; by default they must be exactly equal.

    Returns
    -------
    PartitionedDataSet, AMRDataSet or OctreeDataSet
        The grown pieces, the hierarchy of grown boxes, or the octree with its
        ring.

    Raises
    ------
    ValueError
        If ``layers`` is below 1, ``tolerance`` is negative, there are more
        pieces than identities can number, or a piece already has ghost cells;
        of an octree, if ``layers`` is not 1, a ``tolerance`` is given, or
        ``world`` is not the octree's.
    TypeError
        If ``data`` is not a ``PartitionedDataSet``, an ``AMRDataSet`` or an
        ``OctreeDataSet``, a
        piece's topology is not unstructured, polyhedral or structured, its
        pieces are of more than one kind (structured, unstructured,
        polyhedral; or the default reading's polyhedra beside shapes and
        ``polyhedral="all"``'s: ``as_polyhedra`` makes the shaped ones
        polyhedral), or a field is not one ``ghost_cells`` carries.
    KeyError
        If a piece has no field of a name in ``fields``.
    NotImplementedError
        If a piece is a mesh of lines, or a geometry is not one
        ``ghost_cells`` carries.
    """
    if isinstance(layers, bool) or not isinstance(layers, (int, np.integer)) or layers < 1:
        raise ValueError(f"ghost_cells makes one or more layers, not {layers!r}")
    from tack.dataset.octree import OctreeDataSet

    if isinstance(data, OctreeDataSet):
        if layers != 1 or tolerance:
            raise ValueError("an octree's ghost ring is one leaf deep and matches cells by their "
                             "keys: layers=1, no tolerance")
        if world is not None and world is not data.world:
            raise ValueError("an octree's ranks are its world: give world= to the octree")
        from tack.dataset.algorithms._octree_ghosts import octree_ghost_cells
        from tack.dataset.algorithms.octrees import _names

        return octree_ghost_cells(data, _names(data, fields))
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.amr_ghosts import amr_ghost_cells

        return amr_ghost_cells(data, int(layers), fields)
    if not isinstance(data, PartitionedDataSet):
        raise TypeError(f"ghost_cells takes a PartitionedDataSet, not {type(data).__name__}")
    world = data.world if world is None else world
    pieces = list(data)
    names = []

    def check():                             # on every rank, in the origin's gather
        names.extend(_carried(pieces, fields, high_order=True))
        for i, piece in enumerate(pieces):
            _check_piece(i, piece)

    # Positions are matched as they are; the fields' units agreed in the same gather.
    common_origin(data, "ghost_cells", world, check,
                  units_of=lambda: field_units("ghost_cells", pieces, names))
    tolerance = _tolerance(data, tolerance, "ghost_cells")
    blocks = tc.Blocks([piece.device for piece in pieces], world)
    if blocks.count > 1 << (63 - INDEX_BITS):
        raise ValueError(f"ghost_cells handles up to {1 << (63 - INDEX_BITS)} pieces")
    # 0 unstructured, 1 structured, 2 polyhedral, 3 unstructured with polyhedra
    # beside shapes: every rank's.
    kinds = {g: 1 if isinstance(p.topology, StructuredTopology) else
             (2 if _polyhedral(p.topology) else
              (3 if getattr(p.topology, "has_polyhedra", False) else 0))
             for g, p in zip(blocks.local, pieces)}
    every = blocks.all_gather(kinds)
    if blocks.count and all(k == 1 for k in every):
        out, plans = structured_ghost_cells(blocks, pieces, int(layers), names)
        result = PartitionedDataSet(out, world=world)
        result._ghost_plans = plans
        return result
    if 3 in every and 2 in every:
        raise TypeError("ghost_cells takes pieces read alike, not some with polyhedra beside "
                        "shaped cells (vtk_to_dataset's default reading) and some all "
                        'polyhedra (polyhedral="all"): read every piece the same way')
    if len(set(every) - {3}) > 1 or (3 in every and set(every) - {0, 3}):
        raise TypeError("ghost_cells takes pieces all structured, all unstructured or all "
                        "polyhedral, not a mix (as_polyhedra makes an unstructured piece "
                        "polyhedral)")

    # Polyhedra beside shapes anywhere: every unstructured piece sends its cells'
    # faces (none for a shape) and joins what it receives by them.
    rings = 3 in every
    hosts = {g: _host(piece, rings) for g, piece in zip(blocks.local, pieces)}
    # Global ids come along where every piece has them, and points are matched
    # by them then, by position otherwise.
    numbered = {kind: bool(blocks.all_reduce({
        g: int(p.global_ids is not None and getattr(p.global_ids, kind) is not None)
        for g, p in zip(blocks.local, pieces)}, "min")) if blocks.count else False
        for kind in ("points", "cells")}

    def entry(g, piece):
        chosen = hosts[g]["candidates"]
        unmarked = np.zeros(len(chosen), np.uint8)
        if numbered["points"]:
            return (chosen, [piece.global_ids.points.numpy()[chosen].astype(np.uint64)],
                    unmarked)
        return (chosen, _take_host(hosts[g]["device_positions"], chosen).reshape(-1, 3),
                unmarked)

    entries = {g: entry(g, piece) for g, piece in zip(blocks.local, pieces)}
    near = tolerance and not numbered["points"]
    partners = (_matching.match_positions(blocks, entries, tolerance) if near
                else _matching.match(blocks, {g: e if numbered["points"] else
                                              (e[0], _matching.position_bits(e[1]), e[2])
                                              for g, e in entries.items()}))
    owners = {g: _matching.owners(g, hosts[g]["num_points"], partners[g],
                                  np.zeros(hosts[g]["num_points"], bool))
              for g in blocks.local}
    if near:
        _matching.settled(blocks, owners, partners)
    needed = _needed(blocks, hosts, partners, owners, int(layers))
    sent = _ghost_parts(blocks, pieces, hosts, needed, owners, names, numbered)
    incoming = blocks.exchange(sent)

    out, receive_points, receive_cells, identities = [], {}, {}, {}
    for g, piece in zip(blocks.local, pieces):
        result, points_from, cells_from, identities[g] = _appended(
            g, piece, hosts[g], owners[g], incoming[g], names, numbered, blocks)
        out.append(result)
        receive_points[g], receive_cells[g] = points_from, cells_from
    point_plan = _matching.plan(blocks, receive_points)
    cell_plan = _matching.plan(blocks, receive_cells)
    result = PartitionedDataSet(out, world=world)
    result._ghost_plans = {"points": point_plan, "cells": cell_plan,
                           "identities": identities, "layers": int(layers), "nodes": {}}
    return result


def update_ghosts(data, *fields):
    """Copies fields' values on ghost points and cells from their owners, in place.

    A filter that needs each entity's neighbours -- ``project`` to points,
    point gradients -- is right on what a piece owns and wrong on the ghost
    layer's rim; refreshing the ghosts makes a second such filter right too.
    Each value a piece holds but does not own comes from its owner -- the
    lowest piece with a cell of its own that has it, so a node on an edge or
    face pieces share is owned with that edge's or face's points. One
    exchange moves all the point fields, one all the cell fields, and one the
    fields of each space of higher order (its plan made on first use and
    kept, but for an order per cell or a DOF table's numbering, made each
    time).

    Parameters
    ----------
    data : PartitionedDataSet
        Pieces ``ghost_cells`` or ``ghost_points`` made.
    *fields : str or tuple
        The fields, by key: explicit values on every piece, on points or
        cells, and on pieces ``ghost_cells`` made fields of higher order too
        (``H1`` above order 1, ``L2``).

    Raises
    ------
    ValueError
        If ``data`` was not made by ``ghost_cells`` or ``ghost_points``.
    KeyError
        If a piece lacks a field.
    TypeError
        If a field is not one ``update_ghosts`` refreshes, or does not hold a
        Tack array to write in place.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.algorithms.amr_ghosts import amr_update_ghosts

        amr_update_ghosts(data, fields)
        return
    plans = getattr(data, "_ghost_plans", None)
    if plans is None:
        raise ValueError("update_ghosts needs the PartitionedDataSet ghost_cells or "
                         "ghost_points made, which keeps the exchanges")
    pieces = list(data)
    blocks = plans["points"].blocks
    if not blocks.count:
        return                              # no pieces anywhere: nothing to refresh
    by_kind = {"points": {g: {} for g in blocks.local}, "cells": {g: {} for g in blocks.local}}
    higher = []
    agree(blocks.world, _gather_updated, fields, blocks, pieces, by_kind, higher,
          "identities" in plans)
    for kind, values in by_kind.items():
        # Every rank's pieces' say, a rank without pieces too: it takes part in the
        # exchange the others run.
        if blocks.all_reduce({g: int(bool(values[g])) for g in blocks.local}, "max"):
            plans[kind].run(values)
    if blocks.all_reduce({g: len(higher) for g in blocks.local}, "max"):
        refresh(blocks, pieces, plans, higher)


def _gather_updated(fields, blocks, pieces, by_kind, higher, placed):
    """Each piece's arrays of ``fields`` into ``by_kind``, by the kind of field, and the
    names of fields of higher order into ``higher``, refusing a piece without one,
    or one ``update_ghosts`` cannot refresh (of higher order unless ``placed``:
    pieces ``ghost_cells`` made)."""
    for name in fields:
        for g, piece in zip(blocks.local, pieces):
            if name not in piece.fields:
                raise KeyError(f"partition {g - blocks.local.start} has no field {name!r}")
            field = piece.fields[name]
            kind = field_kind(field)
            if kind in ("nodes", "blocks") and not placed:
                raise TypeError(f"update_ghosts refreshes point and cell fields here; "
                                f"{name!r} is in {field.space!r}, and fields of higher order "
                                "are refreshed on pieces ghost_cells made")
            if kind is None:
                raise TypeError(f"update_ghosts refreshes point, cell, H1 and L2 fields; "
                                f"{name!r} is in {field.space!r}")
            if not isinstance(field.values, tack.Array):
                raise TypeError(f"update_ghosts writes the values in place; {name!r} holds "
                                f"a {type(field.values).__name__}, not a Tack array")
            if kind in ("nodes", "blocks"):
                if name not in higher:
                    higher.append(name)
                continue
            by_kind[kind][g][field_label(name)] = field.values


# -- the pieces ------------------------------------------------------------

def _kind(field):
    space = field.space
    if (isinstance(space, H1) and space.order == 1) or \
            (isinstance(space, Values) and space.on == "points"):
        return "points"
    if isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells"):
        return "cells"
    return None


def _carried(pieces, fields, what="ghost_cells", high_order=False):
    """The names of the fields carried, checked on every piece. ``high_order``: fields
    above order 1 and curved geometries too (``_cell_nodes``)."""
    if not pieces:
        return []
    # Pieces' cells and points travel with their positions at the points: a
    # curved geometry's other nodes would be lost, the pieces made straight,
    # unless they travel with each cell's nodes.
    for i, piece in enumerate(pieces):
        space = piece.geometry.space
        if not high_order and isinstance(space, H1) and space.order > 1:
            raise NotImplementedError(
                f"{what} carries a geometry at the points; partition {i}'s is "
                f"{space!r}, which would come out straight")
        if high_order and not isinstance(space, H1):
            raise NotImplementedError(f"{what} takes an H1 geometry, one position a point; "
                                      f"partition {i}'s is {space!r}")
    names = list(pieces[0].fields) if fields is None else \
        ([fields] if is_field_key(fields) else list(fields))
    for i, piece in enumerate(pieces):
        for name in names:
            if name not in piece.fields:
                raise KeyError(f"partition {i} has no field {name!r}")
            # An H1 field numbered by an element-to-DOF table travels as any other:
            # each cell's nodes read through the table (its corners are its points),
            # and the grown piece's space numbered by entity, as merge_pieces does.
            kind = (field_kind if high_order else _kind)(piece.fields[name])
            if kind is None:
                raise TypeError(f"{what} carries point and cell fields"
                                + (", H1 and L2 fields" if high_order else "")
                                + f"; {name!r} is in {piece.fields[name].space!r} (choose "
                                "others with fields=)")
    return names


def _check_piece(i, piece):
    if not (isinstance(piece.topology, (UnstructuredTopology, StructuredTopology))
            or _polyhedral(piece.topology)):
        raise TypeError(f"ghost_cells takes unstructured, polyhedral or structured pieces; "
                        f"partition {i} is {type(piece.topology).__name__}")
    if piece.topology.dimension == 1:
        raise NotImplementedError(f"ghost_cells matches pieces' cells by their faces; "
                                  f"partition {i} is a mesh of lines, whose faces would "
                                  "be points")
    marks = piece.ghosts
    if marks is not None and marks.cells is not None and \
            (marks.cells.numpy() & Ghosts.DUPLICATECELL).any():
        raise ValueError(f"partition {i} already has ghost cells; remove_ghosts first")


def _on_device(values, device):
    """``values`` (a piece's cell arrays: stored, implicit or NumPy) as a stored Tack
    array on ``device``, for kernels."""
    with device:                    # an implicit array is made on the default device
        if isinstance(values, np.ndarray):
            return tack.array(np.ascontiguousarray(values).reshape(-1))
        return arrays.materialize(values)


def _host(piece, with_rings=False):
    """What the matching and assembly read of a piece, on the host: its cells' points
    as CSR rows (a polyhedron's distinct points), and a polyhedral piece's cells
    as their outward faces too (``rings``), as an unstructured piece's when
    ``with_rings`` (a shape's none)."""
    from tack.dataset.algorithms.generate_global_ids import _boundary_points
    from tack.dataset.polyhedra import outward_rings

    topology = piece.topology
    marks = piece.ghosts
    candidates = _boundary_points(topology)
    if _polyhedral(topology):
        offsets, connectivity = topology.cell_points()
        types = arrays.ConstantArray(42, piece.num_cells, dtype=tack.u8)
        rings = outward_rings(*topology.arrays())
    else:
        offsets, connectivity = topology.offsets, topology.connectivity
        types = topology.types
        rings = None
        if with_rings and topology.has_polyhedra:
            rings = outward_rings(*(getattr(topology, name) for name in topology._POLYHEDRAL))
        elif with_rings:
            rings = (np.zeros(piece.num_cells + 1, np.int64), np.zeros(1, np.int64),
                     np.zeros(0, np.int64))
    geometry = piece.geometry.values
    with piece.device:
        if arrays.size_of(geometry) == piece.num_points:
            positions = arrays.materialize(geometry)
        else:                       # a geometry of higher order holds its nodes
            positions = tack.array(piece.positions(), tack.vec3(arrays.dtype_of(geometry)))
        cell_marks = (tack.zeros((piece.num_cells,), tack.u8) if marks is None
                      or marks.cells is None else arrays.materialize(marks.cells))
    # The piece's arrays stay on its device; what is read of them is taken there
    # (each use reads some cells or points). Copied whole to the host they were
    # 0.75 s of four 4M-cell pieces' ghost cells on CUDA. `_on_host` copies on
    # demand, for polyhedra's faces, which are assembled on the host.
    return {
        "piece": piece,
        "device_cells": tuple(_on_device(a, piece.device) for a in (offsets, connectivity)),
        "device_types": _on_device(types, piece.device),
        "device_positions": positions,
        "device_cell_marks": cell_marks,
        "num_points": piece.num_points,
        "num_cells": piece.num_cells,
        "num_ids": arrays.size_of(connectivity),
        "geometry_dtype": arrays.dtype_of(geometry),
        "candidates": candidates[candidates >= 0].astype(np.int64),
        "rings": rings,
        "on_host": {},
    }


def _on_host(host, name):
    """``host``'s ``name`` (``offsets``, ``connectivity``, ``types``, ``positions``,
    ``cell_marks``, ``point_marks``) copied to the host whole, once."""
    cache = host["on_host"]
    if name not in cache:
        piece = host["piece"]
        if name == "point_marks":
            marks = piece.ghosts
            cache[name] = (np.zeros(piece.num_points, np.uint8) if marks is None
                           or marks.points is None else marks.points.numpy())
        elif name == "positions":
            cache[name] = host["device_positions"].numpy().reshape(-1, 3)
        else:
            values = {"offsets": host["device_cells"][0],
                      "connectivity": host["device_cells"][1],
                      "types": host["device_types"],
                      "cell_marks": host["device_cell_marks"]}[name]
            dtype = np.uint8 if name in ("types", "cell_marks") else np.int64
            cache[name] = np.asarray(arrays.to_host(values), dtype).reshape(-1)
    return cache[name]


def _take_host(values, ids):
    """``values[ids]`` taken on ``values``' device and brought to the host."""
    if not len(ids):
        return np.zeros((0, *arrays.to_host(values[:0]).shape[1:]),
                        arrays.to_host(values[:0]).dtype)
    with values.device:
        return _take(values, tack.array(np.asarray(ids, np.int64), tack.i64)).numpy()


# -- what each piece sends -------------------------------------------------

def _needed(blocks, hosts, partners, owners, layers):
    """The cells each piece sends each other piece, ``{gid: {other: cells}}`` for
    this rank's pieces, in ``layers`` rounds of identities only.

    A piece asks for the cells around its frontier -- first its points other
    pieces share, then the points of the cells the last round brought that it
    had not seen -- by the points' identities. Every piece offers its cells
    within ``layers`` steps of the points it shares, each under its points' identities.
    Requests and offers of one identity meet in a sort over every block
    (``_matching.match``); each offered cell a piece has not been sent goes to
    it, and it hears the identities of that cell's points for the next round."""
    needed = {g: {} for g in blocks.local}
    seen, frontier, offers = {}, {}, {}
    for g in blocks.local:
        host = hosts[g]
        # The identities a piece has: every one it owns (an identity names its
        # owner, so one of this piece's is one of its points) and the others'
        # its shared points carry, kept here. The set of every identity was
        # sorted again in each union and difference: 11 s of a 16M-cell mesh's
        # 14 in four pieces.
        seen[g] = _matching.unique(owners[g][(owners[g] >> INDEX_BITS) != g])
        shared = _matching.unique(partners[g][0])
        frontier[g] = _matching.unique(owners[g][shared])
        # Offered: the cells within ``layers`` of the points another piece holds
        # too, not of every boundary point. A cell another piece asks for has a
        # point a third piece (or the asker) holds too, so it is among them.
        with blocks.device(g):
            offers[g] = _offers(host, owners[g], layers, shared)
    for _ in range(layers):
        entries = {}
        for g in blocks.local:
            cells, ids = offers[g]
            ask = frontier[g]
            index = np.concatenate([cells, -1 - np.arange(len(ask), dtype=np.int64)])
            values = np.concatenate([ids, ask]).astype(np.int64).view(np.uint64)
            flags = np.concatenate([np.zeros(len(cells), np.uint8), np.ones(len(ask), np.uint8)])
            entries[g] = (index, [values], flags)
        found = _matching.match(blocks, entries)
        outgoing = {}
        for g in blocks.local:
            index, other, _, other_flag = found[g]
            offered = (index >= 0) & (other_flag == 1)
            outgoing[g] = {}
            host = hosts[g]
            for b in _matching.unique(other[offered]).tolist():
                cells = _matching.unique(index[offered & (other == b)])
                cells = np.setdiff1d(cells, needed[g].get(b, np.zeros(0, np.int64)),
                                     assume_unique=True)
                if not len(cells):
                    continue
                needed[g][b] = _matching.unique(np.concatenate(
                    [needed[g].get(b, np.zeros(0, np.int64)), cells]))
                with blocks.device(g):
                    _, points = _device_rows(*host["device_cells"],
                                             tack.array(cells.astype(np.int64), tack.i64))
                points = points.numpy()
                outgoing[g][int(b)] = {"ids": tack.array(owners[g][_matching.unique(points)],
                                                         tack.i64, device=blocks.device(g))}
        incoming = blocks.exchange(outgoing)
        for g in blocks.local:
            ids = [m["ids"].numpy() for m in incoming[g].values()]
            new = _matching.unique(np.concatenate(ids)) if ids else np.zeros(0, np.int64)
            new = np.setdiff1d(new[(new >> INDEX_BITS) != g], seen[g], assume_unique=True)
            frontier[g] = new
            seen[g] = _matching.unique(np.concatenate([seen[g], new]))
    return needed


@tack.kernel
def _touching(offsets, connectivity, reached, chosen):
    # A cell is chosen once it has a reached point.
    for c in range(chosen.shape[0]):
        if chosen[c] == 0:
            for k in range(offsets[c], offsets[c + 1]):
                if reached[connectivity[k]] == 1:
                    chosen[c] = 1


@tack.kernel
def _reach(offsets, connectivity, chosen, reached):
    # The points of the chosen cells are reached (every writer writes 1).
    for c in range(chosen.shape[0]):
        if chosen[c] == 1:
            for k in range(offsets[c], offsets[c + 1]):
                reached[connectivity[k]] = 1


@tack.kernel
def _chosen_sizes(offsets, chosen, sizes):
    for c in range(chosen.shape[0]):
        sizes[c] = offsets[c + 1] - offsets[c] if chosen[c] == 1 else 0


@tack.kernel
def _chosen_rows(offsets, connectivity, chosen, starts, identity, cells, ids):
    # One row per (chosen cell, point): the cell and its point's identity.
    for c in range(chosen.shape[0]):
        if chosen[c] == 1:
            at = starts[c]
            for k in range(offsets[c], offsets[c + 1]):
                cells[at] = c
                ids[at] = identity[connectivity[k]]
                at += 1


def _offers(host, identity, layers, shared):
    """A piece's cells within ``layers`` steps of its ``shared`` points, one entry per
    (cell, point): ``(cells, point identities)``, host arrays. On the piece's
    device (`_touching`, `_reach`, then the rows by a scan): on the host it swept
    every cell's points twice a layer, 0.54 s of four 4M-cell pieces' ghost
    cells."""
    from tack.algorithms import exclusive_scan

    offsets, connectivity = host["device_cells"]
    n = host["num_cells"]
    reached = tack.zeros((host["num_points"],), tack.i32)
    chosen = tack.zeros((n,), tack.i32)
    if len(shared):
        reached_host = np.zeros(host["num_points"], np.int32)
        reached_host[shared] = 1
        reached = tack.array(reached_host, tack.i32)
    for _ in range(layers):
        if n:
            _touching(offsets, connectivity, reached, chosen)
            _reach(offsets, connectivity, chosen, reached)
    starts = tack.empty((n + 1,), tack.i64)
    if n:
        _chosen_sizes(offsets, chosen, starts[:n])
    total = exclusive_scan(starts, starts, n, close=True, total=True)
    cells, ids = tack.empty((total,), tack.i64), tack.empty((total,), tack.i64)
    if total:
        _chosen_rows(offsets, connectivity, chosen, starts, tack.array(identity, tack.i64),
                     cells, ids)
    return cells.numpy(), ids.numpy()


def _ghost_parts(blocks, pieces, hosts, needed, owners, names, numbered):
    """Each piece's message to each other piece: the cells it needs (``_needed``)."""
    from tack.dataset.carry import _point_values

    outgoing = {}
    for g, piece in zip(blocks.local, pieces):
        host = hosts[g]
        device = blocks.device(g)
        outgoing[g] = {}
        for neighbour, cells in sorted(needed[g].items()):
            # The cells' rows, types and marks and their points' positions taken on
            # the piece's device; only the rows come to the host, to number the
            # message's points.
            with device:
                at = tack.array(cells.astype(np.int64), tack.i64)
                sizes, used = _device_rows(*host["device_cells"], at)
                used = used.numpy()
                points = _matching.unique(used)
                local = np.searchsorted(points, used)
                message = {
                    "types": _take(host["device_types"], at),
                    "sizes": sizes,
                    "connectivity": tack.array(local.astype(np.int64), tack.i64),
                    "cells": at,
                    "cell_marks": _take(host["device_cell_marks"], at),
                    "identity": tack.array(owners[g][points], tack.i64),
                    "positions": _take(host["device_positions"],
                                       tack.array(points, tack.i64)),
                }
            if host["rings"] is not None:
                # Each polyhedron's faces, wound out of it, on the message's points.
                cell_rings, ring_offsets, ring_points = host["rings"]
                rings, _ = _csr_rows(cell_rings, np.arange(len(ring_offsets) - 1), cells)
                ring_sizes = np.diff(ring_offsets)[rings]
                taken, _ = _csr_rows(ring_offsets, ring_points, rings)
                message["ring_counts"] = tack.array(np.diff(cell_rings)[cells].astype(np.int64),
                                                    tack.i64, device=device)
                message["ring_sizes"] = tack.array(ring_sizes.astype(np.int64), tack.i64,
                                                   device=device)
                message["ring_points"] = tack.array(np.searchsorted(points, taken)
                                                    .astype(np.int64), tack.i64, device=device)
            point_ids = tack.array(points, tack.i64, device=device)
            cell_ids = tack.array(cells.astype(np.int64), tack.i64, device=device)
            for name in names:
                field = piece.fields[name]
                kind = field_kind(field)
                label = "field." + field_label(name)
                if kind in ("nodes", "blocks"):
                    # Each cell's values in node order, and an H1 field's points'.
                    add_nodes(message, label, field, cells, device)
                    if kind == "nodes":
                        message[label] = _take(_point_values(field.values, piece.num_points),
                                               point_ids)
                    elif field.space.varies:
                        message["order." + label] = _take(field.space.cell_keys(), cell_ids)
                    continue
                chosen = point_ids if kind == "points" else cell_ids
                message[label] = _take(field.values, chosen)
            if field_kind(piece.geometry) == "nodes":
                add_nodes(message, "geometry", piece.geometry, cells, device)
            for kind, chosen in (("points", point_ids), ("cells", cell_ids)):
                if numbered[kind]:
                    message["ids." + kind] = _take(getattr(piece.global_ids, kind), chosen)
            outgoing[g][int(neighbour)] = message
    return outgoing


# -- what each piece makes of what it received -----------------------------

def _appended(g, piece, host, identity, received, names, numbered, blocks):
    """The piece with what its neighbours sent appended, where its ghost points and
    cells come from (``{owner: (owner's indices, local indices)}`` for each), and
    its points' and cells' identities and which cells are its own (``_node_plans``)."""
    n_points, n_cells = host["num_points"], host["num_cells"]
    owner = identity >> INDEX_BITS
    point_marks = _on_host(host, "point_marks").copy()
    point_marks[owner != g] |= Ghosts.DUPLICATEPOINT

    # Received points, one per identity, after the piece's own: each mapped to
    # the piece's point of that identity, or to a new point, numbered in order
    # of first arrival (messages in order of source block).
    sources = list(received.items())
    sent = [message["identity"].numpy() for _, message in sources]
    starts = np.concatenate(([0], np.cumsum([len(ids) for ids in sent]))).astype(np.int64)
    arrived = np.concatenate(sent) if sent else np.zeros(0, np.int64)
    local = np.full(len(arrived), -1, np.int64)
    mine = (arrived >> INDEX_BITS) == g
    local[mine] = arrived[mine] & INDEX_MASK
    elsewhere = np.flatnonzero(owner != g)
    if len(elsewhere) and len(arrived):
        order = np.argsort(identity[elsewhere])
        table = identity[elsewhere][order]
        at = np.minimum(np.searchsorted(table, arrived), len(table) - 1)
        hit = ~mine & (table[at] == arrived)
        local[hit] = elsewhere[order][at[hit]]
    unknown = np.flatnonzero(local < 0)
    codes, first, which = np.unique(arrived[unknown], return_index=True, return_inverse=True)
    rank = np.empty(len(codes), np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(codes))
    local[unknown] = n_points + rank[which.reshape(-1)]
    new_from = unknown[np.sort(first)]                 # rows of the new points, in order
    new_identity = arrived[new_from]
    maps = [local[starts[m]:starts[m + 1]] for m in range(len(sources))]

    cell_marks, cells_from = [host["device_cell_marks"]], {}
    start = n_cells
    for m, (source, message) in enumerate(sources):
        count = int(message["types"].shape[0])
        with blocks.device(g):
            cell_marks.append(tack.array(message["cell_marks"].numpy() | Ghosts.DUPLICATECELL,
                                         tack.u8))
        cells_from[source] = (message["cells"].numpy(),
                              np.arange(start, start + count, dtype=np.int64))
        start += count
    total_points = n_points + len(new_identity)
    sent_positions = [message["positions"].numpy().reshape(-1, 3) for _, message in sources]
    new_positions = (np.concatenate(sent_positions)[new_from] if sources
                     else np.zeros((0, 3)))
    geometry_dtype = arrays.dtype_of(piece.geometry.values)
    point_marks = np.concatenate([point_marks,
                                  np.full(len(new_identity), Ghosts.DUPLICATEPOINT, np.uint8)])
    with blocks.device(g):
        cell_marks = _joined(cell_marks)

    # Each ghost point from its owner: the piece's own shared points owned
    # elsewhere, then the new ones.
    every_identity = np.concatenate([identity, new_identity])
    ghosts = np.flatnonzero((every_identity >> INDEX_BITS) != g)
    points_from = {}
    for source in np.unique(every_identity[ghosts] >> INDEX_BITS).tolist():
        mine = ghosts[(every_identity[ghosts] >> INDEX_BITS) == source]
        points_from[int(source)] = (every_identity[mine] & INDEX_MASK, mine)

    # Each cell's identity: its own, then each message's cells' in their source.
    cell_identity = np.concatenate(
        [(np.int64(g) << INDEX_BITS) | np.arange(n_cells, dtype=np.int64)]
        + [(np.int64(source) << INDEX_BITS) | message["cells"].numpy().astype(np.int64)
           for source, message in sources])
    owned = np.arange(len(cell_identity)) < n_cells
    with blocks.device(g):
        if host["rings"] is not None and _polyhedral(piece.topology):
            topology = _polyhedra_with(host["rings"], sources, maps, total_points,
                                       piece.topology.id_dtype)
        elif host["rings"] is not None:
            types = np.concatenate([_on_host(host, "types")]
                                   + [message["types"].numpy() for _, message in sources])
            sizes = np.concatenate([np.diff(_on_host(host, "offsets"))]
                                   + [message["sizes"].numpy() for _, message in sources])
            connectivity = np.concatenate(
                [_on_host(host, "connectivity")]
                + [maps[m][message["connectivity"].numpy()]
                   for m, (_, message) in enumerate(sources)])
            topology = _polyhedra_with(host["rings"], sources, maps, total_points,
                                       piece.topology.id_dtype,
                                       (types, np.concatenate(([0], np.cumsum(sizes))),
                                        connectivity), piece=g)
        else:
            topology = _grown_topology(piece, host, sources, maps, total_points)
        new_positions = new_positions.astype(geometry_dtype.numpy_dtype)
        if host["rings"] is None and arrays.size_of(piece.geometry.values) == n_points:
            # The piece's positions as they are on its device, the new ones after
            # (a geometry of higher order holds its nodes: positions() then).
            positions = _joined([piece.geometry.values,
                                 tack.array(new_positions, tack.vec3(geometry_dtype))])
        else:
            positions = np.concatenate([_on_host(host, "positions"), new_positions])
        out = DataSet(topology, positions, dtype=geometry_dtype,
                      ghosts=Ghosts(cells=cell_marks, points=point_marks), **piece._frame())
        # Fields of higher order: the piece's own cells' nodes, then each message's
        # cells', placed through the grown piece's spaces.
        own = {"cell_at": tack.arange(n_cells, dtype=tack.i64)}
        nodes = [own] + [{**message, "cell_at": tack.array(cells_from[source][1], tack.i64)}
                         for source, message in sources]
        cells = np.arange(n_cells, dtype=np.int64)
        if field_kind(piece.geometry) == "nodes":
            add_nodes(own, "geometry", piece.geometry, cells, blocks.device(g))
            space = H1(out, **space_spec(piece.geometry.space, None))
            out.geometry = Field(space, nodes_placed(space, piece.geometry.values, nodes,
                                                     "geometry", out.geometry.values))
        for name in names:
            field = piece.fields[name]
            kind = field_kind(field)
            label = "field." + field_label(name)
            if kind in ("nodes", "blocks"):
                add_nodes(own, label, field, cells, blocks.device(g))
                out.fields[name] = _placed_field(out, field, kind, label, own, nodes, sources,
                                                 new_from, n_points)
                continue
            parts = [field.values]
            if kind == "points" and len(new_from):
                # Each new point's values from the first message that brought it.
                sent = [message["field." + field_label(name)] for _, message in sources]
                parts.append(_take(_joined(sent), tack.array(new_from, tack.i64)))
            elif kind == "cells":
                parts += [message["field." + field_label(name)] for _, message in sources]
            values = _joined(parts)
            space = field.space
            if kind == "points":
                out.fields[name] = Field(H1(out) if isinstance(space, H1)
                                         else Values(out, "points"), values, field.unit)
            else:
                out.fields[name] = Field(Constant(out) if isinstance(space, Constant)
                                         else Values(out, "cells"), values, field.unit)
        for name, members in piece.sets.items():
            if members.on in ("points", "cells"):
                out.sets[name] = Set(out, members.on, members.ids)
        ids = {}
        for kind in ("points", "cells"):
            if not numbered[kind]:
                continue
            parts = [getattr(piece.global_ids, kind)]
            sent = [message["ids." + kind] for _, message in sources]
            if kind == "points" and len(new_from):
                parts.append(_take(_joined(sent), tack.array(new_from, tack.i64)))
            elif kind == "cells":
                parts += sent
            ids[kind] = _joined(parts)
        if ids:
            out.global_ids = GlobalIds(cells=ids.get("cells"), points=ids.get("points"))
    return out, points_from, cells_from, (every_identity, cell_identity, owned)


def _grown_topology(piece, host, sources, maps, total_points):
    """An unstructured piece's topology with the cells its messages bring after its
    own: its own arrays as they are on its device and the messages' after them,
    one shape kept constant and evenly spaced offsets kept counting. Assembled on
    the host and converted, the arrays were 0.25 s of four 4M-cell pieces' ghost
    cells. Called on the piece's device."""
    from tack.dataset import ids

    own = piece.topology
    n_cells = host["num_cells"]
    own_ids = host["num_ids"]
    ghost_types = (np.concatenate([message["types"].numpy() for _, message in sources])
                   if sources else np.zeros(0, np.uint8))
    ghost_sizes = (np.concatenate([message["sizes"].numpy() for _, message in sources])
                   if sources else np.zeros(0, np.int64))
    ghost_ids = (np.concatenate([maps[m][message["connectivity"].numpy()]
                                 for m, (_, message) in enumerate(sources)])
                 if sources else np.zeros(0, np.int64))
    cells = n_cells + len(ghost_types)
    id_dtype = ids.choose(own.id_dtype, max(total_points, own_ids + len(ghost_ids), 12 * cells))

    def stored(values):
        return ids.as_ids(arrays.materialize(values), id_dtype, check=False)

    if (isinstance(own.types, arrays.ConstantArray)
            and (ghost_types == int(own.types.value.numpy().reshape(-1)[0])).all()):
        types = arrays.ConstantArray(int(own.types.value.numpy().reshape(-1)[0]), cells,
                                     dtype=tack.u8)
    else:
        types = _joined([own.types, tack.array(ghost_types, tack.u8)])
    if (isinstance(own.offsets, arrays.CountingArray) and int(own.offsets.start) == 0
            and (ghost_sizes == int(own.offsets.step)).all()):
        offsets = arrays.CountingArray(cells + 1, start=0, step=int(own.offsets.step),
                                       dtype=id_dtype)
    else:
        offsets = _joined([stored(own.offsets),
                           tack.array(own_ids + np.cumsum(ghost_sizes), id_dtype)])
    connectivity = _joined([stored(own.connectivity), tack.array(ghost_ids, id_dtype)])
    return UnstructuredTopology(types, offsets, connectivity, num_points=total_points,
                                id_dtype=id_dtype)


def _placed_field(out, field, kind, label, own, nodes, sources, new_from, n_points):
    """A field of higher order on the grown piece ``out``: an ``H1`` field's points'
    values (the piece's, then each new point's from the first message that brought
    it) and every cell's nodes (``nodes``: the piece's own cells, then each
    message's); an ``L2`` field's cells' values, an order per cell from both."""
    from tack.dataset.carry import _point_values

    space = field.space
    if kind == "nodes":
        parts = [_point_values(field.values, n_points)]
        if len(new_from):
            sent = [message[label] for _, message in sources]
            parts.append(_take(_joined(sent), tack.array(new_from, tack.i64)))
        made = H1(out, **space_spec(space, None))
        return Field(made, nodes_placed(made, field.values, nodes, label, _joined(parts)),
                     field.unit)
    spec = space_spec(space, lambda values: None)
    if space.varies:
        orders = [arrays.to_host(space.cell_keys())]
        orders += [arrays.to_host(message["order." + label]) for _, message in sources]
        spec["order"] = np.concatenate([np.asarray(o).reshape(-1) for o in orders])
    made = L2(out, **spec)
    return Field(made, nodes_placed(made, field.values, nodes, label), field.unit)


def _polyhedra_with(rings, sources, maps, num_points, id_dtype, cells=None, piece=None):
    """A piece's polyhedra and the ones its neighbours sent, after them in the order
    of the messages, as one topology: every cell's outward faces matched by point
    set (``_from_rings``), so a face a received cell shares with one of the
    piece's own becomes one face with both. With ``cells`` (``types``,
    ``offsets``, ``connectivity`` of every cell, the received ones too), a mixed
    ``UnstructuredTopology``, its shapes with no rings (``mixed_from_rings``)."""
    from tack.dataset.polyhedra import PolyhedralTopology, mixed_from_rings

    cell_rings, ring_offsets, ring_points = rings
    counts = [np.diff(cell_rings)]
    sizes = [np.diff(ring_offsets)]
    points = [ring_points]
    for m, (_, message) in enumerate(sources):
        counts.append(message["ring_counts"].numpy())
        sizes.append(message["ring_sizes"].numpy())
        points.append(maps[m][message["ring_points"].numpy()])
    counts, sizes = np.concatenate(counts), np.concatenate(sizes)
    if cells is not None:
        senders = sorted({int(source) for source, _ in sources})
        return mixed_from_rings(*cells, counts, np.concatenate(([0], np.cumsum(sizes))),
                                np.concatenate(points).astype(np.int64), num_points,
                                id_dtype=id_dtype,
                                where=f"piece {piece} beside the ghost cells of pieces "
                                      f"{senders}")
    return PolyhedralTopology._from_rings(
        np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        np.concatenate(([0], np.cumsum(sizes))).astype(np.int64),
        np.concatenate(points).astype(np.int64), num_points, id_dtype=id_dtype)


def _joined(parts):
    """``parts`` end to end: the first as it is when the others are empty."""
    kept = [arrays.materialize(p) for p in parts[1:] if arrays.size_of(p)]
    if not kept:
        return parts[0]
    return tack.concat([arrays.materialize(parts[0]), *kept])
