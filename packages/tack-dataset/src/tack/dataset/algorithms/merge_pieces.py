# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``merge_pieces``: a partitioned dataset's pieces as one dataset, each cell and point
once, for writing one file or handing to code that knows no pieces."""

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.algorithms import exclusive_scan
from tack.arrays import CartesianProduct, UniformCoordinates
from tack.dataset.algorithms._cell_nodes import (
    add_nodes,
    by_piece,
    field_kind,
    nodes_placed,
    space_spec,
)
from tack.dataset.algorithms._common import _csr_rows, _tolerance
from tack.dataset.dataset import DataSet, Field, is_field_key
from tack.dataset.ghosts import Ghosts
from tack.dataset.global_ids import GlobalIds
from tack.dataset.partitioned import PartitionedDataSet, common_origin, field_units
from tack.dataset.spaces import H1, L2, Constant, Values
from tack.dataset.topology import StructuredTopology, UnstructuredTopology

__all__ = ["merge_pieces"]

def merge_pieces(data, root=0, fields=None, device=None, tolerance=0.0):
    """Merges pieces into one dataset, as VTK's vtkMergeBlocks after vtkRemoveGhosts.

    Every cell a piece owns comes once, and every point once, with the point
    and cell fields. Copies of a point several pieces hold become one point,
    matched as ``generate_global_ids`` matches them (the ghost marks' owners,
    else positions); ghost cells are left out, and hidden cells kept, marked.
    The points and cells are numbered as ``generate_global_ids`` numbers them:
    each piece's owned ones after the pieces before it. The pieces' own global
    ids, if they have them, come along as the result's.

    Structured pieces that tile a box of cells (each placed by its
    ``topology.offset``) give one structured grid of the box -- ``split``'s
    input back -- with its offset and its coordinates (uniform, rectilinear
    or explicit); other pieces give an unstructured dataset. Polyhedra beside
    shapes come along with their faces, matched again by their points, so a
    face two pieces' polyhedra share is one face. Fields of higher order come
    along at their order: an ``H1`` field above order 1, an ``L2`` field and
    a curved (``H1``) geometry travel as each owned cell's nodes and are
    placed through the merged mesh's own numbering, so a node two pieces hold
    is one value, as a point is.

    Parameters
    ----------
    data : PartitionedDataSet
        This rank's pieces, structured or unstructured, with ``H1``
        geometries.
    root : int, optional
        The rank the result is on (default 0).
    fields : sequence, optional
        The fields to carry, by key: ``None`` (default) for all, an empty
        list for none. Every piece must hold a field in the same space (its
        family, order and basis).
    device : str or tack.Device, optional
        The result's device; by default the device of the root rank's first
        piece.
    tolerance : float or quantity, optional
        The farthest apart, in the spatial unit, two copies of a point may be;
        by default their positions must be exactly equal.

    Returns
    -------
    DataSet or None
        The merged dataset on the ``root`` rank, ``None`` elsewhere. A root
        with no pieces gets the merge made on the first rank that has some,
        moved to it (on its default device).

    Raises
    ------
    TypeError
        If ``data`` is not a ``PartitionedDataSet``, a piece is neither
        structured nor unstructured, or a field is not one it carries.
    ValueError
        If ``root`` is not a rank, no rank has pieces, ``tolerance`` is
        negative, or a field (or the geometry) is in different spaces on
        different pieces.
    KeyError
        If a piece lacks a field.
    NotImplementedError
        If a geometry is not ``H1``.
    """
    if not isinstance(data, PartitionedDataSet):
        raise TypeError(f"merge_pieces takes a PartitionedDataSet, not {type(data).__name__}")
    _kind = field_kind

    pieces = list(data)
    names = []
    # On every rank, in the origin's gather: the fields, and their one unit each.
    _, agreed_units = common_origin(
        data, "merge_pieces", check=lambda: names.extend(_chosen(pieces, fields)),
        units_of=lambda: field_units("merge_pieces", pieces, names))
    tolerance = _tolerance(data, tolerance, "merge_pieces")
    blocks = tc.Blocks([piece.device for piece in pieces], data.world)
    world = blocks.world
    if not 0 <= root < world.size:
        raise ValueError(f"root is a rank, 0 to {world.size - 1}, not {root}")
    _same_spaces(blocks, pieces, names)
    firsts = blocks.all_gather({g: g == blocks.local.start for g in blocks.local})
    starts = [g for g, first in enumerate(firsts) if first]
    if not starts:
        raise ValueError("merge_pieces has no pieces on any rank to merge")
    # Onto the root's first piece; a root with no pieces gets the merge made on
    # the first rank that has some (``_to_root``).
    target = next((g for g in starts if blocks.rank_of(g) == root), starts[0])
    on_target = target in blocks.local
    out_device = (tack.device(device) if device is not None else
                  blocks.device(target)) if on_target else None
    structured = blocks.all_gather({g: isinstance(p.topology, StructuredTopology)
                                    for g, p in zip(blocks.local, pieces)})
    tiled = _box(blocks, pieces) if all(structured) else None
    if tiled is not None:
        merged = _merged_structured(blocks, pieces, names, _kind, target, out_device, tiled)
    else:
        merged = _merged_unstructured(blocks, pieces, names, _kind, target, out_device,
                                      tolerance)
    if merged is not None:
        # The units every piece's values are in (unknown where one piece's is).
        for name, unit in agreed_units.items():
            field = merged.fields[name]
            merged.fields[name] = Field(field.space, field.values, unit)
    source = blocks.rank_of(target)
    if source == root:
        return merged
    return _to_root(world, merged, source, root, device)


def _to_root(world, merged, source, root, device):
    """The merged dataset, made on rank ``source``, moved to rank ``root`` (on
    ``device``, by default the default device there): its description in a small
    gather, its arrays in one exchange. ``None`` on every other rank."""
    carrier = tc.Blocks([tack.device(device) if device is not None
                         else tack.get_default_device()], world)   # one block a rank
    description, payload = _described(merged) if world.rank == source else (None, {})
    description = world._allgather(description)[source]
    outgoing = {world.rank: ({root: payload} if world.rank == source else {})}
    incoming = carrier.exchange(outgoing)
    if world.rank != root:
        return None
    with carrier.device(root):
        return _rebuilt(description, incoming[root].get(source, {}))


def _described(data):
    """A merged dataset as ``(description, arrays)``: everything but the arrays in
    small Python values, the arrays (explicit, by name) to send."""
    payload = {}

    def put(name, values):
        payload[name] = arrays.materialize(values)
        return name

    topology = data.topology
    if isinstance(topology, StructuredTopology):
        shape = ("structured", topology.point_dims, topology.offset, topology.id_dtype)
    else:
        shape = ("unstructured", topology.num_points, topology.id_dtype,
                 put("\0types", topology.types), put("\0offsets", topology.offsets),
                 put("\0connectivity", topology.connectivity),
                 tuple(put("\0" + name, getattr(topology, name))
                       for name in topology._POLYHEDRAL) if topology.has_polyhedra else None)
    coordinates = data.geometry.values
    if isinstance(coordinates, UniformCoordinates):
        geometry = ("uniform", coordinates.dims, tuple(coordinates._origin),
                    tuple(coordinates._spacing), np.asarray(coordinates._matrix).tolist())
    elif isinstance(coordinates, CartesianProduct):
        geometry = ("rectilinear", put("\0x", coordinates.xs), put("\0y", coordinates.ys),
                    put("\0z", coordinates.zs))
    else:
        geometry = ("points", put("\0positions", coordinates))
    fields = []
    for name, field in data.fields.items():
        space = type(field.space).__name__
        on = getattr(field.space, "on", None)
        spec = space_spec(field.space, _putter(put, f"orders {len(fields)}"))
        fields.append((name, space, on, field.unit, put(f"field {len(fields)}", field.values),
                       spec))
    if field_kind(data.geometry) == "nodes":
        geometry = ("curved", space_spec(data.geometry.space, None),
                    put("\0geometry", data.geometry.values))
    ghosts = data.ghosts
    marks = (None if ghosts is None or ghosts.cells is None else put("\0cell marks", ghosts.cells),
             None if ghosts is None or ghosts.points is None
             else put("\0point marks", ghosts.points))
    ids = data.global_ids
    numbers = (None if ids is None or ids.cells is None else put("\0cell ids", ids.cells),
               None if ids is None or ids.points is None else put("\0point ids", ids.points))
    return (shape, geometry, data.dtype, data._frame(), fields, marks, numbers), payload


def _rebuilt(description, received):
    """``_described``'s dataset again, from its description and the arrays received."""
    shape, geometry, dtype, frame, fields, marks, numbers = description
    if shape[0] == "structured":
        topology = StructuredTopology(shape[1], id_dtype=shape[3], offset=shape[2])
    else:
        topology = UnstructuredTopology(received[shape[3]], received[shape[4]],
                                        received[shape[5]], num_points=shape[1],
                                        id_dtype=shape[2],
                                        polyhedra=None if shape[6] is None else
                                        tuple(received[name] for name in shape[6]))
    if geometry[0] == "uniform":
        values = UniformCoordinates(geometry[1], geometry[2], geometry[3], geometry[4],
                                    dtype=dtype)
    elif geometry[0] == "rectilinear":
        values = CartesianProduct(*(received[name] for name in geometry[1:]), dtype=dtype)
    elif geometry[0] == "curved":
        from tack.dataset.carry import _point_values

        values = _point_values(received[geometry[2]], topology.num_points)
    else:
        values = received[geometry[1]]
    cell_marks, point_marks = (received[m] if m is not None else None for m in marks)
    cell_ids, point_ids = (received[n] if n is not None else None for n in numbers)
    out = DataSet(topology, values, dtype=dtype,
                  ghosts=Ghosts(cells=cell_marks, points=point_marks)
                  if cell_marks is not None or point_marks is not None else None,
                  global_ids=GlobalIds(cells=cell_ids, points=point_ids)
                  if cell_ids is not None or point_ids is not None else None, **frame)
    if geometry[0] == "curved":
        out.geometry = Field(H1(out, **geometry[1]), received[geometry[2]])
    for name, space, on, unit, key, spec in fields:
        if space == "H1":
            made = H1(out, **(spec or {}))
        elif space == "L2":
            made = L2(out, **{k: (received[v[1]] if isinstance(v, tuple) else v)
                              for k, v in spec.items()})
        elif space == "Constant":
            made = Constant(out)
        else:
            made = Values(out, on)
        out.fields[name] = Field(made, received[key], unit)
    return out


def _putter(put, name):
    """``put`` under ``name``, for ``_spec``."""
    return lambda values: put(name, values)


def _box(blocks, pieces):
    """The box structured pieces tile, ``(lower, upper, every)``, or ``None``."""
    every = blocks.all_gather({g: tuple(p.topology.offset)
                               for g, p in zip(blocks.local, pieces)})
    if len({len(o) for o in every}) != 1:
        return None
    lower = np.array(every, np.int64)
    # Ghost layers overlap; what tiles is each piece's owned cells, which for
    # a structured piece with layers is its block less them. Recover the
    # owned blocks from the marks where there are any.
    own = blocks.all_gather({g: _owned_block(p) for g, p in zip(blocks.local, pieces)})
    if any(o is None for o in own):
        return None
    own_lower = np.array([o[0] for o in own], np.int64)
    own_upper = np.array([o[1] for o in own], np.int64)
    box_lower, box_upper = own_lower.min(axis=0), own_upper.max(axis=0)
    total = int(np.prod(own_upper - own_lower, axis=1).sum())
    if total != int(np.prod(box_upper - box_lower)):
        return None
    for a in range(len(own_lower)):
        for b in range(a + 1, len(own_lower)):
            if np.all(np.maximum(own_lower[a], own_lower[b]) <
                      np.minimum(own_upper[a], own_upper[b])):
                return None
    return box_lower, box_upper, own_lower, own_upper, lower


def _owned_block(piece):
    """The global index box of a structured piece's owned cells, ``(lower, upper)``,
    or ``None`` if they are not a box."""
    topology = piece.topology
    offset = np.array(topology.offset, np.int64)
    cells = np.array([d - 1 for d in topology.point_dims], np.int64)
    marks = piece.ghosts
    if marks is None or marks.cells is None:
        return offset, offset + cells
    owned = (marks.cells.numpy() & Ghosts.DUPLICATECELL) == 0
    if not owned.any():
        return offset, offset          # an empty block
    index = np.flatnonzero(owned)
    local = []
    rest = index.copy()
    for extent in cells:
        local.append(rest % extent)
        rest //= extent
    local = np.stack(local, axis=1)
    lo, hi = local.min(axis=0), local.max(axis=0) + 1
    if int(np.prod(hi - lo)) != len(index):
        return None
    return offset + lo, offset + hi


def _flat(local, extent):
    index = np.zeros(len(local), np.int64)
    for axis in reversed(range(local.shape[1])):
        index = index * extent[axis] + local[:, axis]
    return index


def _grid(lo, hi):
    axes = [np.arange(a, b) for a, b in zip(lo, hi)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.ravel(order="F") for m in mesh], axis=1).astype(np.int64)


def _merged_structured(blocks, pieces, names, kind_of, target, device, tiled):
    """Structured pieces tiling a box: the box's grid, every value at its index."""
    from tack.dataset.algorithms._structured_ghosts import _axes, _grown_geometry

    box_lower, box_upper, own_lower, own_upper, lower = tiled
    point_extent = box_upper - box_lower + 1
    cell_extent = box_upper - box_lower
    outgoing = {}
    for g, piece in zip(blocks.local, pieces):
        dims = np.array(piece.topology.point_dims, np.int64)
        offset = np.array(piece.topology.offset, np.int64)
        # The points it gives: its owned block's, the lowest piece's where two
        # share them, as the marks say.
        cells_here = _grid(own_lower[g], own_upper[g])
        points_here = _grid(own_lower[g], own_upper[g] + 1)
        cell_local = _flat(cells_here - offset, dims - 1)
        point_local = _flat(points_here - offset, dims)
        if piece.ghosts is not None and piece.ghosts.points is not None:
            keep = (piece.ghosts.points.numpy()[point_local] & Ghosts.DUPLICATEPOINT) == 0
            points_here, point_local = points_here[keep], point_local[keep]
        else:
            # Without marks, a point on a shared face goes to the lowest piece.
            mine = np.ones(len(points_here), bool)
            for d in range(g):
                inside = np.all((points_here >= own_lower[d]) & (points_here <= own_upper[d]),
                                axis=1)
                mine &= ~inside
            points_here, point_local = points_here[mine], point_local[mine]
        dev = blocks.device(g)
        message = {"cell_at": tack.array(_flat(cells_here - box_lower, cell_extent), tack.i64,
                                         device=dev),
                   "point_at": tack.array(_flat(points_here - box_lower, point_extent),
                                          tack.i64, device=dev)}
        _add_values(message, piece, names, kind_of, point_local, cell_local, dev,
                    explicit=not isinstance(piece.geometry.values,
                                            (UniformCoordinates, CartesianProduct)))
        outgoing[g] = {target: message}
    rectilinear = _axes(blocks, pieces, lower)
    incoming = blocks.exchange(outgoing)
    if target not in blocks.local:
        return None
    first = pieces[target - blocks.local.start]
    np_, nc = int(np.prod(point_extent)), int(np.prod(cell_extent))
    with device:
        topology = StructuredTopology(tuple(int(d) for d in point_extent),
                                      id_dtype=first.topology.id_dtype,
                                      offset=tuple(int(v) for v in box_lower))
        parts = _placed(incoming[target], np_, nc)
        if "\0positions" in parts["points"]:
            geometry = parts["points"]["\0positions"]
        else:
            geometry = _grown_geometry(first, rectilinear, box_lower, topology,
                                       np.array(first.topology.offset, np.int64), device)
        return _assembled(topology, geometry, first, names, kind_of, parts, incoming[target])


def _merged_unstructured(blocks, pieces, names, kind_of, target, device, tolerance=0.0):
    """Any pieces: owned cells and points, numbered by ``generate_global_ids``."""
    from tack.dataset.algorithms.extract_cells import extract_cells
    from tack.dataset.algorithms.generate_global_ids import generate_global_ids

    converted = []
    for piece in pieces:
        if isinstance(piece.topology, StructuredTopology):
            # As an unstructured mesh of every cell: extract_cells leaves hidden
            # cells out, so the marks go aside and come back (every cell and
            # point is kept, in order).
            bare = DataSet(piece.topology, piece.geometry, fields=dict(piece.fields),
                           dtype=piece.dtype, global_ids=piece.global_ids, **piece._frame())
            with piece.device:
                converted_piece = extract_cells(bare, np.arange(piece.num_cells))
            converted_piece.ghosts = piece.ghosts
            piece = converted_piece
        converted.append(piece)
    numbered = list(generate_global_ids(PartitionedDataSet(converted, world=blocks.world),
                                        tolerance=tolerance))
    # Polyhedra beside shapes anywhere: every piece sends its owned cells' faces,
    # wound out of them (none for a shape), on the merged points.
    rings = bool(blocks.all_reduce({g: int(getattr(p.topology, "has_polyhedra", False))
                                    for g, p in zip(blocks.local, converted)}, "max")) \
        if blocks.count else False
    outgoing = {}
    for g, piece, original in zip(blocks.local, numbered, converted):
        if not isinstance(piece.topology, UnstructuredTopology):
            raise TypeError(f"merge_pieces takes unstructured or structured pieces; "
                            f"partition {g - blocks.local.start} is "
                            f"{type(piece.topology).__name__}")
        point_ids = piece.global_ids.points.numpy()
        cell_ids = piece.global_ids.cells.numpy()
        cell_marks = (np.zeros(piece.num_cells, np.uint8) if piece.ghosts is None
                      or piece.ghosts.cells is None else piece.ghosts.cells.numpy())
        point_marks = (np.zeros(piece.num_points, np.uint8) if piece.ghosts is None
                       or piece.ghosts.points is None else piece.ghosts.points.numpy())
        owned_cells = np.flatnonzero((cell_marks & Ghosts.DUPLICATECELL) == 0)
        owned_points = np.flatnonzero((point_marks & Ghosts.DUPLICATEPOINT) == 0)
        types = np.asarray(arrays.to_host(piece.topology.types), np.uint8).reshape(-1)
        dev = blocks.device(g)
        with dev:
            # The owned cells' points as merged points, gathered on the device: on the
            # host they were most of merging four 4M-cell pieces.
            sizes, connectivity = _device_rows(
                piece.topology.offsets, piece.topology.connectivity,
                tack.array(owned_cells.astype(np.int64), tack.i64),
                piece.global_ids.points)
        message = {"cell_at": tack.array(cell_ids[owned_cells], tack.i64, device=dev),
                   "point_at": tack.array(point_ids[owned_points], tack.i64, device=dev),
                   "types": tack.array(types[owned_cells], tack.u8, device=dev),
                   "sizes": sizes, "connectivity": connectivity}
        if rings:
            message.update(_owned_rings(piece.topology, owned_cells, point_ids, dev))
        _add_values(message, original, names, kind_of, owned_points, owned_cells, dev,
                    explicit=True)
        outgoing[g] = {target: message}
    incoming = blocks.exchange(outgoing)
    if target not in blocks.local:
        return None
    first = converted[target - blocks.local.start]
    messages = by_piece(incoming[target])
    np_ = sum(m["point_at"].size for m in messages)
    nc = sum(m["cell_at"].size for m in messages)
    with device:
        cell_at = (np.concatenate([m["cell_at"].numpy() for m in messages]) if nc
                   else np.zeros(0, np.int64))
        types = np.concatenate([m["types"].numpy() for m in messages]) if nc \
            else np.zeros(0, np.uint8)
        sizes = _concat([m["sizes"] for m in messages], tack.i64)
        conn = _concat([m["connectivity"] for m in messages], tack.i64)
        starts = tack.empty((nc + 1,), tack.i64)
        exclusive_scan(sizes, starts, nc, close=True, total=False)
        if nc and not (np.diff(cell_at) > 0).all():
            # Not in the merged order (pieces' owned cells numbered apart): rows
            # gathered in it on the device.
            order = np.argsort(cell_at, kind="stable")
            types = types[order]
            ordered, connectivity = _device_rows(starts, conn,
                                                 tack.array(order.astype(np.int64), tack.i64))
            offsets = tack.empty((nc + 1,), tack.i64)
            exclusive_scan(ordered, offsets, nc, close=True, total=False)
        else:
            order = np.arange(nc, dtype=np.int64)
            offsets, connectivity = starts, conn
        if rings:
            topology = _merged_rings(messages, order, types, arrays.to_host(offsets),
                                     arrays.to_host(connectivity), np_,
                                     first.topology.id_dtype)
        else:
            topology = UnstructuredTopology(types, offsets, connectivity, num_points=np_,
                                            id_dtype=first.topology.id_dtype)
        parts = _placed(messages, np_, nc)
        return _assembled(topology, parts["points"].pop("\0positions"), first, names,
                          kind_of, parts, messages)


@tack.kernel
def _row_sizes(offsets, cells, sizes):
    for i in range(cells.shape[0]):
        sizes[i] = offsets[cells[i] + 1] - offsets[cells[i]]


@tack.kernel
def _rows_mapped(offsets, connectivity, cells, starts, ids, out):
    # Cell i's points, through ``ids``, at starts[i].
    for i in range(cells.shape[0]):
        at = starts[i]
        for k in range(offsets[cells[i]], offsets[cells[i] + 1]):
            out[at] = ids[connectivity[k]]
            at += 1


@tack.kernel
def _rows(offsets, connectivity, cells, starts, out):
    for i in range(cells.shape[0]):
        at = starts[i]
        for k in range(offsets[cells[i]], offsets[cells[i] + 1]):
            out[at] = connectivity[k]
            at += 1


def _device_rows(offsets, connectivity, cells, ids=None):
    """``_csr_rows`` on the device: ``cells``' sizes and their points one after
    another (i64), each through ``ids`` if given."""
    n = int(cells.shape[0])
    sizes = tack.empty((n,), tack.i64)
    starts = tack.empty((n + 1,), tack.i64)
    total = 0
    if n:
        offsets, connectivity = arrays.materialize(offsets), arrays.materialize(connectivity)
        _row_sizes(offsets, cells, sizes)
        total = exclusive_scan(sizes, starts, n, close=True, total=True)
    out = tack.empty((total,), tack.i64)
    if total and ids is not None:
        _rows_mapped(offsets, connectivity, cells, starts, arrays.materialize(ids), out)
    elif total:
        _rows(offsets, connectivity, cells, starts, out)
    return sizes, out


def _concat(parts, dtype):
    """``parts`` (arrays on one device) end to end, as ``dtype``."""
    kept = [p for p in parts if p.size]
    if not kept:
        return tack.empty((0,), dtype)
    return kept[0] if len(kept) == 1 else tack.concat(kept)


def _owned_rings(topology, cells, point_ids, device):
    """The ``cells`` of a piece's ``topology`` as rings wound out of them, on the
    points' global ids ``point_ids``: ``ring_counts`` a cell (0 for a shape),
    ``ring_sizes`` a ring, ``ring_points``."""
    from tack.dataset.polyhedra import outward_rings

    if getattr(topology, "has_polyhedra", False):
        cell_rings, ring_offsets, ring_points = outward_rings(
            *(getattr(topology, name) for name in topology._POLYHEDRAL))
    else:
        cell_rings = np.zeros(topology.num_cells + 1, np.int64)
        ring_offsets, ring_points = np.zeros(1, np.int64), np.zeros(0, np.int64)
    chosen, counts = _csr_rows(cell_rings, np.arange(len(ring_offsets) - 1), cells)
    taken, sizes = _csr_rows(ring_offsets, ring_points, chosen)
    return {"ring_counts": tack.array(counts.astype(np.int64), tack.i64, device=device),
            "ring_sizes": tack.array(sizes.astype(np.int64), tack.i64, device=device),
            "ring_points": tack.array(point_ids[taken].astype(np.int64), tack.i64,
                                      device=device)}


def _merged_rings(messages, order, types, offsets, connectivity, num_points, id_dtype):
    """The merged cells, in the global order ``order`` gives the messages' cells, with
    their polyhedra's faces matched again by point set (``mixed_from_rings``)."""
    from tack.dataset.polyhedra import mixed_from_rings

    counts = np.concatenate([m["ring_counts"].numpy() for m in messages])
    sizes = np.concatenate([m["ring_sizes"].numpy() for m in messages])
    points = np.concatenate([m["ring_points"].numpy() for m in messages])
    ring_starts = np.concatenate(([0], np.cumsum(counts)))
    ring_offsets = np.concatenate(([0], np.cumsum(sizes)))
    rings, ordered_counts = _csr_rows(ring_starts, np.arange(len(sizes)), order)
    ring_points, ordered_sizes = _csr_rows(ring_offsets, points, rings)
    return mixed_from_rings(types, offsets, connectivity, ordered_counts,
                            np.concatenate(([0], np.cumsum(ordered_sizes))), ring_points,
                            num_points, id_dtype=id_dtype, where="the merged pieces")


def _key(name):
    """A field's name as its messages' key: a string, as a message's keys are.
    A point and a cell field of one name are keyed ``(name, space)``, and each
    gets a string of its own, the same on every rank."""
    return name if isinstance(name, str) else "\0".join(repr(part) for part in name)


def _add_values(message, piece, names, kind_of, points, cells, device, explicit):
    """The values of a piece's chosen points and cells, into ``message``."""
    from tack.dataset.carry import _point_values, _take

    point_ids = tack.array(np.asarray(points, np.int64), tack.i64, device=device)
    cell_ids = tack.array(np.asarray(cells, np.int64), tack.i64, device=device)
    for name in names:
        field = piece.fields[name]
        kind = kind_of(field)
        key = _key(name)
        if kind in ("nodes", "blocks"):
            add_nodes(message, key, field, cells, device)
            if kind == "nodes":
                # Points no owned cell uses keep their values.
                message[f"points.{key}"] = _take(
                    _point_values(field.values, piece.num_points), point_ids)
            elif field.space.varies:
                message[f"cells.\0order {key}"] = _take(field.space.cell_keys(), cell_ids)
            continue
        message[f"{kind}.{key}"] = _take(field.values, point_ids if kind == "points"
                                         else cell_ids)
    if explicit:
        message["points.\0positions"] = _take(
            _point_values(piece.geometry.values, piece.num_points), point_ids)
    if kind_of(piece.geometry) == "nodes":
        add_nodes(message, "\0geometry", piece.geometry, cells, device)
    marks = piece.ghosts
    message["cells.\0marks"] = _take(
        tack.zeros((piece.num_cells,), tack.u8, device=device)
        if marks is None or marks.cells is None else marks.cells, cell_ids)
    message["points.\0marks"] = _take(
        tack.zeros((piece.num_points,), tack.u8, device=device)
        if marks is None or marks.points is None else marks.points, point_ids)
    ids = piece.global_ids
    for kind, chosen in (("points", point_ids), ("cells", cell_ids)):
        if ids is not None and getattr(ids, kind) is not None:
            message[f"{kind}.\0ids"] = _take(getattr(ids, kind), chosen)


def _placed(messages, np_, nc):
    """The values every message brought, each at its index: ``{"points": {name:
    array}, "cells": {...}}`` on the current device."""
    from tack.communication._kernels import scatter

    messages = list(messages.values()) if isinstance(messages, dict) else list(messages)
    out = {"points": {}, "cells": {}}
    for kind, n, at in (("points", np_, "point_at"), ("cells", nc, "cell_at")):
        names = sorted({k[len(kind) + 1:] for m in messages for k in m
                        if k.startswith(kind + ".")})
        for name in names:
            sample = next(m[f"{kind}.{name}"] for m in messages if f"{kind}.{name}" in m)
            array = tack.zeros((n,), sample.dtype)
            for m in messages:
                if f"{kind}.{name}" in m and m[at].size:
                    scatter(m[f"{kind}.{name}"].to_device(array.device),
                            m[at].to_device(array.device), array)
            out[kind][name] = array
    return out


def _assembled(topology, geometry, like, names, kind_of, parts, messages=()):
    marks_cells = parts["cells"].pop("\0marks").numpy() & ~np.uint8(Ghosts.DUPLICATECELL)
    marks_points = parts["points"].pop("\0marks").numpy() & ~np.uint8(Ghosts.DUPLICATEPOINT)
    ghosts = None
    if marks_cells.any() or marks_points.any():
        ghosts = Ghosts(cells=marks_cells if marks_cells.any() else None,
                        points=marks_points if marks_points.any() else None)
    out = DataSet(topology, geometry, dtype=like.dtype, ghosts=ghosts, **like._frame())
    messages = by_piece(messages)
    if kind_of(like.geometry) == "nodes":
        space = H1(out, **space_spec(like.geometry.space, None))
        out.geometry = Field(space, nodes_placed(space, like.geometry.values, messages,
                                                  "\0geometry", out.geometry.values))
    for name in names:
        field = like.fields[name]
        space = field.space
        kind = kind_of(field)
        key = _key(name)
        if kind == "nodes":
            made = H1(out, **space_spec(space, None))
            out.fields[name] = Field(made, nodes_placed(made, field.values, messages, key,
                                                         parts["points"][key]), field.unit)
        elif kind == "blocks":
            spec = space_spec(space, lambda values: None)
            if space.varies:
                spec["order"] = parts["cells"].pop(f"\0order {key}").numpy()
            made = L2(out, **spec)
            out.fields[name] = Field(made, nodes_placed(made, field.values, messages, key),
                                     field.unit)
        elif kind == "points":
            out.fields[name] = Field(H1(out) if isinstance(space, H1) else Values(out, "points"),
                                     parts["points"][key], field.unit)
        else:
            out.fields[name] = Field(Constant(out) if isinstance(space, Constant)
                                     else Values(out, "cells"), parts["cells"][key],
                                     field.unit)
    point_ids, cell_ids = parts["points"].get("\0ids"), parts["cells"].get("\0ids")
    if point_ids is not None or cell_ids is not None:
        out.global_ids = GlobalIds(cells=cell_ids, points=point_ids)
    return out


# ── Fields of higher order: each owned cell's nodes ──────────────────

def _chosen(pieces, fields):
    """The names of the fields merged, checked on every piece."""
    if not pieces:
        return []
    for i, piece in enumerate(pieces):
        if field_kind(piece.geometry) not in ("points", "nodes"):
            raise NotImplementedError(
                f"merge_pieces takes an H1 geometry, one position a point; partition "
                f"{i}'s is {piece.geometry.space!r}")
    names = list(pieces[0].fields) if fields is None else \
        ([fields] if is_field_key(fields) else list(fields))
    for i, piece in enumerate(pieces):
        for name in names:
            if name not in piece.fields:
                raise KeyError(f"partition {i} has no field {name!r}")
            if field_kind(piece.fields[name]) is None:
                raise TypeError(f"merge_pieces carries point, cell, H1 and L2 fields; "
                                f"{name!r} is in {piece.fields[name].space!r} (choose others "
                                "with fields=)")
    return names


def _space_key(space):
    """What must agree between pieces for a field (or the geometry) to merge."""
    if isinstance(space, H1):
        return ("H1", space.order, repr(space_spec(space, None)))
    if isinstance(space, L2):
        return ("L2", "per cell" if space.varies else space.order, space.basis)
    return (type(space).__name__, getattr(space, "on", None))


def _same_spaces(blocks, pieces, names):
    """Every piece's fields (and geometry) in one space, on every rank alike."""
    keys = blocks.all_gather({g: (_space_key(p.geometry.space),
                                  tuple(_space_key(p.fields[n].space) for n in names))
                              for g, p in zip(blocks.local, pieces)})
    if not keys:
        return
    for g, (geometry, spaces) in enumerate(keys):
        if geometry != keys[0][0]:
            raise ValueError(f"merge_pieces merges pieces of one geometry: partition {g}'s "
                             f"is {geometry}, partition 0's {keys[0][0]}")
        for name, mine, first in zip(names, spaces, keys[0][1]):
            if mine != first:
                raise ValueError(f"merge_pieces merges a field in one space: {name!r} is "
                                 f"{mine} on partition {g}, {first} on partition 0")
