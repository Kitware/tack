# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A rank's pieces as one mesh, for particles that cross them (``_particles``).

Over a ``PartitionedDataSet``, ``advect`` and ``streamlines`` move particles in rounds:
each piece advances what it holds, and a particle that leaves its piece waits for the
next round to be routed on. Every round costs host work and a launch per piece, and a
launch over a piece's few particles cannot fill a device. So a rank's pieces of
unstructured cells on one device are advected as one mesh, a *piece set*: their cells
end to end, piece ``k``'s cell ``c`` the set's ``cell_start[k] + c``, and their points
likewise, each piece keeping its own (a point two pieces share is two points, at the same
position with the same values, so interpolation is unchanged). Particles then cross the
rank's pieces inside one launch; rounds are left for crossings between ranks.

- Nothing is matched or merged (``merge_pieces`` is the merged mesh, 0.94 s for the blunt
  fin's six pieces of 220k cells).
- **On the CPU nothing is copied** but the cell marks (a byte a cell): the set's arrays
  are implicit over the pieces' own, as VTK's composite arrays are
  (``tack.arrays.Concatenate``; a piece's ids in the set's numbering through
  ``_Shifted``), so the set costs no memory beyond its marks and its locator. Each piece
  is then an argument of the kernels, so past ``_MOST_IMPLICIT`` pieces the set is
  copied as on a GPU.
- **On a GPU the set is copied once**, into one allocation an array (an array the pieces
  already hold end to end is a view of it, ``tack.arrays._joined``): implicit reads cost
  a GPU more, and copying to the device copies anyway.
- The set is kept on the ``PartitionedDataSet`` and made again only when a piece's
  arrays change (``tack.arrays._revision``), so its locator is kept too.
- A ghost cell of one piece that another of the rank's pieces owns is in the set twice;
  the search leaves the ghost copy out (``masked_marks``), as it leaves out every ghost
  cell when particles are handed on.

The blunt fin in water (1.3M hexahedra in 6 processor pieces), 1000 streamlines of 2000
steps on 8 threads: 338 ms over the pieces, 67 ms through them merged."""

import numpy as np

import tack
from tack import arrays
from tack.arrays import (
    Cast,
    Concatenate,
    ConstantArray,
    CountingArray,
    View,
)
from tack.dataset import ids, shapes
from tack.dataset.dataset import DataSet, Field
from tack.dataset.ghosts import Ghosts
from tack.dataset.spaces import H1, Constant, Values
from tack.dataset.topology import UnstructuredTopology, _Shifted

__all__ = ["piece_set"]


#: The most pieces a set reads in place on the CPU (each an argument of its kernels).
_MOST_IMPLICIT = 32

#: ``Ghosts.DUPLICATECELL`` and ``Ghosts.HIDDENCELL``.
_DUPLICATE = tack.constant(int(Ghosts.DUPLICATECELL), tack.i32)
_HIDDEN = tack.constant(int(Ghosts.HIDDENCELL), tack.i32)


@tack.kernel
def _owned_only(marks, out):
    # Every ghost cell hidden too: a search over the owned cells alone.
    for c in range(marks.shape[0]):
        m = tack.i32(marks[c])
        if (m & _DUPLICATE) != 0:
            m = m | _HIDDEN
        out[c] = tack.u8(m)


@tack.kernel
def _hide(marks, cells):
    for i in range(cells.shape[0]):
        marks[cells[i]] = tack.u8(tack.i32(marks[cells[i]]) | _HIDDEN)


def _hide_local_ghosts(joined):
    """Hide in ``joined`` (the set, its cell marks its own) each ghost cell another of
    its pieces owns: its centre is in an owned cell of the set. The search then finds
    the owned copy, and the particle goes on there; a ghost cell no piece of the set
    owns (another rank's) stays a ghost, where a whole step hands a particle on."""
    from tack.dataset.algorithms.cell_centers import cell_centers
    from tack.dataset.locator import cached_locator

    marks = joined.ghosts.cells
    host = arrays.to_host(marks)
    ghosts = np.flatnonzero(host & int(Ghosts.DUPLICATECELL))
    if not len(ghosts):
        return
    owned = tack.empty_like(marks)
    _owned_only(marks, owned)
    centres = cell_centers(joined).values.numpy().reshape(-1, 3)[ghosts]
    cells, _ = cached_locator(joined)._find_holding(centres, hidden=owned)
    local = ghosts[arrays.to_host(cells) >= 0]
    if len(local):
        _hide(marks, tack.array(local.astype(np.int64), tack.i64))


def _implicit_topology(pieces, cells, corner_start, point_start, idt):
    """The set's types, offsets and connectivity as implicit arrays over the pieces'."""
    def ids_of(values):
        values = arrays._operand(values)
        return values if arrays.dtype_of(values) == idt else Cast(values, idt)

    types = Concatenate(*[p.topology.types for p in pieces])
    offsets = Concatenate(*[_Shifted(View(ids_of(p.topology.offsets), 0, int(cells[k])),
                                     int(corner_start[k])) for k, p in enumerate(pieces)],
                          ConstantArray(int(corner_start[-1]), 1, dtype=idt))
    connectivity = Concatenate(*[_Shifted(ids_of(p.topology.connectivity), int(point_start[k]))
                                 for k, p in enumerate(pieces)])
    return types, offsets, connectivity


@tack.kernel
def _shifted(src, count, shift, out, at):
    # ``src``'s first ``count`` ids, each plus ``shift``, at ``out[at:]``: summed in
    # 64 bits, since i32 ids past a shift can need more than 31.
    for i in range(count):
        out[at + i] = tack.i64(src[i]) + tack.i64(shift)


def _on(field):
    """``"points"`` or ``"cells"``: where a velocity's values are, or None for one the
    set does not take (an order above 1, ``L2``)."""
    space = field.space
    if isinstance(space, H1) and space.order == 1:
        return "points"
    if isinstance(space, Constant):
        return "cells"
    if isinstance(space, Values) and space.on in ("points", "cells"):
        return space.on
    return None


def _eligible(pieces, fields):
    """Whether ``pieces`` with velocities ``fields`` make a set: two or more pieces of
    unstructured shaped cells on one device, of one element type, their geometry
    straight (``H1`` of order 1, no gradient), their velocities of one space and one
    element type, none with a gradient. A curved piece or a velocity of another type
    goes piece by piece, as before."""
    if len(pieces) < 2:
        return False
    first = pieces[0]
    on = {_on(f) for f in fields}
    kinds = {(arrays.element_type(f.values), type(f.space)) for f in fields}
    return (len(on) == 1 and None not in on and len(kinds) == 1
            and all(f.gradient is None for f in fields)
            and all(type(p.topology) is UnstructuredTopology and not p.topology.has_polyhedra
                    and p.device == first.device and p.dtype == first.dtype
                    and isinstance(p.geometry.space, H1) and p.geometry.space.order == 1
                    and p.geometry.gradient is None
                    and p.num_cells for p in pieces))


def _arrays(p):
    """What a piece set reads of piece ``p`` but its velocity."""
    return [p.topology.types, p.topology.offsets, p.topology.connectivity, p.geometry.values,
            None if p.ghosts is None else p.ghosts.cells,
            None if p.ghosts is None else p.ghosts.points]


def _arrays_of(pieces, fields):
    return [a for p, f in zip(pieces, fields) for a in (*_arrays(p), f.values)
            if a is not None]


def _revision(pieces, fields):
    return tuple((id(p), arrays._revision([*_arrays(p), f.values]))
                 for p, f in zip(pieces, fields))


def _marks(pieces, kind):
    """The pieces' ghost marks of ``kind`` end to end, or None where no piece has any."""
    if all(p.ghosts is None or getattr(p.ghosts, kind) is None for p in pieces):
        return None
    parts = []
    for p in pieces:
        marks = None if p.ghosts is None else getattr(p.ghosts, kind)
        count = p.num_cells if kind == "cells" else p.num_points
        parts.append(marks if marks is not None else tack.zeros((count,), tack.u8))
    return arrays._joined(parts)


def _made(pieces, fields):
    first = pieces[0]
    cells = np.array([p.num_cells for p in pieces], np.int64)
    points = np.array([p.num_points for p in pieces], np.int64)
    corners = np.array([int(arrays.size_of(p.topology.connectivity)) for p in pieces],
                       np.int64)
    cell_start = np.concatenate([[0], np.cumsum(cells)])
    point_start = np.concatenate([[0], np.cumsum(points)])
    corner_start = np.concatenate([[0], np.cumsum(corners)])
    idt = ids.choose(None, int(max(point_start[-1], corner_start[-1])),
                     given=[p.topology.offsets for p in pieces])
    in_place = first.device.type == "cpu" and len(pieces) <= _MOST_IMPLICIT
    with first.device:
        if in_place:
            types, offsets, connectivity = _implicit_topology(pieces, cells, corner_start,
                                                              point_start, idt)
            positions = Concatenate(*[p.geometry.values for p in pieces])
            values = Concatenate(*[f.values for f in fields])
        else:
            offsets = tack.empty((int(cell_start[-1]) + 1,), idt)
            connectivity = tack.empty((max(int(corner_start[-1]), 1),), idt)
            for k, p in enumerate(pieces):
                _shifted(arrays.materialize(p.topology.offsets), int(cells[k]),
                         int(corner_start[k]), offsets, int(cell_start[k]))
                _shifted(arrays.materialize(p.topology.connectivity), int(corners[k]),
                         int(point_start[k]), connectivity, int(corner_start[k]))
            last = tack.full((1,), int(corner_start[-1]), idt)
            _shifted(last, 1, 0, offsets, int(cell_start[-1]))
            types = arrays._joined([arrays.materialize(p.topology.types) for p in pieces])
            positions = arrays._joined([arrays.materialize(p.geometry.values) for p in pieces])
            values = arrays._joined([arrays.materialize(f.values) for f in fields])
        topology = UnstructuredTopology(types, offsets, connectivity,
                                        num_points=int(point_start[-1]), id_dtype=idt)
        ghosts = None
        cell_marks, point_marks = _marks(pieces, "cells"), _marks(pieces, "points")
        if cell_marks is not None:
            cell_marks = cell_marks.copy()          # the set's own: its hidden ghosts
        if cell_marks is not None or point_marks is not None:
            ghosts = Ghosts(cells=cell_marks, points=point_marks)
        joined = DataSet(topology, positions, dtype=first.dtype, ghosts=ghosts, **first._frame())
        if cell_marks is not None:
            _hide_local_ghosts(joined)
        on = _on(fields[0])
        space = (H1(joined) if on == "points" and isinstance(fields[0].space, H1)
                 else Constant(joined) if on == "cells" and isinstance(fields[0].space, Constant)
                 else Values(joined, on))
        field = Field(space, values, fields[0].unit)
    # Each piece's box, for a particle that ends outside every piece (``members``).
    boxes = []
    for p in pieces:
        x = p.positions()
        boxes.append((x.min(axis=0), x.max(axis=0)))
    return joined, field, (cell_start, boxes)


class _Mesh:
    """A rank's pieces moved to a device as views of one set (``on_device``): the set
    (``joined``), the pieces made of its views, where each piece's cells and points
    start, and each piece's box."""

    def __init__(self, joined, pieces, cell_start, boxes):
        self.joined, self.pieces, self.cell_start, self.boxes = joined, pieces, cell_start, boxes
        self.search = None          # the set with its ghosts another piece owns hidden
        self.made, self.written = self.state()

    def state(self):
        """``(made, written)``: which arrays the pieces hold (the set's views, until one
        is replaced) and the set's arrays' revision (written in place through a view,
        the search's copied marks are stale)."""
        made = _Same([a for p in self.pieces for a in _arrays(p)])
        j = self.joined
        held = [a for a in (j.topology.types, j.topology.offsets, j.topology.connectivity,
                            j.geometry.values,
                            *(() if j.ghosts is None else (j.ghosts.cells, j.ghosts.points)))
                if a is not None]
        # Written outside Tack, no revision tells: never the same.
        written = object() if arrays._outside(held) else arrays._revision(held)
        return made, written


class _Same:
    """Objects compared by identity, held so that none is collected and its id reused."""

    def __init__(self, objects):
        self.objects = list(objects)

    def __eq__(self, other):
        return (len(self.objects) == len(other.objects)
                and all(a is b for a, b in zip(self.objects, other.objects)))


def on_device(pieces, target):
    """``pieces`` moved to ``target`` as one set there, each piece made of views of it:
    ``(moved pieces, _Mesh)``, or None where they are not a set (fewer than two, not
    all unstructured shaped cells of one element type, origin and unit, a curved
    geometry or a field with a gradient). One upload an array: the positions, the cell
    types, every field the pieces hold alike and the ghost marks are the set's,
    a piece's a stretch of them (``Array._row_views``); a piece's offsets and
    connectivity are the set's stretch less where its corners and points start
    (``_Shifted``), read in place. So the device holds the mesh once, and a piece is
    as any other dataset to every filter."""
    from tack.dataset.dataset import _same_space
    from tack.dataset.sets import Set

    if len(pieces) < 2:
        return None
    first = pieces[0]
    if not all(type(p.topology) is UnstructuredTopology and not p.topology.has_polyhedra
               and isinstance(p.topology.types, (ConstantArray, tack.Array))
               and p.dtype == first.dtype and p.num_cells and p.origin == first.origin
               and p.unit == first.unit and isinstance(p.geometry.space, H1)
               and p.geometry.space.order == 1 and p.geometry.gradient is None
               and all(f.gradient is None for _, f in p.fields.entries()) for p in pieces):
        return None
    dtype = first.dtype
    cells = np.array([p.num_cells for p in pieces], np.int64)
    points = np.array([p.num_points for p in pieces], np.int64)
    offsets_h = [arrays.to_host(p.topology.offsets).astype(np.int64) for p in pieces]
    corners = np.array([o[-1] for o in offsets_h], np.int64)
    cell_start = np.concatenate([[0], np.cumsum(cells)])
    point_start = np.concatenate([[0], np.cumsum(points)])
    corner_start = np.concatenate([[0], np.cumsum(corners)])
    idt = ids.choose(None, int(max(point_start[-1], corner_start[-1])))
    positions_h = [p.positions().astype(dtype.numpy_dtype) for p in pieces]
    boxes = [(x.min(axis=0).astype(np.float64), x.max(axis=0).astype(np.float64))
             for x in positions_h]
    # The fields every piece holds alike: one name, kind of space, element type.
    # A field of another space (an order above 1, L2, on faces or edges) is not cut
    # where the pieces' points or cells start, so it moves piece by piece.
    shared = []
    for name, field in first.fields.entries():
        others = [p.fields[name] if name in p.fields.keys() else None for p in pieces]
        if _on(field) is not None and all(f is not None and _same_space(f.space, field.space)
               and arrays.element_type(f.values) == arrays.element_type(field.values)
               for f in others):
            shared.append(name)

    def ghost_marks(kind, count):
        if all(p.ghosts is None or getattr(p.ghosts, kind) is None for p in pieces):
            return None
        return np.concatenate([np.zeros(n, np.uint8)
                               if p.ghosts is None or getattr(p.ghosts, kind) is None
                               else arrays.to_host(getattr(p.ghosts, kind)).astype(np.uint8)
                               for p, n in zip(pieces, count)])

    # Cells all of one shape: types and offsets implicit (a ConstantArray and a
    # CountingArray), in the set and in each piece, so the topology takes the stored
    # connectivity as its rows rather than gathering them (32 bytes a hexahedron).
    types_h = [arrays.to_host(p.topology.types).astype(np.uint8) for p in pieces]
    if any(np.isin(t, (int(shapes.POLYGON), int(shapes.POLYHEDRON))).any() for t in types_h):
        return None                     # their groups read the topology, not rows
    shape = int(types_h[0][0])
    k = int(offsets_h[0][1] - offsets_h[0][0]) if cells[0] else 0
    uniform = all((t == shape).all() and (o == np.arange(len(o), dtype=np.int64) * k).all()
                  for t, o in zip(types_h, offsets_h))
    with target:
        if uniform:
            types = ConstantArray(shape, int(cell_start[-1]), dtype=tack.u8)
            offsets = CountingArray(int(cell_start[-1]) + 1, start=0, step=k, dtype=idt)
        else:
            types = tack.array(np.concatenate(types_h), tack.u8)
            offsets = tack.array(np.concatenate([o[:-1] + a for o, a in
                                                 zip(offsets_h, corner_start)]
                                                + [corner_start[-1:]]).astype(idt.numpy_dtype),
                                 idt)
        connectivity = tack.array(np.concatenate(
            [arrays.to_host(p.topology.connectivity).astype(np.int64) + a
             for p, a in zip(pieces, point_start)]).astype(idt.numpy_dtype), idt)
        positions = tack.array(np.concatenate(positions_h), tack.vec(3, dtype))
        cell_marks, point_marks = ghost_marks("cells", cells), ghost_marks("points", points)
        cell_marks = None if cell_marks is None else tack.array(cell_marks, tack.u8)
        point_marks = None if point_marks is None else tack.array(point_marks, tack.u8)
        values = {name: tack.array(np.concatenate([arrays.to_host(p.fields[name].values)
                                                   for p in pieces]),
                                   arrays.element_type(first.fields[name].values))
                  for name in shared}
        topology = UnstructuredTopology(types, offsets, connectivity,
                                        num_points=int(point_start[-1]), id_dtype=idt)
        ghosts = (None if cell_marks is None and point_marks is None
                  else Ghosts(cells=cell_marks, points=point_marks))
        joined = DataSet(topology, positions, dtype=dtype, ghosts=ghosts, **first._frame())
        for name in shared:
            f = first.fields[name]
            joined.fields[name] = Field(f.space._rebuilt_on(topology), values[name], f.unit,
                                        kind=f.kind)

        def views(array, starts):
            return array._row_views(starts) if array is not None else [None] * len(pieces)

        type_views = (None if uniform else views(types, cell_start))
        position_views = views(positions, point_start)
        cell_views, point_views = views(cell_marks, cell_start), views(point_marks, point_start)
        field_views = {}
        for name in shared:
            on_cells = values[name].shape[0] == cell_start[-1] and not (
                values[name].shape[0] == point_start[-1] and _on(first.fields[name]) == "points")
            field_views[name] = views(values[name], cell_start if on_cells else point_start)
        # Cells of several shapes: the set's groups gather its rows by shape once, in
        # order of cell id, so each piece's cells of a shape are a stretch of its
        # group's rows and ids; the piece's groups are those stretches, read less where
        # its points and cells start (``_OffsetCells``), with no rows of their own.
        piece_groups = None
        if not uniform:
            from tack.dataset.views import DomainGroup, _OffsetCells

            set_groups = topology.groups()
            per_piece = np.array([np.bincount(t, minlength=256) for t in types_h], np.int64)
            before = np.cumsum(per_piece, axis=0) - per_piece    # a shape's earlier cells
            piece_groups = []
            for kk in range(len(pieces)):
                made, start = [], 0
                for group in set_groups:
                    t = int(group.shape.ID)
                    n = int(per_piece[kk, t])
                    if not n:
                        continue
                    rows, cell_ids, _ = group.args
                    a = int(before[kk, t])
                    made.append(DomainGroup(
                        _OffsetCells, group.shape,
                        (rows._row_views([a, a + n])[0], cell_ids._row_views([a, a + n])[0], n,
                         -int(point_start[kk]), -int(cell_start[kk])), n, start))
                    start += n
                piece_groups.append(made)
        moved = []
        k_corners = k
        for k, p in enumerate(pieces):
            piece_types, piece_offsets = (
                (ConstantArray(shape, int(cells[k]), dtype=tack.u8),
                 CountingArray(int(cells[k]) + 1, start=0, step=k_corners, dtype=idt))
                if uniform else
                (type_views[k], _Shifted(View(offsets, int(cell_start[k]), int(cells[k]) + 1),
                                         -int(corner_start[k]))))
            piece_topology = UnstructuredTopology(
                piece_types, piece_offsets,
                _Shifted(View(connectivity, int(corner_start[k]), int(corners[k])),
                         -int(point_start[k])),
                num_points=int(points[k]), id_dtype=idt)
            if piece_groups is not None:
                piece_topology._known(sorted({int(g.shape.ID) for g in piece_groups[k]}))
                piece_topology._groups = piece_groups[k]
            fields = {}
            for name, f in p.fields.entries():
                kept = field_views[name][k] if name in field_views else f.values.to_device(target)
                fields[name] = Field(f.space._rebuilt_on(piece_topology), kept, f.unit,
                                     kind=f.kind)
            sets = {name: Set._from_sorted_ids(piece_topology, st.on, st.ids.to_device(target))
                    for name, st in p.sets.items()}
            piece_ghosts = (None if cell_marks is None and point_marks is None
                            else Ghosts(cells=cell_views[k], points=point_views[k]))
            out = DataSet(piece_topology, position_views[k], fields, sets, dtype=dtype,
                          ghosts=piece_ghosts,
                          global_ids=None if p.global_ids is None
                          else p.global_ids.to_device(target), **p._frame())
            out._ghosts_lost = p._ghosts_lost
            moved.append(out)
    return moved, _Mesh(joined, moved, cell_start, boxes)


def _from_mesh(mesh, fields):
    """The piece set of pieces made by ``on_device``: the set itself, its velocity the
    pieces' (a view of the set's where they are its views)."""
    joined = mesh.joined
    if mesh.search is None:
        mesh.search = joined
        if joined.ghosts is not None and joined.ghosts.cells is not None:
            # The set's own marks, its ghosts another piece owns hidden; the pieces'
            # (views of the set's) unchanged.
            with joined.device:
                search = DataSet(joined.topology, joined.geometry.values, dtype=joined.dtype,
                                 ghosts=Ghosts(cells=joined.ghosts.cells.copy(),
                                               points=joined.ghosts.points), **joined._frame())
            _hide_local_ghosts(search)
            mesh.search = search
    search = mesh.search
    with search.device:
        values = arrays._joined([arrays.materialize(f.values) for f in fields])
        on = _on(fields[0])
        space = (H1(search) if on == "points" and isinstance(fields[0].space, H1)
                 else Constant(search) if on == "cells" and isinstance(fields[0].space, Constant)
                 else Values(search, on))
        field = Field(space, values, fields[0].unit)
    return search, field, (mesh.cell_start, mesh.boxes)


def piece_set(data, pieces, fields):
    """``(set, velocity, members)`` for this rank's ``pieces`` with velocities ``fields``
    (one each, resolved), or None where they are not one (``_eligible``: one piece,
    other cells than unstructured shaped ones, two devices or element types, a curved
    geometry, velocities of other spaces or element types). ``members`` is
    ``(cell_start, boxes)``: where each piece's cells start in the set, and each
    piece's box. Kept on ``data`` until a piece's arrays change or are replaced, never
    where they may be written outside Tack (``arrays._outside``)."""
    if not _eligible(pieces, fields):
        return None
    mesh = data.__dict__.get("_piece_mesh")
    if (mesh is not None and len(mesh.pieces) == len(pieces)
            and all(a is b for a, b in zip(mesh.pieces, pieces))):
        state = mesh.state()
        if state[0] == mesh.made:
            # The pieces still read the set; written since, its search is made again.
            if state[1] != mesh.written:
                mesh.search, mesh.written = None, state[1]
            return _from_mesh(mesh, fields)
        data._piece_mesh = None     # a piece's arrays replaced: no longer the set's
    key = _revision(pieces, fields)
    kept = data.__dict__.get("_piece_set")
    if kept is not None and kept[0] == key:
        return kept[1]
    made = _made(pieces, fields)
    # Arrays written outside Tack change no revision: a set of them is made each call.
    if not arrays._outside(_arrays_of(pieces, fields)):
        data._piece_set = (key, made)
    return made


def members_of(made, x):
    """Which piece of the set each point of ``x`` (``(n, 3)`` host, relative to the
    pieces' origin) is in: the one owning the set's cell holding it, else the piece
    whose box is nearest (a particle that left the mesh, from the piece it left)."""
    from tack.dataset.ghosts import masked_marks
    from tack.dataset.locator import cached_locator

    joined, _, (cell_start, boxes) = made
    x = np.asarray(x, np.float64).reshape(-1, 3)
    out = np.zeros(len(x), np.int64)
    if not len(x):
        return out
    with joined.device:
        cells, _ = cached_locator(joined)._find_holding(
            x.astype(joined.dtype.numpy_dtype), hidden=masked_marks(joined))
    cells = arrays.to_host(cells).astype(np.int64)
    held = cells >= 0
    out[held] = np.searchsorted(cell_start, cells[held], side="right") - 1
    if (~held).any():
        lo = np.array([b[0] for b in boxes])
        hi = np.array([b[1] for b in boxes])
        away = np.maximum(np.maximum(lo[None] - x[~held][:, None], x[~held][:, None] - hi[None]),
                          0.0)
        out[~held] = np.argmin(np.linalg.norm(away, axis=2), axis=1)
    return out
