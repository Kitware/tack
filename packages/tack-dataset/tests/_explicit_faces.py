# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's faces as explicit tables, derived as #748 (a7dea5f2) derived them: a test
oracle for the side map (``tack.dataset._side_map``), whose computed tables must be
these, element for element.

``derive_sorted`` and ``derive_mixed`` are ``Faces._derive_sorted`` and
``Faces._derive_mixed`` as they were, with the kernels that wrote ``rows``, ``kinds``,
``sides``, ``side_slot`` and ``side_orientation`` per face and per (cell, local face).
Side 0's orientation is the bucketed derivations' (``_side_orientation``), which
filters read by default: the sorts gave ``_orientation`` of the row against itself,
which differs only on a face collapsed to an edge or a point, where it has no
meaning."""

from types import SimpleNamespace

import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan
from tack.dataset import shapes
from tack.dataset.buckets import run_offsets, sorted_key_order
from tack.dataset.topology import (
    _BYTE,
    _NO_POINT,
    Faces,
    _candidate_rows,
    _classify_runs,
    _face_keys,
    _face_row,
    _orientation,
    _polyhedral_candidates,
    _polyhedral_sides_in,
    _row_kind,
    _row_points,
    _wound_into_only_cell,
)
from tack.dataset.views import _COLLAPSED_SIDE

__all__ = ["derive_mixed", "derive_sorted", "explicit_faces"]


@tack.func
def _kind_points(kind):
    return 2 if kind == shapes.LINE else (3 if kind == shapes.TRIANGLE else 4)


@tack.func
def _side_orientation(mine, face, corners, slot):
    # Side 0 as the bucketed derivations set it (their _side_zero_rows): 0, or
    # _COLLAPSED_SIDE where the cell's face has more corners than the row.
    o = _orientation(mine, face, corners)
    if slot == 0:
        o = _COLLAPSED_SIDE if corners > _row_points(face) else 0
    return o


@tack.kernel
def _emit_faces(cells, start, rows, kinds, owners):
    # kinds: the cell's own face shape, whose points a collapsed face's row has
    # fewer of (_orientation).
    for c in cells:
        first = start + cells.index(c) * cells.NUM_FACES
        for f in range(cells.NUM_FACES):
            rows[first + f] = _face_row(cells, c, f)
            kinds[first + f] = cells.face_shape(f)
            owners[first + f] = [cells.entity_id(c), f]


@tack.kernel
def _faces_from_runs(order, offsets, rows, kinds, owners, face_rows, face_kinds, face_sides,
                     side_face, side_slot, orientation, too_many, bad, count):
    # Each run of equal keys is a face: its row (side 0's), kind and two sides;
    # each of its entries learns its face, slot and orientation, in this one pass
    # over the runs (a separate pass over the entries read every face row again,
    # at random).
    for r in range(count):
        begin = offsets[r]
        end = offsets[r + 1]
        first = order[begin]
        face = rows[first]
        face_rows[r] = face
        face_kinds[r] = _row_kind(face)
        o0 = owners[first]
        o1 = owners[order[begin + 1]] if end - begin > 1 else [-1, -1]
        face_sides[r] = [o0[0], o0[1], o1[0], o1[1]]
        if end - begin > 2:
            tack.atomic_add(too_many, 0, 1)
        for i in range(begin, end):
            s = order[i]
            side_face[s] = r
            side_slot[s] = i - begin
            o = _side_orientation(rows[s], face, _kind_points(kinds[s]), i - begin)
            if o < 0:
                orientation[s] = 0
                tack.atomic_add(bad, 0, 1)
            else:
                orientation[s] = o


@tack.kernel
def _polyhedral_face_rows(face_offsets, face_points, sides_in, face_rows, face_kinds,
                          face_sides):
    # The polyhedral faces' records under their own ids: a row of three or four
    # points, or none (-1s) for a polygon of more, whose points stay in
    # face_points.
    for f in range(sides_in.shape[0]):
        begin = face_offsets[f]
        n = face_offsets[f + 1] - begin
        if n <= 4:
            face_rows[f] = [face_points[begin], face_points[begin + 1],
                            face_points[begin + 2] if n >= 3 else _NO_POINT,
                            face_points[begin + 3] if n == 4 else _NO_POINT]
            face_kinds[f] = (shapes.LINE if n == 2 else
                             (shapes.TRIANGLE if n == 3 else shapes.QUAD))
        else:
            face_rows[f] = [_NO_POINT, _NO_POINT, _NO_POINT, _NO_POINT]
            face_kinds[f] = shapes.POLYGON
        face_sides[f] = sides_in[f]


@tack.kernel
def _mixed_faces_from_runs(order, offsets, rows, kinds, owners, candidates, shaped, fresh,
                           first_fresh, polyhedral, face_rows, face_kinds, face_sides,
                           side_face, side_slot, orientation, problems, count):
    # Each run's face: a fresh one, its row and sides from its shaped cells' entries
    # as _faces_from_runs makes them; or a polyhedral face, whose free side its
    # shaped cell takes -- side 0 walking it as stored, side 1 the other way.
    # problems: [2] a cell face that goes round its face's points neither way,
    # [3] a shaped cell walking a polyhedral face the way of the side it cannot
    # take (both cells wound the same way).
    for r in range(count):
        begin = offsets[r]
        end = offsets[r + 1]
        if fresh[r] == 1:
            face = polyhedral + first_fresh[r]
            first = order[begin]
            row = rows[first]
            face_rows[face] = row
            face_kinds[face] = _row_kind(row)
            o0 = owners[first]
            o1 = owners[order[begin + 1]] if end - begin > 1 else [-1, -1]
            face_sides[face] = [o0[0], o0[1], o1[0], o1[1]]
            for i in range(begin, min(end, begin + 2)):
                s = order[i]
                side_face[s] = face
                side_slot[s] = i - begin
                o = _side_orientation(rows[s], row, _kind_points(kinds[s]), i - begin)
                if o < 0:
                    orientation[s] = 0
                    tack.atomic_add(problems, 2, 1)
                else:
                    orientation[s] = o
        else:
            face = -1
            s = -1
            for i in range(begin, end):
                e = order[i]
                if e >= shaped:
                    face = candidates[e - shaped]
                else:
                    s = e
            if s >= 0 and face >= 0:
                slot = 0 if face_sides[face][0] < 0 else 1
                face_sides[face][2 * slot] = owners[s][0]
                face_sides[face][2 * slot + 1] = owners[s][1]
                side_face[s] = face
                side_slot[s] = slot
                o = _orientation(rows[s], face_rows[face], _kind_points(kinds[s]))
                if o < 0:
                    orientation[s] = 0
                    tack.atomic_add(problems, 2, 1)
                else:
                    orientation[s] = o
                    if o % 2 != slot:
                        tack.atomic_add(problems, 3, 1)


def derive_sorted(topology):
    """Any topology's faces: emitted by every cell, matched by a sort of their
    points."""
    self = SimpleNamespace()
    # Codimension 1 of the top dimension: a surface's edges, not also the
    # edges of its polygons' lines; a solid mesh's faces, not its triangles'.
    top = topology.dimension
    cell_groups = [g for g in topology.groups()
                   if g.shape.NUM_FACES and g.shape.DIMENSION == top]
    starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_FACES
                                             for g in cell_groups])]).astype(int)
    total = int(starts[-1])
    self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
    self.id_dtype = idt = topology.id_dtype
    rows = tack.empty((total,), tack.vec(4, idt))
    kinds = tack.empty((total,), _BYTE)
    owners = tack.empty((total,), tack.vec(2, idt))
    for group, start in zip(cell_groups, starts[:-1]):
        if group.count:
            _emit_faces(group.view(), int(start), rows, kinds, owners)

    self.side_face = tack.empty((total,), idt)
    self.side_slot = tack.empty((total,), _BYTE)
    self.side_orientation = tack.empty((total,), _BYTE)
    if total:
        keys = tack.empty((total,), tack.vec(4, idt))
        _face_keys(rows, keys)
        order, ordered = sorted_key_order(keys, topology.num_points, idt)
        offsets, count = run_offsets(keys, order, ordered)
    else:
        count = 0
    self.num_faces = count
    self.rows = tack.empty((count,), tack.vec(4, idt))
    self.kinds = tack.empty((count,), _BYTE)
    self.sides = tack.empty((count,), tack.vec(4, idt))
    if count:
        too_many = tack.zeros((1,), tack.i32)
        bad = tack.zeros((1,), tack.i32)
        _faces_from_runs(order, offsets, rows, kinds, owners, self.rows, self.kinds,
                         self.sides, self.side_face, self.side_slot, self.side_orientation,
                         too_many, bad, count)
        if too_many[0]:
            raise ValueError(f"{too_many[0]} faces are shared by more than two cells")
        if bad[0]:
            raise ValueError(f"{bad[0]} cell faces do not go round their face's points "
                             "in either direction")
    return self


def derive_mixed(topology):
    """The faces of shaped cells and polyhedra together. The polyhedral faces
    keep their stored ids (so a polyhedral view's ``face_id`` is a face here),
    and their sides from ``cell_faces``. A shaped cell's face of the same points
    as a polyhedral face with one side takes the other side: side 0 walking
    it as stored, or side 1 the other way round. The shaped cells' other faces
    are matched among themselves as ``_derive_sorted`` matches them and
    numbered after the polyhedral faces, in the order of their keys.

    The per-(cell, local face) arrays (``side_face``, ``side_slot``,
    ``side_orientation``) cover the shaped cells, at ``group_starts``; a
    polyhedron's are its ``cell_faces`` and ``cell_face_sides``. A polyhedral
    face of more than four points has kind ``POLYGON`` and no row: its points
    are the topology's ``face_points``."""
    self = SimpleNamespace()
    top = topology.dimension
    cell_groups = [g for g in topology.groups()
                   if g.shape.NUM_FACES and g.shape.DIMENSION == top]
    starts = np.concatenate([[0], np.cumsum([g.count * g.shape.NUM_FACES
                                             for g in cell_groups])]).astype(int)
    shaped = int(starts[-1])
    self.group_starts = {g: int(s) for g, s in zip(cell_groups, starts[:-1])}
    self.id_dtype = idt = topology.id_dtype
    self.topology = topology
    nfp = topology.num_polyhedral_faces
    sides_in = _polyhedral_sides_in(topology)

    # The entries to match: every shaped cell's faces, then the polyhedral faces
    # a shaped cell may share (three or four points; a polygon's edges, two).
    flags = tack.empty((nfp,), tack.i32)
    slots = tack.empty((nfp,), idt)
    if nfp:
        _polyhedral_candidates(topology.face_offsets, flags)
    m = exclusive_scan(flags, slots, nfp) if nfp else 0
    total = shaped + m
    rows = tack.empty((total,), tack.vec(4, idt))
    kinds = tack.empty((total,), _BYTE)
    owners = tack.empty((total,), tack.vec(2, idt))
    candidates = tack.empty((max(m, 1),), idt)
    for group, start in zip(cell_groups, starts[:-1]):
        if group.count:
            _emit_faces(group.view(), int(start), rows, kinds, owners)
    if m:
        _candidate_rows(flags, slots, topology.face_offsets, topology.face_points, shaped,
                        rows, kinds, candidates)
    del flags, slots

    problems = tack.zeros((5,), tack.i32)
    if total:
        keys = tack.empty((total,), tack.vec(4, idt))
        _face_keys(rows, keys)
        order, ordered = sorted_key_order(keys, topology.num_points, idt)
        offsets, runs = run_offsets(keys, order, ordered)
        del keys
        fresh = tack.empty((runs,), idt)
        _classify_runs(order, offsets, shaped, candidates, sides_in, fresh, problems, runs)
        first_fresh = tack.empty((runs,), idt)
        new = exclusive_scan(fresh, first_fresh, runs)
    else:
        runs = new = 0
    if problems[0]:
        raise ValueError(f"{problems[0]} faces are shared by more than two cells")
    if problems[1]:
        raise ValueError(f"{problems[1]} polyhedral faces have the same points as another "
                         "polyhedral face: a face two polyhedra share is stored once")
    count = nfp + new
    self.num_faces = count
    self.rows = tack.empty((count,), tack.vec(4, idt))
    self.kinds = tack.empty((count,), _BYTE)
    self.sides = tack.empty((count,), tack.vec(4, idt))
    self.side_face = tack.empty((shaped,), idt)
    self.side_slot = tack.empty((shaped,), _BYTE)
    self.side_orientation = tack.empty((shaped,), _BYTE)
    if nfp:
        _polyhedral_face_rows(topology.face_offsets, topology.face_points, sides_in,
                              self.rows, self.kinds, self.sides)
    if runs:
        _mixed_faces_from_runs(order, offsets, rows, kinds, owners, candidates, shaped,
                               fresh, first_fresh, nfp, self.rows, self.kinds, self.sides,
                               self.side_face, self.side_slot, self.side_orientation,
                               problems, runs)
    if count:
        _wound_into_only_cell(self.sides, problems)
    if problems[2]:
        raise ValueError(f"{problems[2]} cell faces do not go round their face's points "
                         "in either direction")
    if problems[3]:
        raise ValueError(f"{problems[3]} faces a polyhedron shares with a shaped cell are "
                         "wound the same way by both: a shape's faces wind out of it, so "
                         "the polyhedron's face must wind into the shape")
    if problems[4]:
        raise ValueError(f"{problems[4]} faces are wound into their only cell (side 1 "
                         "with no side 0); tack.dataset.polyhedra.orient turns them "
                         "around")
    return self


def explicit_faces(topology):
    """The explicit tables of any topology, a structured grid's too, as ``Faces``."""
    found = derive_mixed(topology) if topology.mixed else derive_sorted(topology)
    faces = Faces()
    faces.__dict__.update(vars(found))
    faces._boundary = None
    if topology.mixed:
        faces.topology = topology
    return faces
