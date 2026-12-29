# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An AMR hierarchy as a table of boxes, whose ``DataSet``s are made when asked for (#821).

A ``DataSet`` a box is a few dozen Python objects, and with tens of thousands of boxes
making and walking them is most of the time of anything whose kernels are quick.
``BoxStore`` holds a rank's boxes instead: their rows on the host, and one array a
device for each field and kind of mark, the boxes' values end to end. ``from_leaves``
and ``from_arrays`` make one, and ``ghost_cells`` of one makes another, of the grown
boxes. A hierarchy made of ``DataSet``s has none: they are there already, and
finding a table in them costs more than a few filters save.

**Reading it.** ``store_of(amr)`` gives the table, or None: the hierarchy has none (made of
``DataSet``s, or of leaves a table does not hold), or a box was edited. A box,
once made, is kept, so an edit of it lasts; the table then no longer describes the
hierarchy, which is read box by box. Writing into a box's values writes the table's.

**Over ranks** the answer is each rank's own: one may have a table and another not (an
edit on one rank). So what a reader sends other ranks must not depend on it.

``_box_table.BoxTable`` is another thing: every rank's boxes on a device, to search."""

import copy
from collections.abc import Sequence

import numpy as np

import tack
from tack import arrays
from tack.arrays import UniformCoordinates
from tack.dataset.dataset import DataSet, Field
from tack.dataset.ghosts import Ghosts
from tack.dataset.partitioned import PartitionedDataSet
from tack.dataset.spaces import H1, Constant, Values
from tack.dataset.topology import StructuredTopology

__all__ = ["BoxStore", "EveryStored", "StoredPieces", "each_box", "store_of"]

ON = ("cells", "points")


class StoredField:
    """A field of every box: ``space`` its space's class, ``on`` ``"cells"`` or
    ``"points"``, ``values`` an array a device (`BoxStore.devices`)."""

    def __init__(self, name, space, on, unit, kind, values):
        self.name, self.space, self.on = name, space, on
        self.unit, self.kind, self.values = unit, kind, values

    @classmethod
    def like(cls, name, field):
        """``field``'s entry, without values, or None where a table holds no such field."""
        space = field.space
        if type(space) is Constant or (type(space) is Values and space.on == "cells"):
            on = "cells"
        elif (type(space) is H1 and space.order == 1) or \
                (type(space) is Values and space.on == "points"):
            on = "points"
        else:
            return None
        if field.gradient is not None:
            return None
        return cls(name, type(space), on, field.unit, field.kind, [])

    def alike(self, name, field):
        """Whether a box's ``field`` is this one's there, but for its values."""
        space = field.space
        return (name == self.name and type(space) is self.space
                and (self.space is not Values or space.on == self.on)
                and (self.space is not H1 or space.order == 1)
                and field.gradient is None and field.unit == self.unit
                and field.kind == self.kind)

    def on_topology(self, topology):
        return Values(topology, self.on) if self.space is Values else self.space(topology)


class BoxStore:
    """This rank's boxes, in the hierarchy's order: ``boxes`` their ``(n, 2, 3)``
    cell-index boxes, ``level_starts`` each level's first; ``corners`` and
    ``spacing`` (``(n, 3)``, f64) their images', the corner relative to ``frame``'s origin;
    ``wide`` whose ids are i64; ``dtype`` the geometry's; ``frame`` the keywords of a
    ``DataSet`` (`DataSet._frame`); ``devices`` and which of them each box is on,
    ``part_of``. ``fields`` are `StoredField`s and ``marks`` ``{"cells", "points"}``, an
    array a device each, set by who makes them."""

    def __init__(self, boxes, level_starts, d, corners, spacing, dtype, frame, wide, devices,
                 part_of):
        self.boxes, self.level_starts, self.d = boxes, np.asarray(level_starts, np.int64), d
        self.corners, self.spacing = corners, spacing
        self.dtype, self.frame, self.wide = dtype, frame, wide
        self.devices, self.part_of = devices, part_of
        self.cells = np.ones((len(boxes), 3), np.int64)
        self.cells[:, :d] = boxes[:, 1, :d] - boxes[:, 0, :d]
        self.point_dims = self.cells.copy()
        self.point_dims[:, :d] += 1
        self.level_of = np.repeat(np.arange(len(self.level_starts) - 1),
                                  np.diff(self.level_starts))
        self.members = [np.flatnonzero(part_of == p) for p in range(len(devices))]
        # On each device: where a box's cells and points start among the device's
        # (``base``), and every start then the total (``starts``).
        self.base = {on: np.zeros(len(boxes), np.int64) for on in ON}
        self.starts = {on: [] for on in ON}
        for on, dims in (("cells", self.cells), ("points", self.point_dims)):
            counts = dims.prod(axis=1)
            for members in self.members:
                starts = np.concatenate([[0], np.cumsum(counts[members])]).astype(np.int64)
                self.starts[on].append(starts)
                self.base[on][members] = starts[:-1]
        self.fields = []
        self.marks = None
        self._made = {}             # box -> (its DataSet, what of it can be replaced)
        self._slices = {}

    def __len__(self):
        return len(self.boxes)

    # -- the arrays --------------------------------------------------------------------

    def part(self, level=None):
        """The one device part the boxes (of ``level``, or all) are on; None where they
        are on several, or there are none."""
        parts = np.unique(self.part_of if level is None else
                          self.part_of[self.level_starts[level]:self.level_starts[level + 1]])
        return int(parts[0]) if len(parts) == 1 else None

    def _stretch(self, key, whole, on, p, level):
        if level is None:
            return whole
        first, last = self.level_starts[level], self.level_starts[level + 1] - 1
        a = int(self.base[on][first])
        b = int(self.base[on][last] + (self.cells if on == "cells" else
                                       self.point_dims)[last].prod())
        if a == 0 and b == whole.shape[0]:
            return whole
        # Kept: what a filter caches by its arrays finds them again.
        if (key, p, level) not in self._slices:
            self._slices[key, p, level] = whole[a:b]
        return self._slices[key, p, level]

    def values(self, field, level=None):
        """``field``'s values over the boxes (of ``level``, or all), which are on one
        device: a view, no copy."""
        p = self.part(level)
        return self._stretch(("field", id(field)), field.values[p], field.on, p, level)

    def marks_of(self, on, level=None):
        p = self.part(level)
        return self._stretch(("marks", on), self.marks[on][p], on, p, level)

    def one(self, field, k):
        """Box ``k``'s values of ``field``, without making the box."""
        return self._one(field.values[self.part_of[k]], field.on, k)

    def one_marks(self, on, k):
        return self._one(self.marks[on][self.part_of[k]], on, k)

    def _one(self, whole, on, k):
        a = int(self.base[on][k])
        dims = self.cells if on == "cells" else self.point_dims
        return whole[a:a + int(dims[k].prod())]

    def field(self, key):
        """The `StoredField` a box's ``fields[key]`` is; its errors for ``key``."""
        k = 0                               # the boxes are alike: any one's names
        return self.fields[self.box(k)._fields._index(key)]

    def images(self):
        """Each box's ``(origin, spacing, point dims)``, a row a box."""
        return np.concatenate([self.corners, self.spacing,
                               self.point_dims.astype(np.float64)], axis=1)

    # -- the boxes ---------------------------------------------------------------------

    def views(self, level):
        """Every box of ``level``'s views of the fields and marks, made in one pass:
        what `box` takes for a walk over the level."""
        first, last = int(self.level_starts[level]), int(self.level_starts[level + 1])
        wanted = [(f.on, f.values) for f in self.fields] + [(on, self.marks[on]) for on in ON]
        out = [[None] * (last - first) for _ in wanted]
        for p, members in enumerate(self.members):
            a, b = np.searchsorted(members, [first, last])
            if a == b:
                continue
            starts = {on: self.starts[on][p][a:b + 1].tolist() for on in ON}
            at = (members[a:b] - first).tolist()
            for row, (on, wholes) in zip(out, wanted):
                for k, view in zip(at, wholes[p]._row_views(starts[on])):
                    row[k] = view
        return first, out

    def box(self, k, views=None):
        """Box ``k``'s ``DataSet``: made the first time, unchecked (its parts are of its
        sizes, on its device), and kept."""
        made = self._made.get(k)
        if made is not None:
            return made[0]
        device, frame, d = self.devices[self.part_of[k]], self.frame, self.d
        dims = tuple(self.point_dims[k].tolist())
        topology = StructuredTopology._assembled(
            dims[:d], tuple(self.boxes[k, 0, :d].tolist()),
            tack.i64 if self.wide[k] else tack.i32, device._backend)
        coordinates = UniformCoordinates._assembled(
            dims, tuple(self.corners[k].tolist()), tuple(self.spacing[k].tolist()), self.dtype,
            device)
        if views is None:
            arrays_ = [self.one(f, k) for f in self.fields] + [self.one_marks(on, k) for on in ON]
        else:
            arrays_ = [row[k - views[0]] for row in views[1]]
        entries = []
        for stored, values in zip(self.fields, arrays_):
            field = Field._assembled(stored.on_topology(topology), values, stored.unit)
            field._kind = stored.kind
            entries.append((stored.name, field))
        out = DataSet._assembled(
            topology, Field._assembled(H1(topology), coordinates, frame["unit"]), entries,
            Ghosts._assembled(*arrays_[len(entries):]), origin=frame["origin"],
            time=frame["time"], time_unit=frame["time_unit"])
        self._made[k] = _as_made(out)
        return out

    def intact(self):
        """Whether the boxes made so far are as they were made, so that the table still
        describes the hierarchy."""
        return all(_unedited(*made) for made in self._made.values())

    def with_field(self, name, field, on, values):
        """This table with ``field`` of the hierarchy's box set (``values`` over every
        box, on one device) for its field ``name``, sharing the rest."""
        out = copy.copy(self)
        out._made, out._slices = {}, {}
        added = StoredField(name, type(field.space), on, field.unit, None, [values])
        out.fields = [f for f in self.fields if f.name != name] + [added]
        return out


def _as_made(box):
    """A box, what of it can be replaced, and its fields with their values."""
    geometry, marks = box._geometry, box._ghosts
    return (box, (geometry, geometry.values, box._origin, box._time, box._time_unit, marks,
                  marks.cells, marks.points),
            [(name, f, f.values, f._unit, f._kind) for name, f in box._fields._entries])


def _unedited(box, parts, held):
    # Sets and global ids, which a table's box has not, count: a hierarchy made from the
    # table (``with_field``) would lose them.
    if box._sets or box._global_ids is not None:
        return False
    geometry, positions, origin, time, time_unit, marks, cells, points = parts
    if not (box._geometry is geometry and geometry.values is positions
            and box._ghosts is marks and marks.cells is cells and marks.points is points
            and not box._ghosts_lost and box._origin == origin and box._time == time
            and box._time_unit == time_unit):
        return False
    entries = box._fields._entries
    if len(entries) != len(held):
        return False
    for entry, (name, field, values, unit, kind) in zip(entries, held):
        if not (entry[1] is field and entry[0] == name and field.values is values
                and field._unit == unit and field._kind is kind and field.gradient is None):
            return False
    return True


class StoredPieces(PartitionedDataSet):
    """A level's boxes of a table: each a ``DataSet`` once it is asked for."""

    def __init__(self, store, level, world):
        self._store, self._level, self.world = store, level, world
        self._first = int(store.level_starts[level])
        self._count = int(store.level_starts[level + 1]) - self._first

    @property
    def _partitions(self):
        return tuple(self)

    def __len__(self):
        return self._count

    def __repr__(self):                 # the cells counted without making the boxes
        cells = int(self._store.cells[self._first:self._first + self._count]
                    .prod(axis=1).sum())
        return f"PartitionedDataSet({self._count} partitions, {cells} cells)"

    def __iter__(self):
        # The first alone, which many ask only for; a walk past it takes the level's
        # views in one pass.
        store, views = self._store, None
        for k in range(self._first, self._first + self._count):
            if views is None and k > self._first and k not in store._made:
                views = store.views(self._level)
            yield store.box(k, views)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self._store.box(self._first + k)
                         for k in range(*index.indices(self._count)))
        return self._store.box(self._first + range(self._count)[index])


class EveryStored(StoredPieces):
    """Every level's boxes of a table as one partitioned dataset, made as asked for."""

    def __init__(self, store, world):
        self._store, self.world = store, world
        self._first, self._count = 0, len(store)

    def __iter__(self):
        for level in range(len(self._store.level_starts) - 1):
            yield from StoredPieces(self._store, level, self.world)

    def _frames(self):
        # The boxes of a table have one frame, unless one was edited.
        return [self._store.box(0)] if self._count and self._store.intact() else self


class _EachBox(Sequence):
    """``list(amr)`` of a table, its boxes made as they are asked for."""

    def __init__(self, store):
        self._store = store

    def __len__(self):
        return len(self._store)

    def __getitem__(self, k):
        k = range(len(self))[k]
        return int(self._store.level_of[k]), self._store.box(k)


def each_box(amr, store=None):
    """This rank's ``(level, box)`` pairs, coarsest level first; of a ``store``, made as
    they are asked for, so asking for one makes one."""
    return list(amr) if store is None else _EachBox(store)


def store_of(amr):
    """``amr``'s table, or None where it is to be read box by box (the module's
    docstring): this rank's answer, which another may not share."""
    store = amr.__dict__.get("_store")
    return store if store is not None and store.intact() else None


class Leaves:
    """What a table needs of the image boxes it is made from (`alike`)."""

    def __init__(self, corners, spacing, dtype, frame, wide, fields, values):
        #: Each box's image's corner and spacing, and whether its ids are i64.
        self.corners, self.spacing, self.wide = corners, spacing, wide
        #: The boxes' element type, and frame (`DataSet._frame`).
        self.dtype, self.frame = dtype, frame
        #: Their fields (`StoredField`, without values), and each one's every box's values.
        self.fields, self.values = fields, values


def alike(boxes, d):
    """`Leaves` of ``boxes``, or None where a table does not hold them: axis-aligned images
    of dimension ``d`` at order 1, of one element type, origin, unit and time, without
    sets or global ids, their fields the same cell and point values but for the values."""
    if not boxes:
        return None
    first = boxes[0]
    dtype, frame = first.dtype, first._frame()
    unit, origin, time, time_unit = (frame[k] for k in ("unit", "origin", "time", "time_unit"))
    fields = [StoredField.like(name, field) for name, field in first._fields._entries]
    if any(f is None for f in fields):
        return None
    elements = [_element(field.values) for _, field in first._fields._entries]
    values = [[] for _ in fields]
    corners, spacing, wide = [], [], []
    for box in boxes:
        geometry, topology, entries = box._geometry, box.topology, box._fields._entries
        c, space, dims = geometry.values, geometry.space, topology.point_dims
        if (type(c) is not UniformCoordinates or c.ORIENTED or type(space) is not H1
                or space.order != 1 or c.dtype != dtype or box._origin != origin
                or box._time != time or box._time_unit != time_unit
                or geometry._unit != unit or len(dims) != d
                or tuple(c.dims) != (*dims, 1, 1)[:3]
                or box._sets or box._global_ids is not None or len(entries) != len(fields)):
            return None
        for stored, element, held, (name, field) in zip(fields, elements, values, entries):
            if not stored.alike(name, field) or _element(field.values) != element:
                return None
            held.append(field.values)
        corners.append(c._origin)
        spacing.append(c._spacing)
        wide.append(topology.id_dtype == tack.i64)
    return Leaves(np.array(corners, np.float64), np.array(spacing, np.float64), dtype, frame,
                  np.array(wide, bool), fields, values)


def _element(values):
    """An array's type of element, stored or implicit."""
    return (values.dtype if type(values) is tack.Array else
            (arrays.dtype_of(values), arrays.width_of(values)))
