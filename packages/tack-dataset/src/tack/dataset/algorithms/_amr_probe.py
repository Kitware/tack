# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``probe`` of an AMR hierarchy of image boxes: each point's cell
found by arithmetic on the levels' lattices, in one launch, and the fields read
from the boxes' values end to end (`tack.arrays._joined`: the level buffers
``vtk_to_dataset`` and the sources give, without a copy), in one launch a field.

Box by box, as pieces (``_probe_pieces``), every box paid a probe of no points,
a locator search and a probe of its points, and ``Routing`` asked each box about
the points near it on the host: 600 times one grid of the same cells for 2,808
boxes (#358). Here a point's candidates at each level are the cells within reach
of it on the level's lattice, their boxes found by bins of the level's boxes
(`amr._box_bins`); each candidate is tested as the box's own search tests it
(``by_id._GridSearch``: its corners from the box's image, its box and
tolerance, ranked by ``_MeshSearch._ranked_in``), so a point takes the cell and
coordinates the box-by-box probe gives it, bit for bit: the finest level whose
cell holds it, else the finest that comes within its tolerance; the lowest box
of a level, and its lowest cell, on a tie.

Over MPI ranks (``_across_ranks``) each rank's boxes are searched so, and
``Routing`` takes each point to the rank whose boxes rank it highest, as it took
it to the box: 3,845 box probes a call of ``voxelize`` on AMR-Wind's 4 ranks
became one search a rank of the points asked about and one of those taken.

Served: image boxes of 2 or 3 dimensions without ghost layers, on one device a
rank; fields with values on points (``H1`` of order 1) or cells (``Constant``),
stored arrays of one element type and unit in every box, on every rank. Anything
else goes box by box (``probe_hierarchy`` gives ``None``, on every rank alike)."""

import copy

import numpy as np

import tack
from tack import arrays
from tack.dataset import shapes
from tack.dataset.by_id import _MASKED, _index_span, _kinds, _MeshSearch, _NoCurves
from tack.dataset.dataset import DataSet, Field, relative_positions
from tack.dataset.spaces import H1, Constant, Values

__all__ = ["probe_hierarchy"]


@tack.device_class
class _HierarchySearch(_MeshSearch):
    """The cells of an AMR hierarchy's image boxes, by level: each level's lattice
    (its first box's origin less its offset, and spacing), the reach of a cell
    holding a point or within its tolerance (in index units, the most of its
    boxes', and what computing on the level's lattice rounds), the bins of its
    boxes; each box's cell-index box, image origin and spacing, and the starts
    of its cells and points in the boxes' values end to end. ``_MeshSearch``
    lends ``_ranked_in`` and ``weight``, so a cell is ranked and evaluated as a
    box's own search ranks and evaluates it."""

    #: 3: solid boxes (hexahedra); 2: sheets (quads). An instance's, compiled in.
    DIMENSION = 3
    #: 0: of two cells holding a point alike, the lower box's, then the lower cell's
    #: (probe's, as the pieces' probe ranks them); 1: the first in lattice order, the
    #: same however the boxes are numbered (advection over ranks, ``for_advection``).
    #: An instance's, compiled in.
    LATTICE_TIES = 0

    def __init__(self, tables, dimension, dtype, device):
        from tack.dataset.locator import _TOLERANCE

        self.curved = _NoCurves()
        kind = shapes.HEXAHEDRON if dimension == 3 else shapes.QUAD
        self.kinds = _kinds(2 if dimension == 3 else 64)
        self.tetra = shapes.Tetra()
        self.hexa = shapes.Hexahedron()
        self.wedge = shapes.Wedge()
        self.pyramid = shapes.Pyramid()
        self.voxel = shapes.Voxel()
        self.triangle = shapes.Triangle()
        self.quad = shapes.Quad()
        self.pixel = shapes.Pixel()
        self.tolerance = float(_TOLERANCE)
        # _ranked_in's ranks for cell 0: 0 holds, 1 within the tolerance, 2 neither.
        self.ncells = 1
        self.kind = int(kind)
        self.DIMENSION = int(dimension)
        self.nlevels = len(tables["lvl_start"])
        with device:
            # The element type of the corners' local array, as _GridSearch's.
            self.lo = tack.zeros((1,), tack.vec(3, dtype))
            self.marks = tack.zeros((1,), tack.u8)
            for name in ("lvl_origin", "lvl_inv", "lvl_reach", "box_origin", "box_spacing"):
                setattr(self, name, tack.array(np.ascontiguousarray(
                    tables[name], dtype.numpy_dtype).reshape(-1), dtype))
            for name in ("lvl_lo", "lvl_cells", "bin_size", "bin_dims", "bin_start", "offsets",
                         "bin_ids", "box_lo", "box_hi", "cell_start", "point_start"):
                setattr(self, name, tack.array(np.ascontiguousarray(
                    tables[name], np.int64).reshape(-1), tack.i64))
            # The part of each box whose values are here (its window, cells [win_lo,
            # win_hi) of its level, its values from cell_start and point_start): the
            # whole box unless the tables say otherwise.
            for name, whole in (("win_lo", "box_lo"), ("win_hi", "box_hi")):
                setattr(self, name, tack.array(np.ascontiguousarray(
                    tables.get(name, tables[whole]), np.int64).reshape(-1), tack.i64))

    def with_marks(self, marks):
        """This search over the boxes' cell marks end to end: a cell hidden or refined
        (``Ghosts.MASKED_CELLS``) holds nothing."""
        out = copy.copy(self)
        out.marks = marks
        return out

    @tack.func
    def _box_of(self, level, q0, q1, q2):
        """The box of ``level`` holding cell ``q`` of the level, or -1."""
        found = tack.i64(-1)
        a = 3 * level
        b0 = (q0 - self.lvl_lo[a]) // self.bin_size[a]
        b1 = (q1 - self.lvl_lo[a + 1]) // self.bin_size[a + 1]
        b2 = (q2 - self.lvl_lo[a + 2]) // self.bin_size[a + 2]
        if (b0 >= 0 and b1 >= 0 and b2 >= 0 and b0 < self.bin_dims[a]
                and b1 < self.bin_dims[a + 1] and b2 < self.bin_dims[a + 2]):
            b = self.bin_start[level] + b0 + self.bin_dims[a] * (b1 + self.bin_dims[a + 1] * b2)
            m = self.offsets[b]
            while m < self.offsets[b + 1] and found < 0:
                j = self.bin_ids[m]
                if (q0 >= self.box_lo[3 * j] and q0 < self.box_hi[3 * j]
                        and q1 >= self.box_lo[3 * j + 1] and q1 < self.box_hi[3 * j + 1]
                        and q2 >= self.box_lo[3 * j + 2] and q2 < self.box_hi[3 * j + 2]):
                    found = j
                m += 1
        return found

    @tack.func
    def held_at(self, b, q0, q1, q2):
        """Cell ``q`` (of box ``b``'s level) among the values here -- ``cell_start[b]``
        plus its place in ``b``'s window, x fastest -- or -1 where ``b``'s values are
        not here (``cell_start`` -1) or ``q`` is outside its window."""
        at = tack.i64(-1)
        if self.cell_start[b] >= 0:
            l0 = self.win_lo[3 * b]
            l1 = self.win_lo[3 * b + 1]
            l2 = self.win_lo[3 * b + 2]
            h0 = self.win_hi[3 * b]
            h1 = self.win_hi[3 * b + 1]
            h2 = max(self.win_hi[3 * b + 2], l2 + 1)
            if q0 >= l0 and q0 < h0 and q1 >= l1 and q1 < h1 and q2 >= l2 and q2 < h2:
                at = self.cell_start[b] + (q0 - l0) + (h0 - l0) * ((q1 - l1)
                                                                  + (h1 - l1) * (q2 - l2))
        return at

    @tack.func
    def _corner(self, b, e, m):
        """Corner ``m`` (VTK's order) of cell ``e`` of box ``b``: its index in the box's
        points, as ``by_id._GridCells.point_id`` numbers them."""
        cx = self.box_hi[3 * b] - self.box_lo[3 * b]
        cy = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
        i = e % cx
        rest = e // cx
        k = rest // cy
        return (i + ((m ^ (m >> 1)) & 1), rest - k * cy + ((m >> 1) & 1), k + (m >> 2))

    @tack.func
    def locate(self, p):
        """``(b, e, pc, held)``: the box and cell holding ``p`` (``b`` -1 for none),
        ``p``'s coordinates there, and 1 if the cell holds it, 0 if it only comes
        within its tolerance."""
        pts = tack.local_array_like(self.lo, 24)
        best_b = tack.i64(-1)
        best_e = tack.i64(0)
        best_held = 0
        best_pc = p - p
        npoints = 8 if self.DIMENSION == 3 else 4
        for m in range(self.nlevels):
            level = self.nlevels - 1 - m
            if best_held == 0:
                a = 3 * level
                i0, i1 = _index_span((p[0] - self.lvl_origin[a]) * self.lvl_inv[a]
                                     - self.lvl_lo[a], self.lvl_reach[a], self.lvl_cells[a])
                j0, j1 = _index_span((p[1] - self.lvl_origin[a + 1]) * self.lvl_inv[a + 1]
                                     - self.lvl_lo[a + 1], self.lvl_reach[a + 1],
                                     self.lvl_cells[a + 1])
                k0 = tack.i64(0)
                k1 = tack.i64(0)
                if self.DIMENSION == 3:
                    k0, k1 = _index_span((p[2] - self.lvl_origin[a + 2]) * self.lvl_inv[a + 2]
                                         - self.lvl_lo[a + 2], self.lvl_reach[a + 2],
                                         self.lvl_cells[a + 2])
                lb = tack.i64(-1)
                le = tack.i64(0)
                lheld = 0
                lpc = p - p
                for k in range(k0, k1 + 1):
                    for j in range(j0, j1 + 1):
                        for i in range(i0, i1 + 1):
                            q0 = i + self.lvl_lo[a]
                            q1 = j + self.lvl_lo[a + 1]
                            q2 = k + self.lvl_lo[a + 2]
                            b = self._box_of(level, q0, q1, q2)
                            e = tack.i64(0)
                            if b >= 0:
                                cx = self.box_hi[3 * b] - self.box_lo[3 * b]
                                cy = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
                                e = (q0 - self.box_lo[3 * b]) + cx * (
                                    (q1 - self.box_lo[3 * b + 1])
                                    + cy * (q2 - self.box_lo[3 * b + 2]))
                            # Advection visits cells in lattice order (x fastest), so
                            # the first equal candidate wins on any deal of the boxes.
                            # Probe keeps its tie by input box, then local cell id.
                            preferred = self.LATTICE_TIES == 0 and (b < lb or (b == lb and e < le))
                            # A box whose values are not here (another rank's,
                            # ``cell_start`` -1, or a cell outside the part of it
                            # here, ``held_at``) is found as any other, its cells
                            # taken as unmasked: the search knows where it is, not
                            # what it holds.
                            masked = 0
                            if b >= 0:
                                at = self.held_at(b, q0, q1, q2)
                                if at >= 0:
                                    masked = tack.i32(self.marks[at]) & _MASKED
                            if (b >= 0 and (lheld == 0 or preferred)
                                    and masked == 0):
                                # The cell's corners as the box's image gives them,
                                # and its box, as CellLocator's.
                                ox = self.box_origin[3 * b]
                                oy = self.box_origin[3 * b + 1]
                                oz = self.box_origin[3 * b + 2]
                                sx = self.box_spacing[3 * b]
                                sy = self.box_spacing[3 * b + 1]
                                sz = self.box_spacing[3 * b + 2]
                                ci, cj, ck = self._corner(b, e, 0)
                                lo = [ox + ci * sx, oy + cj * sy, oz + ck * sz]
                                hi = lo
                                for n in range(npoints):
                                    ci, cj, ck = self._corner(b, e, n)
                                    y = [ox + ci * sx, oy + cj * sy, oz + ck * sz]
                                    pts[3 * n] = y[0]
                                    pts[3 * n + 1] = y[1]
                                    pts[3 * n + 2] = y[2]
                                    lo = min(lo, y)
                                    hi = max(hi, y)
                                s = self.tolerance * (hi - lo).norm()
                                if (p[0] >= lo[0] - s and p[0] <= hi[0] + s
                                        and p[1] >= lo[1] - s and p[1] <= hi[1] + s
                                        and p[2] >= lo[2] - s and p[2] <= hi[2] + s):
                                    rank, pc = self._ranked_in(p, 0, self.kind, s, pts)
                                    if rank <= self.ncells:   # held, or within the tolerance
                                        held = 1 if rank == 0 else 0
                                        if (lb < 0 or held > lheld or (held == lheld and preferred)):
                                            lb = b
                                            le = e
                                            lheld = held
                                            lpc = pc
                # A finer level's cell wins unless this one holds p and it does not.
                if lb >= 0 and (best_b < 0 or lheld > best_held):
                    best_b = lb
                    best_e = le
                    best_held = lheld
                    best_pc = lpc
        return best_b, best_e, best_pc, best_held

    @tack.func
    def point_value(self, values, b, e, pc):
        """Point data of box ``b`` (the boxes' values end to end) at ``pc`` in its cell
        ``e``, by the cell's shape functions, as ``by_id._PointValues``."""
        nx = self.box_hi[3 * b] - self.box_lo[3 * b] + 1
        ny = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1] + 1
        start = self.point_start[b]
        ci, cj, ck = self._corner(b, e, 0)
        v = values[start + ci + nx * (cj + ny * ck)]
        v = v * self.weight(self.kind, 0, pc)
        for n in range(1, 8 if self.DIMENSION == 3 else 4):
            ci, cj, ck = self._corner(b, e, n)
            v += values[start + ci + nx * (cj + ny * ck)] * self.weight(self.kind, n, pc)
        return v


@tack.kernel
def _locate(search, points, boxes, cells, pcs, valid):
    for q in range(points.shape[0]):
        b, e, pc, held = search.locate(points[q])
        boxes[q] = b
        cells[q] = e
        pcs[q] = pc
        valid[q] = 1 if b >= 0 else 0


@tack.kernel
def _point_values(search, values, boxes, cells, pcs, out):
    for q in range(boxes.shape[0]):
        b = boxes[q]
        if b >= 0:
            out[q] = search.point_value(values, b, cells[q], pcs[q])


@tack.kernel
def _cell_values(search, values, boxes, cells, out):
    for q in range(boxes.shape[0]):
        b = boxes[q]
        if b >= 0:
            out[q] = values[search.cell_start[b] + cells[q]]


def _image_rows(boxes):
    """Each box's image as a row ``(origin, spacing, dims)``, or ``None`` where they are
    not all axis-aligned images of one element type, origin and spatial unit."""
    from tack.arrays import UniformCoordinates

    first = boxes[0]
    dtype, origin, unit = first.dtype, first.origin, first.unit
    rows = []
    for box in boxes:
        coords = box.geometry.values
        if (type(coords) is not UniformCoordinates or coords.ORIENTED
                or not isinstance(box.geometry.space, H1) or box.geometry.space.order != 1
                or box.dtype != dtype or box.origin != origin or box.unit != unit):
            return None
        rows.append((coords.ox, coords.oy, coords.oz, coords.sx, coords.sy, coords.sz,
                     *coords.dims))
    return np.asarray(rows, np.float64).reshape(-1, 9)


def _tables(amr, boxes, rows=None, dtype=None, subset=None):
    """``_HierarchySearch``'s tables for ``boxes`` (in the hierarchy's order, every
    level's: every rank's, or those of the global ids ``subset``, ascending), or
    ``None`` where they are not all axis-aligned images of the hierarchy's dimension
    and one element type, origin and spatial unit. ``rows`` (``_image_rows`` of every
    rank's boxes, in the hierarchy's global order) makes them for every rank's boxes:
    ``boxes`` then give the element type alone, or ``dtype`` does (a rank with no
    boxes)."""
    from tack.dataset.amr import _box_bins
    from tack.dataset.locator import _TOLERANCE

    d = amr.dimension
    dtype = dtype if dtype is not None else boxes[0].dtype
    eps = float(np.finfo(dtype.numpy_dtype).eps)
    if rows is None:
        rows = _image_rows(boxes)
        if rows is None:
            return None
    box_origin, box_spacing, dims = rows[:, 0:3], rows[:, 3:6], rows[:, 6:9]
    every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
    level_of = np.repeat(np.arange(amr.num_levels), [len(b) for b in amr._boxes])
    if subset is not None:
        every, level_of = every[subset], level_of[subset]
    lo, hi = every[:, 0], every[:, 1]
    if not np.array_equal(dims[:, :d], (hi - lo)[:, :d] + 1):
        return None
    # A box's reach along each axis, as ``locator._structured`` makes it for the box.
    live = np.zeros(3, bool)
    live[:d] = True
    steps = np.abs(box_spacing) * live
    diagonal = np.linalg.norm(steps, axis=1)
    inverse = np.where(live, 1.0 / np.where(live, box_spacing, 1.0), 0.0)
    high = box_origin + (dims - 1) * box_spacing
    rounding = 64.0 * eps * (np.abs(inverse) * (np.linalg.norm(box_origin, axis=1)[:, None]
                                                 + np.linalg.norm(high - box_origin,
                                                                  axis=1)[:, None]) + dims)
    reach = float(shapes.HOLD_TOLERANCE) + np.abs(inverse) * (
        _TOLERANCE * diagonal * (1.0 + 1e-6))[:, None] + rounding

    tables = {name: [] for name in ("lvl_origin", "lvl_inv", "lvl_reach", "lvl_lo",
                                    "lvl_cells", "bin_size", "bin_dims", "bin_start",
                                    "offsets", "bin_ids", "lvl_start")}
    start = 0
    bins_so_far = 0
    for level in range(amr.num_levels):
        level_boxes = every[level_of == level]
        n = len(level_boxes)
        if not n:  # A rank's share may skip a level: the tables' levels are its own.
            continue
        mine = slice(start, start + n)
        # The cells the level's boxes span: a point beyond them by more than the
        # reach has no candidate there, and costs the level nothing.
        dlo = level_boxes[:, 0].min(axis=0)
        dhi = level_boxes[:, 1].max(axis=0)
        # The level's lattice: its first box's, where index 0 is. Its boxes'
        # lattices agree to the hierarchy's check (1e-9 of the spacing, 1e-6 of it
        # in the origin), which the reach takes in, with the rounding of index
        # coordinates as large as the level's.
        spacing = box_spacing[start]
        lattice = box_origin[start] - lo[start] * spacing
        extent = np.abs(np.concatenate([dlo, dhi])).max() + 1.0
        lattice_reach = reach[mine].max(axis=0) + 64.0 * eps * (
            np.abs(lattice / spacing) + extent) + 1e-9 * extent + 1e-5
        size, bin_dims, offsets, ids = _box_bins(level_boxes, dlo, dhi, d)
        tables["lvl_origin"].append(lattice)
        tables["lvl_inv"].append(1.0 / spacing)
        tables["lvl_reach"].append(lattice_reach)
        tables["lvl_lo"].append(dlo)
        tables["lvl_cells"].append(dhi - dlo)
        tables["bin_size"].append(size)
        tables["bin_dims"].append(bin_dims)
        tables["bin_start"].append([bins_so_far])
        tables["offsets"].append(offsets + sum(len(x) for x in tables["bin_ids"]))
        tables["bin_ids"].append(ids + start)
        tables["lvl_start"].append(start)
        bins_so_far += len(offsets)
        start += n
    out = {name: np.concatenate([np.ravel(np.asarray(v)) for v in values])
           for name, values in tables.items()}
    cells = np.prod(np.maximum(hi - lo, 1), axis=1)
    points = np.prod(np.where(live, hi - lo + 1, 1), axis=1)
    out.update(box_origin=box_origin, box_spacing=box_spacing, box_lo=lo, box_hi=hi,
               cell_start=np.concatenate([[0], np.cumsum(cells)[:-1]]),
               point_start=np.concatenate([[0], np.cumsum(points)[:-1]]))
    return out


def _search(amr, boxes):
    """The hierarchy's search by its levels' lattices, made on first use and kept on
    it, or ``None`` where it cannot serve (other boxes than images, boxes on more
    than one device). One for probe and advection: a ``_HierarchyMesh``
    (``_amr_advection``), the ``_HierarchySearch`` with its cells' numbering, which
    probe's kernels read as the search it is.

    Kept until ``AMRDataSet.release_search`` frees it, and never out of date, since
    a hierarchy's boxes and their geometry are fixed once it is made:
    ``AMRDataSet`` has no way to replace a box or move one, and an image box's
    origin and spacing are numbers, not arrays a caller could write. What changes
    a hierarchy (``with_field``, ``ghost_cells``)
    makes a new one, which makes its own search; fields and marks are read at
    each call, never kept here.

    Over ranks it is this rank's boxes' alone, a plain ``_HierarchySearch``
    (``_across_ranks``): its box ``b`` is the rank's ``b``-th, in the
    hierarchy's order."""
    if "_lattice_search" not in amr.__dict__:
        from tack.dataset.algorithms._amr_advection import _HierarchyMesh
        from tack.dataset.amr import _box_device

        devices = {_box_device(box) for box in boxes}
        subset = None if amr.world.size == 1 else _local_ids(amr)
        tables = _tables(amr, boxes, subset=subset) if len(devices) == 1 else None
        amr._lattice_search = None
        if tables is not None:
            device = devices.pop()
            with device:
                amr._lattice_search = _HierarchySearch(
                    tables, amr.dimension, boxes[0].dtype, device) if subset is not None \
                    else _HierarchyMesh(tables, amr.dimension, boxes[0].dtype, device,
                                        int(sum(b.num_cells for b in boxes)))
    return amr._lattice_search


def _local_ids(amr):
    """This rank's boxes' global ids (every level's boxes, level by level, each
    level's rank by rank), in the hierarchy's order."""
    starts = np.concatenate([[0], np.cumsum([len(b) for b in amr._boxes])])
    return np.concatenate([starts[level] + amr._first[level]
                           + np.arange(len(list(pieces)), dtype=np.int64)
                           for level, pieces in enumerate(amr.levels)]).astype(np.int64)


def _kind(box, name):
    """How ``probe`` evaluates field ``name`` of ``box``: ``"points"`` (point data,
    ``H1`` of order 1), ``"cells"`` (cell data), ``""`` for a field it leaves out
    (not interpolated, or not on points or cells), ``None`` for one only the
    box-by-box path evaluates."""
    from tack.dataset.algorithms._common import _field

    space = _field(box, name).space
    if isinstance(space, Values) and space.on in ("points", "cells"):
        return space.on
    if not getattr(space, "interpolated", False) or space.on not in ("points", "cells"):
        return ""
    if isinstance(space, Constant):
        return "cells"
    if isinstance(space, H1) and space.order == 1:
        return "points"
    return None


def _fields(boxes, fields):
    """``[(name, kind, values end to end, unit)]`` of the fields to probe, ``kind``
    ``"points"`` or ``"cells"``, the values the boxes' in the hierarchy's order;
    ``None`` where one is not served alike in every box (another space, implicit
    values, another element type or unit, other fields selected), which the
    box-by-box path takes, or refuses."""
    from tack.dataset.carry import selected
    from tack.lang.array import Array

    names = selected(boxes[0], fields)
    if any(selected(box, fields) != names for box in boxes[1:]):
        return None
    out = []
    for name in names:
        kind = _kind(boxes[0], name)
        if kind == "":
            continue
        if kind is None:
            return None
        parts = [box.fields[name] for box in boxes]
        first = parts[0]
        if any(type(f.values) is not Array or f.values.ndim != 1
               or f.values.dtype != first.values.dtype or f.unit != first.unit
               for f in parts) or any(_kind(box, name) != kind for box in boxes):
            return None
        out.append((name, kind, arrays._joined([f.values for f in parts]), first.unit))
    return out


def _evaluated(search, located, points, probed, dtype):
    """``({name: values}, valid)``: the fields ``probed`` (``_fields``) at ``points`` (3-vectors
    of ``dtype`` relative to the boxes' origin), each point's cell found by ``located``
    (``search`` with the boxes' marks), 0 where none holds it."""
    from tack.dataset.algorithms.probe import _to_integers

    m = points.shape[0]
    found = tack.empty((m,), tack.i64)
    cells = tack.empty((m,), tack.i64)
    pcs = tack.empty((m,), tack.vec(3, dtype))
    valid = tack.empty((m,), tack.i32)
    if m:
        _locate(located, points, found, cells, pcs, valid)
    out = {}
    for name, kind, values, _ in probed:
        width = arrays.width_of(values)
        given = arrays.dtype_of(values)
        # An interpolated integer field is evaluated in the geometry's float
        # type and rounded, as each box's probe does; cell values are copied.
        rounds = kind == "points" and np.issubdtype(given.numpy_dtype, np.integer)
        evaluated = dtype if rounds else given
        result = (tack.empty((m,), tack.vec(width, evaluated)) if width
                  else tack.empty((m,), evaluated))
        if m:
            result.fill(0)
            if kind == "points":
                _point_values(search, values, found, cells, pcs, result)
            else:
                _cell_values(search, values, found, cells, result)
        if rounds:
            result = _to_integers(result, width, given, dtype)
        out[name] = result
    return out, valid


def probe_hierarchy(amr, where, fields):
    """``probe(amr, where, fields)`` by the levels' lattices (the module's
    docstring), or ``None`` where it does not serve the hierarchy, its fields or
    ``where``. Over ranks, collective, and ``None`` on every rank alike."""
    from tack.dataset.partitioned import PartitionedDataSet

    targets = list(where) if isinstance(where, PartitionedDataSet) else [where]
    refused = any(isinstance(t, DataSet) and not isinstance(t.geometry.space, H1)
                  for t in targets)                 # the box-by-box path refuses it
    ready = prepared(amr, fields, refused)
    return None if ready is None else ready(where)


def prepared(amr, fields, refused=False):
    """``probe(amr, where, fields)`` as a function of ``where`` alone, its search, the
    boxes' marks and fields found once for many calls (``voxelize``'s batches): or
    ``None`` where the levels' lattices do not serve the hierarchy or its fields,
    or ``refused`` (this rank's points are not served). Over ranks, collective, as
    each call of what it gives is, and ``None`` on every rank alike. The points of
    each call must be an array or datasets with an ``H1`` geometry."""
    if amr.layers or amr.dimension not in (2, 3):
        return None
    if amr.world.size > 1:
        return _across_ranks(amr, fields, refused)
    if refused:
        return None
    boxes = [box for _, box in amr]
    if any(box.ghosts is None or box.ghosts.cells is None for box in boxes):
        return None
    search = _search(amr, boxes)
    if search is None:
        return None
    probed = _fields(boxes, fields)
    if probed is None:
        return None
    first = boxes[0]
    with first.device:
        located = search.with_marks(arrays._joined([box.ghosts.cells for box in boxes]))
    return lambda where: _in_one_process(amr, where, first, search, located, probed)


def _in_one_process(amr, where, first, search, located, probed):
    """``probe(amr, where, ...)`` in one process (``prepared``)."""
    from tack.dataset.algorithms._extract import _vertices
    from tack.dataset.ghosts import keep_marks
    from tack.dataset.partitioned import PartitionedDataSet

    many = isinstance(where, PartitionedDataSet)
    targets = list(where) if many else [where]
    dtype, origin, spatial = first.dtype, first.origin, first.unit
    out = []
    with first.device:
        for target in targets:
            # Relative to the boxes' origin, in their precision, as each box's
            # search takes them (an array's through vertices of that precision).
            x = relative_positions(target, origin, spatial).astype(dtype.numpy_dtype)
            m = len(x)
            points = tack.empty((m,), tack.vec(3, dtype))
            if m:
                tack.copyto(points, x)
            if not isinstance(target, DataSet):
                target = _vertices(points, first)
            values, valid = _evaluated(search, located, points, probed, dtype)
            kept = dict(target.fields)
            for name, _, _, unit in probed:
                kept[name] = Field(H1(target), values[name].to_device(target.device), unit)
            kept["valid"] = Field(Values(target, "points"), valid.to_device(target.device))
            out.append(keep_marks(target, DataSet(target.topology, target.geometry,
                                                  fields=kept, sets=dict(target.sets))))
    return PartitionedDataSet(out, world=amr.world) if many else out[0]


@tack.kernel
def _ranked(search, points, level_of, depth, out):
    # Each point's rank among this rank's boxes, as probe's pieces rank it
    # (``_probe_pieces``' ``holds``): 0 where no cell of theirs holds it or comes
    # within its tolerance, else 1 + held, times the levels, plus the box's level.
    for q in range(points.shape[0]):
        b, e, pc, held = search.locate(points[q])
        r = tack.i32(0)
        if b >= 0:
            r = (1 + held) * depth + level_of[b]
        out[q] = r


def _on(device, x, dtype):
    """Host points ``x`` (``(m, 3)``) as 3-vectors of ``dtype`` on ``device``."""
    points = tack.empty((len(x),), tack.vec(3, dtype), device=device)
    if len(x):
        tack.copyto(points, np.ascontiguousarray(x, dtype.numpy_dtype).reshape(-1, 3))
    return points


def _held_bounds(boxes, rows):
    """The box holding what a probe of any of ``boxes`` (their ``_image_rows``) can
    find: the union of their cells' boxes, each grown as ``probe._held_box`` grows a
    piece's, relative to their origin."""
    from tack.dataset.locator import _TOLERANCE

    start, step, dims = rows[:, 0:3], rows[:, 3:6], rows[:, 6:9]
    end = start + (dims - 1) * step
    lower, upper = np.minimum(start, end), np.maximum(start, end)
    grow = (_TOLERANCE * np.linalg.norm(upper - lower, axis=1))[:, None]
    return (lower - grow).min(axis=0), (upper + grow).max(axis=0)


def _across_ranks(amr, fields, refused):
    """``prepared`` over ranks, by each rank's levels' lattices, or ``None`` (on every
    rank alike) where any rank's boxes, fields or points (``refused``) are not
    served or differ from another's. Collective.

    It is the box-by-box probe (``probe._probe_pieces``) with each rank's boxes one
    block: ``Routing`` asks the ranks whose boxes' bounds hold a point, each ranks it
    by its own boxes' search, with its own marks, as each box ranks it there
    (``_ranked``: held, then the finer level, then the lower box and cell), and the
    highest rank takes it, the lower on a tie. Each rank's boxes come before the next
    rank's in the pieces' order, so this is the box the pieces' probe chooses, and
    the point is evaluated there as it is in one process: the same values, bit for
    bit. Each rank searches once for the points it was asked about and once for
    those it took, rather than a probe of every box."""
    from tack import communication as tc
    from tack.dataset.algorithms._common import _stand_in
    from tack.dataset.amr import _box_device

    world = amr.world
    placed = list(amr)
    boxes = [box for _, box in placed]
    search = probed = rows = None
    mine = None
    if boxes:
        if all(box.ghosts is not None and box.ghosts.cells is not None for box in boxes):
            search = _search(amr, boxes)
        if search is not None:
            probed = _fields(boxes, fields)
        if probed is not None:
            rows = _image_rows(boxes)
        first = boxes[0]
        mine = (False,) if rows is None else (True, str(first.dtype), first.origin,
                                              first.unit, [
            (name, kind, tack.vec(arrays.width_of(values), arrays.dtype_of(values))
             if arrays.width_of(values) else arrays.dtype_of(values), unit)
            for name, kind, values, unit in probed])
    # Every rank takes the same path: the box-by-box one where any is not served.
    every = world._allgather((refused, mine))
    held = [m for _, m in every if m is not None]
    if (any(r for r, _ in every) or not held or not all(m[0] for m in held)
            or any(m[1:] != held[0][1:] for m in held)):
        return None
    origin, schema = held[0][2], held[0][4]
    # A rank with no boxes takes part through a piece of nothing (``_stand_in``):
    # its points go to the ranks whose boxes hold them.
    nothing = _stand_in(amr._as_pieces(), origin)
    like = boxes[0] if boxes else nothing
    device = _box_device(boxes[0]) if boxes else nothing.device
    device = device if isinstance(device, tack.Device) else tack.device(device)
    ranks = _Ranks(amr, origin, schema, like, device, tc.Blocks([device], world),
                   _held_bounds(boxes, rows) if boxes else None)
    if boxes:
        with device:
            ranks.search, ranks.probed = search, probed
            ranks.located = search.with_marks(
                arrays._joined([box.ghosts.cells for box in boxes]))
            ranks.level_of = tack.array(np.asarray([level for level, _ in placed], np.int32),
                                        tack.i32)
    return ranks


class _Ranks:
    """``prepared``'s probe over ranks (``_across_ranks``): called with this rank's
    points, collective."""

    def __init__(self, amr, origin, schema, like, device, blocks, bounds):
        self.amr, self.origin, self.like, self.device = amr, origin, like, device
        self.blocks, self.bounds = blocks, bounds
        self.search = self.probed = self.located = self.level_of = None
        #: What every rank gives back, its element type and unit by name; ``valid`` last.
        self.types = {name: element for name, _, element, _ in schema}
        self.types["valid"] = tack.i32
        self.units = {name: unit for name, _, _, unit in schema}
        self.units["valid"] = None

    def holds(self, g, x):
        """``Routing``'s ``holds``: each point's rank among this rank's boxes (``_ranked``)."""
        with self.device:
            ranks = tack.empty((len(x),), tack.i32)
            if len(x):
                _ranked(self.located, _on(self.device, x, self.like.dtype), self.level_of,
                        self.amr.num_levels, ranks)
        return ranks.numpy()

    def __call__(self, where):
        from tack import communication as tc
        from tack.communication._kernels import gather
        from tack.dataset.algorithms._extract import _vertices
        from tack.dataset.ghosts import keep_marks
        from tack.dataset.partitioned import PartitionedDataSet

        like, device, origin = self.like, self.device, self.origin
        dtype, spatial = like.dtype, like.unit
        me = self.blocks.local.start
        many = isinstance(where, PartitionedDataSet)
        targets = list(where) if many else [where]
        # This rank's targets, their points end to end, relative to the boxes' origin,
        # as the pieces' probe takes them (an array's through vertices of the boxes'
        # precision).
        for i, target in enumerate(targets):
            if not isinstance(target, DataSet):
                targets[i] = _vertices(relative_positions(target, origin, spatial), like)
        points = [relative_positions(t, origin, spatial) for t in targets]
        counts = [len(p) for p in points]
        positions = {me: np.concatenate(points) if points else np.zeros((0, 3))}
        del points
        routing = tc.Routing(self.blocks, positions, {me: self.bounds}, self.holds)
        del positions
        x, _ = routing.send()[me]
        answers = {}
        if len(x):
            with device:
                values, valid = _evaluated(self.search, self.located, _on(device, x, dtype),
                                           self.probed, dtype)
            answers[me] = {**values, "valid": valid}
            del values, valid
        del x
        replied = routing.reply(answers, self.types)[me]
        del answers, routing

        out = []
        start = 0
        whole = len(targets) == 1
        for target, n in zip(targets, counts):
            kept = dict(target.fields)
            rows = None if whole else tack.arange(start, start + n, dtype=tack.i64,
                                                  device=device)
            for name in self.types:
                values = replied[name] if whole else gather(replied[name], rows)
                space = Values(target, "points") if name == "valid" else H1(target)
                kept[name] = Field(space, values.to_device(target.device), self.units[name])
            start += n
            out.append(keep_marks(target, DataSet(target.topology, target.geometry,
                                                  fields=kept, sets=dict(target.sets))))
        return PartitionedDataSet(out, world=self.amr.world) if many else out[0]
