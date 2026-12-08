# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Advection through an AMR hierarchy of image boxes in one process: ``streamlines``
and ``advect`` of an ``AMRDataSet`` run the advection kernel (``_advect``) on a mesh of
every level's cells at once, so a particle crosses from box to box and level to level
inside one launch, with no handoff between boxes. (Box by box, as pieces, a particle
stops at every box face and goes on in the next round: AMR-Wind's 1000 streamlines of
200 steps over its 15,598 boxes took 63.6 s that way and 0.36 s this way, on 8 CPU
threads.)

The mesh (``_HierarchyMesh``) answers what ``_advect`` and the fields read by cell id
ask of a mesh (``by_id._MeshSearch``'s): ``find_from(p, hint)``, the cell holding
``p`` -- the finest leaf, by the levels' lattices, as ``probe`` finds it
(``_amr_probe._HierarchySearch.locate``), its id the hierarchy's (its boxes' cells end
to end, the layout of the joined fields) -- trying the particle's last cell first,
where it holds ``p`` well inside (``shapes.WELL_INSIDE``): a leaf no finer box covers,
so no other leaf can hold ``p`` then; ``ncells``; and ``cells.point_id`` for point
data. The velocity is the joined field's, read as for one dataset (``_CellValues``,
``_PointValues``): at each point the finest leaf's, as VTK's
``vtkAMRInterpolatedVelocityField`` takes the finest box's."""

import numpy as np

import tack
from tack import arrays
from tack.dataset import shapes
from tack.dataset.algorithms._amr_probe import _HierarchySearch, _tables
from tack.dataset.by_id import _as_vectors, _CellValues, _NoPolyhedra, _PointValues

__all__ = ["hierarchy_mesh"]

#: log2 of the cells in a bucket of the cell-to-box table: 512, fewer than a box of
#: 8^3 cells has, so a bucket of such boxes spans at most two.
_BUCKET = tack.constant(9)


@tack.func
def _box_of_cell(cell_box, cell_start, e):
    """The box holding the hierarchy's cell ``e``: its bucket's first box, then as many
    steps as boxes start in the bucket after it."""
    b = cell_box[e >> _BUCKET]
    while cell_start[b + 1] <= e:
        b += 1
    return b


@tack.device_class
class _HierarchyCells(_NoPolyhedra):
    """The hierarchy's cells by id, for point data (``by_id._PointValues``): each cell's
    corners as its box's points, in VTK's order."""

    def __init__(self, box_lo, box_hi, cell_start, point_start, cell_box, dimension):
        self.box_lo = box_lo
        self.box_hi = box_hi
        self.cell_start = cell_start
        self.point_start = point_start
        self.cell_box = cell_box
        self.dimension = dimension

    @tack.func
    def num_points(self, e):
        return 8 if self.dimension == 3 else 4

    @tack.func
    def point_id(self, e, j):
        b = _box_of_cell(self.cell_box, self.cell_start, e)
        nx = self.box_hi[3 * b] - self.box_lo[3 * b]
        ny = self.box_hi[3 * b + 1] - self.box_lo[3 * b + 1]
        local = e - self.cell_start[b]
        i = local % nx
        rest = local // nx
        k = rest // ny
        return self.point_start[b] + (i + ((j ^ (j >> 1)) & 1)) + (
            (rest - k * ny + ((j >> 1) & 1)) + (k + (j >> 2)) * (ny + 1)) * (nx + 1)


@tack.device_class
class _HierarchyMesh(_HierarchySearch):
    """The hierarchy as one mesh for advection (the module's docstring)."""

    def __init__(self, tables, dimension, dtype, device, ncells):
        super().__init__(tables, dimension, dtype, device)
        starts = np.asarray(tables["cell_start"], np.int64)
        total = np.concatenate([starts, [ncells]])
        buckets = (ncells >> int(_BUCKET)) + 1
        first = np.searchsorted(total, np.arange(buckets, dtype=np.int64) << int(_BUCKET),
                                side="right") - 1
        with device:
            # Each box's first cell and, past the last, the total: where a cell's box ends.
            self.cell_start = tack.array(total, tack.i64)
            self.cell_box = tack.array(first.astype(np.int64), tack.i64)
        self.ncells = int(ncells)
        self.cells = _HierarchyCells(self.box_lo, self.box_hi, self.cell_start,
                                     self.point_start, self.cell_box, int(dimension))

    @tack.func
    def find(self, p):
        """``(e, kind, pc, tet)``: the finest leaf holding ``p`` (``ncells`` for none)."""
        b, local, pc, held = self.locate(p)
        e = self.ncells + 0 * b
        kind = 0
        if b >= 0:
            e = self.cell_start[b] + local
            kind = self.kind
        return e, kind, pc, -1

    @tack.func
    def find_from(self, p, hint):
        """``find``, trying cell ``hint`` first: taken where it holds ``p`` well inside
        (``shapes.WELL_INSIDE``), as ``_MeshSearch.find_from`` takes it -- a leaf, which
        no finer box covers, so no other leaf holds ``p`` -- its coordinates computed as
        ``locate`` computes them."""
        e = self.ncells + 0 * hint
        kind = 0
        pc = p - p
        if hint >= 0 and hint < self.ncells:
            pts = tack.local_array_like(self.lo, 24)
            b = _box_of_cell(self.cell_box, self.cell_start, hint)
            local = hint - self.cell_start[b]
            ox = self.box_origin[3 * b]
            oy = self.box_origin[3 * b + 1]
            oz = self.box_origin[3 * b + 2]
            sx = self.box_spacing[3 * b]
            sy = self.box_spacing[3 * b + 1]
            sz = self.box_spacing[3 * b + 2]
            for n in range(8 if self.DIMENSION == 3 else 4):
                ci, cj, ck = self._corner(b, local, n)
                pts[3 * n] = ox + ci * sx
                pts[3 * n + 1] = oy + cj * sy
                pts[3 * n + 2] = oz + ck * sz
            converged = 0
            inside = 0
            if self.DIMENSION == 3:
                pc, converged = self.hexa.world_to_parametric(pts, p)
                inside = self.hexa.is_inside(pc, -shapes.WELL_INSIDE)
            else:
                pc, converged = self.quad.world_to_parametric(pts, p)
                inside = self.quad.is_inside(pc, -shapes.WELL_INSIDE)
            if converged == 1 and inside == 1:
                e = hint
                kind = self.kind
        if e == self.ncells:
            e, kind, pc, tet = self.find(p)
        return e, kind, pc, -1


def hierarchy_mesh(amr, field, locator=None):
    """``(box, mesh, velocity)`` for advecting through ``amr`` by ``field`` (a name):
    one of its boxes, for the frame, element type and units; the hierarchy's mesh
    (``_HierarchyMesh``); the velocity by the hierarchy's cell ids, 3-vectors on
    points or cells. Image boxes, one device, one process. ``locator`` must be None:
    the hierarchy's search is its levels' lattices."""
    from tack.dataset.spaces import H1, Constant, Values

    if locator is not None:
        raise ValueError("an AMR hierarchy is searched by its levels' lattices: give it "
                         "no locator")
    if not isinstance(field, str):
        raise TypeError(f"advection through an AMR hierarchy takes the velocity by name, "
                        f"not a {type(field).__name__}")

    if amr.world.size > 1 or amr.layers:
        raise NotImplementedError(
            "advection through an AMR hierarchy is for one process and boxes without "
            "ghost layers: across ranks, or after ghost_cells, advect its boxes as pieces "
            "(amr._as_pieces())")
    boxes = [box for _, box in amr]
    first = boxes[0]
    # The mesh depends on the boxes alone, which a hierarchy never changes: made once
    # and kept on it, as probe keeps its search (57 ms a call on AMR-Wind's 15,598
    # boxes, of a call of about 100).
    if "_advection_mesh" not in amr.__dict__:
        tables = _tables(amr, boxes)
        amr._advection_mesh = None
        if tables is not None:
            with first.device:
                amr._advection_mesh = _HierarchyMesh(
                    tables, amr.dimension, first.dtype, first.device,
                    int(sum(b.num_cells for b in boxes)))
    if amr._advection_mesh is None:
        raise NotImplementedError(
            "advection through an AMR hierarchy takes image boxes on one device: advect "
            "other boxes as pieces (amr._as_pieces())")
    space = first.fields[field].space
    on_points = (isinstance(space, H1) and space.order == 1) or (
        isinstance(space, Values) and space.on == "points")
    on_cells = isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells")
    if not (on_points or on_cells):
        raise NotImplementedError(
            f"advection through an AMR hierarchy takes a velocity on points (linear) or "
            f"cells; {field!r} is in {type(space).__name__}")
    with first.device:
        mesh = amr._advection_mesh.with_marks(arrays._joined([b.ghosts.cells for b in boxes]))
        values = arrays._joined([arrays.materialize(b.fields[field].values) for b in boxes])
        if arrays.width_of(values) != 3:
            raise TypeError("advection needs a field of 3-vectors")
        values = _as_vectors(values, first.dtype)
        velocity = _PointValues(values) if on_points else _CellValues(values)
    return first, mesh, velocity
