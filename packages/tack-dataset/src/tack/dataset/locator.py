# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Finding the cell a point lies in, and probing fields there.

``CellLocator(data)`` of an image or a rectilinear grid (``structured``) builds
nothing: a point's candidate cells come from its index coordinates, or a
binary search of each axis (``by_id._GridSearch``), and are tested and ranked
as the bins' are, so the answers are the same bit for bit. Of any other
dataset, or given ``levels``, ``CellLocator(data)`` bins the cells' bounding boxes on a two-level grid over
the dataset's bounds, as Viskores' CellLocatorTwoLevel does: a coarse uniform
grid of about 32 cells a bin, each bin a uniform grid of leaves sized by its
count (about 8 cells a leaf), so a body's cells in a large far field are not
all in a few bins. ``CellLocator(data, levels=1)`` bins them on one uniform
grid (Viskores' CellLocatorUniformBins), which searches fewer candidates on a
small, even mesh. ``find(points)`` returns each
point's cell -- of the cells that hold it the smallest id, or, if none does
but some come within the tolerance, the smallest of those; -1 for none --
and its parametric coordinates there, found by the shapes' own Newton
inversion (``world_to_parametric``, VTK's EvaluatePosition) and domain test.

The search runs from the points where ``by_id`` serves the dataset (an
order-1 geometry over the shapes it knows, structured grids, polyhedra): one
launch, each point searching the cells its leaf may hold (``cell_bins``),
reached by id. Elsewhere it runs from the cells: the points are bucketed into
a uniform grid of about ``density`` bins a cell, and every cell, through its
own view, tests the points in the bins its box overlaps (a view addresses its cells its own way, a structured
grid's by (i, j, k)), the winner decided by an atomic minimum and a second pass
writing its coordinates. A fresh locator's first query of few points in many
cells also runs from the cells, sparing the cell bins (6-13 entries a cell on
real meshes) until it is used again. Both rank candidates alike: a cell that holds the
point ranks ahead of one that only comes within the tolerance, then the smaller
id wins. Without the first part a point just inside a cell went to a
lower-numbered neighbour within the tolerance, and was extrapolated there.

``probe`` reads point and cell data by cell id where the search ran from the
points (one launch per field); other fields, and every field where it ran
from the cells, are evaluated cell by cell through the fields' bases, the
points bucketed by the cell found.

What it keeps (#720, D7 of the filters' memory plan): the cell bins, built by
counting -- each leaf's cells counted, the counts scanned, the cells written,
each leaf's in increasing id -- with nothing stored per entry but the cell and
nothing per cell, in ``i32`` where the ids fit (1.1 GB on the M6 wing's 46.9M
cells, 5.7 entries a cell). A cell's box is its points' least and greatest,
read where a kernel needs it (``_PointBoxes``, ``_MeshSearch._box``), not
stored: 24 bytes a cell in f32, as large as the bins, for no measurable
search time. Only a curved geometry's boxes, which hold its cells' control
points, are kept (``lo``, ``hi``). A topology's locator is counted by
``tack.memory_info`` (``nbytes``) and freed by its ``release_locator()``.
"""

import copy
from typing import NamedTuple

import numpy as np

import tack
from tack import arrays
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids
from tack.dataset.buckets import bucket_groups
from tack.dataset.by_id import _bin, _leaf, _span
from tack.dataset.dataset import for_each
from tack.dataset.shapes import HOLD_TOLERANCE
from tack.runtime.dispatch import on_inputs_device

__all__ = ["CellLocator", "Locations", "cached_locator"]


class Locations(NamedTuple):
    """Holds where ``CellLocator.find`` put each point.

    On cells with a reference element ``pcs`` are parametric coordinates; in
    a polyhedron they are the weights of the sub-tetrahedron's face point and
    edge points (``views._PolyhedralLocation``), which a field's view
    evaluates with ``tet_value(c, t, pc)``.

    Parameters
    ----------
    cells : tack.Array
        The cell holding each point (-1 for none), in the dataset's
        ``id_dtype``.
    pcs : tack.Array
        Each point's coordinates in its cell (3-vectors).
    tets : tack.Array or None
        In polyhedra, each point's sub-tetrahedron in its cell (``i32``, -1
        for none, and for a shape beside polyhedra); ``None`` on cells with a
        reference element.
    """

    cells: object
    pcs: object
    tets: object = None

# A point just outside a cell counts as in it within this share of the cell's
# diagonal, as vtkProbeFilter's computed tolerance has it (0.1%).
_TOLERANCE = 1e-3

#: ``moved_cell_points``' start for a polyhedron with no kernel: no point inside it
#: sees all of its faces, so its sub-tetrahedra overlap. It holds a point by its
#: winding number (``views._PolyhedralLocation.locate_by_winding``), the location's
#: sub-tetrahedron ``views.NO_KERNEL_TET``.
_SKIPPED = tack.constant(-2)

#: ``moved_cell_points``' start for a polyhedron with no kernel and no volume (flat,
#: or its faces doubled back on each other): its faces wind round nothing, so it
#: holds no points, near ones included -- mean value coordinates are undefined
#: there, their weights cancelling -- and both searches leave it out.
_NO_VOLUME = tack.constant(-3)

# A cell's volume is none when it is within this share of the sum of its fan
# triangles' |f| |a| |b|, the size of what the volume's terms round against (f32
# rounds a flat cell's to a few 1e-7 of it).
_FLAT = tack.constant(1e-5)


@tack.kernel
def _cell_boxes(cells, lo, hi):
    # A curved cell's box holds its Bernstein control points, so all of it.
    for c in cells:
        e = cells.entity_id(c)
        a, b = cells.control_box(c)
        lo[e] = a
        hi[e] = b


@tack.kernel
def _point_bins(points, origin: tack.vec3, inverse: tack.vec3, dims: tack.vec3(tack.i32), slack,
                keys):
    # Each point under its bin (past the last bin: outside the grid).
    for q in range(keys.shape[0]):
        x = points[q]
        i = _bin(x[0], origin.x, inverse.x, dims.x, slack)
        j = _bin(x[1], origin.y, inverse.y, dims.y, slack)
        k = _bin(x[2], origin.z, inverse.z, dims.z, slack)
        b = tack.i64(dims.x * dims.y * dims.z)
        if i >= 0 and j >= 0 and k >= 0:
            b = i + dims.x * (j + dims.y * k)
        keys[q] = b


# Cells that hold no points where a query gives marks: hidden or refined
# (``Ghosts.MASKED_CELLS``).
_MASKED = tack.constant(40, tack.i32)


@tack.kernel
def _test_points(cells, points, lo, hi, kept, bin_offsets, bin_points, origin: tack.vec3,
                 inverse: tack.vec3, dims: tack.vec3(tack.i32), tolerance, ncells, write, found,
                 pcs, marks, hidden):
    for c in cells:
        e = cells.entity_id(c)
        pts = tack.local_array_like(lo, 3 * cells.NUM_POINTS)
        for j in range(cells.NUM_POINTS):
            p = cells.corner_position(c, j)
            pts[3 * j] = p[0]
            pts[3 * j + 1] = p[1]
            pts[3 * j + 2] = p[2]
        # The box: its corners' (_cell_boxes', bit for bit), or the locator's
        # where it keeps them (kept 1: a curved cell's holds its control points).
        a = [pts[0], pts[1], pts[2]]
        b = a
        if kept == 1:
            a = lo[e]
            b = hi[e]
        else:
            for j in range(1, cells.NUM_POINTS):
                q = [pts[3 * j], pts[3 * j + 1], pts[3 * j + 2]]
                a = min(a, q)
                b = max(b, q)
        # The bins of the box widened by the cell's tolerance.
        slack = tolerance * (b - a).norm()
        first = max(tack.i64(floor((a - slack - origin) * inverse)), 0)
        last = min(tack.i64(floor((b + slack - origin) * inverse)), dims - 1)
        i0, j0, k0 = first.x, first.y, first.z
        i1, j1, k1 = last.x, last.y, last.z
        if hidden == 1 and (tack.i32(marks[e]) & _MASKED) != 0:
            k1 = k0 - 1                          # left out: it holds no points
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    bin_ = i + dims.x * (j + dims.y * k)
                    for n in range(bin_offsets[bin_], bin_offsets[bin_ + 1]):
                        q = bin_points[n]
                        x = points[q]
                        if (x[0] >= a[0] - slack and x[0] <= b[0] + slack
                                and x[1] >= a[1] - slack and x[1] <= b[1] + slack
                                and x[2] >= a[2] - slack and x[2] <= b[2] + slack):
                            pc, ok = cells.world_to_parametric(pts, x)
                            if cells.CURVED == 1:
                                pc, ok = cells.curved_to_parametric(c, x)
                            # VTK's probe: inside, or within 0.1% of the cell's
                            # diagonal of its nearest point (surface cells too).
                            near = 0
                            holds = 0
                            if ok == 1:
                                holds = cells.is_inside(pc, HOLD_TOLERANCE)
                                if cells.DIMENSION == 3 and holds == 1:
                                    near = 1
                                else:
                                    d = cells.nearest_point(pts, x, pc) - x
                                    if cells.CURVED == 1:
                                        d = cells.position(c, cells._clamp(pc)) - x
                                    near = 1 if d.dot(d) <= slack * slack else 0
                            if near == 1:
                                # Holding the point (within HOLD_TOLERANCE) ranks
                                # ahead of coming within the tolerance; then the
                                # smaller id.
                                rank = e if holds == 1 else e + ncells
                                if write == 0:
                                    tack.atomic_min(found, q, rank)
                                elif found[q] == rank:
                                    pcs[q] = pc


def _for_cells(kernel, data, fanned, *args):
    """``kernel(view, *args)`` over ``data``'s cell groups with no reference element
    (``fanned``: polyhedra, polygons, polylines) or with one: a mixed mesh's
    polyhedra and shapes take different kernels. Over a topology of one kind it is
    ``for_each`` on its cells."""
    for group in data.launch_groups("cells"):
        if group.count and (not group.shape.REFERENCE) == fanned:
            kernel(data.domain_view("cells", group), *args)


@tack.func
def _polyhedral_box(cells, c):
    """Cell ``c``'s box (no reference element): its points' least and greatest."""
    a = cells.point_position(cells.point_id(c, 0))
    b = a
    for j in range(1, cells.num_points(c)):
        p = cells.point_position(cells.point_id(c, j))
        a = [min(a[0], p[0]), min(a[1], p[1]), min(a[2], p[2])]
        b = [max(b[0], p[0]), max(b[1], p[1]), max(b[2], p[2])]
    return a, b


@tack.kernel
def _polyhedral_boxes(cells, lo, hi):
    for c in cells:
        e = cells.entity_id(c)
        a, b = _polyhedral_box(cells, c)
        lo[e] = a
        hi[e] = b


@tack.func
def _cell_point(cells, c, starts, weights, moved):
    """Cell ``c``'s point: the mean of its points (``cell_point``), or, where the
    locator moved it into the cell's kernel (``moved`` 1 and ``starts`` at the cell
    not -1), the sum of its points by their weights from ``starts``, formed as the
    first point plus the others' differences from it by their weights."""
    # From the first point by the others' differences: the weights sum to 1, and
    # in f32 a sum of whole positions loses a thin kernel at a wall (5 of an
    # AhmedML volume's 119 cells with one).
    s = starts[cells.entity_id(c)] if moved == 1 else -1
    p = cells.cell_point(c)
    if s >= 0:
        first = cells.point_position(cells.point_id(c, 0))
        p = first
        for j in range(1, cells.num_points(c)):
            p += (cells.point_position(cells.point_id(c, j)) - first) * weights[s + j]
    return p


@tack.kernel
def _not_star_shaped(cells, starts, weights, moved, bad):
    # 1 where a sub-tetrahedron is inverted, or the cell's volume is not positive:
    # a cell not star-shaped from its cell point, whose sub-tetrahedra overlap. 2
    # where, besides, it has no volume (_NO_VOLUME), which no point can fix.
    for c in cells:
        p = _cell_point(cells, c, starts, weights, moved)
        total = 0.0
        least = 0.0
        for k in range(cells.num_faces(c)):
            n = cells.side_num_points(c, k)
            f = cells.face_point(c, k) - p
            for j in range(n):
                nxt = j + 1 if j + 1 < n else 0
                v = f.dot((cells.side_position(c, k, j) - p).cross(
                    cells.side_position(c, k, nxt) - p))
                total += v
                least = min(least, v)
        flag = 1 if total <= 0.0 or least < -1e-5 * total else 0
        if flag == 1:
            size = 0.0
            for k in range(cells.num_faces(c)):
                n = cells.side_num_points(c, k)
                f = cells.face_point(c, k) - p
                for j in range(n):
                    nxt = j + 1 if j + 1 < n else 0
                    a = cells.side_position(c, k, j) - p
                    b = cells.side_position(c, k, nxt) - p
                    size += sqrt(f.dot(f) * a.dot(a) * b.dot(b))
            if abs(total) <= _FLAT * size:
                flag = 2
        bad[cells.entity_id(c)] = flag


@tack.kernel
def _not_star_shaped_polygons(cells, bad):
    # 1 where a triangle of the fan from the cell point turns the other way from
    # the polygon (its Newell normal), or the polygon has no area: one not
    # star-shaped from its cell point, whose triangles overlap.
    for c in cells:
        p = cells.cell_point(c)
        normal = p - p
        for k in range(cells.num_faces(c)):
            normal += (cells.side_position(c, k, 0) - p).cross(cells.side_position(c, k, 1) - p)
        total = normal.dot(normal)
        least = total
        for k in range(cells.num_faces(c)):
            v = (cells.side_position(c, k, 0) - p).cross(
                cells.side_position(c, k, 1) - p).dot(normal)
            least = min(least, v)
        bad[cells.entity_id(c)] = 1 if total <= 0.0 or least < -1e-5 * total else 0


@tack.func
def _clearances(cells, c, centre, scale, q, beta):
    # Over the cell's fan triangles (face point, a, b), each as seen from q (relative
    # to centre, in units of 1 / scale): its clearance m, the distance from q to the
    # triangle's plane, positive on its inner side; the least of them; and, with
    # weights exp(-beta (m - least)), their sum and the weighted sums of the unit
    # normals and of their outer products -- what the soft minimum and its first two
    # derivatives need.
    least = scale - scale + 1.0e30
    for k in range(cells.num_faces(c)):
        n = cells.side_num_points(c, k)
        a = (cells.face_point(c, k) - centre) * scale
        for j in range(n):
            nxt = j + 1 if j + 1 < n else 0
            normal = ((cells.side_position(c, k, j) - centre) * scale - a).cross(
                (cells.side_position(c, k, nxt) - centre) * scale - a)
            length = normal.norm()
            if length > 0.0:
                least = min(least, normal.dot(a - q) / length)
    total = least - least
    v = q - q
    m2 = v.outer_product(v)
    for k in range(cells.num_faces(c)):
        n = cells.side_num_points(c, k)
        a = (cells.face_point(c, k) - centre) * scale
        for j in range(n):
            nxt = j + 1 if j + 1 < n else 0
            normal = ((cells.side_position(c, k, j) - centre) * scale - a).cross(
                (cells.side_position(c, k, nxt) - centre) * scale - a)
            length = normal.norm()
            if length > 0.0:
                unit = normal / length
                w = exp(-beta * (unit.dot(a - q) - least))
                total += w
                v += w * unit
                m2 += w * unit.outer_product(unit)
    return least, total, v, m2


@tack.kernel
def _kernel_points(cells, bad, starts, weights):
    # For each flagged cell, a point from which every sub-tetrahedron of its fan is
    # positive -- in its kernel -- and weights on its points that give it; starts -1
    # for a cell not flagged, or with no such point found. The point maximizes the
    # soft minimum of the fan triangles' clearances, F = least - log(sum)/beta, by
    # Newton's method from the mean of the points, the softness narrowed in stages
    # (beta 10 to 1e5, in cell sizes). The weights are the mean's plus the least
    # change that moves it there: w_j = 1/n + d_j . G^-1 q, with d_j the points less
    # their mean and G the sum of d_j d_j^T, so a linear field's value there is the
    # weighted sum of its values.
    for c in cells:
        e = cells.entity_id(c)
        if bad[e] != 1:                          # star-shaped, or no volume
            starts[e] = -1
        else:
            npts = cells.num_points(c)
            centre = cells.cell_point(c)
            size = centre[0] - centre[0]
            for j in range(npts):
                d = cells.point_position(cells.point_id(c, j)) - centre
                size = max(size, max(abs(d[0]), max(abs(d[1]), abs(d[2]))))
            scale = 1.0 / size if size > 0.0 else size - size
            q = centre - centre
            beta = scale - scale + 10.0
            for stage in range(5):
                it = 0
                while it < 40:
                    least, total, v, m2 = _clearances(cells, c, centre, scale, q, beta)
                    value = least - log(total) / beta
                    mean_normal = v / total
                    spread = m2 / total - mean_normal.outer_product(mean_normal)
                    spread += 1.0e-6 * tack.identity(3)
                    step = -(spread.inverse() @ mean_normal) / beta
                    length = step.norm()
                    if length > 0.25:
                        step = step * (0.25 / length)
                    t = scale - scale + 1.0
                    moved = 0
                    while t > 1.0e-6 and moved == 0:
                        trial = q + t * step
                        tl, tt, tv, tm = _clearances(cells, c, centre, scale, trial, beta)
                        if tl - log(tt) / beta > value:
                            q = trial
                            moved = 1
                        else:
                            t = t * 0.5
                    it += 1
                    if moved == 0 or t * step.norm() < 1.0e-7:
                        it = 40
                beta = beta * 10.0
            least, total, v, m2 = _clearances(cells, c, centre, scale, q, beta)
            if least <= 0.0:
                starts[e] = _SKIPPED
            else:
                g = (q - q).outer_product(q - q)
                for j in range(npts):
                    d = (cells.point_position(cells.point_id(c, j)) - centre) * scale
                    g += d.outer_product(d)
                y = g.inverse() @ q
                s = starts[e]
                for j in range(npts):
                    d = (cells.point_position(cells.point_id(c, j)) - centre) * scale
                    weights[s + j] = (scale - scale + 1.0) / npts + d.dot(y)


@tack.kernel
def _moved_counts(cells, bad, counts):
    for c in cells:
        e = cells.entity_id(c)
        counts[e] = cells.num_points(c) if bad[e] == 1 else 0     # 2: no volume


@tack.kernel
def _unmoved(cells, starts):
    # A shape beside polyhedra keeps no cell point.
    for c in cells:
        starts[cells.entity_id(c)] = -1


@tack.kernel
def _skip(bad, starts):
    # A cell still not star-shaped from its point is located by its winding number;
    # one with no volume holds nothing.
    for e in range(bad.shape[0]):
        if bad[e] == 1:
            starts[e] = _SKIPPED
        elif bad[e] == 2:
            starts[e] = _NO_VOLUME


def _moved_cell_points(data, bad):
    """``(starts, weights)`` for the polyhedra ``bad`` flags 1 (``_kernel_points``):
    room for each one's points' weights, by a scan, then the point and weights;
    ``starts`` -1 for the others (those with no volume, flagged 2, included), and
    ``_SKIPPED`` for those with no kernel found."""
    n = data.num_cells
    idt = data.id_dtype
    counts = tack.zeros((n,), idt)           # a shape beside polyhedra moves nothing
    _for_cells(_moved_counts, data, True, bad, counts)
    starts = tack.empty((n,), idt)
    total = int(exclusive_scan(counts, starts, n))
    weights = tack.empty((max(total, 1),), data.dtype)
    _for_cells(_kernel_points, data, True, bad, starts, weights)
    _for_cells(_unmoved, data, False, starts)
    return starts, weights


@tack.kernel
def _test_points_in_polyhedra(cells, points, lo, hi, kept, bin_offsets, bin_points, ox, oy,
                              oz, ix, iy, iz, nx, ny, nz, tolerance, ncells, write, found,
                              tets, pcs, starts, weights, moved, marks, hidden):
    # As _test_points, locating in the cell's sub-tetrahedra, and ranking the
    # same way: holding the point ahead of coming within the tolerance.
    for c in cells:
        e = cells.entity_id(c)
        middle = _cell_point(cells, c, starts, weights, moved)
        # The box: its points' (_polyhedral_boxes'), or the locator's where it
        # keeps them.
        a, b = _polyhedral_box(cells, c)
        if kept == 1:
            a = lo[e]
            b = hi[e]
        slack = tolerance * (b - a).norm()
        i0 = max(tack.i64(floor((a[0] - slack - ox) * ix)), 0)
        j0 = max(tack.i64(floor((a[1] - slack - oy) * iy)), 0)
        k0 = max(tack.i64(floor((a[2] - slack - oz) * iz)), 0)
        i1 = min(tack.i64(floor((b[0] + slack - ox) * ix)), nx - 1)
        j1 = min(tack.i64(floor((b[1] + slack - oy) * iy)), ny - 1)
        k1 = min(tack.i64(floor((b[2] + slack - oz) * iz)), nz - 1)
        skipped = starts[e] if moved == 1 else -1
        if skipped == _NO_VOLUME:
            k1 = k0 - 1                          # no volume: it holds no points
        if hidden == 1 and (tack.i32(marks[e]) & _MASKED) != 0:
            k1 = k0 - 1                          # left out: it holds no points
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    bin_ = i + nx * (j + ny * k)
                    for n in range(bin_offsets[bin_], bin_offsets[bin_ + 1]):
                        q = bin_points[n]
                        x = points[q]
                        if (x[0] >= a[0] - slack and x[0] <= b[0] + slack
                                and x[1] >= a[1] - slack and x[1] <= b[1] + slack
                                and x[2] >= a[2] - slack and x[2] <= b[2] + slack):
                            t = -1
                            pc = x - x
                            inside = 0
                            if skipped == _SKIPPED:
                                t, pc, inside = cells.locate_by_winding(c, middle, x, slack)
                            else:
                                t, pc, inside = cells.locate_from(c, middle, x, slack)
                            if t >= 0:
                                rank = e if inside == 1 else e + ncells
                                if write == 0:
                                    tack.atomic_min(found, q, rank)
                                elif found[q] == rank:
                                    tets[q] = t
                                    pcs[q] = pc


@tack.device_class
class _StoredBoxes:
    """Cells' boxes stored, by cell id: a curved geometry's, which the locator keeps,
    or boxes made for a build where the cells have no ids to read points by
    (``_box_source``)."""

    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi

    @tack.func
    def box(self, e):
        return self.lo[e], self.hi[e]


@tack.device_class
class _PointBoxes:
    """Cells' boxes from their points, by cell id (``by_id``'s cells): the least and
    greatest of their positions, what ``_cell_boxes`` and ``_polyhedral_boxes`` store
    for a straight geometry (min and max are exact, in any order), made where they
    are read rather than stored."""

    def __init__(self, cells, positions):
        self.cells = cells
        self.positions = positions

    @tack.func
    def box(self, e):
        a = self.positions[self.cells.point_id(e, 0)]
        c = a
        for j in range(1, self.cells.num_points(e)):
            y = self.positions[self.cells.point_id(e, j)]
            a = min(a, y)
            c = max(c, y)
        return a, c


@tack.kernel
def _bounds(boxes, n, first, step, count, low, high):
    # The boxes' bounds in partial results, combined on the host: result b over
    # count boxes from b * first, step apart -- on a GPU every k-th box from b
    # (first 1, step k: neighbouring threads read neighbouring boxes), on the
    # CPU a block of them (first count, step 1). min and max are exact, so the
    # bounds are those of every box at once.
    for b in range(low.shape[0]):
        a, c = boxes.box(b * first)
        for j in range(1, count):
            e = b * first + j * step
            if e < n:
                u, v = boxes.box(e)
                a = min(a, u)
                c = max(c, v)
        low[b] = a
        high[b] = c


# Partial results for the boxes' bounds: on a GPU enough threads to fill it,
# few enough to read back and combine at once; on the CPU a few a thread.
_BOUNDS_THREADS = 1 << 16
_BOUNDS_BLOCKS = 256


def _blocks(n, device):
    """``(k, first, step, count)``: ``_bounds``' partial results over ``n`` entries."""
    if device.type == "cpu":
        count = -(-n // min(n, _BOUNDS_BLOCKS))
        return -(-n // count), count, 1, count
    k = min(n, _BOUNDS_THREADS)
    return k, 1, k, -(-n // k)


def _array_bounds(lo, hi):
    """Reduce nonempty arrays of vector bounds on their device."""
    return _box_bounds(_StoredBoxes(lo, hi), lo.shape[0], arrays.dtype_of(lo), lo.device)


def _box_bounds(boxes, n, dtype, device):
    """The bounds of ``n`` (nonempty) cells' boxes, reduced on their device."""
    k, first, step, count = _blocks(n, device)
    lows = tack.empty((k,), tack.vec(3, dtype))
    highs = tack.empty((k,), tack.vec(3, dtype))
    _bounds(boxes, n, first, step, count, lows, highs)
    low = lows.numpy().min(axis=0).astype(float)
    high = highs.numpy().max(axis=0).astype(float)
    return low, high


@tack.kernel
def _partial_sums(counts, first, step, count, sums):
    # As _bounds: sum b over count entries from b * first, step apart, in i64.
    for b in range(sums.shape[0]):
        total = tack.i64(0)
        for j in range(count):
            e = b * first + j * step
            if e < counts.shape[0]:
                total += counts[e]
        sums[b] = total


def _total(counts):
    """The sum of a nonempty integer array, on its device, by partial sums read back
    as ``_box_bounds`` reduces, not the array."""
    k, first, step, count = _blocks(counts.shape[0], counts.device)
    sums = tack.empty((k,), tack.i64)
    _partial_sums(counts, first, step, count, sums)
    return int(sums.numpy().sum())


# ── The two-level grid the search from the points reads ─────────────
#
# Viskores' CellLocatorTwoLevel (Kalojanov, Billeter and Slusallek, "Two-Level
# Grids for Ray Tracing on GPUs", 2011): a coarse uniform grid of about
# _CELLS_PER_BIN cells a bin, and in each bin a uniform grid of leaves sized
# by the bin's count, about _CELLS_PER_LEAF a leaf. One level of about a cell a
# bin held up to 2.1M cells in a bin near the ONERA M6 wing, a mesh graded a
# millionfold: a streamline's location there scanned 164k candidates on
# average, and on a GPU every thread waited for its group's worst. Viskores
# sizes leaves at 2 cells; a bin's count is of the boxes overlapping it, and a
# tetrahedron's box is about six times its volume, so leaves that small held
# each of the aneurysm's tetrahedra 34 times (296M entries, build 1.4 s). At 8,
# 12.9 entries a cell and 0.68 s there, 5.7 and 2.8 s on the M6 (one level:
# 7.8 and 0.83 s, 8.8 and 5.6 s), and the streamlines as fast on the CPU
# (with the leaf counts rounded, 15.6 and 5.7 entries a cell). levels=1 is the
# one level, every bin a leaf: a small, even mesh's cells in fewer candidates.
_CELLS_PER_BIN = 32.0
_CELLS_PER_LEAF = 8.0


@tack.kernel
def _coarse_counts(boxes, n, ox, oy, oz, ix, iy, iz, nx, ny, nz, tolerance, counts):
    # How many cells each coarse bin holds: the cells whose boxes, widened by
    # their tolerance, overlap it.
    for e in range(n):
        a, b = boxes.box(e)
        slack = tolerance * (b - a).norm()
        fi0, fi1, i0, i1 = _span(a[0] - slack, b[0] + slack, ox, ix, nx)
        fj0, fj1, j0, j1 = _span(a[1] - slack, b[1] + slack, oy, iy, ny)
        fk0, fk1, k0, k1 = _span(a[2] - slack, b[2] + slack, oz, iz, nz)
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    tack.atomic_add(counts, i + nx * (j + ny * k), 1)


@tack.kernel
def _leaf_dims(counts, ux, uy, uz, sides, per_leaf, dims, sizes):
    # Each coarse bin's leaves, as Viskores' ComputeGridDimension sizes them:
    # cubes along the axes the grid spans, about per_leaf cells a leaf. ux, uy
    # and uz are a bin's sides over the sides-th root of its volume (0 along an
    # axis the grid does not span), so nothing here depends on the units.
    # Rounded, where Viskores truncates: a bin of 32 cells over leaves of 8 is
    # 1.59 leaves a side, which truncated left every bin of a small even mesh
    # one leaf (fire_ug's 10,462 cells in leaves of 41, and its streamlines
    # twice as slow on a GPU as with one level); Viskores' 2 a leaf gives 2.52.
    for b in range(counts.shape[0]):
        c = counts[b]
        r = 0.0 * ux
        if c > 0:
            r = exp(log(c / per_leaf) / sides)
        lx = max(tack.i64(ux * r + 0.5), 1)
        ly = max(tack.i64(uy * r + 0.5), 1)
        lz = max(tack.i64(uz * r + 0.5), 1)
        dims[3 * b] = lx
        dims[3 * b + 1] = ly
        dims[3 * b + 2] = lz
        sizes[b] = lx * ly * lz


@tack.kernel
def _leaf_counts(boxes, n, ox, oy, oz, ix, iy, iz, nx, ny, nz, dims, leaf_starts, tolerance,
                 counts):
    # How many cells each leaf holds: the cells whose boxes, widened by their
    # tolerance, overlap it.
    for e in range(n):
        a, b = boxes.box(e)
        slack = tolerance * (b - a).norm()
        fi0, fi1, i0, i1 = _span(a[0] - slack, b[0] + slack, ox, ix, nx)
        fj0, fj1, j0, j1 = _span(a[1] - slack, b[1] + slack, oy, iy, ny)
        fk0, fk1, k0, k1 = _span(a[2] - slack, b[2] + slack, oz, iz, nz)
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    bin = i + nx * (j + ny * k)
                    lx = dims[3 * bin]
                    ly = dims[3 * bin + 1]
                    lz = dims[3 * bin + 2]
                    first = leaf_starts[bin]
                    for lk in range(_leaf(fk0, k, lz), _leaf(fk1, k, lz) + 1):
                        for lj in range(_leaf(fj0, j, ly), _leaf(fj1, j, ly) + 1):
                            for li in range(_leaf(fi0, i, lx), _leaf(fi1, i, lx) + 1):
                                tack.atomic_add(counts, first + li + lx * (lj + ly * lk), 1)


@tack.kernel
def _leaf_cells(boxes, n, ox, oy, oz, ix, iy, iz, nx, ny, nz, dims, leaf_starts, tolerance,
                offsets, fill, cells):
    # Each cell into the leaves _leaf_counts counted it in, at its leaf's offset
    # and the next free place there (atomics place them; _sort_leaves orders
    # each leaf after).
    for e in range(n):
        a, b = boxes.box(e)
        slack = tolerance * (b - a).norm()
        fi0, fi1, i0, i1 = _span(a[0] - slack, b[0] + slack, ox, ix, nx)
        fj0, fj1, j0, j1 = _span(a[1] - slack, b[1] + slack, oy, iy, ny)
        fk0, fk1, k0, k1 = _span(a[2] - slack, b[2] + slack, oz, iz, nz)
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    bin = i + nx * (j + ny * k)
                    lx = dims[3 * bin]
                    ly = dims[3 * bin + 1]
                    lz = dims[3 * bin + 2]
                    first = leaf_starts[bin]
                    for lk in range(_leaf(fk0, k, lz), _leaf(fk1, k, lz) + 1):
                        for lj in range(_leaf(fj0, j, ly), _leaf(fj1, j, ly) + 1):
                            for li in range(_leaf(fi0, i, lx), _leaf(fi1, i, lx) + 1):
                                leaf = first + li + lx * (lj + ly * lk)
                                cells[offsets[leaf] + tack.atomic_add(fill, leaf, 1)] = e


#: Leaves of up to this many cells are sorted by insertion (in a local array up
#: to 16), larger ones by heapsort: the M6 wing's largest holds 13,765.
_INSERTION_MAX = 256


@tack.func
def _sift_down(cells, base, root, n):
    """Heapsort's step: the max-heap ``cells[base:base + n]`` restored below
    ``root``."""
    r = root
    moving = 1
    while moving == 1:
        child = 2 * r + 1
        if child >= n:
            moving = 0
        else:
            if child + 1 < n and cells[base + child] < cells[base + child + 1]:
                child += 1
            if cells[base + r] < cells[base + child]:
                t = cells[base + r]
                cells[base + r] = cells[base + child]
                cells[base + child] = t
                r = child
            else:
                moving = 0


@tack.kernel
def _sort_leaves(offsets, cells, nleaves, most):
    # Each leaf's cells in increasing id (each once, so any sort gives the same):
    # by insertion, in a local array up to 16 and in place up to ``most``
    # (_INSERTION_MAX); larger leaves by heapsort, not quadratic.
    for b in range(nleaves):
        begin = offsets[b]
        m = offsets[b + 1] - begin
        if m <= 16:
            local = tack.local_array_like(cells, 16)
            for i in range(m):
                local[i] = cells[begin + i]
            for i in range(1, m):
                e = local[i]
                j = i - 1
                while j >= 0 and e < local[j]:
                    local[j + 1] = local[j]
                    j -= 1
                local[j + 1] = e
            for i in range(m):
                cells[begin + i] = local[i]
        elif m <= most:
            for i in range(begin + 1, begin + m):
                e = cells[i]
                j = i - 1
                while j >= begin and e < cells[j]:
                    cells[j + 1] = cells[j]
                    j -= 1
                cells[j + 1] = e
        else:
            root = m // 2 - 1
            while root >= 0:
                _sift_down(cells, begin, root, m)
                root -= 1
            last = m - 1
            while last > 0:
                t = cells[begin]
                cells[begin] = cells[begin + last]
                cells[begin + last] = t
                _sift_down(cells, begin, 0, last)
                last -= 1


@tack.kernel
def _find_from_points(mesh, points, found, pcs, tets, write_tets):
    # One thread per point: its cell by the cell bins, ranked as the cell-side
    # search ranks them (by_id._MeshSearch.find); no atomics, no grouping.
    for q in range(points.shape[0]):
        e, kind, pc, t = mesh.find(points[q])
        found[q] = e if e < mesh.ncells else -1
        pcs[q] = pc
        if write_tets == 1:
            tets[q] = t


@tack.kernel
def _find_holding_from_points(mesh, points, found, held):
    # As _find_from_points, with whether the cell found holds the point (1) or
    # only comes within its tolerance (0).
    for q in range(points.shape[0]):
        e, kind, pc, t, h = mesh.find_ranked(points[q])
        found[q] = e if e < mesh.ncells else -1
        held[q] = h


@tack.kernel
def _held_ranks(found, none, ncells, held):
    # From the cell-side search's ranks, before _resolve: a cell id holds.
    for q in range(found.shape[0]):
        held[q] = 1 if found[q] < ncells else 0


@tack.kernel
def _resolve(found, none, ncells):
    # A rank back to its cell; -1 for none.
    for q in range(found.shape[0]):
        r = found[q]
        if r == none:
            found[q] = -1
        elif r >= ncells:
            found[q] = r - ncells


#: Face neighbours kept a cell (cell_neighbors): a hexahedron's six.
_MAX_FACES = 6


@tack.kernel
def _face_neighbors(sides, per_cell, neighbors):
    # Each interior face makes its two cells neighbours, in their local faces' slots.
    for f in range(len(sides)):
        s = sides[f]
        if s[2] >= 0:
            neighbors[per_cell * s[0] + s[1]] = s[2]
            neighbors[per_cell * s[2] + s[3]] = s[0]


class CellLocator:
    """Locates points in a dataset's cells; build once, ``find`` many times.

    Of an image (``UniformCoordinates``) or a rectilinear grid
    (``CartesianProduct``, its axes increasing) of solid or sheet cells it
    builds nothing and finds cells by arithmetic (``structured``; VTK's
    ``vtkImageData::FindCell``, Viskores' ``CellLocatorUniformGrid`` and
    ``CellLocatorRectilinearGrid``), the same cells and coordinates, bit for
    bit, as the bins. Elsewhere it bins the cells, following their bounding
    boxes when it is made.

    It records the geometry it was made from and that geometry's state
    (``serves``): ``probe`` and advection take it for any dataset of the same
    topology and geometry, and refuse it once Tack has written the positions
    since (a kernel, ``fill`` or ``copyto`` into them). Without one they use
    the locator the topology keeps (``cached_locator``), made again when the
    geometry changes, or kept for a geometry of the same positions (a copy:
    ``rebound``).

    Parameters
    ----------
    data : DataSet
        The dataset.
    density : float, optional
        The bins per cell of the uniform grid a search from the cells buckets
        the points in (default 1).
    levels : int, optional
        The levels of the cell bins (``cell_bins``) a search from the points
        reads: 2 (the default) for a two-level grid, as Viskores'
        ``CellLocatorTwoLevel``, which holds meshes graded toward a body in a
        large far field; 1 for a uniform grid, as Viskores'
        ``CellLocatorUniformBins`` and VTK's ``vtkStaticCellLocator``, fewer
        candidates a search on a small, even mesh. Given on a structured
        grid, it asks for the bins anyway.

    Raises
    ------
    ValueError
        If ``levels`` is not 1 or 2.
    NotImplementedError
        If cells without a reference element are not star-shaped from their
        cell point and cannot be located.

    Notes
    -----
    Writes Tack does not see -- through memory shared by DLPack,
    ``export_memory`` or ``wrap_ptr`` -- need a new locator.
    """

    @on_inputs_device
    def __init__(self, data, density=1.0, levels=None):
        from tack.dataset import units
        from tack.dataset.dataset import DataSet

        units.uniform("CellLocator geometry", data.unit)
        if levels not in (None, 1, 2):
            raise ValueError(f"a cell locator has 1 or 2 levels of bins, not {levels!r}")
        #: Cells with no reference element -- polyhedra, polygons, polylines --
        #: have no parametric coordinates: points are located in a piece of each
        #: cell's fan (a polyline's segment), which ``find`` says (``tets``). True
        #: of a mixed mesh too, whose shapes beside them are located by their
        #: coordinates (``tets`` -1 there).
        self._structure = data.topology._current()._structure
        self.polyhedral = not getattr(data.topology, "reference_cells", True)
        #: An image's or a rectilinear grid's layout (``_Structured``), whose cells
        #: are found by arithmetic (``by_id._GridSearch``), with no boxes or bins;
        #: ``None`` elsewhere, or with ``levels`` given, which asks for the bins.
        self.structured = _structured(data) if levels is None else None
        self.levels = levels = 2 if levels is None else levels
        #: The cells and their positions, without the fields: what the bins and
        #: searches read, held by a locator a topology keeps.
        self.data = DataSet(data.topology, data.geometry, **data._frame())
        self.density = density
        self._geometry = data.geometry.values
        self._revision = arrays._revision(self._geometry)
        n = data.num_cells
        #: Each cell's box, kept only for a curved geometry (``None`` elsewhere),
        #: whose box holds the cell's control points: elsewhere the build and the
        #: searches take a cell's box from its points where they read it
        #: (``_box_source``).
        self.lo = self.hi = None
        #: ``None``, or ``(starts, weights)`` where it moved polyhedra's cell points:
        #: a polyhedron not star-shaped from the mean of its points (snappyHexMesh's
        #: concave cells at walls) is fanned from a point of its kernel instead, the
        #: sum of its points by ``weights[starts[c] + j]`` (``starts[c]`` -1 for a cell
        #: that keeps the mean). ``find``'s ``tets`` and ``pcs`` there are relative to
        #: that point; ``probe`` and advection evaluate there. A polyhedron with no
        #: kernel (tangled, inside out, a face whose fan folds) has ``starts[c]`` -2:
        #: it holds a point by its winding number, and point data there is
        #: interpolated by mean value coordinates (``views.NO_KERNEL_TET``). One with
        #: no volume as well (flat, or folded back on itself) has ``starts[c]`` -3
        #: and holds no points, near ones included: its faces wind round nothing,
        #: and mean value coordinates are undefined beside it (``_NO_VOLUME``).
        self.moved_cell_points = None
        if n and self.polyhedral:
            bad = tack.zeros((n,), tack.i32)
            dimension = data.topology.dimension
            if dimension == 3:
                _for_cells(_not_star_shaped, data, True, *self._moved(), bad)
                if int(bad.numpy().sum()):
                    self.moved_cell_points = _moved_cell_points(data, bad)
                    bad.fill(0)
                    _for_cells(_not_star_shaped, data, True, *self._moved(), bad)
            elif dimension == 2:
                # A polyline needs no fan, so has no such failure.
                _for_cells(_not_star_shaped_polygons, data, True, bad)
            count = int(np.count_nonzero(bad.numpy()))
            if count and dimension == 3:
                _skip(bad, self.moved_cell_points[0])
            elif count:
                raise NotImplementedError(
                    f"{count} of the {n} cells are not star-shaped from their cell point "
                    "(the mean of their points), or have no area: locating points in "
                    "them needs another inside test, not built yet")
        if self.structured is not None:
            low, high = self.structured.bounds
        elif n:
            # On the device: reading the boxes back to take their bounds there
            # was 1.0 of the M6's 1.4 s build on an M1 Max's GPU (NumPy's
            # strided reductions, and the copy, over PCIe elsewhere).
            if _keeps_boxes(data):
                self.lo, self.hi = self._made_boxes()
            low, high = _box_bounds(self._box_source(), n, data.dtype, self.data.device)
        else:
            low = high = np.zeros(3)
        #: The box of its cells' boxes, relative to the dataset's origin: what a
        #: piece's locator can hold (``probe._held_box``), found here once.
        self.box = (low, high)
        extent = high - low
        size = max(float(extent.max()), 1e-30)
        live = extent > 1e-9 * size
        # About density * n bins, cubes along the axes the cells span.
        side = (np.prod(extent[live]) / max(density * n, 1)) ** (1.0 / max(live.sum(), 1))
        dims = np.where(live, np.clip(np.ceil(extent / max(side, 1e-30)), 1, 1024), 1)
        self.dims = dims.astype(np.int64)
        self.origin = low
        self.inverse = np.where(live, self.dims / np.where(live, extent, 1.0), 0.0)
        # A point this close to the grid can be within a cell's tolerance.
        self.slack = _TOLERANCE * float(np.linalg.norm(extent))
        # The coarse grid of the two-level one (cell_bins), as the uniform grid
        # above with about _CELLS_PER_BIN cells a bin; with one level, that grid.
        per_bin = _CELLS_PER_BIN if levels == 2 else 1.0 / density
        side = (np.prod(extent[live]) / max(n / per_bin, 1)) ** (1.0 / max(live.sum(), 1))
        coarse = np.where(live, np.clip(np.ceil(extent / max(side, 1e-30)), 1, 1024), 1)
        self.coarse_dims = coarse.astype(np.int64)
        self.coarse_inverse = np.where(live, coarse / np.where(live, extent, 1.0), 0.0)
        # Its bins' sides over the sides-th root of their volume, for the leaves.
        widths = np.where(live, extent / coarse, 0.0)
        sides = max(int(live.sum()), 1)
        root = float(np.prod(widths[live])) ** (1.0 / sides) if live.any() else 1.0
        self._units = (*map(float, widths / root), float(sides))

    def _made_boxes(self):
        """``(lo, hi)``, each cell's box: the boxes it keeps, or made now for the caller,
        who lets them go."""
        if self.lo is not None:
            return self.lo, self.hi
        data = self.data
        n = data.num_cells
        lo = tack.empty((n,), tack.vec(3, data.dtype))
        hi = tack.empty((n,), tack.vec(3, data.dtype))
        if n and self.polyhedral:
            _for_cells(_polyhedral_boxes, data, True, lo, hi)
            _for_cells(_cell_boxes, data, False, lo, hi)    # shapes beside them
        elif n:
            for_each(_cell_boxes, data, "cells", lo, hi)
        return lo, hi

    def _box_source(self):
        """The cells' boxes by id for the build's kernels: the kept ones; or each made
        from the cell's points where it is read (``_PointBoxes``), on a straight
        geometry ``by_id`` reaches the cells of; else made now (``_made_boxes``),
        let go with the source."""
        if self.lo is not None:
            return _StoredBoxes(self.lo, self.hi)
        from tack.dataset.by_id import _as_vectors, cells_by_id
        from tack.dataset.spaces import H1

        data = self.data
        space = data.geometry.space
        if isinstance(space, H1) and space.order == 1:
            positions = _as_vectors(data.geometry.values, data.dtype)
            found = cells_by_id(data, positions, strict=False)
            if found is not None:
                return _PointBoxes(found[0], positions)
        return _StoredBoxes(*self._made_boxes())

    def _kept_boxes(self):
        """The arguments of the kernels that read the boxes it keeps: ``(lo, hi, 1)``,
        or stand-ins of their type and 0 (never read)."""
        if self.lo is not None:
            return self.lo, self.hi, 1
        lo = tack.zeros((1,), tack.vec(3, self.data.dtype), device=self._device)
        return lo, lo, 0

    def _moved(self):
        """The arguments of the kernels that take a cell's point (``_cell_point``):
        ``moved_cell_points`` and 1, or stand-ins and 0 (never read)."""
        if self.moved_cell_points is not None:
            return (*self.moved_cell_points, 1)
        device = self._device
        return (tack.full((1,), -1, self.data.id_dtype, device=device),
                tack.zeros((1,), self.data.dtype, device=device), 0)

    @property
    def nbytes(self):
        """The bytes of device memory it keeps: its cell bins and leaves, the boxes
        it keeps for a curved geometry, and the cell points it moved into
        polyhedra's kernels. The search a topology keeps with it holds the
        topology's own arrays, not counted here; nor the face neighbours
        (``cell_neighbors``), which the topology keeps."""
        kept = [self.lo, self.hi]
        kept += list(self.__dict__.get("_cell_bins", ()))
        kept += list(self.__dict__.get("_leaves", ()))
        kept += list(self.moved_cell_points or ())
        return sum(int(a.nbytes) for a in kept if a is not None)

    def serves(self, data):
        """Tells whether it locates in a dataset's cells as they are.

        Parameters
        ----------
        data : DataSet
            The dataset.

        Returns
        -------
        bool
            Whether ``data`` has the topology and the geometry's values it was
            made from, with nothing written to them by Tack since.
        """
        return (data.topology is self.data.topology
                and data.topology._current()._structure == self._structure
                and data.geometry.values is self._geometry
                and arrays._revision(self._geometry) == self._revision)

    def holds_positions_of(self, data):
        """Tells whether a dataset has the positions it was made from, in another geometry.

        Its bins are then the dataset's too.

        Parameters
        ----------
        data : DataSet
            The dataset: its topology at its origin, with a copy of the positions
            or new arrays of the same values.

        Returns
        -------
        bool
            Whether the positions are the same, compared on the device.
        """
        mine, theirs = self._geometry, data.geometry.values
        return (data.topology is self.data.topology
                and data.topology._current()._structure == self._structure
                and np.array_equal(np.asarray(data.origin), np.asarray(self.data.origin))
                and arrays._revision(mine) == self._revision
                and _same_values(mine, theirs, data))

    def rebound(self, data):
        """Gives this locator for a geometry of the same positions (``holds_positions_of``).

        Parameters
        ----------
        data : DataSet
            The dataset.

        Returns
        -------
        CellLocator
            A locator sharing this one's bins and boxes, its search, which reads
            the positions themselves, made again from ``data``'s.
        """
        from tack.dataset.dataset import DataSet

        out = copy.copy(self)
        out.__dict__.pop("_mesh_search", None)
        out.data = DataSet(data.topology, data.geometry, **data._frame())
        out._geometry = data.geometry.values
        out._revision = arrays._revision(out._geometry)
        return out

    def _bins(self):
        """The leaves' grid as the vectors a kernel takes: origin, inverse spacing, counts."""
        return (tuple(map(float, self.origin)), tuple(map(float, self.inverse)),
                tuple(map(int, self.dims)))

    def _grid(self):
        return (*map(float, self.origin), *map(float, self.inverse), *map(int, self.dims))

    def _coarse_grid(self):
        return (*map(float, self.origin), *map(float, self.coarse_inverse),
                *map(int, self.coarse_dims))

    @on_inputs_device
    def cell_bins(self):
        """Gives the cells each leaf may hold, for queries that run from the points.

        A particle asking for its cell is one such query. The leaves hold the
        cells whose boxes, widened by their tolerance, overlap them. With two
        levels the leaves are a two-level grid: a coarse uniform grid of about
        ``_CELLS_PER_BIN`` cells a bin, each bin a uniform grid of leaves sized by
        its count (``leaves``); with one, the uniform grid of about ``density``
        bins a cell, each bin one leaf. Made on first use and kept.

        Built by counting: each leaf's cells counted, the counts scanned, the
        cells written, each leaf's in increasing id, which ``_MeshSearch`` stops
        reading once a cell holding the point is found. Nothing is stored per
        entry but the cell, in the dataset's ``id_dtype``, and the offsets are
        ``i32`` where the entries fit.

        Returns
        -------
        tuple of tack.Array
            ``(offsets, cells)``, CSR by leaf.
        """
        if "_cell_bins" not in self.__dict__:
            boxes = self._box_source()
            data = self.data
            n = data.num_cells
            grid = self._coarse_grid()
            nbins = int(np.prod(self.coarse_dims))
            # Each coarse bin's cells, then its leaves (sizes, by a scan their
            # first leaf; with one level every bin is its own leaf), then each
            # cell's leaves, entered and grouped.
            dims = tack.empty((3 * nbins,), tack.i32)
            sizes = tack.empty((nbins,), tack.i64)
            if self.levels == 2:
                counts = tack.zeros((nbins,), tack.i32)
                if n:
                    _coarse_counts(boxes, n, *grid, _TOLERANCE, counts)
                _leaf_dims(counts, *self._units, _CELLS_PER_LEAF, dims, sizes)
                del counts
            else:
                dims.fill(1)
                sizes.fill(1)
            leaf_starts = tack.empty((nbins,), tack.i64)
            nleaves = int(exclusive_scan(sizes, leaf_starts, nbins))
            del sizes
            # Each leaf's cells counted, the counts scanned to the leaves' offsets,
            # the cells written at them, and each leaf's put in increasing id. Nothing
            # is kept per entry but the cell, nor anything per cell: the entries and
            # their offsets in i32 where they fit.
            counts = tack.zeros((nleaves,), ids.at_least(tack.i32, n))
            if n:
                _leaf_counts(boxes, n, *grid, dims, leaf_starts, _TOLERANCE, counts)
            total = _total(counts) if n else 0
            index = ids.at_least(data.id_dtype, max(total, nleaves))
            offsets = tack.empty((nleaves + 1,), index)
            exclusive_scan(counts, offsets, nleaves, total=False, close=True)
            cells = tack.empty((total,), data.id_dtype)
            if total:
                fill = counts                   # read: each leaf's next free place
                fill.fill(0)
                _leaf_cells(boxes, n, *grid, dims, leaf_starts, _TOLERANCE, offsets,
                            fill, cells)
                del fill
                _sort_leaves(offsets, cells, nleaves, _INSERTION_MAX)
            del counts, boxes
            self._leaves = (dims, leaf_starts)
            self._cell_bins = (offsets, cells)
        return self._cell_bins

    @on_inputs_device
    def leaves(self):
        """Gives the two-level grid's leaves (``cell_bins``).

        Returns
        -------
        tuple of tack.Array
            ``(dims, starts)``: each coarse bin's leaves along x, y and z
            (``dims[3 * b + axis]``) and its first leaf's index.
        """
        self.cell_bins()
        return self._leaves

    @on_inputs_device
    def cell_neighbors(self):
        """Gives each cell's neighbours across its faces, for advection's walk.

        ``advect(..., neighbors=True)`` reads them. Made from the topology's
        faces on first use and kept.

        Returns
        -------
        tack.Array or tack.arrays implicit array or None
            ``_MAX_FACES`` ids a cell (computed on a structured grid), cell ``c``'s
            across its local face ``k`` at
            ``_MAX_FACES * c + k``, -1 where there is none (the boundary, a face it
            does not have); ``None`` for a topology whose cells are not solids, or
            that has polyhedra, alone or beside shapes.

        Notes
        -----
        It costs ``_MAX_FACES`` ids a cell (1.1 GB at 46.9M cells), and the
        faces' derivation the first time; nothing on a structured grid. They depend on the cells alone, so
        the topology keeps them, not the locator: a locator made again for moved
        points finds them made.
        """
        data = self.data
        topology = data.topology._current()
        if topology.dimension != 3 or self.polyhedral or not data.num_cells:
            return None
        from tack.dataset.topology import StructuredTopology

        neighbors = topology.__dict__.get("_cell_neighbors")
        if neighbors is None and isinstance(topology, StructuredTopology):
            from tack.dataset._structured_incidence import cell_neighbors

            # The next cell along each face's axis: computed, stored nowhere.
            neighbors = topology._cell_neighbors = cell_neighbors(topology)
        elif neighbors is None:
            neighbors = tack.full((_MAX_FACES * data.num_cells,), -1, data.id_dtype)
            sides = topology.faces().sides
            if arrays.size_of(sides):
                _face_neighbors(sides, _MAX_FACES, neighbors)
            topology._cell_neighbors = topology._derived(neighbors)
        return neighbors

    @property
    def _device(self):
        data = self.__dict__.get("data")
        return data._device if data is not None else None

    def _search(self):
        """The search from the points (``by_id._MeshSearch``) over this locator's
        cell bins, or ``None`` where ``by_id`` cannot serve the dataset. Made on
        first use and kept, as the bins are."""
        if "_mesh_search" not in self.__dict__:
            from tack.dataset.by_id import mesh_search

            self._mesh_search = mesh_search(self.data, self)
        return self._mesh_search

    @on_inputs_device
    def find(self, points, hidden=None):
        """Finds each point's cell and its coordinates there.

        Parameters
        ----------
        points : numpy.ndarray or Field
            An ``(n, 3)`` host array, or a field of 3-vectors.
        hidden : tack.Array, optional
            A dataset's cell ghost marks (``data.ghosts.cells``), whose hidden
            and refined cells are left out: they hold no points, so a point in one
            is found in a neighbour within its tolerance, or nowhere -- what the
            dataset with them extracted (``ghosts.visible``) gives, without
            extracting them or building another locator. The marks are the
            query's, not the locator's, so one locator serves datasets of any
            marks.

        Returns
        -------
        Locations
            ``(cells, pcs, tets)``: each point's cell (-1 for none), its
            coordinates there, and in polyhedra its sub-tetrahedron.
        """
        return self._find(points, hidden=hidden)[0]

    def _find_holding(self, points, hidden=None):
        """``find``'s cells, and per point 1 if its cell holds it, 0 if the cell
        only comes within its tolerance (or there is none), as i32 arrays: what
        decides between pieces that both come close to a point
        (``probe`` and advection over a ``PartitionedDataSet``)."""
        locations, held = self._find(points, want_held=True, hidden=hidden)
        return locations.cells, held

    def _find(self, points, want_held=False, hidden=None):
        data = self.data
        if data.topology._current()._structure != self._structure:
            raise ValueError("the topology changed after the locator was built: make a new locator")
        dtype = data.dtype
        if not hasattr(points, "numpy"):
            host = np.ascontiguousarray(np.asarray(points, dtype.numpy_dtype).reshape(-1, 3))
            points = tack.empty((len(host),), tack.vec(3, dtype))
            if len(host):
                tack.copyto(points, host)
        m = arrays.size_of(points)
        # From the points needs the cell bins (about 8 entries a cell); a first
        # query of few points in many cells is cheaper from the cells. Both give
        # the same answer.
        first = not self.__dict__.get("_found_before")
        self._found_before = True
        worth_bins = (self.structured is not None or "_cell_bins" in self.__dict__
                      or not first or 4 * m >= data.num_cells)
        search = self._search() if worth_bins else None
        if search is not None and hidden is not None:
            search = search.with_masks(hidden)
        if search is not None:
            # From the points: one launch, each point searching its bin's cells.
            found = tack.empty((m,), data.id_dtype)
            pcs = tack.empty((m,), tack.vec(3, dtype))
            tets = tack.empty((m,), tack.i32) if self.polyhedral else None
            held = tack.empty((m,), tack.i32) if want_held else None
            if m and want_held:
                _find_holding_from_points(search, points, found, held)
            elif m:
                _find_from_points(search, points, found, pcs,
                                  tets if tets is not None else found,
                                  1 if tets is not None else 0)
            return Locations(found, pcs, tets), held
        # From the cells, where by_id cannot serve the dataset (an order-2 or L2
        # geometry, line or vertex cells). The best rank wins by an atomic minimum (a cell id, or past the ids for
        # a cell the point is only near): in i32 below 2**30 cells, as every
        # backend has those atomics; in i64 past that.
        scratch = ids.at_least(tack.i32, 2 * data.num_cells)
        none = ids.LIMIT if scratch == tack.i32 else 2**63 - 1
        if scratch == tack.i64:
            from tack.runtime.dispatch import get_backend

            if tack.i64 not in get_backend().supported_atomic_dtypes:
                raise NotImplementedError(
                    f"locating points among {data.num_cells} cells needs 64-bit atomics, "
                    f"which the {get_backend().name} backend does not have")
        found = tack.full((m,), none, scratch) if m else tack.empty((0,), scratch)
        pcs = tack.empty((m,), tack.vec(3, dtype))
        tets = tack.empty((m,), tack.i32) if self.polyhedral else None
        if m:
            pcs.fill(0)
            if tets is not None:
                tets.fill(-1)
        if m and data.num_cells:
            boxes = self._kept_boxes()
            nbins = int(np.prod(self.dims))
            keys = tack.empty((m,), tack.i32)
            _point_bins(points, *self._bins(), float(self.slack), keys)
            # The extra bin: outside the grid, where no cell looks, so not filled.
            order, starts = bucket_groups(keys, nbins + 1, ids.at_least(data.id_dtype, m),
                                          skip=nbins)
            marks = (hidden, 1) if hidden is not None else (
                tack.zeros((1,), tack.u8, device=self._device), 0)
            for write in (0, 1):
                if self.polyhedral:
                    _for_cells(_test_points_in_polyhedra, data, True, points, *boxes,
                               starts, order, *self._grid(), _TOLERANCE,
                               data.num_cells, write, found, tets, pcs, *self._moved(),
                               *marks)
                    # A mixed mesh's shapes, which rank with them by the atomic.
                    _for_cells(_test_points, data, False, points, *boxes, starts,
                               order, *self._bins(), _TOLERANCE, data.num_cells, write,
                               found, pcs, *marks)
                else:
                    for_each(_test_points, data, "cells", points, *boxes, starts,
                             order, *self._bins(), _TOLERANCE, data.num_cells, write, found,
                             pcs, *marks)
            if want_held:
                held = tack.empty((m,), tack.i32)
                _held_ranks(found, none, data.num_cells, held)
            _resolve(found, none, data.num_cells)
        elif m:
            found.fill(-1)
        if want_held and (not m or not data.num_cells):
            held = tack.zeros((m,), tack.i32)
        held = held if want_held else None
        if self.polyhedral:
            return Locations(ids.as_ids(found, data.id_dtype), pcs, tets), held
        return Locations(ids.as_ids(found, data.id_dtype), pcs), held


class _Structured(NamedTuple):
    """An image's or a rectilinear grid's layout, for ``by_id._GridSearch``: the
    cells along each axis as ``by_id._GridCells`` numbers them; a rectilinear
    grid's ``axes`` (``None`` for an image); how far from a point along each
    axis a cell that holds it, or comes within its tolerance, can be (``reach``:
    in index units for an image, the geometry's for a rectilinear grid); an
    image's ``origin`` and the matrix taking a position less it to index
    coordinates (``to_index``); and the cells' ``bounds``, as the boxes'."""

    cells: tuple
    axes: object
    reach: tuple
    origin: tuple
    to_index: tuple
    bounds: tuple


def _structured(data):
    """``data``'s ``_Structured`` layout if it is an image (``UniformCoordinates``) or
    a rectilinear grid (``CartesianProduct``, its axes increasing) of solid or sheet
    cells, along every axis it has more than one point; else ``None``."""
    from tack.dataset.spaces import H1
    from tack.dataset.topology import StructuredTopology

    topology, geometry = data.topology, data.geometry
    if not isinstance(topology, StructuredTopology) or not data.num_cells:
        return None
    point_dims = tuple(topology.point_dims)
    if len(point_dims) not in (2, 3) or min(point_dims) < 2:
        return None
    if not isinstance(geometry.space, H1) or geometry.space.order != 1:
        return None
    values = geometry.values
    dims = point_dims + (1,) * (3 - len(point_dims))
    cells = (dims[0] - 1, max(dims[1] - 1, 1), max(dims[2] - 1, 1))
    live = np.array([d > 1 for d in dims])
    eps = float(np.finfo(data.dtype.numpy_dtype).eps)
    real = data.dtype.numpy_dtype
    if type(values) is arrays.UniformCoordinates and tuple(values.dims) == dims:
        # Index axis a's step is column a of ``edges``; its inverse takes a
        # position to index coordinates.
        origin, edges = values.index_to_world
        try:
            to_index = np.linalg.inv(edges)
        except np.linalg.LinAlgError:
            return None
        ends = np.array([[0, 0, 0], [1, 1, 1]]) * (np.asarray(dims) - 1)
        corners = np.array([[ends[a][0], ends[b][1], ends[c][2]] for a in (0, 1)
                            for b in (0, 1) for c in (0, 1)], float)
        world = (origin + corners @ edges.T).astype(real).astype(float)
        low, high = world.min(axis=0), world.max(axis=0)
        # A cell's tolerance (a share of its box's diagonal), and how far that,
        # holding within HOLD_TOLERANCE, and rounding take a point in index units.
        diagonal = float(np.linalg.norm(np.abs(edges[:, live]).sum(axis=1)))
        tolerance = _TOLERANCE * diagonal * (1.0 + 1e-6)
        rows = np.linalg.norm(to_index, axis=1)
        rounding = 64.0 * eps * (rows * (np.linalg.norm(origin) + np.linalg.norm(high - low))
                                 + np.asarray(dims))
        reach = float(HOLD_TOLERANCE) + rows * tolerance + rounding
        return _Structured(cells, None, tuple(map(float, reach)), tuple(map(float, origin)),
                           tuple(tuple(map(float, row)) for row in to_index), (low, high))
    if type(values) is arrays.CartesianProduct and tuple(values.dims) == dims:
        axes = [arrays.to_host(a).astype(float).reshape(-1)
                for a in (values.xs, values.ys, values.zs)]
        if any(len(a) > 1 and not np.all(np.diff(a) > 0) for a in axes):
            return None
        steps = np.array([np.diff(a).max() if len(a) > 1 else 0.0 for a in axes])
        tolerance = _TOLERANCE * float(np.linalg.norm(steps)) * (1.0 + 1e-6)
        rounding = np.array([64.0 * eps * float(np.abs(a).max()) for a in axes])
        reach = tolerance + float(HOLD_TOLERANCE) * steps + rounding
        low = np.array([a.min() for a in axes])
        high = np.array([a.max() for a in axes])
        return _Structured(cells, (values.xs, values.ys, values.zs), tuple(map(float, reach)),
                           (0.0, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                           (low, high))
    return None


#: Keep every mesh's boxes, as before #720's D7 (for measuring the two against
#: each other); otherwise only a curved geometry's.
_KEEP_BOXES = False


def _keeps_boxes(data):
    """Whether a locator keeps ``data``'s cell boxes: a curved geometry's, whose
    boxes hold the cells' control points, a Bernstein conversion each."""
    return _KEEP_BOXES or getattr(data.geometry.space, "order", 1) != 1


@on_inputs_device
def cached_locator(data):
    """The locator ``data``'s topology keeps (one, at the default density), made
    now if it has none or the one it has does not serve ``data``: another
    geometry, or positions Tack has written since. `probe` and advection use
    it when given no locator, so repeated calls build the bins once."""
    topology = data.topology._current()
    locator = topology._locator
    if locator is None or not locator.serves(data):
        # A geometry of the same positions -- a temporal filter's copy of a step,
        # or a simulation's new arrays over an unchanged mesh -- keeps the bins:
        # building them again was half of a step of pathlines.
        if locator is not None and locator.holds_positions_of(data):
            locator = locator.rebound(data)
        else:
            locator = CellLocator(data)
        topology._locator = locator
    return locator


@tack.kernel
def _differing(a, b, out):
    for i in range(out.shape[0]):
        out[i] = 1 if any(a[i] != b[i]) else 0


def _same_values(a, b, data):
    """Whether position arrays ``a`` and ``b`` (stored or implicit) hold the same
    values, compared on ``data``'s device (NaN never equal)."""
    if a is b:
        return True
    n = arrays.size_of(a)
    if (n != arrays.size_of(b) or arrays.width_of(a) != arrays.width_of(b)
            or arrays.dtype_of(a) != arrays.dtype_of(b)):
        return False
    if not n:
        return True
    with data.device:
        flags = tack.empty((n,), tack.i32)
        _differing(a, b, flags)
        return int(flags.max()) == 0
