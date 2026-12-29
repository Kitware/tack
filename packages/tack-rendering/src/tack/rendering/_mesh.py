# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's field as a volume: the samples along each ray found in the mesh's cells.

The sampler (``MeshSampler``) is the dataset's own cell search and field by cell id
(``tack.dataset.by_id``, advection's): each sample asks ``find_from`` for the cell
holding it, starting from the cell the ray's last sample was in (the march's hint),
then that cell's face neighbours, then the locator's bins. The field is read there
through the cell's shape functions (a point field), as a constant (a cell field), or
through its views (higher orders). A sample no cell holds (outside the mesh, or a
hole in it) shows nothing.

Steps are the march's ``sample_distance`` of the local cell's size, its box's
diagonal over the square root of 3. A sample no cell holds steps the smallest cell
meeting its macrocell, doubling with each such sample in a row up to the median
cell, so a ray crosses a hole (or the space between a curved boundary and the
cells' boxes) in a few searches and comes back into the mesh within a step of
where it starts again. Opacity is given per median cell.

Empty space is skipped by macrocells, each holding the range of the cells whose boxes
meet it, and finer by divided macrocells, where the cells are small enough: a divided
cell no cell's box meets is a hole, and is skipped wherever it is. A cell's range is
its points' (each component's, for a vector field rendered by its magnitude): a bound
of a linear cell, a polyhedron's fan or a constant. A field of a higher order can
overshoot its nodes, so its cells never hide a macrocell by their values.
"""

import math
import time
import warnings

import numpy as np

import tack
from tack import arrays
from tack.dataset import by_id, extract_cells
from tack.dataset.ghosts import Ghosts, masked_marks
from tack.dataset.locator import cached_locator
from tack.rendering._renderer import VolumeRenderer

__all__ = ["MeshRenderer", "MeshSampler", "orderable"]

#: The cell marks a search leaves out (hidden, refined).
_MASKED_CELLS = int(Ghosts.MASKED_CELLS)

#: Beyond any value, for the macrocells' ranges.
HUGE = tack.constant(3.0e38)
#: A cell's size from its box: the diagonal over the square root of 3 (a cube's side).
_SIDE = tack.constant(1.0 / math.sqrt(3.0))
#: How far a cell's box is widened, in macrocells, as it is binned: a sample at a
#: macrocell's face may round into a cell whose box ends on that face.
_PAD = tack.constant(1e-4)


@tack.device_class
class MeshSampler:
    """Holds a mesh's search and field, sampled for the march.

    Parameters
    ----------
    search : device class
        The mesh's cell search (``tack.dataset.by_id.mesh_search``), with
        ``find_from(p, hint)`` and ``ncells``.
    field : device class
        The field by cell id (``tack.dataset.by_id.field_by_id``), with
        ``value(mesh, e, kind, pc, tet)``.
    lo, hi : tack.Array
        Each cell's box (3-vectors, the locator's), its size's measure.
    fine : tack.Array
        Per macrocell the smallest cell meeting it (f32), the step of a sample no
        cell holds.
    grid : dict
        The macrocells, ``{"origin", "size", "dims"}``, in the search's frame.
    cell : float
        The median cell's size, the most a sample no cell holds steps.
    """

    def __init__(self, search, field, lo, hi, fine, grid, cell):
        self.search = search
        self.field = field
        self.lo = lo
        self.hi = hi
        self.fine = fine
        self.ox, self.oy, self.oz = (float(v) for v in grid["origin"])
        self.ix, self.iy, self.iz = (1.0 / float(v) for v in grid["size"])
        self.gx, self.gy, self.gz = (int(v) for v in grid["dims"])
        self.cell = float(cell)

    @tack.func
    def scalar(self, v):
        """The value rendered of the field's value ``v``: itself."""
        return v

    @tack.func
    def size_of(self, e):
        """Cell ``e``'s size: its box's diagonal over the square root of 3."""
        return tack.f32((self.hi[e] - self.lo[e]).norm() * _SIDE)

    @tack.func
    def miss_size(self, p):
        """The smallest cell meeting ``p``'s macrocell, at most the median one: the
        step at ``p`` where no cell holds it, before any doubling."""
        i = min(max(int(floor((p[0] - self.ox) * self.ix)), 0), self.gx - 1)
        j = min(max(int(floor((p[1] - self.oy) * self.iy)), 0), self.gy - 1)
        k = min(max(int(floor((p[2] - self.oz) * self.iz)), 0), self.gz - 1)
        return min(self.fine[i + self.gx * (j + self.gy * k)], self.cell)

    @tack.func
    def sample(self, p, first, stop, hint):
        """The field at ``p``, found from the ray's last cell.

        Parameters
        ----------
        p : vec3
            The point, in the search's frame.
        first, stop : int
            The macrocell's levels, which a mesh does not use.
        hint : int
            The cell the ray's last sample was in; else, negative, one less than
            minus the samples in a row no cell held (-1 for none).

        Returns
        -------
        value : float
            The field's value at ``p`` (0 where no cell holds it).
        size : float
            The size of the cell holding ``p``; else the smallest meeting its
            macrocell, doubled for each sample before it in a row no cell held,
            at most the median cell.
        valid : int
            1 where a cell holds ``p``.
        hint : int
            The cell holding ``p``; else the count of misses, one more.
        """
        # In the mesh's precision: the march's points are f32.
        q = self.lo[0] - self.lo[0] + p
        none = self.search.ncells
        start = none
        misses = 0
        if hint >= 0:
            start = hint
        else:
            misses = -1 - hint
        e, kind, pc, tet = self.search.find_from(q, start)
        value = 0.0
        size = min(self.miss_size(p) * tack.f32(1 << min(misses, 30)), self.cell)
        valid = 0
        out = -2 - misses
        if e < none:
            value = tack.f32(self.scalar(self.field.value(self.search, e, kind, pc, tet)))
            size = self.size_of(e)
            valid = 1
            out = tack.i32(e)
        return value, size, valid, out


@tack.device_class
class _MagnitudeSampler(MeshSampler):
    """``MeshSampler`` of a vector field, rendered by its magnitude."""

    @tack.func
    def scalar(self, v):
        return v.norm()


# -- each cell's range ------------------------------------------------------------------

@tack.kernel
def _point_ranges(cells, values, lows, highs):
    """Each cell's least and greatest point value."""
    for e in range(lows.shape[0]):
        v = values[cells.point_id(e, 0)]
        low = v
        high = v
        for j in range(1, cells.num_points(e)):
            w = values[cells.point_id(e, j)]
            low = min(low, w)
            high = max(high, w)
        lows[e] = tack.f32(max(low, -HUGE))
        highs[e] = tack.f32(min(high, HUGE))


@tack.kernel
def _point_magnitudes(cells, values, lows, highs):
    """Each cell's bounds of a vector field's magnitude: at least the distance from
    zero to the box of its points' components, at most its greatest point's."""
    for e in range(lows.shape[0]):
        v = values[cells.point_id(e, 0)]
        least = v
        most = v
        high = v.norm()
        for j in range(1, cells.num_points(e)):
            w = values[cells.point_id(e, j)]
            least = min(least, w)
            most = max(most, w)
            high = max(high, w.norm())
        zero = v - v
        lows[e] = tack.f32(min(max(zero, least), most).norm())
        highs[e] = tack.f32(min(high, HUGE))


@tack.kernel
def _cell_ranges(values, lows, highs):
    """Each cell's value, its least and greatest."""
    for e in range(lows.shape[0]):
        v = tack.f32(min(max(values[e], -HUGE), HUGE))
        lows[e] = v
        highs[e] = v


@tack.kernel
def _cell_magnitudes(values, lows, highs):
    """Each cell's vector's magnitude, its least and greatest."""
    for e in range(lows.shape[0]):
        v = tack.f32(min(values[e].norm(), HUGE))
        lows[e] = v
        highs[e] = v


# -- the macrocells ---------------------------------------------------------------------

@tack.func
def _span(a, b, origin, inverse, n):
    """The macrocells ``[i0, i1]`` along one axis a box from ``a`` to ``b`` meets."""
    i0 = min(max(int(floor((a - origin) * inverse - _PAD)), 0), n - 1)
    i1 = min(max(int(floor((b - origin) * inverse + _PAD)), 0), n - 1)
    return i0, i1


@tack.kernel
def _macro_ranges(lo, hi, clows, chighs, ox, oy, oz, ix, iy, iz, gx, gy, gz, lows, highs,
                  fine):
    """Per macrocell the range of the cells whose boxes meet it, and its smallest
    cell's size."""
    for e in range(clows.shape[0]):
        a = lo[e]
        b = hi[e]
        size = tack.f32((b - a).norm() * _SIDE)
        i0, i1 = _span(a[0], b[0], ox, ix, gx)
        j0, j1 = _span(a[1], b[1], oy, iy, gy)
        k0, k1 = _span(a[2], b[2], oz, iz, gz)
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    m = i + gx * (j + gy * k)
                    tack.atomic_min(lows, m, clows[e])
                    tack.atomic_max(highs, m, chighs[e])
                    tack.atomic_min(fine, m, size)


@tack.kernel
def _sub_ranges(lo, hi, clows, chighs, index, ox, oy, oz, mx, my, mz, gx, gy, gz, shift,
                lows, highs):
    """Per cell of each divided macrocell (``index``: its place among them, or -1;
    ``1 << shift`` cells along each axis, x fastest) the range of the cells whose
    boxes meet it."""
    for e in range(clows.shape[0]):
        a = lo[e]
        b = hi[e]
        i0, i1 = _span(a[0], b[0], ox, 1.0 / mx, gx)
        j0, j1 = _span(a[1], b[1], oy, 1.0 / my, gy)
        k0, k1 = _span(a[2], b[2], oz, 1.0 / mz, gz)
        across = 1 << shift
        sx = tack.f32(across) / mx
        sy = tack.f32(across) / my
        sz = tack.f32(across) / mz
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    m = i + gx * (j + gy * k)
                    place = index[m]
                    if place >= 0:
                        # From the macrocell's corner.
                        cx = ox + tack.f32(i) * mx
                        cy = oy + tack.f32(j) * my
                        cz = oz + tack.f32(k) * mz
                        si0, si1 = _span(a[0], b[0], cx, sx, across)
                        sj0, sj1 = _span(a[1], b[1], cy, sy, across)
                        sk0, sk1 = _span(a[2], b[2], cz, sz, across)
                        base = place << (3 * shift)
                        for sk in range(sk0, sk1 + 1):
                            for sj in range(sj0, sj1 + 1):
                                for si in range(si0, si1 + 1):
                                    n = base + si + (sj << shift) + (sk << (2 * shift))
                                    tack.atomic_min(lows, n, clows[e])
                                    tack.atomic_max(highs, n, chighs[e])


# -- pieces over regions of their own -----------------------------------------------------

#: Each rank's cell sizes the unit of opacity over ranks samples, at most.
_SIZES = 4096


def _pooled_median(facts):
    """The median of every rank's sizes, from each rank's ``(sample, count, ...)``:
    exact where every rank sent all its sizes, else the sizes' weighted median, each
    sample standing for its rank's count."""
    samples = [(np.asarray(f[0], np.float64), f[1]) for f in facts if f[1]]
    if not samples:
        raise ValueError("a mesh with no cells has no volume to render")
    if all(len(sample) == count for sample, count in samples):
        return float(np.median(np.concatenate([sample for sample, _ in samples])))
    values = np.concatenate([sample for sample, _ in samples])
    weights = np.concatenate([np.full(len(sample), count / len(sample))
                              for sample, count in samples])
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(cumulative, cumulative[-1] / 2),
                                   len(values) - 1)])


def _polyhedral(piece):
    """Whether ``piece`` has polyhedra, which ``redistribute`` does not carry."""
    from tack.dataset.polyhedra import PolyhedralTopology

    topology = piece.topology
    return isinstance(topology, PolyhedralTopology) or getattr(topology, "has_polyhedra",
                                                               False)


def _straight_grids(pieces):
    """Whether ``pieces`` are structured grids of straight geometry on one device,
    which ``piece_set`` takes once their cells are listed."""
    from tack.dataset.spaces import H1
    from tack.dataset.topology import StructuredTopology

    first = pieces[0]
    return all(isinstance(p.topology, StructuredTopology) and isinstance(p.geometry.space, H1)
               and p.geometry.space.order == 1 and p.device == first.device
               for p in pieces)


def _one_mesh(data, pieces, field):
    """Several pieces of one rank as one mesh and its field: joined as advection takes
    them (``piece_set``), a straight curvilinear grid's as hexahedra first, curved
    cells by ``redistribute`` into one region. Polyhedra that cannot be one mesh are
    refused."""
    from tack.dataset.algorithms._piece_set import piece_set
    from tack.dataset.partitioned import PartitionedDataSet

    made = piece_set(data, pieces, [piece.fields[field] for piece in pieces])
    if made is None and _straight_grids(pieces):
        cells = PartitionedDataSet([extract_cells(piece, np.arange(piece.num_cells),
                                                  fields=[field]) for piece in pieces])
        made = piece_set(cells, list(cells), [piece.fields[field] for piece in cells])
    if made is None and not any(_polyhedral(piece) for piece in pieces):
        from tack.dataset import kd_cuts, redistribute

        together = PartitionedDataSet(pieces)
        joined = next(iter(redistribute(together, kd_cuts(together, parts=1), fields=[field])))
        return joined, joined.fields[field]
    if made is None:
        raise ValueError("this rank's pieces are polyhedra that cannot be one mesh; "
                         "render them with mode='redistribute', or merge them")
    return made[0], made[1]


def _owned_marks(data):
    """``data``'s cell marks with its ghost copies (``DUPLICATECELL``) hidden too, so
    each cell is sampled on the rank that owns it alone; else ``masked_marks``."""
    ghosts = data.ghosts
    if ghosts is None or ghosts.cells is None:
        return masked_marks(data)
    cells = ghosts.cells.numpy()
    if not (cells & int(Ghosts.DUPLICATECELL)).any():
        return masked_marks(data)
    hidden = np.where(cells & int(Ghosts.DUPLICATECELL), cells | int(Ghosts.HIDDENCELL), cells)
    with data.device:
        return tack.array(hidden.astype(cells.dtype), ghosts.cells.dtype)


def _owned_box(piece):
    """The box of ``piece``'s own cells (not ``DUPLICATECELL``), in world
    coordinates, as ``(lo, hi)``: a ghost layer reaches into its neighbours'."""
    with piece.device:
        locator = cached_locator(piece)
        locator._boxes()
        lo, hi = locator.lo.numpy().astype(np.float64), locator.hi.numpy().astype(np.float64)
        ghosts = piece.ghosts
        if ghosts is not None and ghosts.cells is not None:
            own = (ghosts.cells.numpy() & int(Ghosts.DUPLICATECELL)) == 0
            if own.any():
                lo, hi = lo[own], hi[own]
    origin = np.asarray(piece.origin, np.float64)
    return lo.min(axis=0) + origin, hi.max(axis=0) + origin


def orderable(boxes, tolerance=1e-6):
    """Planes that order ``boxes`` for any view, if there are any.

    Parameters
    ----------
    boxes : sequence of (numpy.ndarray, numpy.ndarray)
        Each box's ``(lo, hi)`` corners.
    tolerance : float, optional
        How far, of the boxes' whole extent, a box may reach past a plane and
        still lie on its side (default 1e-6): neighbours' boxes share faces.

    Returns
    -------
    tuple or None
        ``(tree, regions)``: the planes as ``_ranks.front_to_back`` reads them
        (``(axis, position, below, above)`` a node, ``-1 - box`` a leaf, node 0
        the root), and each box's region, ``(x0, x1, y0, y1, z0, z1)``, the
        boxes' whole box cut by the planes; or ``None`` where some boxes no
        axis-aligned plane separates.
    """
    los = np.array([np.asarray(b[0], np.float64) for b in boxes])
    his = np.array([np.asarray(b[1], np.float64) for b in boxes])
    whole_lo, whole_hi = los.min(axis=0), his.max(axis=0)
    slack = tolerance * float(np.max(whole_hi - whole_lo))
    tree = []
    regions = [None] * len(boxes)

    def cut(members, lo, hi):
        if len(members) == 1:
            regions[members[0]] = tuple(float(v) for pair in zip(lo, hi) for v in pair)
            return -1 - members[0]
        best = None
        for axis in range(3):
            for c in sorted({*los[members, axis], *his[members, axis]}):
                below = [m for m in members if his[m, axis] <= c + slack]
                above = [m for m in members if los[m, axis] >= c - slack]
                if (below and above and len(below) + len(above) == len(members)
                        and not set(below) & set(above)):
                    score = abs(len(below) - len(above))
                    if best is None or score < best[0]:
                        best = (score, axis, float(c), below, above)
        if best is None:
            return None
        _, axis, c, below, above = best
        node = len(tree)
        tree.append(None)
        upper = hi.copy()
        upper[axis] = c
        lower = lo.copy()
        lower[axis] = c
        first = cut(below, lo, upper)
        second = cut(above, lower, hi) if first is not None else None
        if second is None:
            return None
        tree[node] = (axis, c, first, second)
        return node

    if cut(list(range(len(boxes))), whole_lo, whole_hi) is None:
        return None
    return tree, regions


class MeshRenderer(VolumeRenderer):
    """Renders a mesh's field as a volume.

    Each sample is found in the mesh's cells by the dataset's cell search,
    starting from the cell the ray's last sample was in, and the field is read
    there; steps follow the local cell's size.

    Parameters
    ----------
    data : tack.dataset.DataSet or tack.dataset.PartitionedDataSet
        The mesh: unstructured cells of any 3D shape, polyhedra, a structured
        grid, or a curved geometry; or its pieces, in one process (see Notes).
    field : str
        Name of a point or cell field, of any order the dataset reads by cell
        id; a vector field is rendered by its magnitude.
    macrocells : int, optional
        Number of macrocells along the bounds' longest axis (default 128).
    mode : str, optional
        Over MPI ranks: ``"redistribute"`` (default), the cells moved into a
        region a rank and the pictures composited in order; or ``"fragments"``,
        the cells left where they are and each ray's stretches in each rank's
        cells composited by depth (see Notes). In one process, either is the
        same.

    Raises
    ------
    ValueError
        If the mesh has no cells, or its cells are not solids; or if pieces
        that cannot be one mesh cannot be cut apart by planes either; or
        ``mode`` is neither; or, with ``"fragments"``, a rank's pieces are
        polyhedra that cannot be one mesh.
    TypeError
        If the cell search cannot serve the mesh, or the field cannot be read
        by cell id.
    NotImplementedError
        Over MPI ranks, for polyhedra, curved geometry or fields of a higher
        order, which ``redistribute`` does not carry yet (#700).

    Notes
    -----
    Opacity is given per median cell (``unit_distance`` of them); a cell's
    size is its box's diagonal over the square root of 3. Hidden and refined
    cells (``tack.dataset.ghosts``) hold no samples.

    Pieces in one process are rendered as one mesh where advection takes them
    as one (``piece_set``: unstructured cells of straight geometry, on one
    device), a ray crossing from piece to piece within a launch, each ghost
    cell drawn once, by the piece that owns it. Structured grids of straight
    geometry are listed as unstructured hexahedra first (``extract_cells``, a
    copy of their cells), since a curvilinear grid's pieces, cut by index
    ranges, overlap in space; curved cells and fields of higher orders are
    joined by ``redistribute`` into one region. Polyhedra are each
    rendered over a region of their own, the regions the leaves of planes that
    cut no piece's own cells' box (``orderable``), and the pictures composited
    front to back; the opacity's unit and the value range are all the
    pieces'. Pieces no such planes separate are refused.

    Over MPI ranks every rank makes it together. The cells are redistributed
    into a region a rank (``tack.dataset.redistribute``): the planes of the
    ranks' own cells' boxes where there are such (``orderable``: the cells
    stay where they are, but for copies across a plane), else a kd tree of the
    cells' centres (``kd_cuts``). Each rank renders its region, its rays
    clipped to it, and the pictures are composited on rank 0 in the tree's
    order for the view (``render`` gives the picture there, ``None``
    elsewhere); the unit of opacity and the value range are every rank's.
    ``cuts`` holds the regions, so that geometry drawn with the volume can be
    distributed with them.

    With ``mode="fragments"`` nothing moves: each rank renders its own cells
    where they are (its pieces joined as one mesh, ghost cells left to the rank
    that owns them) over the whole view, recording each stretch a ray spends in
    them as a fragment, its near and far depths and its colour over it
    (``FragmentRecord``, at most 8 a ray, more joined into the last and
    counted in ``overflow``); a stretch ends where a sample finds no cell of
    the rank's, or where the ray skips space its macrocells show empty. The
    fragments of every rank are merged by depth a pixel and blended front to
    back (``composite_reentrant``). For data too large to move, or that
    changes every frame; a fragment's ends are as exact as a step.
    """

    def __init__(self, data, field, macrocells=128, mode="redistribute"):
        from tack.dataset.partitioned import PartitionedDataSet

        if mode not in ("redistribute", "fragments"):
            raise ValueError(f"mode is 'redistribute' or 'fragments', not {mode!r}")
        #: How the pieces over ranks are composited (``"redistribute"``, ``"fragments"``).
        self.mode = mode
        #: Pieces rendered each over its region (``_by_regions``), or None.
        self._parts = None
        self.region = None
        #: Fragments over ranks: how many stretches joined the last past the cap.
        self.overflow = 0
        if isinstance(data, PartitionedDataSet):
            if data.world.size > 1:
                if mode == "fragments":
                    self._fragments_over_ranks(data, field, macrocells)
                else:
                    self._over_ranks(data, field, macrocells)
                return
            pieces = [piece for piece in data if piece.num_cells]
            if not pieces:
                raise ValueError("a mesh with no cells has no volume to render")
            if len(pieces) > 1:
                from tack.dataset.algorithms._piece_set import piece_set

                made = piece_set(data, pieces, [piece.fields[field] for piece in pieces])
                if made is None and _straight_grids(pieces):
                    # A curvilinear grid's pieces, cut by index ranges, overlap in space
                    # (the blunt fin's): as unstructured hexahedra they are one mesh.
                    cells = PartitionedDataSet([
                        extract_cells(piece, np.arange(piece.num_cells), fields=[field])
                        for piece in pieces])
                    pieces = list(cells)
                    made = piece_set(cells, pieces, [piece.fields[field] for piece in pieces])
                if made is None and not any(_polyhedral(piece) for piece in pieces):
                    # Curved cells and fields of higher orders: the pieces' own cells
                    # redistributed into one region are one mesh, nodes and all.
                    from tack.dataset import kd_cuts, redistribute

                    together = PartitionedDataSet(pieces)
                    joined = next(iter(redistribute(together, kd_cuts(together, parts=1),
                                                    fields=[field])))
                    self.pieces = "one mesh"
                    self._build(joined, joined.fields[field], field, macrocells)
                    return
                if made is None:
                    self._by_regions(pieces, field, macrocells)
                    return
                #: How the pieces are rendered: as one mesh, or each over its region.
                self.pieces = "one mesh"
                self._build(made[0], made[1], field, macrocells)
                return
            data = pieces[0]
        self.pieces = None
        self._build(data, data.fields[field], field, macrocells)

    def _build(self, data, source, field, macrocells, marks=None):
        """The renderer of ``data``'s field ``source`` (named ``field``), its cells'
        marks ``marks`` (by default ``masked_marks``'s)."""
        if data.num_cells == 0:
            raise ValueError("a mesh with no cells has no volume to render")
        if data.topology.dimension != 3:
            raise ValueError(f"a volume is rendered from solid cells, not cells of "
                             f"dimension {data.topology.dimension}")
        self.data = data
        self.name = field
        device = data.device
        with device:
            locator = cached_locator(data)
            if marks is None:
                marks = masked_marks(data)
            search = by_id.mesh_search(data, locator, neighbors=True, marks=marks)
            if search is None:
                raise TypeError("the cell search cannot serve this mesh's cells or geometry")
            values = by_id.field_by_id(data, source)
            if values is None:
                raise TypeError(f"field {field!r} cannot be read by cell id")
            vector = bool(getattr(arrays.materialize(source.values), "_vector_n", None))
            count = data.num_cells
            clows = tack.empty((count,), tack.f32)
            chighs = tack.empty((count,), tack.f32)
            #: Whether the cells' ranges bound the field (a higher order's may not).
            self.bounded = True
            if isinstance(values, by_id._PointValues):
                (_point_magnitudes if vector else _point_ranges)(search.cells, values.values,
                                                                 clows, chighs)
            elif isinstance(values, by_id._CellValues):
                (_cell_magnitudes if vector else _cell_ranges)(values.values, clows, chighs)
            else:
                self.bounded = False
                clows.fill(-3.0e38)
                chighs.fill(3.0e38)
            # A grid's search finds cells by arithmetic and keeps no boxes.
            locator._boxes()
            lo, hi = locator.lo, locator.hi
            low = np.min(lo.numpy(), axis=0).astype(np.float64)
            high = np.max(hi.numpy(), axis=0).astype(np.float64)
            sizes = np.linalg.norm(hi.numpy() - lo.numpy(), axis=1) / math.sqrt(3.0)
            # The unit, the finest cell and the range are those of the cells a sample
            # can reach: pieces joined as one mesh keep their ghost copies, hidden.
            reached = (np.ones(count, bool) if marks is None
                       else (marks.numpy() & _MASKED_CELLS) == 0)
            if not reached.any():
                raise ValueError("every cell of the mesh is hidden: no volume to render")
            sizes = sizes[reached]
            cell = float(np.median(sizes))
            finest = float(sizes[sizes > 0].min()) if (sizes > 0).any() else cell
            span = np.maximum(high - low, 1e-30)
            side = float(span.max()) / int(macrocells) * (1 + 1e-6)
            dims = tuple(int(v) for v in np.maximum(np.ceil(span / side - 1e-9), 1))
            grid = {"origin": tuple(float(v) for v in low), "size": (side,) * 3,
                    "dims": dims}
            total = int(np.prod(dims))
            lows = tack.full((total,), 3.0e38, tack.f32)
            highs = tack.full((total,), -3.0e38, tack.f32)
            fine = tack.full((total,), 3.0e38, tack.f32)
            _macro_ranges(lo, hi, clows, chighs, *grid["origin"], *(1.0 / side,) * 3, *dims,
                          lows, highs, fine)
            if self.bounded:
                value_range = (float(clows.numpy()[reached].min()),
                               float(chighs.numpy()[reached].max()))
            else:
                host = arrays.materialize(source.values).numpy()
                host = np.linalg.norm(host, axis=-1) if vector else host
                value_range = (float(host.min()), float(host.max()))
            sampler = (_MagnitudeSampler if vector else MeshSampler)(search, values, lo, hi,
                                                                     fine, grid, cell)
        origin = tuple(float(v) for v in data.origin)
        bounds = tuple(float(v) for pair in zip(low + origin, high + origin) for v in pair)
        VolumeRenderer.__init__(self, sampler, bounds, cell, grid, lows, highs,
                                value_range=value_range, device=device,
                                sample_origin=origin)
        #: The smallest cell, which bounds a ray's steps.
        self.finest = finest
        self._cells = (lo, hi, clows, chighs, fine)
        self._divided = {}

    def _over_ranks(self, data, field, macrocells):
        """This rank's region of ``data``'s cells, redistributed, and the renderer of
        it, its unit and range every rank's."""
        from tack import communication as tc
        from tack.dataset import Cuts, kd_cuts, redistribute

        world = data.world
        pieces = [piece for piece in data if piece.num_cells]
        device = pieces[0].device if pieces else tack.get_default_device()
        blocks = tc.Blocks([device], world)
        me = blocks.local.start
        mine = None
        if pieces:
            boxes = [_owned_box(piece) for piece in pieces]
            mine = (np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0))
        every = blocks.all_gather({me: mine})
        found = orderable(every) if all(box is not None for box in every) else None
        cuts = Cuts(*found) if found is not None else kd_cuts(data)
        #: The regions the cells were redistributed into, one a rank, in world
        #: coordinates, and the planes between them (``tack.dataset.Cuts``).
        self.cuts = cuts
        local = next(iter(redistribute(data, cuts, fields=[field])))
        self._empty = local.num_cells == 0 or (
            local.ghosts is not None
            and ((local.ghosts.cells.numpy() & _MASKED_CELLS) != 0).all())
        if not self._empty:
            self._build(local, local.fields[field], field, macrocells)
        else:
            self.data, self.name, self.device = local, field, device
            self.timings, self.truncated, self.interrupted, self._rate = {}, 0, False, None
        self._every_ranks(blocks, local)
        region = cuts.regions[world.rank]
        whole = np.array(cuts.regions)
        domain_hi = whole[:, 1::2].max(axis=0)
        self.world = world
        self.region, self.regions, self.tree = region, list(cuts.regions), cuts.tree
        self._lattice = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        # The rays run through this rank's region alone, so the regions' pictures
        # cover disjoint stretches of every ray.
        self.bounds = self.extent = tuple(float(v) for v in region)
        # A ray in a plane between regions belongs to the upper one.
        self._open_upper = sum(1 << a for a in range(3) if region[2 * a + 1] < domain_hi[a])
        self.pieces = "over ranks"

    def _every_ranks(self, blocks, local):
        """Every rank's unit of opacity (the median of the cells every rank owns),
        finest cell and range, from this rank's ``local`` cells (collective)."""
        me = blocks.local.start
        sizes = np.zeros(0)
        if not self._empty:
            lo, hi = self._cells[0].numpy(), self._cells[1].numpy()
            marks = (local.ghosts.cells.numpy() if local.ghosts is not None
                     and local.ghosts.cells is not None else None)
            own = (np.ones(len(lo), bool) if marks is None else
                   (marks & (_MASKED_CELLS | int(Ghosts.DUPLICATECELL))) == 0)
            sizes = np.sort(np.linalg.norm(hi[own] - lo[own], axis=1) / math.sqrt(3.0))
        picked = sizes[np.linspace(0, len(sizes) - 1, min(_SIZES, len(sizes))).astype(int)] \
            if len(sizes) else sizes
        facts = blocks.all_gather({me: (picked, len(sizes), None if self._empty else (
            self.finest, *self.range))})
        self.cell = _pooled_median(facts)
        known = [f[2] for f in facts if f[2] is not None]
        if not known:
            raise ValueError("a mesh with no cells has no volume to render")
        self.finest = float(min(f[0] for f in known))
        self.range = (float(min(f[1] for f in known)), float(max(f[2] for f in known)))

    def _fragments_over_ranks(self, data, field, macrocells):
        """This rank's own cells where they are, ghosts hidden, and the renderer of
        them, its unit and range every rank's; the pictures composite as fragments."""
        from tack import communication as tc

        world = data.world
        pieces = [piece for piece in data if piece.num_cells]
        device = pieces[0].device if pieces else tack.get_default_device()
        blocks = tc.Blocks([device], world)
        local, source, marks = None, None, None

        def joined():
            if not pieces:
                return None, None
            if len(pieces) == 1:
                return pieces[0], pieces[0].fields[field]
            return _one_mesh(data, pieces, field)

        from tack.dataset.partitioned import _agreed, _attempt

        made, error, said = _attempt(joined)
        _agreed(world._allgather(said), error)
        local, source = made
        if local is not None:
            marks = _owned_marks(local)
        self._empty = local is None or (
            marks is not None and ((marks.numpy() & _MASKED_CELLS) != 0).all())
        if not self._empty:
            self._build(local, source, field, macrocells, marks=marks)
        else:
            self.data, self.name, self.device = local, field, device
            self.timings, self.truncated, self.interrupted, self._rate = {}, 0, False, None
            self.bounds = self.extent = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._every_ranks(blocks, local)
        self.world = world
        self.pieces = "fragments over ranks"
        #: The last march's fragments (``FragmentRecord``), over ranks.
        self._fragments = None

    def _over_ranks_path(self):
        return (self.mode == "fragments" and getattr(self, "world", None) is not None \
            and self.world.size > 1) or VolumeRenderer._over_ranks_path(self)

    def _record(self, count):
        if self.pieces != "fragments over ranks" or self._empty:
            return None
        from tack.rendering._march import FragmentRecord

        with self.device:
            self._fragments = FragmentRecord.made(count, self.sample_origin)
        return self._fragments

    def _composited(self, view, size, picture, final=True):
        if self.pieces != "fragments over ranks":
            return VolumeRenderer._composited(self, view, size, picture, final)
        from tack.rendering._compositor import composite_reentrant
        from tack.rendering._ranks import screen_rect

        t = time.perf_counter()
        pieces = []
        if not self._empty and self._fragments is not None:
            pieces = [(self._fragments, screen_rect(view, size, self.bounds))]
        stats = {}
        out = composite_reentrant(self.world, pieces, size, self.device, stats=stats,
                                  tidy=final)
        if final and self._fragments is not None:
            self.overflow = int(self._fragments.overflow.numpy()[0])
            if self.overflow:
                warnings.warn(f"{self.overflow} stretches of rays joined the last of their "
                              f"{self._fragments.CAP} fragments: where another rank's lay "
                              "between, the picture is approximate", RuntimeWarning,
                              stacklevel=4)
        self.timings["composite_ms"] = 1000 * (time.perf_counter() - t)
        self.timings["composite"] = stats
        return out

    def _march(self, view, size, table, lo, hi, depth, sample_distance, unit_distance,
               min_step, jitter, divide, region, budget=None, round_ms=None, stop=None,
               deadline=None, between=None):
        if getattr(self, "_empty", False):
            # A region no cell reaches draws nothing, but still composites.
            w, h = (int(v) for v in size)
            with self.device:
                out = tack.zeros((w * h,), tack.vec4(tack.f32))
            self.timings = {"rays_ms": 0.0, "march_ms": 0.0, "rounds": 0, "rounds_ms": []}
            self.truncated, self.interrupted = 0, False
            return out
        return VolumeRenderer._march(self, view, size, table, lo, hi, depth, sample_distance,
                                     unit_distance, min_step, jitter, divide, region, budget,
                                     round_ms, stop, deadline, between)

    def _by_regions(self, pieces, field, macrocells):
        """Each piece its own renderer, over its region of ``orderable``'s planes,
        with every piece's opacity unit and value range."""
        boxes = [_owned_box(piece) for piece in pieces]
        found = orderable(boxes)
        if found is None:
            raise ValueError(
                "these pieces cannot be one mesh (polyhedra or curved cells), and no "
                "planes cut them apart without cutting a piece's own cells: render them "
                "merged (merge_pieces), or each alone")
        self._tree, regions = found
        parts = [MeshRenderer(piece, field, macrocells) for piece in pieces]
        cell = float(np.median([part.cell for part in parts]))
        for part in parts:
            # One unit of opacity, whichever piece a stretch of a ray is in.
            part.cell = cell
        self._parts = list(zip(parts, regions))
        self.pieces = "by regions"
        self.data = None
        self.name = field
        self.cell = cell
        self.finest = min(part.finest for part in parts)
        self.range = (min(part.range[0] for part in parts),
                      max(part.range[1] for part in parts))
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        self.bounds = self.extent = tuple(float(v) for pair in zip(lo, hi) for v in pair)
        self.device = pieces[0].device
        self.region = None
        self.timings = {}
        self.truncated = 0
        self.interrupted = False
        self._rate = None

    def render(self, view, size, table, lo=None, hi=None, depth=None, **options):
        """As ``VolumeRenderer.render``; pieces rendered each over its region are
        composited front to back for ``view``, and ``stop`` giving one up gives up
        the rest."""
        if self._parts is None:
            return VolumeRenderer.render(self, view, size, table, lo, hi, depth, **options)
        from tack.rendering._ranks import front_to_back

        lo = self.range[0] if lo is None else lo
        hi = self.range[1] if hi is None else hi
        asked = options.pop("region", None)
        deadline_ms = options.pop("deadline_ms", None)
        progress = options.pop("progress", None)
        started = time.perf_counter()
        w, h = (int(v) for v in size)
        picture = np.zeros((h, w, 4), np.float32)
        timings = {}
        self.truncated = 0
        self.interrupted = False
        for index in front_to_back(self._tree, view, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)):
            part, region = self._parts[index]
            if asked is not None:
                region = tuple(max(a, b) if i % 2 == 0 else min(a, b)
                               for i, (a, b) in enumerate(zip(region, asked)))
                if any(region[2 * a] >= region[2 * a + 1] for a in range(3)):
                    continue
            if deadline_ms is not None:
                # What is left of the frame's time, for this piece and the rest.
                options["deadline_ms"] = max(
                    deadline_ms - 1000 * (time.perf_counter() - started), 0.0)
            if progress is not None:
                options["progress"] = (lambda fragment, so_far=picture:
                                       progress(so_far + (1.0 - so_far[..., 3:]) * fragment))
            fragment = part.render(view, size, table, lo, hi, depth, region=region, **options)
            # Front to back, premultiplied: what is behind shows through what is not
            # yet opaque.
            picture += (1.0 - picture[..., 3:]) * fragment
            for key, value in part.timings.items():
                if key != "rounds_ms":
                    timings[key] = timings.get(key, 0) + value
            self.truncated += part.truncated
            if part.interrupted:
                self.interrupted = True
                break
        self.timings = timings
        return picture

    def render_over(self, frame, view, size, table, lo=None, hi=None, depth=None, **options):
        """As ``VolumeRenderer.render_over``."""
        if self._parts is None:
            return VolumeRenderer.render_over(self, frame, view, size, table, lo, hi, depth,
                                              **options)
        from tack.rendering._renderer import _frame_shape, blend

        if options.pop("geometry_first", False):
            raise ValueError("geometry_first composites the ranks' geometry; this is one "
                             "process")
        _frame_shape("the frame", frame, size, 4)
        return blend(frame, self.render(view, size, table, lo, hi, depth, **options))

    def divided(self, shift):
        """Divides the macrocells whose smallest cell is at most half a divided
        cell; a divided cell no cell's box meets is empty, skipped wherever a
        ray meets it.

        Parameters
        ----------
        shift : int
            The division's power of two.

        Returns
        -------
        dict or None
            As ``VolumeRenderer.divided``.
        """
        if shift not in self._divided:
            lo, hi, clows, chighs, fine = self._cells
            width = min(self.grid["size"]) / (1 << shift)
            met = (self.lows.numpy() <= self.highs.numpy())
            small = fine.numpy() <= width * (1 + 1e-6) / 2
            chosen = np.flatnonzero(met & small)[:(1 << 17) - 1]
            if not len(chosen):
                self._divided[shift] = None
                return None
            index = np.full(len(met), -1, np.int32)
            index[chosen] = np.arange(len(chosen), dtype=np.int32)
            count = len(chosen) << (3 * shift)
            with self.device:
                sub_lows = tack.full((count,), 3.0e38, tack.f32)
                sub_highs = tack.full((count,), -3.0e38, tack.f32)
                _sub_ranges(lo, hi, clows, chighs, tack.array(index), *self.grid["origin"],
                            *self.grid["size"], *self.grid["dims"], int(shift), sub_lows,
                            sub_highs)
            self._divided[shift] = {"index": index, "lows": sub_lows, "highs": sub_highs,
                                    "shift": int(shift), "count": len(chosen)}
        return self._divided[shift]
