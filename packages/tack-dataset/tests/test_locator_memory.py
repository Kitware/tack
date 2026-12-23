# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The cell locator's memory (#720, D7 of ``docs/design/plans/filters-memory.md``).

Its bins are built by counting: each leaf's cells counted, the counts scanned, the
cells written and each leaf's put in increasing id, nothing kept per entry but the
cell and nothing per cell at all, the cells' boxes read from their points. The leaves must hold the cells the sort over
(leaf, cell) keys gave them (``_entries``, that build's kernel, kept here as the
oracle). Cells' boxes are kept only for a curved geometry: elsewhere a search
takes a cell's box from its points where it tries it, which must find what the
kept boxes do, bit for bit (``_KEEP_BOXES``). A topology's locator is counted by
``tack.memory_info`` and freed by ``release_locator()``.
"""

import gc

import numpy as np
import pytest
from test_curved_advection import _mesh
from test_mixed_cells import _as_mixed, _hexes

import tack
import tack.dataset as td
from tack.dataset import locator as L
from tack.dataset.by_id import _leaf, _span
from tack.dataset.locator import CellLocator, cached_locator

pytestmark = pytest.mark.quick      # the inner-loop set; see CLAUDE.md, Tests


def _bits(a):
    return np.asarray(a).view(np.uint8)


def _jittered(data, dtype=tack.f32, seed=4):
    x = data.positions().astype(np.float64)
    rng = np.random.default_rng(seed)
    x = x + rng.uniform(-0.2, 0.2, x.shape) * np.ptp(x, axis=0).max() / 40
    return td.DataSet(data.topology, tack.array(x.astype(dtype.numpy_dtype), tack.vec3(dtype)))


def _triangles(nx=7, ny=6):
    """Two triangles a square of an ``nx`` by ``ny`` grid of points, jittered."""
    x, y = np.meshgrid(np.arange(nx) * 0.3, np.arange(ny) * 0.25)
    pts = np.c_[x.ravel(), y.ravel(), np.zeros(nx * ny)]
    pts[:, :2] += np.random.default_rng(6).uniform(-0.04, 0.04, (nx * ny, 2))
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            tris += [a, b, c, a, c, d]
    n = len(tris) // 3
    topology = td.UnstructuredTopology(np.full(n, 5, np.uint8), np.arange(0, 3 * n + 1, 3),
                                       np.array(tris), num_points=len(pts))
    return td.DataSet(topology, tack.array(pts.astype(np.float32), tack.vec3(tack.f32)))


def _real():
    """f64 where the default device has it, else f32 (Metal)."""
    return tack.f64 if tack.get_default_device()._backend.supports_f64 else tack.f32


def _f64():
    """f64, the test skipped where the default device has none (Metal)."""
    if not tack.get_default_device()._backend.supports_f64:
        pytest.skip("the device has no f64")
    return tack.f64


def _hexes_beside_polyhedra():
    """``_hexes`` jittered, a third of its cells polyhedra. ``_hexes`` gives f64
    points, which a device without f64 cannot hold: it is made on the CPU and its
    topology made again on the default device, its points in ``_real()``."""
    with tack.device("cpu"):
        base = _hexes((5, 4, 4))
    t = base.topology
    shaped = td.DataSet(td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(),
                                                t.connectivity.numpy(),
                                                num_points=t.num_points),
                        tack.array(base.positions(), tack.vec3(_real())))
    hexes = _jittered(shaped, _real())
    return _as_mixed(hexes, list(range(0, hexes.num_cells, 3)))


def _cube():
    return td.uniform_grid((7, 6, 5), spacing=(0.3, 0.25, 0.2))


def _clipped():
    clipped = td.clip(_jittered(_cube()), td.Plane((0.9, 0.6, 0.4), (1.0, 0.7, 0.4)))
    return td.DataSet(clipped.topology, clipped.geometry.values)


#: Each mesh, made when a test asks for it (not at collection, on a device the
#: test has not chosen).
_MESHES = {
    "tetrahedra": lambda: _jittered(td.tetrahedralize(_cube())),
    "tetrahedra f64": lambda: _jittered(td.tetrahedralize(_cube()), _f64()),
    "curvilinear": lambda: _jittered(_cube()),
    "image": _cube,
    "mixed shapes": _clipped,
    "polyhedra": lambda: _jittered(td.as_polyhedra(td.tetrahedralize(
        td.uniform_grid((4, 4, 3), spacing=(0.3, 0.25, 0.2))))),
    "polyhedra beside shapes": _hexes_beside_polyhedra,
    "triangles": _triangles,
    "polygons": lambda: td.as_polygons(td.uniform_grid((6, 5))),
}

_NAMES = list(_MESHES)


def _points(data, n=600, seed=5):
    x = data.positions().astype(np.float64)
    lo, hi = x.min(axis=0), x.max(axis=0)
    rng = np.random.default_rng(seed)
    points = np.r_[lo + rng.uniform(-0.05, 1.05, (n, 3)) * (hi - lo), x]
    if data.topology.dimension == 2:
        points[:, 2] = x[0, 2]
    return points


# ── The bins ────────────────────────────────────────────────────────

@tack.kernel
def _per_cell(lo, hi, ox, oy, oz, ix, iy, iz, nx, ny, nz, dims, tolerance, counts):
    # The leaves each cell's box, widened by its tolerance, overlaps.
    for e in range(counts.shape[0]):
        a = lo[e]
        b = hi[e]
        slack = tolerance * (b - a).norm()
        fi0, fi1, i0, i1 = _span(a[0] - slack, b[0] + slack, ox, ix, nx)
        fj0, fj1, j0, j1 = _span(a[1] - slack, b[1] + slack, oy, iy, ny)
        fk0, fk1, k0, k1 = _span(a[2] - slack, b[2] + slack, oz, iz, nz)
        total = tack.i64(0)
        for k in range(k0, k1 + 1):
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    c = 3 * (i + nx * (j + ny * k))
                    total += ((_leaf(fi1, i, dims[c]) - _leaf(fi0, i, dims[c]) + 1)
                              * (_leaf(fj1, j, dims[c + 1]) - _leaf(fj0, j, dims[c + 1]) + 1)
                              * (_leaf(fk1, k, dims[c + 2]) - _leaf(fk0, k, dims[c + 2]) + 1))
        counts[e] = total


@tack.kernel
def _entries(lo, hi, ox, oy, oz, ix, iy, iz, nx, ny, nz, dims, leaf_starts, tolerance,
             starts, keys, cells):
    # Each cell's (leaf, cell) entries, as the build before counting wrote them.
    for e in range(starts.shape[0]):
        a = lo[e]
        b = hi[e]
        slack = tolerance * (b - a).norm()
        fi0, fi1, i0, i1 = _span(a[0] - slack, b[0] + slack, ox, ix, nx)
        fj0, fj1, j0, j1 = _span(a[1] - slack, b[1] + slack, oy, iy, ny)
        fk0, fk1, k0, k1 = _span(a[2] - slack, b[2] + slack, oz, iz, nz)
        at = starts[e]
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
                                keys[at] = first + li + lx * (lj + ly * lk)
                                cells[at] = e
                                at += 1


def _sorted_entries(locator):
    """The bins as the sort over (leaf, cell) keys made them: ``(leaf, cell)`` pairs
    in order."""
    lo, hi = locator._made_boxes()
    dims, leaf_starts = locator.leaves()
    n = locator.data.num_cells
    grid = locator._coarse_grid()
    per_cell = tack.empty((n,), tack.i64)
    _per_cell(lo, hi, *grid, dims, L._TOLERANCE, per_cell)
    counts = per_cell.numpy()
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    total = int(counts.sum())
    keys = tack.empty((total,), tack.i64)
    cells = tack.empty((total,), tack.i64)
    _entries(lo, hi, *grid, dims, leaf_starts, L._TOLERANCE, tack.array(starts), keys, cells)
    keys, cells = keys.numpy(), cells.numpy()
    order = np.lexsort((cells, keys))
    return keys[order], cells[order]


@pytest.mark.parametrize("levels", [2, 1])
@pytest.mark.parametrize("name", _NAMES)
def test_each_leaf_holds_the_cells_the_sort_gave_it_in_increasing_id(backend, name, levels):
    data = _MESHES[name]()
    locator = CellLocator(data, levels=levels)
    offsets, cells = (a.numpy() for a in locator.cell_bins())
    keys, expected = _sorted_entries(locator)
    nleaves = len(offsets) - 1
    np.testing.assert_array_equal(offsets, np.searchsorted(keys, np.arange(nleaves + 1)))
    np.testing.assert_array_equal(cells, expected)        # each leaf in increasing id
    ids = np.int64 if data.id_dtype == tack.i64 else np.int32    # i64 under --ids=i64
    assert offsets.dtype == ids and cells.dtype == ids


def test_large_leaves_are_sorted_too(backend):
    """Leaves past insertion's size go by heapsort: here every leaf past 16."""
    rng = np.random.default_rng(1)
    sizes = rng.integers(0, 300, 200)
    sizes[:3] = (0, 1, 17)
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int32)
    cells = np.concatenate([rng.permutation(10_000)[:s] for s in sizes]).astype(np.int32)
    out = tack.array(cells)
    L._sort_leaves(tack.array(offsets), out, len(sizes), 0)
    got = out.numpy()
    for b in range(len(sizes)):
        leaf = slice(offsets[b], offsets[b + 1])
        np.testing.assert_array_equal(got[leaf], np.sort(cells[leaf]))


# ── Boxes from the cells' points ────────────────────────────────────

def _finds(data, points, levels, hidden):
    out = []
    locator = CellLocator(data, levels=levels)
    for query in (points[:5], points):                   # from the cells, then the bins
        found = locator.find(query, hidden=hidden)
        out += [found.cells.numpy(), found.pcs.numpy()]
        if found.tets is not None:
            out.append(found.tets.numpy())
    out.append(locator._find_holding(points, hidden=hidden)[1].numpy())
    return out, locator


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("name", _NAMES)
def test_boxes_from_the_points_find_what_kept_boxes_do(backend, name, masked, monkeypatch):
    data = _MESHES[name]()
    points = _points(data)
    hidden = None
    if masked:
        marks = np.zeros(data.num_cells, np.uint8)
        marks[np.random.default_rng(3).random(data.num_cells) < 0.2] = td.Ghosts.HIDDENCELL
        hidden = tack.array(marks)
    for levels in (2, 1):
        got, locator = _finds(data, points, levels, hidden)
        assert locator.lo is None
        monkeypatch.setattr(L, "_KEEP_BOXES", True)
        expected, kept = _finds(data, points, levels, hidden)
        monkeypatch.setattr(L, "_KEEP_BOXES", False)
        assert kept.lo is not None
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(_bits(a), _bits(b))


def test_advection_without_kept_boxes_takes_the_same_paths(backend, monkeypatch):
    data = _jittered(td.tetrahedralize(td.uniform_grid((7, 6, 5), spacing=(0.3, 0.25, 0.2))))
    x = data.positions().astype(np.float64)
    v = np.c_[-(x[:, 1] - 0.6), x[:, 0] - 0.7, 0.3 + 0.1 * np.sin(x[:, 0])]
    data.fields["v"] = td.Field(td.H1(data), tack.array(v.astype(np.float32), tack.vec3(tack.f32)))
    seeds = np.random.default_rng(2).uniform(0.3, 0.9, (20, 3)) * np.array([1.8, 1.25, 0.8])

    def paths():
        data.topology.release_locator()
        lines = td.streamlines(data, "v", seeds, 0.02, 40, step_unit="length")
        walked = td.advect(data, "v", seeds, 0.02, 40, step_unit="length", neighbors=True)
        return [lines.positions(), walked.positions()]

    got = paths()
    monkeypatch.setattr(L, "_KEEP_BOXES", True)
    expected = paths()
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(_bits(a), _bits(b))


def test_a_curved_geometry_keeps_its_boxes(f64_backend):
    """A curved cell's box holds its control points, a Bernstein conversion: kept."""
    data = _mesh("tetrahedra", 2)
    locator = cached_locator(data)
    assert locator.lo is not None and locator.lo.shape[0] == data.num_cells
    found = locator.find(_points(data, 50))
    assert (found.cells.numpy() >= 0).any()


# ── Counted and freed ───────────────────────────────────────────────

def _live():
    gc.collect()
    tack.sync()
    return tack.memory_info().live


def _slack():
    """Bytes the counts may differ by: in debug mode a launch's bounds-check arrays
    (a thread's extents) stay live, sized by the last kernel's arguments."""
    from tack.runtime import dispatch

    return 16 * 1024 if dispatch._debug else 0


def test_the_locator_is_counted_and_released(backend):
    data = td.tetrahedralize(td.uniform_grid((16, 15, 14), dtype=tack.f32))
    data.topology.groups()
    warm = cached_locator(td.DataSet(data.topology, tack.array(
        data.positions(), tack.vec3(tack.f32))))          # compiled before counting
    warm.find(_points(data, 50))
    data.topology.release_locator()
    del warm
    before = _live()
    tack.reset_peak_memory()
    locator = cached_locator(data)
    offsets, cells = locator.cell_bins()
    peak = tack.memory_info().peak - before
    kept = _live() - before
    assert locator.lo is None and abs(kept - locator.nbytes) <= _slack()
    assert locator.nbytes == offsets.nbytes + cells.nbytes + sum(
        a.nbytes for a in locator.leaves())
    # The build's peak: what it keeps and a count a leaf; no boxes, read from the
    # cells' points where they are needed, nor anything per entry or per cell.
    assert peak - kept <= 4 * (offsets.shape[0] - 1) + 64 * 1024 + _slack()
    td.probe(data, _points(data, 200))
    # A probe keeps nothing else but its search's few stand-ins (a byte, an id, a box).
    assert _live() - before - kept < 64 + _slack()
    assert data.topology.release_locator() is data.topology
    del locator, offsets, cells
    assert abs(_live() - before) <= _slack()
    assert data.topology._locator is None
