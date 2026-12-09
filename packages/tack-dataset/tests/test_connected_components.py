# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Connected components: cells connected through shared points, on one dataset and
across the pieces of a partitioned one.

On one dataset the regions are VTK's ``vtkConnectivityFilter``'s (all regions,
colored), numbered alike. Across pieces each copy of a cell gets one region,
the partition is the whole's, and with the whole's global ids on the pieces
the numbering is the whole's too, in one process and across MPI ranks
(``_connected_components_mpi.py``).
"""

import os
import types

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import Ghosts
from tack.runtime import dispatch
from tack.runtime.cpu import CPUBackend
from tack.runtime.dispatch import env_flag

try:
    import vtkmodules.vtkCommonDataModel  # noqa: F401  (registers the pythonic API)
    from vtkmodules.vtkFiltersCore import vtkConnectivityFilter

    from tack.interop.vtk import dataset_to_vtk
except ImportError:
    if env_flag("TACK_REQUIRE_VTK"):
        raise
    vtk = None
else:
    vtk = types.SimpleNamespace()

needs_vtk = pytest.mark.skipif(vtk is None, reason="needs VTK, the reference")

pytestmark = pytest.mark.quick


class _SecondCPU(CPUBackend):
    """A CPU backend posing as another device's: its arrays are not the default's."""

    display_name = "second device"

    @property
    def memory_domain(self):
        return ("cpu", 1)


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


def lobes():
    """The tangle's low lobes: eight regions."""
    data = td.tangle((32, 32, 32))
    data.global_ids = td.GlobalIds(cells=np.arange(data.num_cells),
                                   points=np.arange(data.num_points))
    values = data.fields["tangle"].values.numpy()
    return data, float(values.min()), float(np.percentile(values, 8))


def _regions(data):
    return data.fields["region"].values.numpy(), data.fields["point_region"].values.numpy()


def test_one_dataset():
    data, lo, hi = lobes()
    blobs = td.threshold(data, "tangle", lo, hi)
    cells, points = _regions(td.connected_components(blobs))
    assert cells.max() + 1 == 8 and np.bincount(cells).min() > 150
    # Regions in order of their lowest cell; a point takes its cells' region.
    firsts = [int(np.flatnonzero(cells == r)[0]) for r in range(8)]
    assert firsts == sorted(firsts)
    offsets = tack.arrays.to_host(blobs.topology.offsets)
    conn = tack.arrays.to_host(blobs.topology.connectivity)
    for c in range(0, blobs.num_cells, 97):
        assert set(points[conn[offsets[c]:offsets[c + 1]]].tolist()) == {cells[c]}
    whole = td.connected_components(data)                          # structured, one region
    assert set(_regions(whole)[0].tolist()) == {0}


@needs_vtk
def test_one_dataset_is_vtks():
    data, lo, hi = lobes()
    blobs = td.threshold(data, "tangle", lo, hi)
    cells, _ = _regions(td.connected_components(blobs))
    out = vtkConnectivityFilter(extraction_mode=5, color_regions=True)(dataset_to_vtk(blobs))
    np.testing.assert_array_equal(cells, np.asarray(out.cell_data["RegionId"]))


def test_hidden_cells_and_unused_points():
    grid = td.uniform_grid((6, 3, 3))
    marks = np.zeros(grid.num_cells, np.uint8)
    marks[[2, 7, 12, 17]] = Ghosts.HIDDENCELL       # the x = 2 slab: two regions
    grid.ghosts = Ghosts(cells=marks)
    cells, points = _regions(td.connected_components(grid))
    assert set(cells[marks != 0].tolist()) == {-1}
    assert len(set(cells[marks == 0].tolist())) == 2
    planar = td.uniform_grid((5, 4))
    assert set(_regions(td.connected_components(planar))[0].tolist()) == {0}
    lonely = td.DataSet(td.UnstructuredTopology([10], [0, 4], [0, 1, 2, 3], num_points=5),
                        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 5, 5]],
                                 np.float32))
    assert _regions(td.connected_components(lonely))[1].tolist() == [0, 0, 0, 0, -1]


def _across(pieces, min_size=None):
    """Each cell's region by its global id, refusing two regions for one cell."""
    out = {}
    for piece in td.connected_components(pieces, min_size=min_size):
        cells, _ = _regions(piece)
        for gid, r in zip(piece.global_ids.cells.numpy().tolist(), cells.tolist()):
            assert out.setdefault(gid, r) == r, f"cell {gid} in two regions"
    return out


@pytest.mark.parametrize("layers", [0, 1])
def test_pieces_number_regions_as_the_whole(layers):
    data, lo, hi = lobes()
    blobs = td.threshold(data, "tangle", lo, hi)
    whole = dict(zip(blobs.global_ids.cells.numpy().tolist(),
                     _regions(td.connected_components(blobs))[0].tolist()))
    pieces = td.PartitionedDataSet([td.threshold(p, "tangle", lo, hi)
                                    for p in td.split(data, (2, 2, 2), ghost_layers=layers)])
    assert _across(pieces) == whole


@pytest.mark.parametrize("layers", [0, 1])
def test_pieces_drop_small_regions_as_the_whole(layers):
    """``min_size`` over pieces counts each shared point once, where it is owned."""
    data, lo, hi = lobes()
    blobs = td.threshold(data, "tangle", lo, hi)
    sizes = np.bincount(_regions(td.connected_components(blobs))[1] + 1)[1:]
    least = int(np.sort(sizes)[len(sizes) // 2])
    regions = _regions(td.connected_components(blobs, min_size=least))[0]
    assert 0 < regions.max() + 1 < len(sizes)
    whole = dict(zip(blobs.global_ids.cells.numpy().tolist(), regions.tolist()))
    pieces = td.PartitionedDataSet([td.threshold(p, "tangle", lo, hi)
                                    for p in td.split(data, (2, 2, 2), ghost_layers=layers)])
    assert _across(pieces, least) == whole


def test_a_region_beside_a_ghost_layers_edge_keeps_its_points():
    """A slab of cells just beyond the lower piece's ghost layer, the cells between
    hidden: its near face is at that layer's edge, where the lower piece's copies
    touch no cell of it. Each point counts where it is held unmarked, not at that
    copy (which lost the face: 36 of the slab's 72 points)."""
    from tack.dataset import Ghosts

    grid = td.uniform_grid((6, 6, 8))              # cut at z = 3, ghosts to z = 4
    k = td.cell_centers(grid).values.numpy()[:, 2]
    hidden = np.where(np.abs(k - 4.5) < 0.1, 0, int(Ghosts.HIDDENCELL)).astype(np.uint8)
    masked = td.DataSet(grid.topology, grid.geometry, ghosts=Ghosts(cells=tack.array(hidden)))
    whole = td.connected_components(masked, min_size=72)
    assert int(_regions(whole)[0].max()) == 0                   # one region of 72 points
    for layers in (0, 1):
        pieces = td.split(masked, (1, 1, 2), ghost_layers=layers)
        across = td.connected_components(pieces, min_size=72)
        assert max(int(_regions(p)[0].max()) for p in across) == 0, layers


def test_matched_keeps_the_points_matched_across_pieces_for_later_calls(monkeypatch):
    """A caller labelling pieces of one mesh again and again (a temporal filter's
    steps) keeps the matches in ``matched``: a later call matches no points and gives
    what a fresh call gives."""
    from tack.dataset import _matching
    from tack.dataset.algorithms.connected_components import _components_pieces

    grid = td.uniform_grid((6, 6, 8))
    k = td.cell_centers(grid).values.numpy()[:, 2]

    def pieces(visible):
        hidden = np.where(visible(k), 0, int(Ghosts.HIDDENCELL)).astype(np.uint8)
        masked = td.DataSet(grid.topology, grid.geometry, ghosts=Ghosts(cells=tack.array(hidden)))
        return td.split(masked, (1, 1, 2), ghost_layers=1)

    matched = {}
    _components_pieces(pieces(lambda z: z > 0), None, matched)
    assert {"numbered", "partners"} <= set(matched)
    two_slabs = pieces(lambda z: (z < 2) | (z > 5))
    fresh = _components_pieces(two_slabs, None)
    calls = []
    real = _matching.match
    monkeypatch.setattr(_matching, "match", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    again = _components_pieces(two_slabs, None, matched)
    assert calls == []
    for a, b in zip(fresh, again, strict=True):
        for x, y in zip(_regions(a), _regions(b), strict=True):
            np.testing.assert_array_equal(x, y)
    assert max(int(_regions(p)[0].max()) for p in again) == 1          # two regions
    # Pieces of another split match again: the kept partners would label wrongly.
    other = td.split(td.uniform_grid((6, 6, 8)), (1, 2, 1), ghost_layers=1)
    fresh = _components_pieces(other, None)
    calls.clear()
    again = _components_pieces(other, None, matched)
    assert calls == [1]
    for a, b in zip(fresh, again, strict=True):
        for x, y in zip(_regions(a), _regions(b), strict=True):
            np.testing.assert_array_equal(x, y)


def test_pieces_without_global_ids_and_on_two_devices():
    """Matched by position, numbered by (piece, cell): the whole's partition."""
    data, lo, hi = lobes()
    blobs = td.threshold(data, "tangle", lo, hi)
    whole = dict(zip(blobs.global_ids.cells.numpy().tolist(),
                     _regions(td.connected_components(blobs))[0].tolist()))
    second = dispatch.as_device(_SecondCPU())
    pieces = []
    for g, p in enumerate(td.split(data, (2, 2, 2), ghost_layers=1)):
        piece = td.threshold(p, "tangle", lo, hi)
        cell_ids = piece.global_ids.cells
        piece.global_ids = None
        piece = piece.to_device(second) if g % 2 else piece
        pieces.append((piece, cell_ids.numpy()))
    out = td.connected_components(td.PartitionedDataSet([p for p, _ in pieces]))
    pairs = set()
    for (piece, ids), result in zip(pieces, out):
        assert result.device == piece.device
        pairs |= {(whole[i], r) for i, r in zip(ids.tolist(), _regions(result)[0].tolist())}
    assert len(pairs) == 8 == len({a for a, _ in pairs}) == len({b for _, b in pairs})


def test_connected_components_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_connected_components_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr


def components_across(world):
    """Each cell's region by global id over this rank's share of eight pieces."""
    data, lo, hi = lobes()
    every = [td.threshold(p, "tangle", lo, hi)
             for p in td.split(data, (2, 2, 2), ghost_layers=1)]
    mine = np.array_split(np.arange(len(every)), world.size)[world.rank]
    return _across(td.PartitionedDataSet([every[i] for i in mine], world))


# -- split at sharp edges (feature_angle) ------------------------------------------------

def _surface(points, cells):
    """A surface of quads, triangles and polygons from lists of point ids."""
    kinds = {3: 5, 4: 9}
    types = [kinds.get(len(c), 7) for c in cells]
    offsets = np.concatenate(([0], np.cumsum([len(c) for c in cells])))
    return td.DataSet(td.UnstructuredTopology(types, offsets, np.concatenate(cells),
                                              num_points=len(points)),
                      np.asarray(points, np.float32))


def _cylinder(segments=16, flipped=()):
    """A closed cylinder: ``segments`` side quads, two polygon caps; cells in
    ``flipped`` wound the other way."""
    t = 2 * np.pi * np.arange(segments) / segments
    ring = np.stack([np.cos(t), np.sin(t)], 1)
    points = np.concatenate([np.c_[ring, np.zeros(segments)], np.c_[ring, np.ones(segments)]])
    cells = [[k, (k + 1) % segments, segments + (k + 1) % segments, segments + k]
             for k in range(segments)]
    cells += [list(range(segments))[::-1], list(range(segments, 2 * segments))]
    cells = [c[::-1] if i in flipped else c for i, c in enumerate(cells)]
    return _surface(points, cells)


def _sphere(around=24, up=12):
    lat = np.pi * np.arange(1, up) / up
    lon = 2 * np.pi * np.arange(around) / around
    rings = [np.c_[np.sin(a) * np.cos(lon), np.sin(a) * np.sin(lon), np.full(around, np.cos(a))]
             for a in lat]
    points = np.concatenate([*rings, [[0, 0, 1]], [[0, 0, -1]]])
    north, south = len(points) - 2, len(points) - 1
    cells = [[north, k, (k + 1) % around] for k in range(around)]
    for r in range(up - 2):
        a, b = r * around, (r + 1) * around
        cells += [[a + k, b + k, b + (k + 1) % around, a + (k + 1) % around]
                  for k in range(around)]
    last = (up - 2) * around
    cells += [[last + (k + 1) % around, last + k, south] for k in range(around)]
    return _surface(points, cells)


def _split(data, angle):
    cells, points = _regions(td.connected_components(data, feature_angle=angle))
    return cells, points


def test_a_box_splits_into_its_sides_below_ninety_degrees():
    box = td.uniform_grid((5, 4, 3))
    surface = td.extract_surface(box, td.boundary_faces(box))
    for angle in (10, 45, 89):
        cells, _ = _split(surface, angle)
        assert sorted(np.bincount(cells).tolist()) == [6, 6, 8, 8, 12, 12]
    for angle in (91, 180):
        assert set(_split(surface, angle)[0].tolist()) == {0}
    # Point connectivity joins them all, whatever the angle.
    assert set(_regions(td.connected_components(surface))[0].tolist()) == {0}


def test_min_size_of_a_split_counts_the_points_each_region_uses():
    # The sides of a 5x4x3 box use 20, 20, 15, 15, 12 and 12 points. A point on a
    # split edge is labelled with one side, but min_size counts it in each.
    box = td.uniform_grid((5, 4, 3))
    surface = td.extract_surface(box, td.boundary_faces(box))
    quads = surface.topology.connectivity.numpy().reshape(-1, 4)
    sides = _split(surface, 30)[0]
    used = [len(np.unique(quads[sides == r])) for r in range(6)]
    assert sorted(used) == [12, 12, 15, 15, 20, 20]
    for least in (12, 13, 16, 21):
        cells, points = _regions(td.connected_components(surface, feature_angle=30,
                                                         min_size=least))
        # The sides using at least ``least`` points, numbered again in order.
        kept = [r for r in range(6) if used[r] >= least]
        number = np.full(6, -1)
        number[kept] = np.arange(len(kept))
        assert cells.tolist() == number[sides].tolist()
        # Each point takes its lowest kept cell's region, -1 if no kept cell uses it.
        expected = np.full(surface.num_points, -1)
        for c in np.flatnonzero(cells >= 0)[::-1]:
            expected[quads[c]] = cells[c]
        assert points.tolist() == expected.tolist()


@pytest.mark.parametrize("flipped", [(), (0, 3, 7, 16)])
def test_a_cylinder_splits_into_its_side_and_caps_however_wound(flipped):
    data = _cylinder(16, flipped)
    cells, points = _split(data, 30)                   # 22.5 degrees between side quads
    assert cells.tolist() == [0] * 16 + [1, 2]
    cells, _ = _split(data, 20)                        # every side quad on its own
    assert cells.tolist() == list(range(18))
    # A point takes its lowest cell's region: the side's, on the rims.
    assert set(_split(data, 30)[1].tolist()) == {0}


def test_a_smooth_sphere_is_one_region():
    data = _sphere()
    assert set(_split(data, 30)[0].tolist()) == {0}
    assert _split(data, 1)[0].max() + 1 == data.num_cells   # at least 2 degrees apart


def test_corners_and_non_manifold_edges_join_nothing():
    # Two squares touching at a corner point: one region by points, two by edges.
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0]]
    touching = _surface(points, [[0, 1, 2, 3], [2, 4, 5, 6]])
    assert set(_regions(td.connected_components(touching))[0].tolist()) == {0}
    assert _split(touching, 30)[0].tolist() == [0, 1]
    # Three flat fins on one edge: none joins across it, however flat.
    points = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [-1, 0, 0], [-1, 1, 0],
              [0, 0, 1], [0, 1, 1]]
    fins = _surface(points, [[0, 2, 3, 1], [4, 0, 1, 5], [0, 1, 7, 6]])
    assert _split(fins, 179)[0].tolist() == [0, 1, 2]


def test_split_hidden_cells_and_other_cells():
    data = _cylinder(8)
    marks = np.zeros(data.num_cells, np.uint8)
    marks[2] = Ghosts.HIDDENCELL
    data.ghosts = Ghosts(cells=marks)
    cells, _ = _split(data, 50)
    assert cells[2] == -1 and len(set(cells[cells >= 0].tolist())) == 3   # the side cut open
    assert set(cells[:8][cells[:8] >= 0].tolist()) == {0}


def test_split_refusals():
    box = td.uniform_grid((3, 3, 3))
    with pytest.raises(ValueError, match="extract_surface first"):
        td.connected_components(box, feature_angle=30)
    surface = td.extract_surface(box, td.boundary_faces(box))
    with pytest.raises(ValueError, match="0 to 180"):
        td.connected_components(surface, feature_angle=200)
    with pytest.raises(ValueError, match="give one"):
        td.connected_components(surface, feature_angle=30, radius=0.1)
    with pytest.raises(NotImplementedError, match="merge them first"):
        td.connected_components(td.PartitionedDataSet([surface, surface]), feature_angle=30)


def test_split_on_a_device_without_f64():
    from test_dataset_devices import _NoF64CPU

    device = dispatch.as_device(_NoF64CPU())
    data = _cylinder(16).to_device(device)
    assert _split(data, 30)[0].tolist() == [0] * 16 + [1, 2]
