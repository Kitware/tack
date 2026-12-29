# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Block-structured AMR (``AMRDataSet``): the hierarchy, its marks, ghost cells and
averages. Probing and the MPI runs, which compile probe's kernels, are in
``test_amr_probe.py``.

The marks are held to VTK's ``vtkAMRUtilities::BlankCells`` and its Gaussian
pulse source, cell for cell. The same hierarchy as images, as rectilinear
grids and as curvilinear grids gives the same marks, since they are computed
in index space. Reductions count each region of space and each location once,
checked against the hierarchy's geometry by brute force. The same checks run
with boxes on a simulated second device.
"""


import gc

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import Ghosts
from tack.dataset.amr import in_device_buffers
from tack.runtime import dispatch
from tack.runtime.cpu import CPUBackend
from tack.runtime.dispatch import env_flag

try:
    import vtkmodules.vtkCommonDataModel  # noqa: F401  (registers the pythonic API)
    from vtkmodules.vtkCommonDataModel import vtkAMRUtilities
    from vtkmodules.vtkFiltersAMR import vtkAMRGaussianPulseSource

    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset
except ImportError:
    if env_flag("TACK_REQUIRE_VTK"):
        raise
    vtkAMRGaussianPulseSource = None

needs_vtk = pytest.mark.skipif(vtkAMRGaussianPulseSource is None, reason="needs VTK")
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


def image(lo, cells, spacing, origin=(0.0, 0.0, 0.0), values=None):
    """An image box of ``cells`` cells whose first cell is ``lo`` in its level, on the
    lattice of ``spacing`` from ``origin``; a cell field ``c`` of its centres' x
    and a point field ``p`` of its points' y."""
    d = len(cells)
    corner = np.asarray(origin[:d]) + np.asarray(lo) * spacing
    grid = td.uniform_grid(tuple(n + 1 for n in cells), origin=tuple(corner),
                           spacing=(spacing,) * d)
    topology = td.StructuredTopology(tuple(n + 1 for n in cells), offset=tuple(lo))
    box = td.DataSet(topology, grid.geometry.values)
    x = box.positions()
    box.fields["p"] = td.Field(td.H1(box), tack.array(x[:, 1].astype(np.float32)))
    centres = td.cell_centers(box).values.numpy().reshape(-1, 3)
    box.fields["c"] = td.Field(td.Constant(box), tack.array(centres[:, 0].astype(np.float32)))
    return box


def amr_of(levels, ratios=(), **kwargs):
    """``td.AMRDataSet`` of ``levels`` with each level's fields in one array, each
    box's values a view of it, as ``vtk_to_dataset`` and the sources give a
    hierarchy: every algorithm here is tested on that form."""
    return td.AMRDataSet(in_device_buffers(levels), ratios, **kwargs)


def hierarchy(kind="image", d=2):
    """Three levels in 2D (or 3D): a root of two abutting boxes, three level-1 boxes
    (two abutting, one across the root boxes' seam), and a level-2 box; as
    images, or the same boxes as rectilinear or curvilinear grids."""
    if d == 2:
        levels = [[((0, 0), (4, 8)), ((4, 0), (4, 8))],
                  [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
                  [((6, 6), (4, 4))]]
    else:
        levels = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                  [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
                  [((6, 6, 6), (4, 2, 2))]]
    spacings = [1.0, 0.5, 0.25]
    boxes = [[image(lo, cells, h) for lo, cells in level] for level, h in zip(levels, spacings)]
    if kind == "image":
        return amr_of(boxes, ratios=[2, 2])
    return amr_of([[_as(kind, box) for box in level] for level in boxes], ratios=[2, 2])


def _as(kind, box):
    """``box`` with its geometry as a rectilinear or curvilinear grid's, the same
    points, fields kept."""
    coordinates = box.geometry.values
    if kind == "rectilinear":
        dims, origin, spacing = coordinates.dims, coordinates._origin, coordinates._spacing
        axes = [origin[a] + spacing[a] * np.arange(dims[a]) for a in range(3)]
        geometry = tack.arrays.CartesianProduct(*axes)
    else:
        geometry = box.positions()
    out = td.DataSet(box.topology, geometry)
    for name, field in box.fields.items():
        space = td.H1(out) if isinstance(field.space, td.H1) else td.Constant(out)
        out.fields[name] = td.Field(space, field.values)
    return out


def marks(amr):
    return [(box.ghosts.cells.numpy(), box.ghosts.points.numpy()) for _, box in amr]


# -- the marks -------------------------------------------------------------------------

@needs_vtk
@pytest.mark.parametrize("dimension", [2, 3])
def test_the_gaussian_pulse_is_vtks(dimension):
    source = vtkAMRGaussianPulseSource(dimension=dimension)
    source.Update()
    theirs = vtk_to_dataset(source.GetOutput())
    ours = td.amr_gaussian_pulse(dimension=dimension)
    assert theirs.ratios == ours.ratios and theirs.num_levels == ours.num_levels == 2
    for level in range(2):
        np.testing.assert_array_equal(theirs.boxes(level), ours.boxes(level))
    for (_, a), (_, b) in zip(theirs, ours):
        np.testing.assert_array_equal(a.world_positions(), b.world_positions())
        np.testing.assert_array_equal(a.ghosts.cells.numpy(), b.ghosts.cells.numpy())
        for name in ("Gaussian-Pulse", "Centroid"):
            np.testing.assert_array_equal(a.fields[name].values.numpy(),
                                          b.fields[name].values.numpy())
    # VTK's own blanking of the source: the refined cells, by VTK's REFINEDCELL.
    vtk_marks = np.asarray(source.GetOutput().GetDataSetAsCartesianGrid(0, 0)
                           .cell_data["vtkGhostType"])
    np.testing.assert_array_equal(vtk_marks, ours.levels[0][0].ghosts.cells.numpy())


@needs_vtk
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("kind", ["image", "rectilinear"])
def test_vtk_blanks_the_export_as_tack_does(kind, d):
    amr = hierarchy(kind, d)
    out = dataset_to_vtk(amr)
    assert out.class_name == "vtkOverlappingAMR"
    blocks = [(level, k) for level in range(out.GetNumberOfLevels())
              for k in range(out.GetNumberOfBlocks(level))]
    for level, k in blocks:
        out.GetDataSetAsCartesianGrid(level, k).cell_data.RemoveArray("vtkGhostType")
    vtkAMRUtilities.BlankCells(out)
    for (level, k), (_, box) in zip(blocks, amr):
        got = np.asarray(out.GetDataSetAsCartesianGrid(level, k).cell_data["vtkGhostType"])
        np.testing.assert_array_equal(got, box.ghosts.cells.numpy() & Ghosts.REFINEDCELL)
    back = vtk_to_dataset(dataset_to_vtk(amr))
    assert back.ratios == amr.ratios
    for (_, a), (_, b) in zip(back, amr):
        np.testing.assert_allclose(a.world_positions(), b.world_positions(), atol=1e-6)
        np.testing.assert_array_equal(a.ghosts.cells.numpy(), b.ghosts.cells.numpy())


@needs_vtk
def test_a_curvilinear_hierarchy_goes_to_vtk_as_levels():
    out = dataset_to_vtk(hierarchy("curvilinear"))
    assert out.class_name == "vtkPartitionedDataSetCollection"
    assert out.number_of_partitioned_data_sets == 3


@pytest.mark.parametrize("d", [2, 3])
def test_every_kind_of_box_is_marked_alike(d):
    expected = marks(hierarchy("image", d))
    for kind in ("rectilinear", "curvilinear"):
        for (a, b), (c, e) in zip(marks(hierarchy(kind, d)), expected):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, e)


def _world_points(amr):
    """Every box's points as world positions, with whether each is skipped."""
    out = []
    for _, box in amr:
        skipped = (box.ghosts.points.numpy() & Ghosts.SKIPPED_POINTS) != 0
        out.append((np.round(box.world_positions(), 9), skipped))
    return out


@pytest.mark.parametrize("d", [2, 3])
def test_each_location_and_region_counts_once(d):
    """Every location of every box's points is owned once: at the finest level
    holding it, by the lowest of the siblings sharing it. Every region is owned
    once: the owned cells' volumes add to the root's."""
    amr = hierarchy("image", d)
    owned = {}
    every = set()
    for positions, skipped in _world_points(amr):
        every |= set(map(tuple, positions))
        for x in map(tuple, positions[~skipped]):
            owned[x] = owned.get(x, 0) + 1
    assert set(owned) == every and set(owned.values()) == {1}
    volume = 0.0
    for level, box in amr:
        kept = (box.ghosts.cells.numpy() & Ghosts.SKIPPED_CELLS) == 0
        volume += kept.sum() * (0.5 ** level) ** d
    root = sum(np.prod(b[1] - b[0]) for b in amr.boxes(0))
    assert volume == root
    stats = td.statistics(amr, "c")
    assert stats.n == sum(((box.ghosts.cells.numpy() & Ghosts.SKIPPED_CELLS) == 0).sum()
                          for _, box in amr)
    assert td.statistics(amr, "p").n == len(every)


def test_marks_already_given_are_recomputed_and_others_kept():
    amr = hierarchy()
    first = amr.levels[0][0]
    cells = first.ghosts.cells.numpy().copy()
    cells[0] |= Ghosts.HIDDENCELL
    cells[1] |= Ghosts.REFINEDCELL          # stale: recomputed away
    first.ghosts = Ghosts(cells=cells, points=first.ghosts.points.numpy())
    again = amr_of([list(amr.levels[0]), *map(list, amr.levels[1:])], amr.ratios)
    got = again.levels[0][0].ghosts.cells.numpy()
    assert got[0] & Ghosts.HIDDENCELL
    assert not got[1] & Ghosts.REFINEDCELL


def test_marks_given_on_some_boxes_only_are_kept():
    """Given marks not one stretch of an array (some boxes without any) are kept
    box by box, the rest zeros before the hierarchy's own."""
    amr = hierarchy()
    levels = [[td.DataSet(box.topology, box.geometry, fields=dict(box.fields))
               for box in level] for level in amr.levels]
    first = levels[0][0]
    cells = np.zeros(first.num_cells, np.uint8)
    cells[0] = Ghosts.HIDDENCELL
    first.ghosts = Ghosts(cells=cells)
    again = td.AMRDataSet(levels, amr.ratios)
    for (_, a), (_, b) in zip(again, amr):
        np.testing.assert_array_equal(a.ghosts.points.numpy(), b.ghosts.points.numpy())
    got = again.levels[0][0].ghosts.cells.numpy()
    expected = amr.levels[0][0].ghosts.cells.numpy().copy()
    expected[0] |= Ghosts.HIDDENCELL
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("closed", [False, True])
def test_box_pairs_are_every_pair_that_meets(d, closed):
    from tack.dataset._box_pairs import pairs

    rng = np.random.default_rng(d + 3 * closed)

    def boxes(n, most):
        lo = np.zeros((n, 3), np.int64)
        hi = np.ones((n, 3), np.int64)
        lo[:, :d] = rng.integers(-5, 40, (n, d))
        hi[:, :d] = lo[:, :d] + rng.integers(1, most, (n, d))
        return np.stack([lo, hi], 1)

    def meet(a, b):
        low, high = np.maximum(a[0, :d], b[0, :d]), np.minimum(a[1, :d], b[1, :d])
        return bool((low <= high).all() if closed else (low < high).all())

    a = boxes(120, 9)
    for b, distinct in ((boxes(90, 20), False), (a, True)):
        found = pairs(a, b, d, closed, distinct)
        got = list(zip(found.first.numpy().tolist(), found.second.numpy().tolist()))
        assert len(got) == len(set(got)) == found.count
        assert set(got) == {(i, j) for i in range(len(a)) for j in range(len(b))
                            if not (distinct and i == j) and meet(a[i], b[j])}
        first = found.first.numpy()
        np.testing.assert_array_equal(found.offsets.numpy(),
                                      np.searchsorted(first, np.arange(len(a) + 1)))


def test_hierarchies_that_vtks_model_cannot_hold_are_refused():
    boxes = [[image((0, 0), (8, 8), 1.0)], [image((2, 2), (4, 4), 0.5)]]
    with pytest.raises(ValueError, match="overlap"):
        td.AMRDataSet([[image((0, 0), (4, 4), 1.0), image((2, 2), (4, 4), 1.0)]])
    with pytest.raises(ValueError, match="properly nested"):
        td.AMRDataSet([[image((0, 0), (4, 4), 1.0)], [image((6, 6), (4, 4), 0.5)]], [2])
    with pytest.raises(ValueError, match="one lattice"):
        td.AMRDataSet([[image((0, 0), (4, 4), 1.0), image((4, 0), (4, 4), 1.0, (0.1, 0, 0))]])
    with pytest.raises(ValueError, match="2 levels take 1"):
        td.AMRDataSet(boxes, [2, 2, 2])
    with pytest.raises(ValueError, match="whole number of at least 1"):
        td.AMRDataSet(boxes, [0])
    with pytest.raises(ValueError, match="one dimension"):
        td.AMRDataSet([[image((0, 0), (4, 4), 1.0)], [image((0, 0, 0), (2, 2, 2), 0.5)]], [2])
    with pytest.raises(ValueError, match="axis-aligned"):
        turned = td.uniform_grid((5, 5), direction=[[0.0, -1.0], [1.0, 0.0]])
        amr_of([[turned]])
    with pytest.raises(ValueError, match="ghost cells"):
        td.AMRDataSet([list(td.split(td.uniform_grid((9, 9)), 2, ghost_layers=1))])
    with pytest.raises(TypeError, match="StructuredTopology"):
        td.AMRDataSet([[td.point_cloud(np.zeros((3, 3)))]])
    # Anisotropic ratios are Tack's: VTK's AMR takes one per level.
    flat = amr_of([[image((0, 0), (4, 4), 1.0)],
                          [image((2, 0), (2, 4), 0.5).rebased((0.0, 0.0, 0.0))]], [(2, 1)])
    assert flat.ratios == ((2, 1, 1),)


# -- what reads them -------------------------------------------------------------------

def test_filters_leave_refined_cells_out():
    amr = td.amr_gaussian_pulse()
    root = amr.levels[0][0]
    refined = (root.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0
    values = root.fields["Gaussian-Pulse"].values.numpy()
    kept = td.threshold(root, "Gaussian-Pulse", float(values.min()), float(values.max()))
    assert kept.num_cells == (~refined).sum()
    assert td.remove_ghosts(root).num_cells == (~refined).sum()
    # The same cells' results still cover every cell: refined data are valid.
    assert td.cell_centers(root).values.shape[0] == root.num_cells
    assert td.connected_components(root).fields["region"].values.numpy()[refined].max() == -1


def test_boxes_on_two_devices():
    second = dispatch.as_device(_SecondCPU())
    amr = hierarchy()
    moved = amr_of([[box.to_device(second) if k % 2 else box
                            for k, box in enumerate(level)] for level in
                           (list(lv) for lv in amr.levels)], amr.ratios)
    for (_, a), (_, b) in zip(moved, amr):
        assert a.ghosts.device == a.device
        np.testing.assert_array_equal(a.ghosts.cells.numpy(), b.ghosts.cells.numpy())
    assert td.statistics(moved, "c").n == td.statistics(amr, "c").n


# -- ghost cells and averages --------------------------------------------------------

SPACING = [1.0, 0.5, 0.25]


def _expected_cell_x(amr, level, q):
    """The ghost cell value ``c`` (its centre's x) that ghost_cells gives cell ``q``:
    its own where a sibling holds it, else its coarse cell's, injected."""
    if any(np.all((q >= b[0, :2]) & (q < b[1, :2])) for b in amr.boxes(level)):
        return (q[0] + 0.5) * SPACING[level]
    return _expected_cell_x(amr, level - 1, q // 2)


@pytest.mark.parametrize("kind", ["image", "rectilinear", "curvilinear"])
def test_ghost_layers_come_from_siblings_and_the_coarser_level(kind):
    amr = hierarchy(kind)
    grown = td.ghost_cells(amr, layers=1)
    assert grown.layers == 1
    for (level, box), (_, own) in zip(grown, amr):
        x = box.world_positions()
        marks = box.ghosts
        # Grown by one cell within the level's domain, the extra marked.
        lo, hi = grown.level_domain(level)
        valid = amr.boxes(level)
        extent = np.array([box.topology.offset, np.asarray(box.topology.offset)
                           + np.asarray(box.topology.point_dims) - 1])
        assert any((extent[0] == np.maximum(b[0, :2] - 1, lo[:2])).all() and
                   (extent[1] == np.minimum(b[1, :2] + 1, hi[:2])).all() for b in valid)
        ghost_cells = (marks.cells.numpy() & Ghosts.DUPLICATECELL) != 0
        assert ghost_cells.sum() == box.num_cells - own.num_cells
        # Positions are the lattice everywhere, as an image's would be.
        ij = np.stack(np.meshgrid(*[np.arange(n) for n in box.topology.point_dims[::-1]],
                                  indexing="ij")[::-1], -1).reshape(-1, 2) + extent[0]
        np.testing.assert_allclose(x[:, :2], ij * SPACING[level], atol=1e-6)
        # A point field linear in position is exact at every ghost point,
        # copied or interpolated in the coarse cells.
        np.testing.assert_allclose(box.fields["p"].values.numpy(), x[:, 1], atol=1e-6)
        # A cell field: a sibling's value, else the coarse cell's.
        cells = np.stack(np.meshgrid(*[np.arange(n - 1) for n in
                                       box.topology.point_dims[::-1]],
                                     indexing="ij")[::-1], -1).reshape(-1, 2) + extent[0]
        got = box.fields["c"].values.numpy()
        expected = [_expected_cell_x(amr, level, q) for q in cells[ghost_cells]]
        np.testing.assert_allclose(got[ghost_cells], expected, atol=1e-6)
    # Ghosts are copies: the hierarchy's statistics do not change.
    assert td.statistics(grown, "c").n == td.statistics(amr, "c").n
    assert td.statistics(grown, "p").n == td.statistics(amr, "p").n


def _same_boxes(got, expected, device):
    """Marks exactly, positions and values to a few ulps (a device may fuse a
    multiply into a sum)."""
    assert [level for level, _ in got] == [level for level, _ in expected]
    for (level, box), (_, want) in zip(got, expected):
        where = f"level {level} on {device}"
        assert box.device == tack.device(device), where
        assert list(box.fields) == list(want.fields), where
        for what, a, b in [("cell marks", box.ghosts.cells, want.ghosts.cells),
                           ("point marks", box.ghosts.points, want.ghosts.points)]:
            np.testing.assert_array_equal(a.numpy(), b.numpy(), err_msg=f"{what}, {where}")
        np.testing.assert_allclose(box.world_positions(), want.world_positions(),
                                   rtol=1e-6, atol=1e-6, err_msg=f"positions, {where}")
        for name in want.fields:
            np.testing.assert_allclose(box.fields[name].values.numpy(),
                                       want.fields[name].values.numpy(), rtol=1e-6,
                                       atol=1e-6, err_msg=f"{name!r}, {where}")


@pytest.mark.parametrize("kind, d", [("image", 2), ("rectilinear", 2), ("curvilinear", 2),
                                     ("image", 3), ("curvilinear", 3)])
@pytest.mark.parametrize("layers", [1, 2])
def test_ghost_cells_are_the_cpus_on_every_device(backend, kind, d, layers):
    """A device's ghost marks, positions and values are the CPU's (#374)."""
    with tack.device("cpu"):
        expected = td.ghost_cells(hierarchy(kind, d), layers=layers)
    _same_boxes(td.ghost_cells(hierarchy(kind, d), layers=layers), expected, backend)


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
@pytest.mark.parametrize("field", ["c", "p"])
def test_average_down_is_the_cpus_on_every_device(backend, kind, field):
    """average_down gives the CPU's values on every device (#374)."""
    with tack.device("cpu"):
        expected = hierarchy(kind)
        td.average_down(expected, field)
    got = hierarchy(kind)
    td.average_down(got, field)
    _same_boxes(got, expected, backend)


def test_every_kind_of_box_grows_alike():
    grown = [td.ghost_cells(hierarchy(kind)) for kind in ("image", "rectilinear",
                                                          "curvilinear")]
    for boxes in zip(*(list(g) for g in grown)):
        first = boxes[0][1]
        for _, box in boxes[1:]:
            np.testing.assert_array_equal(box.ghosts.cells.numpy(), first.ghosts.cells.numpy())
            np.testing.assert_array_equal(box.ghosts.points.numpy(),
                                          first.ghosts.points.numpy())
            np.testing.assert_allclose(box.world_positions(), first.world_positions(),
                                       atol=1e-6)
            for name in ("c", "p"):
                np.testing.assert_array_equal(box.fields[name].values.numpy(),
                                              first.fields[name].values.numpy())


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_ghosts_nothing_holds_are_hidden(kind):
    """An L of root boxes, and a fine box at the L's inner corner: ghost cells in the
    L's notch have no source, and are hidden, as are the points only they use;
    a curvilinear box's hidden points are extrapolated along the lattice."""
    root = [image((0, 0), (4, 4), 1.0), image((4, 0), (4, 4), 1.0),
            image((0, 4), (4, 4), 1.0)]
    fine = [image((6, 2), (2, 4), 0.5)]
    amr = amr_of([root, fine], [2])
    if kind == "curvilinear":
        amr = amr_of([[_as(kind, b) for b in level] for level in
                             ([*amr.levels[0]], [*amr.levels[1]])], [2])
    grown = td.ghost_cells(amr)
    second = grown.levels[0][1]                     # grows up into the notch at x 4..8
    hidden = (second.ghosts.cells.numpy() & Ghosts.HIDDENCELL) != 0
    assert hidden.sum() == 4                        # the notch's row above it, x 4..8
    np.testing.assert_allclose(second.world_positions()[:, :2] % 1.0, 0.0, atol=1e-6)
    kept = td.threshold(second, "c", -1e9, 1e9)
    assert kept.num_cells == second.num_cells - hidden.sum() - (
        (second.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0).sum() + (
        hidden & ((second.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0)).sum()


def test_update_ghosts_refreshes_both_kinds_of_ghost():
    grown = td.ghost_cells(hierarchy())
    for _, box in grown:
        owned = (box.ghosts.points.numpy() & Ghosts.DUPLICATEPOINT) == 0
        y = box.world_positions()[:, 1]
        values = np.where(owned, 2.0 * y, -1.0).astype(np.float32)
        box.fields["p"] = td.Field(td.H1(box), tack.array(values))
    td.update_ghosts(grown, "p")
    for _, box in grown:
        y = box.world_positions()[:, 1]
        hidden = (box.ghosts.points.numpy() & Ghosts.HIDDENPOINT) != 0
        np.testing.assert_allclose(box.fields["p"].values.numpy()[~hidden], 2.0 * y[~hidden],
                                   atol=1e-5)


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_average_down_puts_fine_data_into_coarse_cells_and_points(kind):
    amr = hierarchy(kind)
    for _, box in amr:                              # the superseded values, spoilt
        for name, bit in (("c", Ghosts.REFINEDCELL), ("p", Ghosts.REFINEDPOINT)):
            marks = box.ghosts.cells if name == "c" else box.ghosts.points
            values = box.fields[name].values.numpy().copy()
            values[(marks.numpy() & bit) != 0] = -1.0
            space = td.Constant(box) if name == "c" else td.H1(box)
            box.fields[name] = td.Field(space, tack.array(values))
    td.average_down(amr, "c")
    td.average_down(amr, "p")
    for _, box in amr:
        centres = td.cell_centers(box).values.numpy().reshape(-1, 3)[:, 0]
        np.testing.assert_allclose(box.fields["c"].values.numpy(), centres, atol=1e-6)
        np.testing.assert_allclose(box.fields["p"].values.numpy(),
                                   box.world_positions()[:, 1], atol=1e-6)


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_average_down_sums_an_extensive_cell_field(kind):
    """Each cell holding its own measure, an extensive field: a refined coarse cell
    takes the sum of the fine cells over it, its own measure again, where averaging
    them gave a fine cell's."""
    amr = hierarchy(kind)
    extensive = td.Kind(extent="extensive")
    for _, box in amr:
        measures = td.cell_geometry(box).measure.values.numpy()
        values = np.where((box.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0, -1.0, measures)
        box.fields["m"] = td.Field(td.Constant(box), tack.array(values.astype(np.float32)),
                                   kind=extensive)
    td.average_down(amr, "m")
    for _, box in amr:
        np.testing.assert_allclose(box.fields["m"].values.numpy(),
                                   td.cell_geometry(box).measure.values.numpy(), rtol=1e-5)


@pytest.mark.parametrize("swapped", [False, True])
def test_average_down_weighs_images_and_grids_alike(f64_backend, swapped):
    """Image and rectilinear boxes on one device, a field in f32 and positions in f64:
    the cells' measures join in one type (they did not, a ``TypeError``)."""
    def box(lo, dims, h, stretched):
        points = tuple(n + 1 for n in dims)
        at = [np.array([(a + i) * h for i in range(n)]) for a, n in zip(lo, points)]
        geometry = (tack.arrays.CartesianProduct(*at, dtype=tack.f64) if stretched else
                    tack.arrays.UniformCoordinates(points, origin=[a[0] for a in at],
                                                   spacing=(h,) * len(dims), dtype=tack.f64))
        made = td.DataSet(td.StructuredTopology(points, offset=lo), geometry)
        made.fields["c"] = td.Field(td.Constant(made), tack.array(
            np.arange(made.num_cells, dtype=np.float32)))
        return made

    amr = td.AMRDataSet([[box((0, 0), (4, 4), 1.0, swapped)],
                         [box((0, 0), (4, 4), 0.5, swapped),
                          box((4, 0), (4, 4), 0.5, not swapped)]], (2,))
    td.average_down(amr, "c")
    got = amr.levels[0][0].fields["c"].values.numpy().reshape(4, 4)
    of_a_box = np.arange(16).reshape(2, 2, 2, 2).mean(axis=(1, 3))
    np.testing.assert_array_equal(got[:2], np.hstack([of_a_box, of_a_box]))
    np.testing.assert_array_equal(got[2:], np.arange(8, 16).reshape(2, 4))


def test_average_down_sums_an_extensive_count_exactly():
    """A count is extensive and integral: each refined coarse cell takes the count
    of the leaf cells under it (each holding 1), in the count's own type, as the
    same field in floats sums to, and an integer field that is not extensive is
    refused, naming it."""
    amr = hierarchy()
    extensive = td.Kind(extent="extensive")
    for _, box in amr:
        refined = (box.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0
        counts = np.where(refined, -7, 1)
        box.fields["n"] = td.Field(td.Constant(box), tack.array(counts.astype(np.int32)),
                                   kind=extensive)
        box.fields["f"] = td.Field(td.Constant(box), tack.array(counts.astype(np.float32)),
                                   kind=extensive)
        box.fields["i"] = td.Field(td.Constant(box), tack.full((box.num_cells,), 1, tack.i32))
    td.average_down(amr, "n")
    td.average_down(amr, "f")
    summed = 0
    for level, box in amr:
        values = box.fields["n"].values
        assert values.dtype == tack.i32
        assert values.numpy().tolist() == box.fields["f"].values.numpy().astype(int).tolist()
        refined = (box.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0
        assert (values.numpy()[refined] > 1).all() and (values.numpy()[~refined] == 1).all()
        summed += int(refined.sum())
    assert summed
    with pytest.raises(TypeError, match="'i'"):
        td.average_down(amr, "i")


#: Hierarchies whose fine boxes do not all start on a coarse cell's edge, so a coarse
#: cell's fine cells can be in two boxes: 2D and 3D, ratios 2 and 4, three levels.
_SPLIT = {
    "r2_2d": ([[((0, 0), (4, 8)), ((4, 0), (4, 8))],
               [((2, 2), (5, 4)), ((7, 2), (2, 4)), ((2, 10), (8, 4)), ((11, 3), (3, 5))],
               [((6, 6), (4, 4)), ((10, 5), (3, 3))]], [2, 2], [1.0, 0.5, 0.25]),
    "r2_3d": ([[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
               [((2, 2, 2), (3, 4, 2)), ((5, 2, 2), (5, 4, 2)), ((1, 1, 5), (4, 3, 3))],
               [((6, 6, 6), (4, 2, 2)), ((5, 5, 5), (1, 3, 2))]], [2, 2], [1.0, 0.5, 0.25]),
    "r4_2d": ([[((0, 0), (4, 4)), ((4, 0), (4, 4)), ((0, 4), (8, 4))],
               [((5, 2), (6, 8)), ((11, 2), (5, 7)), ((17, 13), (9, 6))]], [4], [1.0, 0.25]),
    "r4_3d": ([[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
               [((5, 2, 3), (6, 8, 4)), ((11, 2, 3), (5, 7, 5)), ((17, 4, 1), (6, 3, 2))]],
              [4], [1.0, 0.25]),
}


def _split(name, joined=True, second=None):
    """``_SPLIT[name]``'s hierarchy, random values in ``c`` and ``p`` and an extensive
    integer count ``n``; each level's values in one array (``joined``) or each box's
    its own, every other box on ``second`` if given."""
    layout, ratios, spacings = _SPLIT[name]
    rng = np.random.default_rng(7)
    levels = []
    for level, h in zip(layout, spacings):
        boxes = []
        for k, (lo, cells) in enumerate(level):
            box = image(lo, cells, h)
            box.fields["c"] = td.Field(td.Constant(box), tack.array(
                rng.random(box.num_cells).astype(np.float32)))
            box.fields["p"] = td.Field(td.H1(box), tack.array(
                rng.random(box.num_points).astype(np.float32)))
            box.fields["n"] = td.Field(td.Constant(box), tack.array(
                rng.integers(0, 9, box.num_cells).astype(np.int32)))
            boxes.append(box.to_device(second) if second is not None and k % 2 else box)
        levels.append(boxes)
    amr = amr_of(levels, ratios) if joined else td.AMRDataSet(levels, ratios)
    for _, box in amr:
        box.fields["n"] = td.Field(td.Constant(box), box.fields["n"].values,
                                   kind=td.Kind(extent="extensive"))
    return amr


def _averaged_by_hand(amr, name):
    """``average_down`` of ``name`` in NumPy, summed in the order it sums: a coarse
    cell's fine cells by fine box, the lowest first, then x fastest; each a value times
    its measure in f32 over the measures' f32 sum (an image box's measure one a
    box), or summed (the extensive count); a coarse point the fine point's value in
    the lowest fine box holding it."""
    d = amr.dimension
    values = [[box.fields[name].values.numpy().copy() for box in level]
              for level in amr.levels]
    points = isinstance(amr.levels[0][0].fields[name].space, td.H1)
    summed = name == "n"
    for level in range(amr.num_levels - 2, -1, -1):
        r = np.asarray(amr.ratios[level][:d])
        fine = amr.boxes(level + 1)[:, :, :d]
        volume = [np.float32(np.prod(b.geometry.values._spacing[:d]))
                  for b in amr.levels[level + 1]]

        def flat(box, q, extra):
            n = box[1] - box[0] + extra
            at = 0
            for a in range(d - 1, -1, -1):
                at = at * n[a] + (q[a] - box[0][a])
            return at

        for j, box in enumerate(amr.boxes(level)[:, :, :d]):
            out = values[level][j]
            extra = 1 if points else 0
            for q in np.ndindex(*(box[1] - box[0] + extra)):
                q = box[0] + np.asarray(q)
                if points:
                    f = q * r
                    held = [s for s in range(len(fine))
                            if (fine[s][0] <= f).all() and (f <= fine[s][1]).all()]
                    if held:
                        out[flat(box, q, 1)] = values[level + 1][held[0]][flat(fine[held[0]],
                                                                               f, 1)]
                    continue
                found = []
                for k in np.ndindex(*r[::-1]):
                    f = q * r + np.asarray(k[::-1])
                    for s in range(len(fine)):
                        if (fine[s][0] <= f).all() and (f < fine[s][1]).all():
                            found.append((s, f))
                if not found:
                    continue
                found.sort(key=lambda e: e[0])         # stable: x fastest within a box
                total = measure = None
                for s, f in found:
                    v = values[level + 1][s][flat(fine[s], f, 0)]
                    term, m = (v, v) if summed else (np.float32(v * volume[s]), volume[s])
                    total = term if total is None else total + term
                    measure = m if measure is None else np.float32(measure + m)
                out[flat(box, q, 0)] = total if summed else np.float32(total / measure)
    return values


@pytest.mark.parametrize("layout", sorted(_SPLIT))
@pytest.mark.parametrize("form", ["joined", "separate", "two devices"])
def test_average_down_is_summed_in_order_by_hand(layout, form):
    """Coarse cells whose fine cells are in two boxes, ratios 2 and 4, in 2D and 3D:
    ``average_down`` reads the fine values where they are, from one array, each
    box's own (through a table, writing a box at a time) or staged from another
    device, and gives the same bits as summing them by hand in its order; an
    extensive count exactly."""
    second = dispatch.as_device(_SecondCPU()) if form == "two devices" else None
    for name in ("c", "p", "n"):
        amr = _split(layout, joined=form != "separate", second=second)
        expected = _averaged_by_hand(amr, name)
        td.average_down(amr, name)
        for level, boxes in enumerate(amr.levels):
            for box, want in zip(boxes, expected[level]):
                got = box.fields[name].values.numpy()
                np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32),
                                              err_msg=f"{name!r}, level {level}")


@pytest.mark.parametrize("joined", [True, False])
@pytest.mark.parametrize("name", ["c", "p", "n"])
def test_average_down_holds_nothing_a_fine_cell(peak_memory, joined, name):
    """A root of 64 x 64 x 32 cells in 32 boxes and 131,072 fine cells over a quarter of
    it in 64 boxes: ``average_down`` holds tables a pair of boxes, nothing a fine or
    coarse cell, under a byte a fine cell in all (it held six i64 arrays a fine cell,
    and the values and measures weighed: 1.9 GB a rank on AMR-Wind, 7 MB here), and
    leaves nothing behind."""
    coarse = [image((i, j, k), (16, 16, 8), 1.0) for k in range(0, 32, 8)
              for j in range(0, 64, 16) for i in range(0, 64, 16)]
    fine = [image((i, j, k), (16, 16, 8), 0.5) for k in range(16, 48, 8)
            for j in range(32, 96, 16) for i in range(32, 96, 16)]
    amr = amr_of([coarse, fine], [2]) if joined else td.AMRDataSet([coarse, fine], [2])
    for _, box in amr:
        box.fields["n"] = td.Field(td.Constant(box), tack.full((box.num_cells,), 1, tack.i32),
                                   kind=td.Kind(extent="extensive"))
    td.average_down(amr, name)                  # compiled, and the box table made
    gc.collect()                                # not another test's garbage, freed below
    live = tack.memory_info().live
    _, peak = peak_memory(td.average_down, amr, name)
    fine_cells = sum(b.num_cells for b in amr.levels[1])
    assert fine_cells == 131072
    assert peak <= fine_cells, peak
    assert tack.memory_info().live == live


def test_average_down_refuses_an_extensive_point_field():
    amr = hierarchy()
    for _, box in amr:
        box.fields["p"] = td.Field(td.H1(box), box.fields["p"].values,
                                   kind=td.Kind(extent="extensive"))
    with pytest.raises(ValueError, match="'p'"):
        td.average_down(amr, "p")


def test_average_down_refuses_boxes_that_disagree_on_extent():
    amr = hierarchy()
    (_, first), *_ = amr
    first.fields["c"] = td.Field(td.Constant(first), first.fields["c"].values,
                                 kind=td.Kind(extent="extensive"))
    with pytest.raises(TypeError, match="'c'"):
        td.average_down(amr, "c")


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("grown", [False, True])
def test_average_down_searches_only_the_refined_cells(monkeypatch, d, grown):
    """``average_down`` searches the fine boxes only for the coarse cells the
    hierarchy marks refined (``REFINEDCELL``), a row of a box a thread: the same
    sources, so the same bits, as searching every cell (the marks withheld), with
    ghost layers too."""
    from tack.dataset.algorithms import amr_ghosts

    def averaged():
        amr = hierarchy(d=d)
        if grown:
            amr = td.ghost_cells(amr, 1)
        for _, box in amr:
            values = box.fields["c"].values.numpy().copy()
            values[(box.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0] = -1.0
            box.fields["c"] = td.Field(td.Constant(box), tack.array(values))
        td.average_down(amr, "c")
        return [box.fields["c"].values.numpy() for _, box in amr]

    marked = averaged()
    monkeypatch.setattr(amr_ghosts, "_level_marks", lambda *args: None)
    for a, b in zip(marked, averaged()):
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
        # Every refined own cell is averaged; a grown box's refined ghost cells are
        # update_ghosts', not average_down's.
        assert grown or (a != -1.0).all()


@pytest.mark.parametrize("kind", ["rectilinear", "curvilinear"])
def test_ghost_geometry_is_interpolated_in_the_coarse_cells(kind):
    """A root stretched along x (rectilinear) or sheared (curvilinear), and a fine
    box whose points subdivide its coarse cells linearly: the fine box's ghost
    layer, which no sibling holds, gets the same subdivision from the root."""
    def stretch(i):                     # the root's x, linear between its points
        i = np.asarray(i, np.float64)
        lo = np.floor(i)
        def at(k):
            return k + 0.05 * k * k
        return at(lo) + (i - lo) * (at(lo + 1) - at(lo))

    def map_(i, j):                     # world position at fractional root index (i, j)
        if kind == "rectilinear":
            return np.stack([stretch(i), j], -1)
        return np.stack([i + 0.3 * j, j + 0.1 * i], -1)

    def box(lo, cells, ratio):
        i = (lo[0] + np.arange(cells[0] + 1)) / ratio
        j = (lo[1] + np.arange(cells[1] + 1)) / ratio
        topology = td.StructuredTopology((cells[0] + 1, cells[1] + 1), offset=lo)
        if kind == "rectilinear":
            geometry = tack.arrays.CartesianProduct(stretch(i), j)
        else:
            jj, ii = np.meshgrid(j, i, indexing="ij")
            xy = map_(ii, jj).reshape(-1, 2)
            geometry = np.column_stack([xy, np.zeros(len(xy))])
        out = td.DataSet(topology, geometry)
        out.fields["p"] = td.Field(td.H1(out), tack.array(out.positions()[:, 1]))
        return out

    amr = amr_of([[box((0, 0), (8, 8), 1)], [box((4, 4), (6, 6), 2)]], [2])
    fine = td.ghost_cells(amr).levels[1][0]
    lo = np.asarray(fine.topology.offset)
    dims = fine.topology.point_dims
    jj, ii = np.meshgrid(np.arange(dims[1]) + lo[1], np.arange(dims[0]) + lo[0], indexing="ij")
    expected = map_(ii / 2.0, jj / 2.0).reshape(-1, 2)
    np.testing.assert_allclose(fine.world_positions()[:, :2], expected, atol=1e-5)


def test_ghost_cells_refuses_what_it_cannot_do():
    grown = td.ghost_cells(hierarchy())
    with pytest.raises(ValueError, match="already has ghost cells"):
        td.ghost_cells(grown)
    with pytest.raises(ValueError, match="ghost_cells made"):
        td.update_ghosts(hierarchy(), "p")
    with pytest.raises(TypeError, match="AMRDataSet"):
        td.average_down(td.PartitionedDataSet([]), "p")


def test_ghost_cells_in_3d():
    grown = td.ghost_cells(hierarchy("curvilinear", 3))
    hidden_somewhere = False
    for level, box in grown:
        x = box.world_positions()
        filled = (box.ghosts.points.numpy() & Ghosts.HIDDENPOINT) == 0
        hidden_somewhere |= not filled.all()
        np.testing.assert_allclose(box.fields["p"].values.numpy()[filled], x[filled, 1],
                                   atol=1e-6)
        np.testing.assert_allclose(x[:, 2] % 0.25, 0.0, atol=1e-6)   # extrapolated too
    assert hidden_somewhere              # the level-2 box grows past its coarse box


def _many_boxes():
    """A 3D hierarchy of many small boxes: a 16 x 16 x 8 root in 64 boxes of 4 x 4 x 2,
    and a refined region (coarse cells [4, 12) x [4, 12) x [2, 6)) in 32 boxes of
    4 x 4 x 4."""
    coarse = [image((i, j, k), (4, 4, 2), 1.0) for k in range(0, 8, 2)
              for j in range(0, 16, 4) for i in range(0, 16, 4)]
    fine = [image((i, j, k), (4, 4, 4), 0.5) for k in range(4, 12, 4)
            for j in range(8, 24, 4) for i in range(8, 24, 4)]
    return amr_of([coarse, fine], ratios=[2])


def test_ghost_cells_of_many_boxes_are_exact_for_linear_fields():
    """Every box's ghosts, over 96 boxes: the point field (y) linear, so exact wherever
    a ghost point is filled, from a sibling or by the coarse corners' weights; the
    cell field (the centres' x) exact on the root, whose ghost cells are all
    siblings'. The sources are found by kernels over a level's boxes at once
    (a mask or a loop per box made AMR-Wind's 6,436 boxes take minutes)."""
    amr = _many_boxes()
    grown = td.ghost_cells(amr)
    filled_points = 0
    for level, box in grown:
        x = box.world_positions()
        points = (box.ghosts.points.numpy() & Ghosts.HIDDENPOINT) == 0
        filled_points += int(points.sum())
        np.testing.assert_allclose(box.fields["p"].values.numpy()[points], x[points, 1],
                                   atol=1e-6)
        if level == 0:
            cells = (box.ghosts.cells.numpy() & Ghosts.HIDDENCELL) == 0
            centres = td.cell_centers(box).values.numpy().reshape(-1, 3)
            np.testing.assert_allclose(box.fields["c"].values.numpy()[cells], centres[cells, 0],
                                       atol=1e-6)
    assert filled_points > sum(b.num_points for _, b in amr)       # ghosts were filled
    # Averaging the fine points down leaves the linear field as it is.
    before = [box.fields["p"].values.numpy().copy() for _, box in amr]
    td.average_down(amr, "p")
    for (_, box), old in zip(amr, before):
        np.testing.assert_allclose(box.fields["p"].values.numpy(), old, atol=1e-6)


def across(world):
    """This rank's share of each level's boxes: their marks by (level, global index),
    and the statistics of the cell field over the hierarchy."""
    every = [list(level) for level in hierarchy().levels]
    mine, keys = [], []
    for level, boxes in enumerate(every):
        chosen = list(range(len(boxes)))[world.rank::world.size]
        mine.append([_unmarked(boxes[i]) for i in chosen])
        keys.append(chosen)
    # Boxes are numbered by rank, then in order: map ours back to the whole's.
    amr = amr_of(mine, [2, 2], world=world)
    for _, box in amr:
        box.fields["rank_weight"] = td.Field(td.Constant(box), tack.full(
            (box.num_cells,), 1.0 if world.rank else 0.0, dtype=tack.f32))
    with pytest.raises(ValueError, match="positive sum of weights"):
        td.statistics(amr, "c", weights="rank_weight")
    out = {}
    for level, boxes in enumerate(amr.levels):
        for box, whole in zip(boxes, keys[level]):
            out[(level, whole)] = (box.ghosts.cells.numpy().tolist(),
                                   (box.ghosts.points.numpy() & (0xFF ^ Ghosts.DUPLICATEPOINT))
                                   .tolist())
    points = np.column_stack([np.linspace(0.1, 7.9, 40), np.linspace(7.9, 0.1, 40),
                              np.zeros(40)])[world.rank::world.size]
    out["probe", world.rank] = td.probe(amr, points).fields["c"].values.numpy().tolist()
    grown = td.ghost_cells(amr)
    for level, boxes in enumerate(grown.levels):
        for box, whole in zip(boxes, keys[level]):
            out[(level, whole, "ghosts")] = (box.fields["c"].values.numpy().tolist(),
                                             box.fields["p"].values.numpy().tolist())
    n = td.statistics(amr, "c").n
    # average_down over the ranks, finer boxes on other ranks: in place, so last.
    td.average_down(amr, "c")
    td.average_down(amr, "p")
    for level, boxes in enumerate(amr.levels):
        for box, whole in zip(boxes, keys[level]):
            out[(level, whole, "down")] = (box.fields["c"].values.numpy().tolist(),
                                           box.fields["p"].values.numpy().tolist())
    # An extensive field of each cell's measure sums down to the coarse cells' own,
    # and a field extensive on rank 0's first box alone is refused on every rank.
    extensive = td.Kind(extent="extensive")
    for i, (_, box) in enumerate(amr):
        measures = td.cell_geometry(box).measure.values
        box.fields["m"] = td.Field(td.Constant(box), measures.copy(), kind=extensive)
        box.fields["k"] = td.Field(td.Constant(box), box.fields["c"].values,
                                   kind=extensive if world.rank == 0 and i == 0 else None)
    td.average_down(amr, "m")
    for _, box in amr:
        np.testing.assert_allclose(box.fields["m"].values.numpy(),
                                   td.cell_geometry(box).measure.values.numpy(), rtol=1e-5)
    with pytest.raises(TypeError, match="'k'"):
        td.average_down(amr, "k")
    return out, n


def _unmarked(box):
    return td.DataSet(box.topology, box.geometry.values, fields=dict(box.fields))


# -- the single-array form (a level's values in one array, the boxes views) ---------

def _is_view_of_one(arrays):
    """Whether every array is a view of one root buffer, end to end in order."""
    roots = [getattr(a._buffer, "_root", None) for a in arrays]
    if None in roots or len({id(r) for r in roots}) != 1:
        return False
    starts = [a._buffer._start for a in arrays]
    return starts == sorted(starts)


def test_a_hierarchy_is_one_array_a_device():
    """The marks a hierarchy makes, and the fields ``in_device_buffers`` (the VTK
    adapter, the sources, this file's ``amr_of``) puts in, are views of one array
    per device, levels in order: a level's boxes, and a device's boxes of any run of
    levels, are one stretch of it, which algorithms take as it is."""
    from tack import arrays

    for amr in (hierarchy(), td.amr_gaussian_pulse()):
        boxes = [b for _, b in amr]
        assert _is_view_of_one([b.ghosts.cells for b in boxes])
        assert _is_view_of_one([b.ghosts.points for b in boxes])
        for name in [n for n, _ in boxes[0].fields.entries()]:
            assert _is_view_of_one([b.fields[name].values for b in boxes]), name
            for level in amr.levels:
                assert arrays._joined_view([b.fields[name].values for b in level]) is not None


def test_writes_to_a_box_reach_its_level_array():
    amr = hierarchy()
    first, second = list(amr.levels[1])[:2]
    before = second.fields["c"].values.numpy()
    first.fields["c"].values.fill(-1.0)
    np.testing.assert_array_equal(second.fields["c"].values.numpy(), before)
    view = first.fields["c"].values._buffer
    n, start = first.fields["c"].values.shape[0], view._start
    assert (view._root.to_numpy()[start:start + n] == -1.0).all()


@needs_vtk
def test_vtk_to_dataset_gives_the_single_array_form():
    amr = td.amr_gaussian_pulse()
    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset
    back = vtk_to_dataset(dataset_to_vtk(amr))
    for boxes in back.levels:
        boxes = list(boxes)
        assert _is_view_of_one([b.fields["Gaussian-Pulse"].values for b in boxes])
    shared = vtk_to_dataset(dataset_to_vtk(amr), copy=False)
    assert all(getattr(b.fields["Gaussian-Pulse"].values._buffer, "_root", None) is None
               for _, b in shared)


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
@pytest.mark.parametrize("name, weights", [("c", None), ("c", "volume"), ("p", None),
                                           ("c", "c")])
def test_statistics_a_level_at_a_time_are_the_boxes(kind, name, weights):
    """Statistics reduce each level as one array: the level's own where the boxes
    are its views, a copy where they are not (boxes made one by one), and box by box
    before. All three agree (to the order of summation)."""
    def levels():
        return [[(image(lo, cells, h) if kind == "image" else _as(kind, image(lo, cells, h)))
                 for lo, cells in level] for level, h in
                zip([[((0, 0), (4, 8)), ((4, 0), (4, 8))],
                     [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
                     [((6, 6), (4, 4))]], [1.0, 0.5, 0.25])]

    views = td.statistics(amr_of(levels(), [2, 2]), name, weights)
    copies = td.statistics(td.AMRDataSet(levels(), [2, 2]), name, weights)
    amr = td.AMRDataSet(levels(), [2, 2])
    by_box = td.statistics(amr._as_pieces(), name, weights)
    for a in (views, copies):
        for field in ("n", "weight", "min", "max"):
            assert getattr(a, field) == getattr(by_box, field), field
        for field in ("sum", "mean", "m2", "m4"):
            np.testing.assert_allclose(getattr(a, field), getattr(by_box, field),
                                       rtol=1e-5, atol=1e-6, err_msg=field)
        # m3 sums cubes that nearly cancel: f32 rounding of the scale m2^1.5.
        np.testing.assert_allclose(a.m3, by_box.m3, atol=1e-6 * by_box.m2 ** 1.5)
        assert a.unit == by_box.unit and a.weight_unit == by_box.weight_unit


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
@pytest.mark.parametrize("name, weights", [("c", None), ("p", None), ("c", "volume"),
                                           ("c", "c"), ("k", None)])
def test_entropy_a_level_at_a_time_is_the_boxes(kind, name, weights):
    """Entropy takes each level's extrema and histogram as one array, as statistics
    takes its moments: the same counts as box by box, so the same bits without
    weights (counts are whole numbers) and the same to rounding with them. ``k``
    is an implicit field (``CountingArray``), which goes box by box."""
    def levels():
        out = [[(image(lo, cells, h) if kind == "image" else _as(kind, image(lo, cells, h)))
                for lo, cells in level] for level, h in
               zip([[((0, 0), (4, 8)), ((4, 0), (4, 8))],
                    [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
                    [((6, 6), (4, 4))]], [1.0, 0.5, 0.25])]
        for level in out:
            for box in level:
                box.fields["k"] = td.Field(td.Constant(box), tack.arrays.CountingArray(
                    box.num_cells, 0.0, 0.5, dtype=tack.f32))
        return out

    by_box = td.entropy(td.AMRDataSet(levels(), [2, 2])._as_pieces(), name, 7, weights)
    for amr in (amr_of(levels(), [2, 2]), td.AMRDataSet(levels(), [2, 2])):
        ours = td.entropy(amr, name, 7, weights)
        if weights is None:
            assert ours == by_box
        else:
            assert ours == pytest.approx(by_box, rel=1e-12)


def test_entropy_of_a_hierarchy_takes_a_scalar_field():
    amr = hierarchy()
    for _, box in amr:
        box.fields["v"] = td.Field(td.Constant(box), tack.zeros((box.num_cells,),
                                                                tack.vec3(tack.f32)))
    with pytest.raises(TypeError, match="scalar"):
        td.entropy(amr, "v")


def test_statistics_of_a_level_take_ids_that_reach_the_level(backend, monkeypatch):
    """A level's marks are its boxes' end to end, so the owned ids taken from them
    are as wide as the level needs, whatever one box's ids are: ``i64`` for a level
    past ``i32``'s limit (made small here, since 2**31 entries do not fit a test).
    Integer fields take them; a float field's level is read in place, its marks
    beside it, and takes none (#487)."""
    from importlib import import_module

    from tack.dataset import ghosts, ids

    stats = import_module("tack.dataset.algorithms.statistics")

    levels = _three_levels("image")
    for level in levels:
        for box in level:
            c = box.fields["c"].values.numpy()
            box.fields["i"] = td.Field(td.Constant(box), tack.array((4 * c).astype(np.int32)))
    amr = amr_of(levels, [2, 2])
    seen = []
    taking = ghosts.owned_ids

    def spy(marks, skipped, id_dtype):
        seen.append((marks.shape[0], id_dtype))
        return taking(marks, skipped, id_dtype)

    joins = []
    join = stats._level_arrays

    def record_join(boxes, given, d):
        joins.append(len(boxes))
        return join(boxes, given, d)

    monkeypatch.setattr(stats, "_level_arrays", record_join)
    monkeypatch.setattr(ghosts, "owned_ids", spy)
    monkeypatch.setattr(ids, "LIMIT", 8)
    td.statistics(amr, "i")
    assert seen and all(kind == tack.i64 for n, kind in seen if n > ids.LIMIT)
    assert len(joins) == len(levels)
    joins.clear()
    seen.clear()
    td.statistics(amr, "c")
    assert len(joins) == len(levels)
    assert bool(seen) == (not levels[0][0].device._backend.supports_f64)


@pytest.mark.parametrize("weights", [None, "volume", "w"])
def test_statistics_of_a_long_f32_field_are_accurate_on_every_device(backend, weights):
    """On a GPU, ``Array.sum()`` adds an f32 array with f32 partial sums. Over an AMR
    level of 160M cells reduced as one array, the volume came out 3e-4 off on Metal
    and the variance 0.7% (#314). The moments' sums are partial sums of a few hundred
    values, added in f64 on the host (``_sum``), so a field of 4M values (one array,
    as a level's are) agrees with NumPy's f64 moments of the same values. A
    level's cells have one volume, which is not a power of two here: adding equal
    f32 values in order rounds the same way every time (5880 off in that volume
    before the chunks were added with compensation)."""
    h = (0.3, 0.7, 0.11)
    data = td.uniform_grid((257, 129, 129), spacing=h)
    n = data.num_cells
    k = np.arange(n)
    x = (291.0 + 0.7 * np.sin(k * 1e-3)).astype(np.float32)
    w = (1.0 + 0.5 * np.cos(k * 7e-4)).astype(np.float32)
    data.fields["c"] = td.Field(td.Constant(data), tack.array(x))
    data.fields["w"] = td.Field(td.Constant(data), tack.array(w))
    got = td.statistics(data, "c", weights)
    xs = x.astype(np.float64)
    ws = {None: np.ones(n), "volume": np.full(n, float(np.prod(np.float32(h)))),
          "w": w.astype(np.float64)}[weights]
    total = ws.sum()
    mean = (ws * xs).sum() / total
    m2 = (ws * (xs - mean) ** 2).sum()
    assert got.n == n
    np.testing.assert_allclose(got.weight, total, rtol=3e-7)    # a cell's volume, in f32
    np.testing.assert_allclose(got.mean, mean, rtol=1e-7)
    np.testing.assert_allclose(got.m2, m2, rtol=1e-4)
    np.testing.assert_allclose(got.population_variance, m2 / total, rtol=1e-4)


def test_partial_sums_add_every_value_once(backend):
    """``_partial_sums``, which a GPU's statistics add in f64: every value once,
    the last chunk short."""
    from tack.dataset.algorithms.statistics import _SUM_CHUNK, _partial_sums

    for n in (1, _SUM_CHUNK, 1_000_003):
        x = np.random.default_rng(n).random(n).astype(np.float32)
        parts = tack.empty((-(-n // _SUM_CHUNK),), tack.f32)
        _partial_sums(tack.array(x), n, _SUM_CHUNK, parts)
        np.testing.assert_allclose(np.sum(parts.numpy(), dtype=np.float64),
                                   np.sum(x, dtype=np.float64), rtol=1e-6)
    # One value many times, as a level's cell volumes are: added in order without
    # compensation, every step rounds the same way (2e-6 here).
    n = 1_000_003
    v = np.float32(0.3) * np.float32(0.7) * np.float32(0.11)
    parts = tack.empty((-(-n // _SUM_CHUNK),), tack.f32)
    _partial_sums(tack.full((n,), v, tack.f32), n, _SUM_CHUNK, parts)
    np.testing.assert_allclose(np.sum(parts.numpy(), dtype=np.float64), n * float(v),
                               rtol=1e-7)


def _three_levels(kind):
    boxes = [[image(lo, cells, h) for lo, cells in level] for level, h in
             zip([[((0, 0), (4, 8)), ((4, 0), (4, 8))],
                  [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
                  [((6, 6), (4, 4))]], [1.0, 0.5, 0.25])]
    return boxes if kind == "image" else [[_as(kind, b) for b in level] for level in boxes]


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_fills_in_place_are_the_copying_fills(kind):
    """``ghost_cells`` and ``update_ghosts`` fill a device's boxes in place where they
    are one stretch of memory (``_Fill.run``), and through a copy where they are not
    (boxes made one by one); ``average_down`` reads the one stretch, or each box's
    array through a table, and writes a box at a time: the same bits either way, and
    the grown hierarchy is in the single-array form."""
    views = amr_of(_three_levels(kind), [2, 2])
    copies = td.AMRDataSet(_three_levels(kind), [2, 2])
    grown_views, grown_copies = td.ghost_cells(views), td.ghost_cells(copies)
    boxes = [b for _, b in grown_views]
    for name in ("c", "p"):
        assert _is_view_of_one([b.fields[name].values for b in boxes])
        for (_, a), (_, b) in zip(grown_views, grown_copies):
            np.testing.assert_array_equal(a.fields[name].values.numpy(),
                                          b.fields[name].values.numpy())
    for amr in (grown_views, grown_copies):
        for _, box in amr:
            box.fields["c"].values.fill(7.0)
        td.update_ghosts(amr, "c")
    for (_, a), (_, b) in zip(grown_views, grown_copies):
        np.testing.assert_array_equal(a.fields["c"].values.numpy(), b.fields["c"].values.numpy())
    for name in ("c", "p"):
        td.average_down(views, name)
        td.average_down(copies, name)
        for (_, a), (_, b) in zip(views, copies):
            np.testing.assert_array_equal(a.fields[name].values.numpy(),
                                          b.fields[name].values.numpy())


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_ghost_cells_and_averages_on_two_devices_are_one_devices(kind):
    """Every other box on a simulated second device: each device's boxes a group
    whose ghosts the other group's boxes fill, staged across by ``_Fill``'s plan
    (its remote sources, the only rows that come to the host). The grown marks
    and values, ``update_ghosts`` and ``average_down`` are one device's, bit for
    bit."""
    second = dispatch.as_device(_SecondCPU())
    one = amr_of(_three_levels(kind), [2, 2])
    two = amr_of([[b.to_device(second) if k % 2 else b for k, b in enumerate(level)]
                  for level in _three_levels(kind)], [2, 2])
    grown_one, grown_two = td.ghost_cells(one), td.ghost_cells(two)
    assert any(box.device == second for _, box in grown_two)
    assert all(any(group["m"] for group in grown_two._fills[what].boxes.values())
               for what in ("cells", "points"))      # sources staged across

    def same(a_amr, b_amr, names):
        for (_, a), (_, b) in zip(a_amr, b_amr):
            np.testing.assert_array_equal(a.ghosts.cells.numpy(), b.ghosts.cells.numpy())
            np.testing.assert_array_equal(a.ghosts.points.numpy(), b.ghosts.points.numpy())
            for name in names:
                np.testing.assert_array_equal(a.fields[name].values.numpy(),
                                              b.fields[name].values.numpy())

    same(grown_one, grown_two, ("c", "p"))
    for amr in (grown_one, grown_two):
        for _, box in amr:
            box.fields["c"].values.fill(7.0)
        td.update_ghosts(amr, "c")
    same(grown_one, grown_two, ("c",))
    for name in ("c", "p"):
        td.average_down(one, name)
        td.average_down(two, name)
    same(one, two, ("c", "p"))


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_average_down_on_two_devices_stays_in_its_arrays(kind):
    """A group's arrays have room after its own entries for the sources the other
    device's boxes stage. The kernels that scale and copy its own entries stop at
    them; read past them, results are unchanged (the staged sources are written
    after), so only bounds checks (debug mode) see it."""
    second = dispatch.as_device(_SecondCPU())
    two = amr_of([[b.to_device(second) if k % 2 else b for k, b in enumerate(level)]
                  for level in _three_levels(kind)], [2, 2])
    was = dispatch.debug_enabled()
    tack.set_debug(True)
    try:
        td.average_down(two, "c")
    finally:
        tack.set_debug(was)


def test_grown_boxes_on_two_devices_have_room_for_their_staged_sources():
    """``ghost_cells`` makes each group's arrays with room after its boxes for the
    sources the other device's boxes stage (``_with_room``), so the fills run in
    place: a group's values are one stretch with that room, as ``_Fill.run`` asks."""
    from tack import arrays

    second = dispatch.as_device(_SecondCPU())
    two = amr_of([[b.to_device(second) if k % 2 else b for k, b in enumerate(level)]
                  for level in _three_levels("image")], [2, 2])
    grown = td.ghost_cells(two)
    boxes = [box for _, box in grown]
    staged = 0
    for what in ("cells", "points"):
        fill = grown._fills[what]
        name = "c" if what == "cells" else "p"
        for g in fill.groups.blocks.local:
            m = fill.boxes[g]["m"]
            if m:
                parts = [boxes[i].fields[name].values for i in fill.groups.members[g]]
                assert arrays._joined_view(parts, m) is not None, (what, g)
                staged += 1
    assert staged


@pytest.mark.parametrize("kind", ["image", "curvilinear"])
@pytest.mark.parametrize("d", [2, 3])
def test_rows_meeting_more_boxes_than_they_keep_search_entry_by_entry(kind, d, monkeypatch):
    """``ghost_cells``' source kernels find the siblings meeting a row of a box's
    shell once (``row_boxes``), and a row meeting more than they keep
    (``_row_most``) searches the bins entry by entry. Keeping none, every row that
    meets a sibling does: the same grown hierarchy, bit for bit."""
    from tack.dataset.algorithms import amr_ghosts

    kept = td.ghost_cells(hierarchy(kind, d))
    monkeypatch.setattr(amr_ghosts, "_row_most", 0)
    searched = td.ghost_cells(hierarchy(kind, d))
    for (_, a), (_, b) in zip(kept, searched):
        np.testing.assert_array_equal(a.ghosts.cells.numpy(), b.ghosts.cells.numpy())
        np.testing.assert_array_equal(a.ghosts.points.numpy(), b.ghosts.points.numpy())
        for name in a.fields:
            np.testing.assert_array_equal(a.fields[name].values.numpy(),
                                          b.fields[name].values.numpy())


def _same_part(a, b):
    """Whether two datasets' attribute values are alike: the same object where the
    constructor keeps what it was given, else equal (containers by content)."""
    from tack.dataset.dataset import Fields
    from tack.dataset.sets import Sets

    if isinstance(a, Fields):
        return (type(b) is Fields and a._topology is b._topology
                and [(n, f) for n, f in a._entries] == [(n, f) for n, f in b._entries])
    if isinstance(a, Sets):
        return type(b) is Sets and a._topology is b._topology and dict(a) == dict(b)
    if isinstance(a, td.Field):
        return (type(b) is td.Field and a.space is b.space and a.values is b.values
                and a.unit == b.unit and a.gradient is b.gradient)
    return a is b or (type(a) is type(b) and a == b)


@pytest.mark.parametrize("parts", ["all", "none"])
def test_assembled_datasets_are_constructed_ones(parts):
    """``DataSet._assembled`` (what makes an AMR hierarchy's boxes by the thousand,
    in ``ghost_cells`` and ``vtk_to_dataset``) makes, without checking, the dataset
    ``DataSet(...)`` makes of the same parts: attribute for attribute, so a part the
    constructor sets is not one ``_assembled`` forgets."""
    from tack.dataset import GlobalIds
    from tack.dataset.dataset import DataSet

    box = image((2, 4), (4, 6), 0.5)
    topology = box.topology
    geometry = td.Field(td.H1(topology), box.geometry.values, "m")
    p = td.Field(td.H1(topology), box.fields["p"].values, "K")
    c = td.Field(td.Constant(topology), box.fields["c"].values)
    shared = td.Field(td.Constant(topology), box.fields["c"].values, "s")
    if parts == "all":
        ghosts = Ghosts(cells=tack.zeros(topology.num_cells, tack.u8),
                        points=tack.zeros(topology.num_points, tack.u8))
        ids = GlobalIds(cells=tack.arange(topology.num_cells, dtype=tack.i64),
                        points=tack.arange(topology.num_points, dtype=tack.i64))
        frame = {"origin": (1.0, 2.0, 3.0), "time": 0.5, "time_unit": "s"}
        entries = [("p", p), ("c", c), ("p", shared)]
    else:
        ghosts = ids = None
        frame = {"origin": (0.0, 0.0, 0.0), "time": None, "time_unit": None}
        entries = []
    made = DataSet(topology, geometry, fields=[((n, f.space), f) for n, f in entries],
                   ghosts=ghosts, global_ids=ids, **frame)
    assembled = DataSet._assembled(topology, geometry, entries, ghosts, ids, **frame)
    assert vars(assembled).keys() == vars(made).keys()
    for key, value in vars(made).items():
        assert _same_part(vars(assembled)[key], value), key
    assert assembled.unit == made.unit == "m" and assembled.dtype == made.dtype


def _same_vars(a, b, what):
    """``a`` and ``b`` have the same attributes, in the same order, of equal values:
    numbers, tuples, types; device arrays the same object (an image's shared
    identity); NumPy arrays equal; domain groups by their own attributes."""
    from tack.dataset.views import DomainGroup

    assert list(vars(a)) == list(vars(b)), what
    for key, x in vars(a).items():
        y = vars(b)[key]
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=f"{what}.{key}")
        elif isinstance(x, list) and x and isinstance(x[0], DomainGroup):
            assert [vars(g) for g in x] == [vars(g) for g in y], f"{what}.{key}"
        elif isinstance(x, tack.Array):
            assert x is y, f"{what}.{key}"
        elif key == "topology":                 # each its own box's (the caller's check)
            continue
        elif key != "_spaces":                  # weak references, per topology
            assert type(x) is type(y) and x == y, f"{what}.{key}"


@pytest.mark.parametrize("dims", [(3,), (3, 4), (3, 4, 5)])
def test_assembled_parts_are_constructed_ones(dims):
    """The parts an AMR hierarchy's boxes are made of by the thousand, assembled
    without their constructors' checks (``StructuredTopology._assembled``,
    ``UniformCoordinates._assembled``, ``Field._assembled``), are the ones the
    constructors make: attribute for attribute, in order."""
    from tack.arrays import UniformCoordinates
    from tack.dataset import StructuredTopology, ids
    from tack.runtime.dispatch import backend_of

    offset = tuple(range(2, 2 + len(dims)))
    made = StructuredTopology(dims, offset=offset)
    n = max(made.num_points, 12 * made.num_cells)
    _same_vars(StructuredTopology._assembled(dims, offset, ids.choose(None, n),
                                             backend_of(None)), made, "topology")
    three = dims + (1,) * (3 - len(dims))
    for dtype in (tack.f32, tack.f64):
        made = UniformCoordinates(dims, (0.5, -1.0, 2.0), (0.25, 0.5, 1.0), dtype=dtype)
        _same_vars(UniformCoordinates._assembled(three, (0.5, -1.0, 2.0), (0.25, 0.5, 1.0),
                                                 dtype, tack.get_default_device()),
                   made, "coordinates")
    topology = StructuredTopology(dims)
    values = tack.zeros(topology.num_points, tack.f32)
    made = td.Field(td.H1(topology), values, "K")
    assembled = td.Field._assembled(td.H1(topology), values, "K")
    assert list(vars(assembled)) == list(vars(made))
    assert all(vars(assembled)[k] is v or vars(assembled)[k] == v for k, v in vars(made).items())
    cells = tack.zeros(topology.num_cells, tack.u8)
    points = tack.zeros(topology.num_points, tack.u8)
    for given in ((cells, points), (cells, None), (None, points)):
        made, assembled = Ghosts(*given), Ghosts._assembled(*given)
        assert list(vars(assembled)) == list(vars(made))
        assert all(vars(assembled)[k] is v for k, v in vars(made).items())


@needs_vtk
@pytest.mark.parametrize("copy", [True, False])
@pytest.mark.parametrize("source", ["pulse", "hierarchy", "ghosts"])
def test_staged_boxes_are_the_boxes_converted_one_by_one(source, copy, monkeypatch):
    """``vtk_to_dataset`` of a ``vtkOverlappingAMR`` stages its boxes' values in one
    array a field (copying; or shares blocks lying end to end, ``copy=False``) and
    makes each image box from parts made without their checks
    (``_ImageBoxes``, ``DataSet._assembled``). The boxes are the ones the long
    way, ``_vtk_to_dataset`` of each block, makes: attribute for attribute, in
    order (the topology, the coordinates, the fields and their spaces), marks,
    global ids and frame."""
    from tack.interop import vtk as interop
    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset

    amr = td.amr_gaussian_pulse() if source == "pulse" else hierarchy("image", 3)
    if source == "hierarchy":
        for _, box in amr:
            box.fields["p"] = td.Field(box.fields["p"].space, box.fields["p"].values, "K")
    vtk = dataset_to_vtk(amr)
    if source == "ghosts":                      # VTK's own marks, and global ids
        from vtkmodules.vtkCommonCore import vtkIdTypeArray

        for block in _vtk_blocks(vtk):
            ids = vtkIdTypeArray(np.arange(block.GetNumberOfCells()))
            ids.SetName("ids")
            block.GetCellData().SetGlobalIds(ids)
    quick_box, made = interop._ImageBoxes.box, []
    monkeypatch.setattr(interop._ImageBoxes, "box",
                        lambda self, block, lo: made.append(quick_box(self, block, lo))
                        or made[-1])
    quick = vtk_to_dataset(vtk, copy=copy)
    assert made and None not in made                   # every box the quick way
    monkeypatch.setattr(interop._ImageBoxes, "box", lambda self, block, lo: None)
    long = vtk_to_dataset(vtk, copy=copy)
    for (_, a), (_, b) in zip(quick, long, strict=True):
        assert vars(a).keys() == vars(b).keys()
        _same_vars(a.topology, b.topology, "topology")
        _same_vars(a.geometry.values, b.geometry.values, "coordinates")
        assert type(a.geometry.space) is type(b.geometry.space)
        assert a.geometry.unit == b.geometry.unit and a.geometry.gradient is None
        assert [(n, type(f.space), f.unit) for n, f in a.fields.entries()] == \
            [(n, type(f.space), f.unit) for n, f in b.fields.entries()]
        for (_, fa), (_, fb) in zip(a.fields.entries(), b.fields.entries()):
            assert list(vars(fa)) == list(vars(fb)) and fa.gradient is fb.gradient is None
            assert fa.space.topology is a.topology and fb.space.topology is b.topology
            _same_vars(fa.space, fb.space, "space")
            np.testing.assert_array_equal(fa.values.numpy(), fb.values.numpy())
        for kind in ("cells", "points"):
            ma, mb = getattr(a.ghosts, kind), getattr(b.ghosts, kind)
            assert (ma is None) == (mb is None)
            if ma is not None:
                np.testing.assert_array_equal(ma.numpy(), mb.numpy())
            ia = getattr(a.global_ids, kind, None)
            ib = getattr(b.global_ids, kind, None)
            assert (ia is None) == (ib is None)
            if ia is not None:
                np.testing.assert_array_equal(ia.numpy(), ib.numpy())
        assert (a.global_ids is None) == (source != "ghosts")
        assert (a.origin, a.unit, a.time, a.time_unit, a.dtype) == \
            (b.origin, b.unit, b.time, b.time_unit, b.dtype)


def _vtk_blocks(out):
    """A VTK export's blocks in the hierarchy's order: a ``vtkOverlappingAMR``'s, or
    the levels' partitions of a collection."""
    if out.class_name == "vtkOverlappingAMR":
        return [out.GetDataSetAsCartesianGrid(level, i)
                for level in range(out.GetNumberOfLevels())
                for i in range(out.GetNumberOfBlocks(level))]
    return [out.GetPartitionedDataSet(level).GetPartition(i)
            for level in range(out.number_of_partitioned_data_sets)
            for i in range(out.GetPartitionedDataSet(level).number_of_partitions)]


@needs_vtk
@pytest.mark.parametrize("kind", ["image", "curvilinear"])
def test_a_hierarchy_given_to_vtk_without_copies_shares_its_arrays(kind):
    """``dataset_to_vtk(amr, copy=False)`` hands VTK the boxes' own memory, as it does
    any dataset's: each block's arrays point at the box's views, at their offsets in
    the one array of the field, for a ``vtkOverlappingAMR`` (images) and for the
    collection of levels a curvilinear hierarchy becomes. ``copy=True`` copies."""
    amr = amr_of(_three_levels(kind), [2, 2])
    boxes = [box for _, box in amr]
    shared, copied = dataset_to_vtk(amr, copy=False), dataset_to_vtk(amr)
    assert shared.class_name == ("vtkOverlappingAMR" if kind == "image"
                                 else "vtkPartitionedDataSetCollection")
    for name, data in (("c", "GetCellData"), ("p", "GetPointData")):
        views = [box.fields[name].values for box in boxes]
        root = views[0]._buffer._root
        assert all(v._buffer._root is root for v in views)
        size = views[0].dtype.numpy_dtype.itemsize
        for block, view in zip(_vtk_blocks(shared), views):
            at = np.asarray(getattr(block, data)().GetArray(name)).ctypes.data
            assert at == root.address + view._buffer._start * size
        for block, view in zip(_vtk_blocks(copied), views):
            at = np.asarray(getattr(block, data)().GetArray(name)).ctypes.data
            assert at != root.address + view._buffer._start * size


@needs_vtk
def test_blocks_lying_end_to_end_come_back_as_one_shared_array():
    """``vtk_to_dataset(amr, copy=False)`` of a ``vtkOverlappingAMR`` whose blocks' arrays
    lie end to end in memory (a field read into one array, each block a view of it,
    as ``dataset_to_vtk(amr, copy=False)`` and a NumPy reader lay them out) shares
    them as one array a field, each box's values a view of it, over the same memory;
    it outlives the VTK and Tack objects it came from. Blocks that do not abut (a
    copy), or values converted to another type, are taken box by box, alike."""
    import gc

    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset

    amr = amr_of(_three_levels("image"), [2, 2])
    expected = {name: [box.fields[name].values.numpy() for _, box in amr]
                for name in ("c", "p")}
    roots = {name: next(iter(amr))[1].fields[name].values._buffer._root for name in expected}
    vtk = dataset_to_vtk(amr, copy=False)
    back = vtk_to_dataset(vtk, copy=False, dtype=None)
    for name, values in expected.items():
        views = [box.fields[name].values for _, box in back]
        assert _is_view_of_one(views)
        assert views[0]._buffer._root.address == roots[name].address    # the same memory
        for view, want in zip(views, values):
            np.testing.assert_array_equal(view.numpy(), want)
    del amr, vtk, roots
    gc.collect()
    for name, values in expected.items():
        for (_, box), want in zip(back, values):
            np.testing.assert_array_equal(box.fields[name].values.numpy(), want)

    apart = vtk_to_dataset(dataset_to_vtk(amr_of(_three_levels("image"), [2, 2])),
                           copy=False, dtype=None)
    converted = vtk_to_dataset(dataset_to_vtk(amr_of(_three_levels("image"), [2, 2]),
                                              copy=False), copy=False, dtype=tack.f64)
    for other in (apart, converted):
        assert not _is_view_of_one([box.fields["c"].values for _, box in other])
        for (_, box), want in zip(other, expected["c"]):
            np.testing.assert_array_equal(box.fields["c"].values.numpy(), want)


def _numpy_moments(x, marks, w):
    keep = marks == 0
    xs = x[keep]
    ws = np.ones(keep.sum()) if w is None else w[keep]
    total = ws.sum()
    mean = (ws * xs).sum() / total
    return (keep.sum(), total, (ws * ws).sum(), xs.min(), xs.max(), (ws * xs).sum(), mean,
            (ws * (xs - mean) ** 2).sum(), (ws * (xs - mean) ** 3).sum(),
            (ws * (xs - mean) ** 4).sum())


@pytest.mark.parametrize("weighted", [False, True])
def test_a_level_s_moments_in_one_pass_are_numpy_s(f64_backend, weighted):
    """A float field's level is read once (`_one_pass_moments`, #487): chunks sum
    the powers of each owned value's difference from the chunk's first owned one,
    in f64, and are merged in order. It agrees with NumPy's two passes over the
    owned values whatever the skipped entries hold (a NaN first, values of 1e30
    that a shift taken from them would ruin), over chunks with few owned values or
    none, merged on the device and on the host, and a NaN among the owned values
    makes the moments NaN."""
    from tack.dataset.algorithms.statistics import _MERGE_GROUP, _MOMENT_CHUNK, _one_pass_moments

    rng = np.random.default_rng(487)
    n = (_MERGE_GROUP + 3) * _MOMENT_CHUNK + 1001        # merged on the device too
    for x in (rng.normal(3.0, 2.0, n), rng.lognormal(0.0, 3.0, n)):
        marks = (rng.random(n) < 0.2).astype(np.uint8) * 4
        marks[_MOMENT_CHUNK:2 * _MOMENT_CHUNK] = 4                 # a chunk of ghosts...
        marks[_MOMENT_CHUNK + 77:_MOMENT_CHUNK + 80] = 0           # ...but three
        x[marks != 0] = 1e30
        x[0], marks[0] = np.nan, 4
        w = rng.random(n) if weighted else None
        got = _one_pass_moments(tack.array(x), tack.array(marks), 4,
                                None if w is None else tack.array(w))
        np.testing.assert_allclose(got[:10], _numpy_moments(x, marks, w), rtol=1e-11)
    assert _one_pass_moments(tack.array(x), tack.array(np.full(n, 4, np.uint8)), 4, None) is None
    x[5000] = np.nan
    got = _one_pass_moments(tack.array(x), None, 0, None)
    assert all(np.isnan(got[k]) for k in (3, 4, 6, 7))


@pytest.mark.parametrize("merge_group", [64, 2], ids=["host", "device"])
@pytest.mark.parametrize("leading_weight", [0.0, -0.125, np.nan])
def test_chunk_weights_are_validated_over_the_level(f64_backend, monkeypatch, merge_group, leading_weight):
    from importlib import import_module

    stats = import_module("tack.dataset.algorithms.statistics")
    monkeypatch.setattr(stats, "_MOMENT_CHUNK", 4)
    monkeypatch.setattr(stats, "_MERGE_GROUP", merge_group)
    x = np.tile([1., 3., 2., 4.], 5)
    w = np.ones_like(x)
    w[:8] = leading_weight
    box = td.uniform_grid((len(x) + 1, 2))
    box.fields["x"] = td.Field(td.Constant(box), tack.array(x))
    box.fields["w"] = td.Field(td.Constant(box), tack.array(w))
    amr = amr_of([[box]])
    if np.isnan(leading_weight):
        with pytest.raises(ValueError, match="positive sum of weights"):
            td.statistics(amr, "x", weights="w")
    else:
        got = td.statistics(amr, "x", weights="w")
        expected = td.statistics(box, "x", weights="w")
        np.testing.assert_allclose(got[:-2], expected[:-2], atol=1e-14)


def test_a_zero_weight_outlier_and_cancelling_values(f64_backend):
    from tack.dataset.algorithms.statistics import _one_pass_moments

    x = np.array([1e20, 1., 2., 3.])
    w = np.array([0., 1., 1., 1.])
    got = _one_pass_moments(tack.array(x), None, 0, tack.array(w))
    np.testing.assert_allclose(got[:10], _numpy_moments(x, np.zeros(4), w), atol=1e-14)
    # The weighted mean of the two nearby values is halfway between floats;
    # the zero-weight first value forces the chunk to choose a new center.
    spacing = np.spacing(1e14)
    x = np.array([1e20, 1e14, 1e14 + spacing])
    got = _one_pass_moments(tack.array(x), None, 0, tack.array(np.array([0., 1., 1.])))
    np.testing.assert_allclose((got.m2, got.m3, got.m4),
                               (2 * (spacing / 2) ** 2, 0., 2 * (spacing / 2) ** 4), atol=0)

    x = np.array([1e16, -1e16, 1.])
    got = _one_pass_moments(tack.array(x), None, 0, None)
    assert got[5] == 1.0 and got[6] == 1.0 / 3.0


def test_a_finite_field_can_have_an_infinite_sum(f64_backend):
    from tack.dataset.algorithms.statistics import _one_pass_moments

    with np.errstate(over="ignore", invalid="ignore"):
        got = _one_pass_moments(tack.array(np.full(4, 1e308)), None, 0, None)
    assert got[5] == np.inf and got[6] == np.inf


def test_moment_merges_are_independent_of_weight_scale(f64_backend, monkeypatch):
    from importlib import import_module

    stats = import_module("tack.dataset.algorithms.statistics")
    monkeypatch.setattr(stats, "_MOMENT_CHUNK", 4)
    monkeypatch.setattr(stats, "_MERGE_GROUP", 2)
    x = np.arange(31, dtype=np.float64) ** 2
    for scale in (1e-120, 1e120):
        w = np.full_like(x, scale)
        got = stats._one_pass_moments(tack.array(x), None, 0, tack.array(w))
        np.testing.assert_allclose(got[:10], _numpy_moments(x, np.zeros(x.size), w), rtol=1e-12, atol=0)


def test_statistics_of_amr_rejects_a_vector_field():
    grid = td.uniform_grid((2, 2))
    grid.fields["position"] = grid.geometry
    with pytest.raises(TypeError, match="statistics takes a scalar field"):
        td.statistics(amr_of([[grid]]), "position")


def test_amr_statistics_uses_each_fields_own_ghost_marks():
    left, right = [image((x, 0), (2, 2), 1.) for x in (0, 2)]
    left.fields["mixed"] = left.fields["c"]
    right.fields["mixed"] = right.fields["p"]
    amr = td.AMRDataSet([[left, right]])
    got = td.statistics(amr, "mixed")
    expected = td.statistics(amr._as_pieces(), "mixed")
    np.testing.assert_allclose(got[:-2], expected[:-2])


@pytest.mark.parametrize("merge_group", [64, 2], ids=["host", "device"])
def test_chunk_merges_keep_low_bits_of_means_and_sums(f64_backend, monkeypatch, merge_group):
    from importlib import import_module

    stats = import_module("tack.dataset.algorithms.statistics")
    monkeypatch.setattr(stats, "_MOMENT_CHUNK", 4)
    monkeypatch.setattr(stats, "_MERGE_GROUP", merge_group)
    grid = td.uniform_grid((17, 2))
    space = td.Constant(grid)
    # Half the chunks have a mean halfway between adjacent representable values.
    offsets = np.array([0., 0., 0., 0., 0., 2., 0., 2.] * 2)
    grid.fields["x"] = td.Field(space, tack.array(1e16 + offsets))
    result = td.statistics(td.AMRDataSet([[grid]]), "x")
    centered = offsets - offsets.mean()
    np.testing.assert_allclose((result.m2, result.m3, result.m4),
                               [np.sum(centered ** k) for k in (2, 3, 4)], rtol=1e-14)

    for positions in ((0, 1, 2), (0, 1, 4), (0, 4, 8)):
        x = np.zeros(16)
        x[list(positions)] = [1e16, 1., -1e16]
        grid.fields["x"] = td.Field(space, tack.array(x))
        result = td.statistics(td.AMRDataSet([[grid]]), "x")
        assert result.sum == 1. and result.mean == 1. / len(x)

    grid.fields["x"] = td.Field(space, tack.array(np.full(16, 2e307)))
    with np.errstate(over="ignore", invalid="ignore"):
        result = td.statistics(td.AMRDataSet([[grid]]), "x")
    assert result.sum == np.inf and result.mean == np.inf


@pytest.mark.parametrize("weight", [1e-120, 1e120])
def test_standardized_moments_are_independent_of_units_and_weight_scale(f64_backend, weight):
    grid = td.uniform_grid((3, 2))
    space = td.Constant(grid)
    scale = 1e-25 if weight < 1 else 1e25
    grid.fields["x"] = td.Field(space, tack.array(np.array([2., 4.]) * scale))
    grid.fields["w"] = td.Field(space, tack.array(np.full(2, weight)))
    result = td.statistics(td.AMRDataSet([[grid]]), "x", weights="w")
    assert result.population_stddev == pytest.approx(scale, abs=0)
    assert result.skewness == pytest.approx(0., abs=1e-14)
    assert result.kurtosis == pytest.approx(1.)


@pytest.mark.parametrize("mixed", ["values", "weights"])
def test_statistics_of_boxes_with_different_storage_types(f64_backend, mixed):
    left, right = [image((x, 0), (2, 2), 1.) for x in (0, 2)]
    for key in ("values", "weights"):
        for box in (left, right):
            dtype = np.float64 if box is right and mixed == key else np.float32
            box.fields[key] = td.Field(td.Constant(box), tack.array(np.arange(1, 5, dtype=dtype)))
    amr = td.AMRDataSet([[left, right]])
    got = td.statistics(amr, "values", weights="weights")
    expected = td.statistics(amr._as_pieces(), "values", weights="weights")
    np.testing.assert_allclose(got[:-2], expected[:-2])
