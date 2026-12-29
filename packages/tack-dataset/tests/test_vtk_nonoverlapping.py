# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``vtkNonOverlappingAMR``, a hierarchy's leaves alone, to and from ``AMRDataSet``, and in the
VTK wrappers. The hierarchies are octrees of blocks, their values functions of the place."""

import itertools
import os

import numpy as np
import pytest

pytest.importorskip("vtkmodules")

import vtkmodules.vtkCommonDataModel as dm
from vtkmodules.vtkCommonCore import vtkDataArray, vtkFloatArray

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset import Ghosts
from tack.interop.vtk import _nonoverlapping, dataset_to_vtk, vtk_to_dataset
from tack.interop.vtk import algorithms as ta

pytestmark = pytest.mark.quick

GHOSTS = "vtkGhostType"


@pytest.fixture(autouse=True)
def cpu():
    with tack.device("cpu"):
        yield


def _octree(d, n=4, levels=3):
    """``[(level, lo)]``: blocks of ``n`` cells a side, some of each level's refined. Nothing
    is refined at the low corner, so a coarse block sits there."""
    out, here = [], [tuple(n * a for a in at) for at in np.ndindex(*(3,) * d)]
    for level in range(levels):
        finer = []
        for lo in here:
            k = sum(lo) // n
            if level < levels - 1 and k % 3 == 1:
                finer += [tuple(2 * a + n * b for a, b in zip(lo, at))
                          for at in np.ndindex(*(2,) * d)]
            else:
                out.append((level, lo))
        here = finer
    return out


def _block(level, lo, d, n=4, origin=(1.0, 2.0, 3.0), h=0.5):
    """An image block, extent from 0, with cell, point, vector and integer arrays."""
    step = np.array([h / 2 ** level if a < d else 1.0 for a in range(3)])
    corner = np.array(origin) + np.array((*lo, 0, 0)[:3]) * step
    dims = [n + 1 if a < d else 1 for a in range(3)]
    out = dm.vtkImageData(dimensions=dims, origin=tuple(corner), spacing=tuple(step))
    x, y, z = (corner[a] + step[a] * np.arange(dims[a]) for a in range(3))
    points = (np.sin(x)[None, None] + np.cos(y)[None, :, None] + z[:, None, None]).reshape(-1)
    centre = [c[:-1] + step[a] / 2 if a < d else c for a, c in enumerate((x, y, z))]
    cells = (centre[0][None, None] + 2 * centre[1][None, :, None]
             + 3 * centre[2][:, None, None]).reshape(-1)
    out.point_data["p"] = points
    out.cell_data["c"] = cells.astype(np.float32)
    out.cell_data["Normals"] = np.stack([cells, -cells, 0 * cells], 1)
    out.cell_data["label"] = np.full(len(cells), 10 * level, np.int32)
    out.cell_data.GetAbstractArray("c").GetInformation().Set(vtkDataArray.UNITS_LABEL(), "K")
    return out


def _amr(blocks, count=None):
    """A ``vtkNonOverlappingAMR`` of ``[(level, block)]``."""
    count = count or 1 + max(level for level, _ in blocks)
    levels = [[b for at, b in blocks if at == level] for level in range(count)]
    out = dm.vtkNonOverlappingAMR()
    out.Initialize([len(row) for row in levels])
    for level, row in enumerate(levels):
        for index, block in enumerate(row):
            out.SetDataSet(level, index, block)
    return out


def _tree(d, **kwargs):
    return _amr([(level, _block(level, lo, d, **kwargs)) for level, lo in _octree(d)])


def _same_blocks(got, expected, atol=1e-12):
    assert got.GetClassName() == "vtkNonOverlappingAMR"
    levels = range(expected.GetNumberOfLevels())
    assert [got.GetNumberOfBlocks(l) for l in range(got.GetNumberOfLevels())] == \
        [expected.GetNumberOfBlocks(l) for l in levels]
    for (level, index, a), (*at, b) in zip(ta._blocks(got), ta._blocks(expected)):
        assert [level, index] == at
        assert a.GetDimensions() == b.GetDimensions() and a.GetExtent() == b.GetExtent()
        np.testing.assert_allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=atol)
        np.testing.assert_allclose(a.GetSpacing(), b.GetSpacing(), rtol=1e-12)
        for mine, other in ((a.GetPointData(), b.GetPointData()),
                            (a.GetCellData(), b.GetCellData())):
            names = sorted(name for name, _ in _arrays(other))
            assert sorted(name for name, _ in _arrays(mine)) == names
            for name, array in _arrays(other):
                values = np.asarray(mine.GetAbstractArray(name))
                assert values.dtype == np.asarray(array).dtype
                np.testing.assert_array_equal(values, np.asarray(array))


def _arrays(attributes):
    return [(attributes.GetArrayName(i), attributes.GetAbstractArray(i))
            for i in range(attributes.GetNumberOfArrays())]


def _same_hierarchy(a, b):
    assert a.ratios == b.ratios and a.num_levels == b.num_levels and a.domain == b.domain
    for level in range(a.num_levels):
        np.testing.assert_array_equal(a.boxes(level), b.boxes(level))
        np.testing.assert_array_equal(a.added(level), b.added(level))
        assert len(a.levels[level]) == len(b.levels[level])
        for x, y in zip(a.levels[level], b.levels[level]):
            assert x.origin == y.origin and x.time == y.time and x.dtype == y.dtype
            np.testing.assert_array_equal(x.world_positions(), y.world_positions())
            np.testing.assert_array_equal(x.ghosts.cells.numpy(), y.ghosts.cells.numpy())
            np.testing.assert_array_equal(x.ghosts.points.numpy(), y.ghosts.points.numpy())
            assert [name for name, _ in x.fields.entries()] == \
                [name for name, _ in y.fields.entries()]
            for (_, f), (_, g) in zip(x.fields.entries(), y.fields.entries()):
                assert type(f.space) is type(g.space) and f.unit == g.unit
                assert f.values.dtype == g.values.dtype
                np.testing.assert_array_equal(f.values.numpy(), g.values.numpy())


# -- reading ------------------------------------------------------------------------------

@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("options", [{}, {"dtype": None}, {"dtype": None, "copy": False}])
def test_blocks_are_placed_and_completed(d, options, monkeypatch):
    """The boxes are the octree's, with the parents under them; blocks read in bulk and one
    by one give the same hierarchy."""
    amr = vtk_to_dataset(_tree(d), **options)
    assert amr._store is not None and amr.ratios == ((2,) * d + (1,) * (3 - d),) * 2
    tree = _octree(d)
    for level in range(3):
        own = amr.boxes(level)[~amr.added(level)]
        assert [tuple(b) for b in own[:, 0, :d].tolist()] == \
            [lo for at, lo in tree if at == level]
        assert ((own[:, 1] - own[:, 0])[:, :d] == 4).all()
    amr._check_nesting()
    box = next(box for level, box in amr if level == 0)
    np.testing.assert_allclose(box.world_positions()[0], (1.0, 2.0, 3.0))
    assert box.fields["c"].unit == "K"
    parent = amr.levels[1][int(np.flatnonzero(amr.added(1))[0])]
    assert (parent.ghosts.cells.numpy() == Ghosts.REFINEDCELL).all()

    monkeypatch.setattr(_nonoverlapping, "values_of", lambda *args: None)
    _same_hierarchy(amr, vtk_to_dataset(_tree(d), **options))


def test_the_added_boxes_hold_the_leaves_averages():
    amr = vtk_to_dataset(_tree(3), dtype=None)
    copy = vtk_to_dataset(_tree(3), dtype=None)
    td.average_down(copy, "c")
    for (_, a), (_, b) in zip(amr, copy):
        np.testing.assert_allclose(a.fields["c"].values.numpy(), b.fields["c"].values.numpy(),
                                   rtol=1e-6)
    # Linear in the place, so an average is the value at the coarse cell's centre.
    for _, box in amr:
        x = box.world_positions().reshape(5, 5, 5, 3)
        x = np.mean([x[a:a + 4, b:b + 4, c:c + 4] for a, b, c in np.ndindex(2, 2, 2)], axis=0)
        np.testing.assert_allclose(box.fields["c"].values.numpy(),
                                   (x @ [1.0, 2.0, 3.0]).reshape(-1), rtol=1e-6)


@pytest.mark.parametrize("extent", [3, 40])
def test_a_block_is_placed_by_its_extent_too(extent):
    """A block whose extent does not start at 0 has its origin elsewhere."""
    tree = _tree(2)
    for _, _, block in ta._blocks(tree):
        h = block.GetSpacing()[0]
        x, y, z = block.GetOrigin()
        block.SetExtent(extent, extent + 4, -1, 3, 0, 0)
        block.SetOrigin(x - extent * h, y + h, z)
    _same_hierarchy(vtk_to_dataset(tree), vtk_to_dataset(_tree(2)))


def test_levels_without_blocks():
    """Between two with blocks the ratio is shared alike; before the first and after the last
    the nearest is taken, or 2."""
    coarse, fine = _block(0, (0, 0), 2), [
        _block(2, lo, 2) for lo in itertools.product(range(16, 32, 4), range(0, 16, 4))]
    amr = vtk_to_dataset(_amr([(1, coarse), *((3, b) for b in fine)], 5))
    assert amr.ratios == ((2, 2, 1),) * 4
    assert [len(amr.boxes(level)) for level in range(5)] == [1, 2, 4, 16, 0]
    assert [int(amr.added(level).sum()) for level in range(5)] == [1, 1, 4, 0, 0]
    assert vtk_to_dataset(_amr([(1, coarse)])).ratios == ((2, 2, 1),)
    back = dataset_to_vtk(amr, leaves=True)
    assert [back.GetNumberOfBlocks(level) for level in range(5)] == [0, 1, 0, 16, 0]


def test_blocks_placed_in_single_precision():
    """Corners rounded to f32, thousands of cells from the origin, snap to the lattice."""
    tree = _tree(3, origin=(40.1, 0.3, -77.7), h=0.1)
    exact = vtk_to_dataset(tree, dtype=None)
    for _, _, block in ta._blocks(tree):
        block.SetOrigin(*np.asarray(block.GetOrigin(), np.float32).tolist())
    rounded = vtk_to_dataset(tree, dtype=None)
    for level in range(3):
        np.testing.assert_array_equal(exact.boxes(level), rounded.boxes(level))
    # Far from zero for its size: f32 positions are kept from an origin near the data.
    near = vtk_to_dataset(_tree(3, origin=(4000.1, 0.3, -77.7), h=0.1))
    box = next(box for _, box in near)
    assert box.dtype == tack.f32 and box.origin == (4000.0, 0.0, -78.0)
    np.testing.assert_allclose(box.world_positions()[0], (4000.1, 0.3, -77.7), atol=1e-6)
    given = vtk_to_dataset(_tree(3), origin=(1.0, 0.0, 0.0))
    assert next(box for _, box in given).origin == (1.0, 0.0, 0.0)


def test_blocks_that_are_not_alike_in_kind_are_read_one_by_one():
    """An implicit array, hidden cells or global ids have no place in one array a field; a
    field some blocks lack is refused, as ``from_leaves`` refuses it."""
    from vtkmodules.vtkCommonCore import vtkConstantArray

    plain, tree = _tree(2), _tree(2)
    for _, _, block in ta._blocks(tree):
        block.cell_data["one"] = vtkConstantArray[np.float64](16, 2.5)
        marks = np.zeros(16, np.uint8)
        marks[3] = Ghosts.HIDDENCELL
        block.cell_data[GHOSTS] = marks
    amr = vtk_to_dataset(tree)
    for level, pieces in enumerate(amr.levels):
        for box, added in zip(pieces, amr.added(level)):
            if not added:
                assert (box.fields["one"].values.numpy() == 2.5).all()
                assert box.ghosts.cells.numpy()[3] & Ghosts.HIDDENCELL
    back = dataset_to_vtk(amr, leaves=True)
    for _, _, block in ta._blocks(back):
        assert np.asarray(block.cell_data[GHOSTS]).tolist() == \
            [32 if i == 3 else 0 for i in range(16)]
        assert GHOSTS not in block.point_data.keys()

    next(ta._blocks(plain))[2].cell_data.RemoveArray("c")
    with pytest.raises(ValueError, match="same fields.*'c'"):
        vtk_to_dataset(plain)


def _off_lattice(tree):
    block = tree.GetDataSetAsCartesianGrid(1, 0)
    block.SetOrigin(block.GetOrigin()[0] + 0.01, *block.GetOrigin()[1:])


def _stretched(tree):
    tree.GetDataSetAsCartesianGrid(1, 1).SetSpacing(0.25, 0.26, 1.0)


def _between_ratios(tree):
    for k in range(tree.GetNumberOfBlocks(1)):
        tree.GetDataSetAsCartesianGrid(1, k).SetSpacing(0.3, 0.3, 1.0)


def _rectilinear(tree):
    tree.SetDataSet(0, 0, dm.vtkRectilinearGrid(dimensions=(5, 5, 1)))


def _turned(tree):
    tree.GetDataSetAsCartesianGrid(0, 0).direction_matrix = (0, -1, 0, 1, 0, 0, 0, 0, 1)


def _ghosted(tree):
    marks = np.zeros(16, np.uint8)
    marks[0] = Ghosts.DUPLICATECELL
    tree.GetDataSetAsCartesianGrid(0, 1).cell_data[GHOSTS] = marks


def _out_of_plane(tree):
    block = tree.GetDataSetAsCartesianGrid(0, 0)
    block.SetOrigin(*block.GetOrigin()[:2], 9.0)


def _overlapping(tree):
    a, b = (tree.GetDataSetAsCartesianGrid(0, k) for k in (0, 1))
    b.SetOrigin(a.GetOrigin())


@pytest.mark.parametrize("change, said", [
    (_off_lattice, "off its level's lattice"), (_stretched, "different spacings"),
    (_between_ratios, "not a whole number of times"), (_rectilinear, "vtkRectilinearGrid"),
    (_turned, "not axis-aligned"), (_ghosted, "ghost cells"), (_out_of_plane, "one plane"),
    (_overlapping, "overlap")])
def test_blocks_that_cannot_be_placed_are_refused(change, said):
    tree = _tree(2)
    change(tree)
    with pytest.raises(ValueError, match=said):
        vtk_to_dataset(tree)


def test_more_refusals():
    with pytest.raises(ValueError, match="a block somewhere"):
        vtk_to_dataset(_amr([], 2))
    with pytest.raises(ValueError, match="no cells"):
        vtk_to_dataset(_amr([(0, dm.vtkImageData(dimensions=(1, 1, 1)))]))
    # One VTK hierarchy's blocks are alike in their axes; two ranks' need not be.
    flat, solid = _nonoverlapping._images([(0, 0, _block(0, (0, 0), 2))]), \
        _nonoverlapping._images([(0, 0, _block(0, (0, 0, 0), 3))])
    with pytest.raises(ValueError, match="the same axes"):
        _nonoverlapping._placed([np.concatenate(p) for p in zip(flat, solid)], slice(0, 1), 1)
    with pytest.raises(ValueError, match="first 2 axes"):
        vtk_to_dataset(_amr([(0, dm.vtkImageData(dimensions=(5, 1, 5)))]))
    with pytest.raises(ValueError, match="no whole refinement ratio"):
        vtk_to_dataset(_amr([(0, _block(0, (0, 0), 2)), (2, _block(1, (8, 0), 2))]))


# -- writing ------------------------------------------------------------------------------

@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("copy", [True, False])
def test_the_leaves_go_back_as_they_came(d, copy, monkeypatch):
    tree = _tree(d)
    tree.GetInformation().Set(dm.vtkDataObject.DATA_TIME_STEP(), 2.5)
    amr = vtk_to_dataset(tree, dtype=None)
    assert amr._store.frame["time"] == 2.5 and not amr._store._made
    bulk = dataset_to_vtk(amr, copy=copy, leaves=True)
    assert not amr._store._made                 # no DataSet was made for a box
    monkeypatch.setattr(_nonoverlapping, "_bulk", lambda *args: None)
    each = dataset_to_vtk(amr, copy=copy, leaves=True)
    for out in (bulk, each):
        _same_blocks(out, tree)
        assert out.GetInformation().Get(dm.vtkDataObject.DATA_TIME_STEP()) == 2.5
    for (*_, a), (*_, b) in zip(ta._blocks(bulk), ta._blocks(each)):
        assert a.GetCellData().GetNormals().GetName() == "Normals"
        for name, array in _arrays(a.GetCellData()):
            other = b.GetCellData().GetAbstractArray(name)
            assert array.GetClassName() == other.GetClassName()
        key = vtkDataArray.UNITS_LABEL()
        assert key.Get(a.GetCellData().GetAbstractArray("c").GetInformation()) == "K"
    # The arrays outlive Tack's; with copy they are not Tack's.
    first = amr._store.fields[1].values[0]
    np.asarray(next(ta._blocks(bulk))[2].cell_data["c"])[0] = -5.0
    assert (first.numpy()[0] == -5.0) == (not copy)


def test_every_box_goes_out_as_an_overlapping_hierarchy():
    amr = vtk_to_dataset(_tree(3), dtype=None)
    whole = dataset_to_vtk(amr)
    assert whole.GetClassName() == "vtkOverlappingAMR"
    assert [whole.GetNumberOfBlocks(level) for level in range(3)] == \
        [len(amr.boxes(level)) for level in range(3)]


def test_only_leaves_are_written_as_leaves():
    from vtkmodules.vtkFiltersAMR import vtkAMRGaussianPulseSource

    whole = vtk_to_dataset(vtkAMRGaussianPulseSource(dimension=2)())
    with pytest.raises(ValueError, match="box 0 of level 0 lies under finer boxes"):
        dataset_to_vtk(whole, leaves=True)
    with pytest.raises(TypeError, match="AMRDataSet's leaves, not a DataSet"):
        dataset_to_vtk(td.uniform_grid((3, 3)), leaves=True)


def test_rectilinear_leaves_are_written():
    def box(lo, h):
        lines = [h * (a + np.arange(5.0)) ** 1.0 for a in lo]
        topology = td.StructuredTopology((5, 5), offset=lo)
        out = td.rectilinear_grid(*lines)
        return td.DataSet(topology, out.geometry.values, fields={
            "c": td.Field(td.Constant(topology), tack.array(np.arange(16.0)))})

    leaves = [[box((0, 0), 1.0)], [box(lo, 0.5) for lo in ((8, 0), (12, 0), (8, 4), (12, 4))]]
    out = dataset_to_vtk(td.AMRDataSet.from_leaves(leaves, (2,)), leaves=True)
    assert [out.GetNumberOfBlocks(level) for level in range(2)] == [1, 4]
    assert all(b.GetClassName() == "vtkRectilinearGrid" for _, _, b in ta._blocks(out))
    np.testing.assert_allclose(
        np.asarray(out.GetDataSetAsCartesianGrid(1, 1).GetXCoordinates()), 6 + np.arange(5) / 2)


# -- the wrappers -------------------------------------------------------------------------

def test_reductions_count_each_leaf_cell_once():
    tree = _tree(3)
    table = ta.Statistics(fields=["c"])(tree)
    assert table.GetColumnByName("n").GetValue(0) == sum(
        block.GetNumberOfCells() for _, _, block in ta._blocks(tree))
    volume = ta.Integrate(fields=["c"])(tree).cell_data["Volume"].GetValue(0)
    assert volume == pytest.approx(6.0 ** 3)


def test_a_field_filter_gives_the_leaves_back():
    """Its blocks are the input's with the new arrays; what is read of it next is the
    completed hierarchy, the added boxes' new values the leaves' averages."""
    tree = _tree(3)
    out = ta.Elevation()(tree)
    assert out.GetClassName() == "vtkNonOverlappingAMR"
    for (*_, a), (*_, b) in zip(ta._blocks(out), ta._blocks(tree)):
        alone = ta.Elevation()(b)
        np.testing.assert_array_equal(np.asarray(a.point_data["elevation"]),
                                      np.asarray(alone.point_data["elevation"]))
        assert "elevation" not in b.point_data.keys()
    assert ta.Statistics(fields=["elevation"])(out).GetColumnByName("n").GetValue(0) > 0
    _same_hierarchy(ta._as_dataset(out), vtk_to_dataset(out, dtype=None))


def test_filters_that_give_a_hierarchy_give_its_leaves():
    tree = _tree(3)
    grown = ta.GhostCells(layers=1)(tree)
    assert grown.GetClassName() == "vtkNonOverlappingAMR"
    expected = td.ghost_cells(vtk_to_dataset(tree, dtype=None), 1)
    boxes = [box for level, pieces in enumerate(expected.levels)
             for box, added in zip(pieces, expected.added(level)) if not added]
    blocks = [block for *_, block in ta._blocks(grown)]
    assert len(blocks) == len(boxes) == sum(1 for _ in ta._blocks(tree))
    for block, box in zip(blocks, boxes):
        assert block.GetDimensions() == tuple(box.topology.point_dims)
        np.testing.assert_array_equal(np.asarray(block.cell_data["c"]),
                                      box.fields["c"].values.numpy())
        assert (np.asarray(block.cell_data[GHOSTS]) & Ghosts.DUPLICATECELL).any()
        np.testing.assert_allclose(block.GetOrigin(), box.world_positions()[0], atol=1e-12)
    # The next filter has the grown hierarchy: VTK's blocks alone are refused.
    assert ta._as_dataset(grown).layers == 1
    once = ta.Statistics(fields=["c"])(tree).GetColumnByName("n").GetValue(0)
    assert ta.Statistics(fields=["c"])(grown).GetColumnByName("n").GetValue(0) == once
    with pytest.raises(ValueError, match="ghost layers"):
        vtk_to_dataset(grown)

    down = ta.AverageDown(field="c")(tree)
    _same_blocks(down, tree)


def test_filters_that_make_a_dataset_take_the_leaves():
    """A partitioned dataset a level, of the leaves' pieces alone."""
    tree = _tree(3)
    probe = ta.Probe()
    probe.SetInputDataObject(0, tree)
    probe.SetSourceData(tree)
    probe.Update()
    assert probe.error is None, probe.error
    out = probe.GetOutputDataObject(0)
    assert out.GetClassName() == "vtkPartitionedDataSetCollection"
    assert [out.GetPartitionedDataSet(level).GetNumberOfPartitions() for level in range(3)] == \
        [tree.GetNumberOfBlocks(level) for level in range(3)]
    cells = ta.Threshold(field=("c", "cells"), lower=-1e9, upper=1e9)(tree)
    assert sum(b.number_of_cells for level in range(3)
               for b in cells.GetPartitionedDataSet(level)) == \
        sum(b.number_of_cells for *_, b in ta._blocks(tree))
    dual = ta.DualGrid(fields=["c"])(tree)
    assert dual.number_of_cells == td.dual_grid(vtk_to_dataset(tree, dtype=None),
                                                ["c"]).num_cells
    # A level without leaves: a partitioned dataset without pieces.
    gap = _amr([(0, _block(0, (0, 0), 2)), *(
        (2, _block(2, lo, 2)) for lo in itertools.product(range(16, 32, 4), range(0, 16, 4)))])
    levels = ta.Contour(field="p", value=2.0)(gap)
    assert levels.GetNumberOfPartitionedDataSets() == 3
    with pytest.raises(Exception, match="mislead"):
        ta.GenerateGlobalIds()._check_amr(tree, 0)


def test_a_field_in_single_precision_keeps_its_class():
    tree = _tree(2)
    out = dataset_to_vtk(vtk_to_dataset(tree, dtype=None), leaves=True)
    assert isinstance(next(ta._blocks(out))[2].cell_data.GetAbstractArray("c"), vtkFloatArray)


# -- over ranks ---------------------------------------------------------------------------

def check_ranks(world):
    """Every rank's blocks are its own, the last rank's none; the hierarchy is one
    process's, and goes back to the blocks each gave."""
    d = 3
    owners = max(world.size - 1, 1)
    tree, whole = _octree(d), _tree(d)
    one = vtk_to_dataset(whole, dtype=None, world=tc.World())
    mine = dm.vtkNonOverlappingAMR()
    counts = [whole.GetNumberOfBlocks(level) for level in range(3)]
    mine.Initialize(counts)
    held = set()
    for level, index, block in ta._blocks(whole):
        if index * owners // counts[level] == world.rank:       # in rank order
            mine.SetDataSet(level, index, block)
            held.add((level, index))
    for options in ({}, {"id_dtype": tack.i64}):                # in bulk, and one by one
        amr = vtk_to_dataset(mine, dtype=None, world=world, **options)
        for level in range(3):
            got = {tuple(b.reshape(-1)): a for b, a in zip(amr.boxes(level), amr.added(level))}
            assert got == {tuple(b.reshape(-1)): a
                           for b, a in zip(one.boxes(level), one.added(level))}
            known = {tuple(b.reshape(-1)): box
                     for b, box in zip(one.boxes(level), one.levels[level])}
            first = amr._first[level]
            for b, box in zip(amr.boxes(level)[first:], amr.levels[level]):
                other = known[tuple(b.reshape(-1))]
                for name in ("c", "p", "label", "Normals"):
                    np.testing.assert_array_equal(box.fields[name].values.numpy(),
                                                  other.fields[name].values.numpy())
        back = dataset_to_vtk(amr, leaves=True)
        assert {(level, index) for level, index, _ in ta._blocks(back)} == held
        _same_blocks(back, mine)
    # What one rank's block has is refused on every rank.
    if world.rank == 0:
        _ghosted(mine)
    try:
        vtk_to_dataset(mine, world=world)
    except ValueError as error:
        assert "ghost" in str(error)
    else:
        raise AssertionError("ghost cells on one rank were taken")
    assert len(tree) == sum(counts)


def test_one_rank():
    check_ranks(tc.World())


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_read_one_process_s_hierarchy(mpiexec, ranks):
    path = os.path.join(os.path.dirname(__file__), "_vtk_nonoverlapping_mpi.py")
    out = mpiexec(ranks, path)
    assert out.stdout.count("ok") == ranks, out.stdout + out.stderr
