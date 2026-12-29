# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A ``vtkOverlappingAMR`` of images with the same arrays as a table of boxes
(``interop/vtk/_overlapping.py``): the hierarchy its blocks converted one by one make,
with no ``DataSet`` made for a block; anything else is converted one by one."""

import os

import numpy as np
import pytest
from test_amr import hierarchy
from test_amr_box_store import _agree, _box_arrays, _made, _set_arrays

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset._box_store import store_of

vtk = pytest.importorskip("tack.interop.vtk")
pytest.importorskip("vtkmodules.vtkCommonDataModel")

from vtkmodules.vtkCommonCore import (
    vtkDataArray,
    vtkIdTypeArray,
    vtkUnsignedCharArray,
)
from vtkmodules.vtkCommonDataModel import vtkDataObject

from tack.interop.vtk import _overlapping

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


def _blocks(grid):
    return [grid.GetDataSetAsCartesianGrid(level, k) for level in range(grid.GetNumberOfLevels())
            for k in range(grid.GetNumberOfBlocks(level))]


def _marked(values):
    array = vtkUnsignedCharArray(np.asarray(values, np.uint8))
    array.SetName("vtkGhostType")
    return array


def _grid(d=2, kind="image", copy=True):
    """A hierarchy's ``vtkOverlappingAMR``: cell and point fields, a unit, a vector in f64
    and integers."""
    amr = hierarchy(kind, d)
    for _, box in amr:
        cells = np.arange(box.num_cells)
        box.fields["c"] = td.Field(td.Constant(box), box.fields["c"].values, "K")
        box.fields["v"] = td.Field(td.Constant(box),
                                   tack.array(np.stack([cells, -cells, 0.1 * cells], 1),
                                              tack.vec3(tack.f64)))
        box.fields["label"] = td.Field(td.Constant(box), tack.array(cells.astype(np.int32)))
    grid = vtk.dataset_to_vtk(amr)
    if copy:
        return grid
    # Each field one array, which the blocks have views of.
    return vtk.dataset_to_vtk(vtk.vtk_to_dataset(grid, dtype=None), copy=False)


def _both(grid, monkeypatch, **options):
    """``grid`` converted as it is, and block by block."""
    ours = vtk.vtk_to_dataset(grid, **options)
    with monkeypatch.context() as patch:
        patch.setattr(_overlapping, "to_dataset", lambda *_: None)
        return ours, vtk.vtk_to_dataset(grid, **options)


def _alike(ours, theirs):
    """The same hierarchy, box set and boxes."""
    assert (ours.ratios, ours.domain, ours.dimension) == \
        (theirs.ratios, theirs.domain, theirs.dimension)
    for a, b in zip(ours._image_lattice, theirs._image_lattice):
        np.testing.assert_array_equal(a, b)
    for level in range(ours.num_levels):
        np.testing.assert_array_equal(ours.boxes(level), theirs.boxes(level))
    _agree({"set": _set_arrays(ours.box_set()), "boxes": _box_arrays(ours)},
           {"set": _set_arrays(theirs.box_set()), "boxes": _box_arrays(theirs)})
    for (_, a), (_, b) in zip(ours, theirs, strict=True):
        assert a.origin == b.origin
        assert vars(a.geometry.values).keys() == vars(b.geometry.values).keys()
        np.testing.assert_array_equal(a.geometry.values._origin, b.geometry.values._origin)
        np.testing.assert_array_equal(a.geometry.values._spacing, b.geometry.values._spacing)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("options", [{}, {"dtype": None}, {"dtype": tack.f64},
                                     {"id_dtype": tack.i64}, {"origin": (1.0, 2.0, 0.0)}],
                         ids=["f32", "VTK's types", "f64", "i64 ids", "origin"])
def test_images_are_a_table_of_the_boxes_converted_one_by_one(d, options, monkeypatch):
    ours, theirs = _both(_grid(d), monkeypatch, **options)
    assert store_of(ours) is not None and store_of(theirs) is None
    assert _made(ours) == 0
    _alike(ours, theirs)


def test_blocks_lying_end_to_end_are_shared_as_a_table(monkeypatch):
    grid = _grid(copy=False)
    ours, theirs = _both(grid, monkeypatch, copy=False, dtype=None)
    assert store_of(ours) is not None
    _alike(ours, theirs)
    first = _blocks(grid)[0].GetCellData().GetAbstractArray("label")
    np.asarray(first)[0] = 77
    assert ours.box_set().fields["label"].values.numpy()[0] == 77


def _hidden(grid):
    block = _blocks(grid)[0]
    marks = np.zeros(block.GetNumberOfCells(), np.uint8)
    marks[2] = td.Ghosts.HIDDENCELL
    block.GetCellData().AddArray(_marked(marks))


def test_vtks_marks_are_kept(monkeypatch):
    """A cell VTK hides stays hidden, with the marks the hierarchy makes itself; a block
    without marks has none of VTK's."""
    grid = _grid()
    for block in _blocks(grid):
        block.GetCellData().RemoveArray("vtkGhostType")
        block.GetPointData().RemoveArray("vtkGhostType")
    _hidden(grid)
    ours, theirs = _both(grid, monkeypatch)
    assert store_of(ours) is not None
    _alike(ours, theirs)
    assert ours.levels[0][0].ghosts.cells.numpy()[2] & td.Ghosts.HIDDENCELL


@pytest.mark.parametrize("where", ["the hierarchy", "every block", "some blocks"])
def test_the_time_is_every_boxs(where, monkeypatch):
    grid, key = _grid(), vtkDataObject.DATA_TIME_STEP()
    blocks = _blocks(grid)
    for block in blocks:
        block.GetInformation().Remove(key)
    if where != "every block":
        grid.GetInformation().Set(key, 2.5)
    if where != "the hierarchy":
        for block in blocks if where == "every block" else blocks[1:]:
            block.GetInformation().Set(key, 2.5)
    ours, theirs = _both(grid, monkeypatch)
    assert store_of(ours) is not None and _made(ours) == 0
    _alike(ours, theirs)
    assert {box.time for _, box in ours} == {2.5}


def _global_ids(grid):
    for block in _blocks(grid):
        ids = vtkIdTypeArray(np.arange(block.GetNumberOfCells()))
        ids.SetName("ids")
        block.GetCellData().SetGlobalIds(ids)


def _lacking(grid):
    _blocks(grid)[1].GetCellData().RemoveArray("label")


def _another_unit(grid):
    array = _blocks(grid)[1].GetCellData().GetAbstractArray("c")
    array.GetInformation().Set(vtkDataArray.UNITS_LABEL(), "degC")


def _hidden_point(grid):
    block = _blocks(grid)[0]
    marks = np.zeros(block.GetNumberOfPoints(), np.uint8)
    marks[7] = td.Ghosts.HIDDENPOINT
    block.GetPointData().AddArray(_marked(marks))


@pytest.mark.parametrize("change", [_global_ids, _lacking, _another_unit, _hidden_point])
def test_what_a_table_does_not_hold_is_converted_one_by_one(change, monkeypatch):
    grid = _grid()
    change(grid)
    ours, theirs = _both(grid, monkeypatch)
    assert store_of(ours) is None
    ours, theirs = _box_arrays(ours), _box_arrays(theirs)
    _agree({"boxes": ours}, {"boxes": theirs})


def test_rectilinear_blocks_are_converted_one_by_one():
    amr = vtk.vtk_to_dataset(_grid(kind="rectilinear"))
    assert store_of(amr) is None and amr.num_levels == 3


def test_what_is_refused_says_why():
    grid = _grid()
    block = _blocks(grid)[0]
    marks = np.zeros(block.GetNumberOfCells(), np.uint8)
    marks[0] = td.Ghosts.DUPLICATECELL
    block.GetCellData().AddArray(_marked(marks))
    with pytest.raises(ValueError, match="box 0 of level 0 has ghost cells"):
        vtk.vtk_to_dataset(grid)
    grid, key = _grid(), vtkDataObject.DATA_TIME_STEP()
    for k, block in enumerate(_blocks(grid)):
        block.GetInformation().Set(key, float(k))
    with pytest.raises(ValueError, match="time"):
        vtk.vtk_to_dataset(grid)


def check_ranks(world):
    """Every rank's part of one hierarchy, the last of several ranks without a block, is
    one process's; and where one rank's blocks are no table, every rank's are converted one
    by one."""
    whole = vtk.vtk_to_dataset(_grid(), world=tc.World())
    boxes, owners = [box for _, box in whole], max(world.size - 1, 1)
    mine = [k for k in range(len(boxes)) if k % owners == world.rank]
    levels, k = [[] for _ in range(whole.num_levels)], 0
    for level, box in whole:
        if k in mine:
            levels[level].append(box)
        k += 1
    grid = vtk.dataset_to_vtk(td.AMRDataSet(levels, whole.ratios, world=world))
    held = [block for block in _blocks(grid) if block is not None]
    assert len(held) == len(mine)
    for table in (True, False):
        if not table and world.rank == 0:
            held[0].GetCellData().RemoveArray("label")
        amr = vtk.vtk_to_dataset(grid, world=world)
        assert (store_of(amr) is not None) == (table and bool(mine))
        assert [len(amr.boxes(level)) for level in range(3)] == \
            [len(whole.boxes(level)) for level in range(3)]
        for (_, ours), theirs in zip(amr, (boxes[k] for k in mine), strict=True):
            assert ours.topology.offset == theirs.topology.offset
            np.testing.assert_array_equal(ours.world_positions(), theirs.world_positions())
            for name in ("c", "p", "v"):
                np.testing.assert_array_equal(ours.fields[name].values.numpy(),
                                              theirs.fields[name].values.numpy())
            for on in ("cells", "points"):
                np.testing.assert_array_equal(getattr(ours.ghosts, on).numpy(),
                                              getattr(theirs.ghosts, on).numpy())
        ours, theirs = (td.integrate(v, "c") for v in (amr, whole))
        np.testing.assert_allclose(ours.measure, theirs.measure, rtol=1e-12)
        np.testing.assert_allclose(ours.values["c"], theirs.values["c"], rtol=1e-6)


def test_one_process_is_a_world_of_one():
    check_ranks(tc.World())


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_read_one_process_s_hierarchy(mpiexec, ranks):
    path = os.path.join(os.path.dirname(__file__), "_vtk_overlapping_mpi.py")
    out = mpiexec(ranks, path)
    assert out.stdout.count("ok") == ranks, out.stdout + out.stderr
