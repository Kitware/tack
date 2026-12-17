# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``vtkTackOctreeGrid``: Tack's octree carried through a VTK pipeline as it is. It
describes itself (counts, arrays, bounds, ranges), converts to a ``vtkHyperTreeGrid``
for VTK's own algorithms, and Tack's octree filters take it and give it, so a chain
of them never converts. Needs a VTK with ``vtkPythonDataObject`` (VTK master)."""

import numpy as np
import pytest
from test_vtk_algorithms import _by_node, _hyper_tree_grid

import tack
import tack.dataset as td
from tack.interop import vtk as iv

vtk_python = pytest.importorskip("vtkmodules.vtkFiltersPython")
if not hasattr(vtk_python, "vtkPythonDataObject"):
    pytest.skip("VTK build has no vtkPythonDataObject", allow_module_level=True)

from vtkmodules.vtkCommonDataModel import (
    vtkDataObject,
    vtkDataObjectSummary,
    vtkHyperTreeGrid,
    vtkPolyData,
    vtkTable,
    vtkUnstructuredGrid,
)

import tack.interop.vtk.algorithms as ta
from tack.interop.vtk.octree_data import vtkTackOctreeGrid

pytestmark = pytest.mark.quick

CELLS = vtkDataObject.FIELD_ASSOCIATION_CELLS


def _octree():
    htg = _hyper_tree_grid()
    return iv.vtk_to_dataset(htg, dtype=tack.f64), htg.GetCellData().GetArrayName(0)


def _shown(octree):
    return (octree.marks.numpy() & int(td.Ghosts.REFINEDCELL | td.Ghosts.HIDDENCELL)) == 0


def test_it_describes_its_octree():
    """Its kind, its visible leaves' count, its arrays, its bounds and a field's range
    over its visible leaves; a shallow copy holds the same octree."""
    octree, name = _octree()
    grid = vtkTackOctreeGrid(octree)
    assert grid.IsDataType("vtkTackOctreeGrid") and grid.dataset is octree
    summary = vtkDataObjectSummary()
    assert grid.Describe(summary) and summary.GetKind() == "tack.octree"
    assert summary.GetNumberOfElements(CELLS) == np.count_nonzero(_shown(octree))
    assert name in [summary.GetArrayName(i) for i in range(summary.GetNumberOfArrays())]
    bounds = [0.0] * 6
    summary.GetBounds(bounds)
    np.testing.assert_allclose(bounds, iv.dataset_to_vtk(octree).GetBounds())
    values = octree.fields[name].numpy()[_shown(octree)]
    lo_hi = [0.0, 0.0]
    assert grid.ComputeRange(name, CELLS, 0, lo_hi)
    np.testing.assert_allclose(lo_hi, (values.min(), values.max()))
    assert not grid.ComputeRange("missing", CELLS, 0, lo_hi)
    assert grid.GetActualMemorySize() > 0
    copy = vtkTackOctreeGrid()
    copy.ShallowCopy(grid)
    assert copy.dataset is octree


def test_it_converts_to_a_hyper_tree_grid():
    """VTK's own algorithms get a vtkHyperTreeGrid through vtkExternalDataToDataObject:
    the octree's leaves and fields, as dataset_to_vtk makes it."""
    from vtkmodules.vtkFiltersCore import vtkExternalDataToDataObject

    octree, name = _octree()
    convert = vtkExternalDataToDataObject()
    convert.SetInputDataObject(vtkTackOctreeGrid(octree))
    convert.Update()
    out = convert.GetOutputDataObject(0)
    assert isinstance(out, vtkHyperTreeGrid)
    back = iv.vtk_to_dataset(out, dtype=tack.f64)
    a, b = _by_node(back, name), _by_node(octree, name)
    assert a.keys() == b.keys()
    np.testing.assert_array_equal([a[k] for k in a], [b[k] for k in a])


@pytest.mark.parametrize("make,direct", [
    (lambda: ta.AverageUp(), lambda o, f: td.average_up(o)),
    (lambda: ta.LimitDepth(depth=2), lambda o, f: td.limit_depth(o, 2)),
    (lambda: ta.Threshold(lower=0.5, upper=2.5), lambda o, f: td.threshold(o, f, 0.5, 2.5)),
    (lambda: ta.ExtractBox(lower=(0.2, 0.2, 0.2), upper=(0.7, 0.6, 0.5)),
     lambda o, f: td.extract_box(o, (0.2, 0.2, 0.2), (0.7, 0.6, 0.5))),
    (lambda: ta.AxisSlice(axis=2, position=0.4), lambda o, f: td.axis_slice(o, 2, 0.4)),
    (lambda: ta.ProjectAlong(field="Depth", axis=1), lambda o, f: td.project_along(o, f, 1)),
    (lambda: ta.ConnectedComponents(), lambda o, f: td.connected_components(o)),
], ids=["AverageUp", "LimitDepth", "Threshold", "ExtractBox", "AxisSlice", "ProjectAlong",
        "ConnectedComponents"])
def test_an_octree_filter_takes_and_gives_tacks_octree(make, direct):
    """Given a vtkTackOctreeGrid an octree filter gives one, holding what the Tack
    function gives, never converted."""
    octree, name = _octree()
    algorithm = make()
    if isinstance(algorithm, ta.Threshold):
        algorithm.SetInputArrayToProcess(0, 0, 0, CELLS, name)
    algorithm.SetInputDataObject(vtkTackOctreeGrid(octree))
    algorithm.Update()
    assert algorithm.error is None
    out = algorithm.GetOutputDataObject(0)
    assert out.IsDataType("vtkTackOctreeGrid") and isinstance(out.dataset, td.OctreeDataSet)
    expected = direct(octree, name)
    a, b = _by_node(out.dataset, name), _by_node(expected, name)
    assert a.keys() == b.keys() and len(a)
    np.testing.assert_array_equal([a[k] for k in a], [b[k] for k in a])
    np.testing.assert_array_equal(out.dataset.marks.numpy(), expected.marks.numpy())


def test_a_chain_of_octree_filters_never_converts(monkeypatch):
    """Average up, limit the depth, threshold: Tack's octree from end to end, the
    conversions to and from vtkHyperTreeGrid never called, and the result the Tack
    functions'."""
    octree, name = _octree()

    def refused(*_, **__):
        raise AssertionError("converted")

    monkeypatch.setattr(iv, "_octree_to_htg", refused)
    monkeypatch.setattr(iv, "_htg_to_octree", refused)
    up = ta.AverageUp()
    up.SetInputDataObject(vtkTackOctreeGrid(octree))
    limit = ta.LimitDepth(depth=2)
    limit.SetInputConnection(up.GetOutputPort())
    threshold = ta.Threshold(lower=0.5, upper=2.5)
    threshold.SetInputArrayToProcess(0, 0, 0, CELLS, name)
    threshold.SetInputConnection(limit.GetOutputPort())
    threshold.Update()
    assert threshold.error is None
    out = threshold.GetOutputDataObject(0)
    expected = td.threshold(td.limit_depth(td.average_up(octree), 2), name, 0.5, 2.5)
    a, b = _by_node(out.dataset, name), _by_node(expected, name)
    assert a.keys() == b.keys() and len(a)
    np.testing.assert_array_equal([a[k] for k in a], [b[k] for k in a])


def test_a_hyper_tree_grid_still_gives_one():
    """VTK's octree in gives VTK's octree out, as before."""
    algorithm = ta.AverageUp()
    algorithm.SetInputDataObject(_hyper_tree_grid())
    algorithm.Update()
    assert isinstance(algorithm.GetOutputDataObject(0), vtkHyperTreeGrid)


def test_slices_contours_histograms_and_dual_grids_of_tacks_octree():
    """The filters that make meshes or tables of an octree take vtkTackOctreeGrid too,
    and give what they give of the same vtkHyperTreeGrid."""
    octree, name = _octree()
    native = vtkTackOctreeGrid(octree)
    plane = ta.SlicePlane(origin=(0.41, 0.3, 0.2), normal=(1.0, 0.2, 0.1), merge_points=False)
    plane.SetInputDataObject(native)
    plane.Update()
    out = plane.GetOutputDataObject(0)
    assert plane.error is None and isinstance(out, vtkPolyData)
    assert out.GetNumberOfCells() == td.slice_plane(octree, (0.41, 0.3, 0.2), (1.0, 0.2, 0.1),
                                                    merge_points=False).num_cells > 0
    leaves = octree.fields[name].numpy()[octree.is_leaf]
    value = float(leaves.min() + leaves.max()) / 2 + 0.25
    contour = ta.Contour(value=value)
    contour.SetInputArrayToProcess(0, 0, 0, CELLS, name)
    contour.SetInputDataObject(native)
    contour.Update()
    assert contour.error is None
    assert contour.GetOutputDataObject(0).GetNumberOfCells() == \
        td.contour(octree, name, value).num_cells > 0
    dual = ta.DualGrid()
    dual.SetInputDataObject(native)
    dual.Update()
    grid = dual.GetOutputDataObject(0)
    assert dual.error is None and isinstance(grid, vtkUnstructuredGrid)
    assert grid.GetNumberOfCells() == td.dual_grid(octree).num_cells > 0
    edges = np.linspace(0.0, 4.0, 5)
    histogram = ta.Histogram(by=name, edges=edges)
    histogram.SetInputDataObject(native)
    histogram.Update()
    table = histogram.GetOutputDataObject(0)
    assert histogram.error is None and isinstance(table, vtkTable)
    np.testing.assert_array_equal(np.asarray(table.GetColumnByName("count")),
                                  td.histogram(octree, name, edges).count)


def test_a_mesh_filter_refuses_tacks_octree():
    """A filter that takes no octree refuses vtkTackOctreeGrid as it refuses a
    vtkHyperTreeGrid: the executive, before running it."""
    octree, _ = _octree()
    algorithm = ta.Clip(value=0.5)
    algorithm.SetInputDataObject(vtkTackOctreeGrid(octree))
    shown = vtkDataObject.GetGlobalWarningDisplay()
    vtkDataObject.GlobalWarningDisplayOff()
    try:
        assert algorithm.GetExecutive().Update() == 0
    finally:
        vtkDataObject.SetGlobalWarningDisplay(shown)


def test_a_filters_device_moves_tacks_octree_once():
    """A filter given another device runs there on Tack's octree moved, once: a rerun
    reads the same copy."""
    from test_dataset_devices import _SecondCPU

    from tack.runtime import dispatch

    second = dispatch.as_device(_SecondCPU())
    octree, name = _octree()
    native = vtkTackOctreeGrid(octree)
    up = ta.AverageUp(device=second)
    up.SetInputDataObject(native)
    up.Update()
    assert up.error is None
    out = up.GetOutputDataObject(0).dataset
    assert out.device == second
    np.testing.assert_array_equal(out.fields[name].numpy(),
                                  td.average_up(octree).fields[name].numpy())
    moved = native._tack_moved[2]
    up.Modified()
    up.Update()
    assert native._tack_moved[2] is moved


def test_gradients_and_flow_quantities_of_tacks_octree():
    """The same of Tack's octree: vtkTackOctreeGrid through both, the fields the
    Tack functions give."""
    from test_vtk_algorithms import _hyper_tree_grid_with_velocity

    _, octree = _hyper_tree_grid_with_velocity()
    gradients = ta.Gradients(field="v")
    gradients.SetInputDataObject(vtkTackOctreeGrid(octree))
    flow = ta.FlowQuantities(gradient="gradient")
    flow.SetInputConnection(gradients.GetOutputPort())
    flow.Update()
    assert gradients.error is None and flow.error is None
    out = flow.GetOutputDataObject(0)
    assert out.IsDataType("vtkTackOctreeGrid")
    expected = td.flow_quantities(td.gradients(octree, "v"), "gradient")
    for name in ("gradient", "divergence", "vorticity", "q_criterion"):
        np.testing.assert_array_equal(out.dataset.fields[name].numpy(),
                                      expected.fields[name].numpy())
