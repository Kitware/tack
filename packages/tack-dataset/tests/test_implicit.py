# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Implicit functions and the filters that take them, against VTK: the functions'
values, slice (vtkCutter), extract_geometry (vtkExtractGeometry), and the
point and cell extractions (vtkExtractPoints, vtkThresholdPoints,
vtkMaskPoints, vtkExtractCells). On polyhedra the same as on shape cells."""

import numpy as np
import pytest
from test_dataset_api import _two_hexes_and_a_pyramid

import tack
import tack.dataset as td
from tack.dataset.algorithms.implicit_values import _implicit_values

try:
    import vtkmodules.all as vtk

    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset
except ImportError:
    vtk = None

needs_vtk = pytest.mark.skipif(vtk is None, reason="needs VTK, the reference")

KINDS = {"hexahedron": 12, "tetra": 10, "wedge": 13}

# Away from the grid's integer points, so no point sits on (or within 1e-7 of)
# a zero: there vtkCutter triangulates differently from VTK's own contour
# filters, which agree with Tack. test_no_point_is_near_a_zero checks it.
FUNCTIONS = {
    "plane": (lambda: td.Plane((3.03, 2.97, 3.1), (1, 0.4, 0.2)),
              lambda: vtk.vtkPlane(origin=(3.03, 2.97, 3.1), normal=_unit((1, 0.4, 0.2)))),
    "sphere": (lambda: td.Sphere((3.1, 2.9, 3.05), 2.3),
               lambda: vtk.vtkSphere(center=(3.1, 2.9, 3.05), radius=2.3)),
    "box": (lambda: td.Box((1.1, 0.9, 1.3), (4.7, 5.1, 3.9)),
            lambda: vtk.vtkBox(bounds=(1.1, 4.7, 0.9, 5.1, 1.3, 3.9))),
    "cylinder": (lambda: td.Cylinder((3.05, 3.1, 0.0), (0.2, 0.1, 1.0), 1.9),
                 lambda: vtk.vtkCylinder(center=(3.05, 3.1, 0.0), axis=_unit((0.2, 0.1, 1.0)),
                                         radius=1.9)),
    "planes": (lambda: td.Planes([(2.07, 0, 0), (4.13, 0, 0)], [(-1, 0.1, 0), (1, 0, 0.2)]),
               lambda: _vtk_planes([(2.07, 0, 0), (4.13, 0, 0)], [(-1, 0.1, 0), (1, 0, 0.2)])),
    # VTK's vtkImplicitBoolean: the smaller value, the larger, and the first's
    # or the rest's union negated; a Planes inside one follows the data too.
    "union": (lambda: td.Union(td.Sphere((1.1, 2.9, 3.05), 1.3), td.Box((3.1, 0.9, 1.3),
                                                                        (4.7, 5.1, 3.9))),
              lambda: _vtk_boolean("Union", vtk.vtkSphere(center=(1.1, 2.9, 3.05), radius=1.3),
                                   vtk.vtkBox(bounds=(3.1, 4.7, 0.9, 5.1, 1.3, 3.9)))),
    "intersection": (lambda: td.Intersection(
        td.Sphere((3.1, 2.9, 3.05), 2.3), td.Cylinder((3.05, 3.1, 0.0), (0.2, 0.1, 1.0), 1.9),
        td.Plane((3.03, 2.97, 3.1), (1, 0.4, 0.2))),
        lambda: _vtk_boolean("Intersection", vtk.vtkSphere(center=(3.1, 2.9, 3.05), radius=2.3),
                             vtk.vtkCylinder(center=(3.05, 3.1, 0.0),
                                             axis=_unit((0.2, 0.1, 1.0)), radius=1.9),
                             vtk.vtkPlane(origin=(3.03, 2.97, 3.1),
                                          normal=_unit((1, 0.4, 0.2))))),
    "difference": (lambda: td.Difference(
        td.Box((1.1, 0.9, 1.3), (4.7, 5.1, 3.9)), td.Sphere((3.1, 2.9, 3.05), 1.4),
        td.Planes([(2.07, 0, 0), (4.13, 0, 0)], [(-1, 0.1, 0), (1, 0, 0.2)])),
        lambda: _vtk_boolean("Difference", vtk.vtkBox(bounds=(1.1, 4.7, 0.9, 5.1, 1.3, 3.9)),
                             vtk.vtkSphere(center=(3.1, 2.9, 3.05), radius=1.4),
                             _vtk_planes([(2.07, 0, 0), (4.13, 0, 0)],
                                         [(-1, 0.1, 0), (1, 0, 0.2)]))),
    # A transform on the function (VTK's SetTransform), on one holding arrays too.
    "transformed": (lambda: td.Transformed(td.Cylinder((0, 0, 0), (0, 0, 1), 1.9), _TURN),
                    lambda: _vtk_turned(vtk.vtkCylinder(center=(0, 0, 0), axis=(0, 0, 1),
                                                        radius=1.9))),
    "transformed planes": (
        lambda: td.Transformed(td.Planes([(-1.03, 0, 0), (1.07, 0, 0)],
                                         [(-1, 0.1, 0), (1, 0, 0.2)]), _TURN),
        lambda: _vtk_turned(_vtk_planes([(-1.03, 0, 0), (1.07, 0, 0)],
                                        [(-1, 0.1, 0), (1, 0, 0.2)]))),
    # vtkImplicitSelectionLoop: a loop not in one plane, not convex, projected
    # along a normal given; and one finding its own.
    "selection loop": (lambda: td.SelectionLoop(_LOOP, _LOOP_NORMAL),
                       lambda: _vtk_loop(_LOOP, _LOOP_NORMAL)),
    "selection loop's normal": (lambda: td.SelectionLoop(_FLAT_LOOP),
                                lambda: _vtk_loop(_FLAT_LOOP)),
}

#: Turned 25 degrees about x, then 40 about z, about (3.05, 3.1, 3.0): world
#: positions into the frame of a function placed there.
_TURN = np.hstack([
    np.array([[np.cos(0.7), -np.sin(0.7), 0], [np.sin(0.7), np.cos(0.7), 0], [0, 0, 1]])
    @ np.array([[1, 0, 0], [0, np.cos(0.44), -np.sin(0.44)],
                [0, np.sin(0.44), np.cos(0.44)]]), np.zeros((3, 1))])
_TURN[:, 3] = -_TURN[:, :3] @ (3.05, 3.1, 3.0)

_LOOP = [(1.13, 1.07, 2.9), (4.91, 1.21, 3.2), (4.83, 2.93, 3.1), (2.87, 3.05, 2.8),
         (2.79, 4.97, 3.3), (1.21, 4.89, 3.0)]
_LOOP_NORMAL = tuple(np.array([0.2, -0.1, 1.0]) / np.linalg.norm([0.2, -0.1, 1.0]))
#: In the plane z = 3.25, its corners exact in binary, so VTK's normal and
#: Tack's are both along z to the bit.
_FLAT_LOOP = [(1.125, 1.0625, 3.25), (4.875, 1.1875, 3.25), (4.8125, 2.9375, 3.25),
              (2.875, 3.0625, 3.25), (2.8125, 4.9375, 3.25), (1.1875, 4.875, 3.25)]


def _vtk_turned(function):
    transform = vtk.vtkTransform()
    transform.SetMatrix(list(np.vstack([_TURN, [0, 0, 0, 1]]).flat))
    function.SetTransform(transform)
    function.transform = transform                      # kept alive with it
    return function


def _vtk_loop(points, normal=None):
    loop = vtk.vtkImplicitSelectionLoop()
    loop.SetLoop(vtk.vtkPoints(data=np.array(points, np.float64)))
    if normal is not None:
        loop.SetAutomaticNormalGeneration(False)
        loop.SetNormal(normal)
    return loop


def _vtk_boolean(operation, *functions):
    out = vtk.vtkImplicitBoolean()
    getattr(out, f"SetOperationTypeTo{operation}")()     # no pythonic setter for the enum
    for f in functions:
        out.AddFunction(f)
    out.functions = list(functions)                      # kept alive with it
    return out


def _unit(v):
    return tuple(np.asarray(v, float) / np.linalg.norm(v))


def _vtk_planes(origins, normals):
    # vtkPoints' default storage, f32, as InsertNextPoint filled it.
    points = vtk.vtkPoints(data=vtk.vtkFloatArray(np.asarray(origins, np.float32)))
    return vtk.vtkPlanes(points=points,
                         normals=vtk.vtkDoubleArray(np.array([_unit(n) for n in normals])))


def _grid(kind):
    grid = vtk.vtkCellTypeSource(cell_type=KINDS[kind], blocks_dimensions=(6, 6, 6))()
    x = np.asarray(grid.points.data)
    grid.point_data["h"] = (x[:, 2] + 0.3 * np.sin(x[:, 0])).astype(np.float32)
    return grid


def _measure(grid, what):
    cell_data = vtk.vtkIntegrateAttributes()(grid).cell_data
    # A missing name reads as a NoneArray, not None, so ask first.
    return cell_data[what].GetValue(0) if what in cell_data.keys() else 0.0


@needs_vtk
@pytest.mark.parametrize("name", FUNCTIONS)
def test_values_are_vtks(backend, name):
    ours, theirs = FUNCTIONS[name]
    data = vtk_to_dataset(_grid("hexahedron"))
    values = td.algorithms.implicit_values(data, ours()).values.numpy()
    reference = theirs()
    # FunctionValue, not EvaluateFunction: only the first applies a transform.
    expected = [reference.FunctionValue(p) for p in data.positions()]
    np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-5)


@needs_vtk
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_slice_is_vtks_cutter(backend, kind, name):
    ours, theirs = FUNCTIONS[name]
    grid = _grid(kind)
    reference = vtk.vtkCutter(cut_function=theirs(), generate_triangles=True)(grid)
    out = td.slice(vtk_to_dataset(grid), ours())
    assert (out.num_cells, out.num_points) == (reference.number_of_cells,
                                               reference.number_of_points)
    np.testing.assert_allclose(_measure(dataset_to_vtk(out), "Area"),
                               _measure(reference, "Area"), rtol=1e-4)
    # The point data comes along, interpolated.
    assert "h" in out.fields


@needs_vtk
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("inside, boundary", [(True, False), (False, False), (True, True)])
def test_extract_geometry_is_vtks(backend, kind, name, inside, boundary):
    ours, theirs = FUNCTIONS[name]
    grid = _grid(kind)
    reference = vtk.vtkExtractGeometry(implicit_function=theirs(), extract_inside=inside,
                                       extract_boundary_cells=boundary)(grid)
    out = td.extract_geometry(vtk_to_dataset(grid), ours(), inside=inside, boundary=boundary)
    assert (out.num_cells, out.num_points) == (reference.number_of_cells,
                                               reference.number_of_points)
    if out.num_cells:
        np.testing.assert_allclose(_measure(dataset_to_vtk(out), "Volume"),
                                   _measure(reference, "Volume"), rtol=1e-5)


@needs_vtk
@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("inside", [True, False])
def test_extract_points_is_vtks(backend, name, inside):
    ours, theirs = FUNCTIONS[name]
    grid = _grid("hexahedron")
    # A point cloud filter has two outputs, the points and the outliers: a tuple.
    reference, _ = vtk.vtkExtractPoints(implicit_function=theirs(), extract_inside=inside,
                                        generate_vertices=True)(grid)
    out = td.extract_points(vtk_to_dataset(grid), ours(), inside=inside)
    assert out.num_points == out.num_cells == reference.number_of_points
    np.testing.assert_allclose(
        np.sort(out.positions(), axis=0),
        np.sort(np.asarray(reference.points.data), axis=0))
    assert "h" in out.fields


@needs_vtk
def test_threshold_points_is_vtks(backend):
    grid = _grid("tetra")
    threshold = vtk.vtkThresholdPoints(
        threshold_function=vtk.vtkThresholdPoints.THRESHOLD_BETWEEN, lower_threshold=2.05,
        upper_threshold=3.95)
    threshold.SetInputArrayToProcess(0, 0, 0, 0, "h")
    reference = threshold(grid)
    out = td.threshold_points(vtk_to_dataset(grid), "h", 2.05, 3.95)
    assert out.num_points == reference.number_of_points > 0
    values = out.fields["h"].values.numpy()
    assert (values >= 2.05).all() and (values <= 3.95).all()


@needs_vtk
@pytest.mark.parametrize("stride", [1, 3, 7])
def test_mask_points_is_vtks(backend, stride):
    grid = _grid("wedge")
    reference = vtk.vtkMaskPoints(on_ratio=stride, random_mode=False, offset=0,
                                  generate_vertices=True, maximum_number_of_points=10 ** 9)(grid)
    data = vtk_to_dataset(grid)
    out = td.mask_points(data, stride)
    np.testing.assert_allclose(out.positions(), data.positions()[::stride])
    np.testing.assert_allclose(out.positions(), np.asarray(reference.points.data))


@needs_vtk
def test_extract_cells_and_mask_are_vtks(backend):
    grid = _grid("tetra")
    data = vtk_to_dataset(grid)
    ids = np.arange(0, data.num_cells, 5)
    cell_list = vtk.vtkIdList()   # vtkIdList(ids) makes an empty list
    for i in ids:
        cell_list.InsertNextId(int(i))
    reference = vtk.vtkExtractCells(cell_list=cell_list)(grid)
    for out in (td.extract_cells(data, ids), td.extract_cells(data, ids[::-1].copy()),
                td.mask(data, 5)):
        assert (out.num_cells, out.num_points) == (reference.number_of_cells,
                                                   reference.number_of_points)
        np.testing.assert_allclose(_measure(dataset_to_vtk(out), "Volume"),
                                   _measure(reference, "Volume"), rtol=1e-5)
    with pytest.raises(IndexError):
        td.extract_cells(data, [data.num_cells])


@needs_vtk
@pytest.mark.parametrize("name", FUNCTIONS)
def test_on_polyhedra_as_on_shape_cells(backend, name):
    ours, _ = FUNCTIONS[name]
    data = vtk_to_dataset(_grid("wedge"))
    poly = td.as_polyhedra(data)
    f = ours()
    for run in (lambda d: td.slice(d, f), lambda d: td.extract_geometry(d, f),
                lambda d: td.extract_geometry(d, f, boundary=True),
                lambda d: td.extract_points(d, f)):
        theirs, mine = run(data), run(poly)
        assert mine.num_points == theirs.num_points
        np.testing.assert_allclose(np.unique(mine.positions().round(5), axis=0),
                                   np.unique(theirs.positions().round(5), axis=0), atol=1e-5)


def test_bad_functions_are_refused():
    with pytest.raises(ValueError):
        td.Plane((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        td.Sphere((0, 0, 0), -1)
    with pytest.raises(ValueError):
        td.Box((1, 0, 0), (0, 1, 1))
    with pytest.raises(ValueError):
        td.Planes([], [])
    with pytest.raises(ValueError):
        td.SelectionLoop([(0, 0, 0), (1, 0, 0)])
    with pytest.raises(ValueError):
        td.SelectionLoop([(0, 0, 0), (1, 0, 0), (2, 0, 0)])     # no normal of its own
    with pytest.raises(ValueError):
        td.Transformed(td.Sphere((0, 0, 0), 1), np.ones((4, 4)))
    with pytest.raises(TypeError):
        td.Transformed(object(), np.eye(4))


def test_planes_follow_the_datas_precision(f64_backend):
    """Planes stored its planes in f32 whatever the data: a plane at x = 0.1 was
    off by ~1e-9 on f64 data unless dtype=tack.f64 was asked for. Now filters
    evaluate a copy at the geometry's precision, as the other functions'
    Python numbers are: exact on f64 data, f32 on f32 data, the copy made once."""
    planes = td.Planes([(0.1, 0, 0)], [(1, 0, 0)])
    data = td.uniform_grid((5, 2, 2), spacing=(0.1, 1, 1), dtype=tack.f64)
    x = data.positions()[:, 0]
    got = td.implicit_values(data, planes).values.numpy()
    np.testing.assert_allclose(got, x - 0.1, rtol=0, atol=1e-12)
    assert planes._matching(tack.f64, data.device) is planes._matching(tack.f64, data.device)
    assert planes.planes.dtype is tack.f32                 # its own stays as made
    single = td.uniform_grid((5, 2, 2), spacing=(0.1, 1, 1))
    assert planes._matching(tack.f32, single.device) is planes
    np.testing.assert_allclose(td.implicit_values(single, planes).values.numpy(),
                               single.positions()[:, 0] - np.float32(0.1), atol=1e-6)
    # Every filter taking a function goes through implicit_values.
    cut = td.extract_geometry(data, planes)
    assert (cut.positions()[:, 0] <= 0.1 + 1e-12).all()


def test_functions_give_the_same_bits_on_every_backend(backend):
    """Every product in a function's value is named, so it is rounded on its own and
    no backend fuses it into a sum: the values are NumPy's, computed step by step
    in f32, bit for bit. With a fused multiply-add, Metal's values at points on
    a plane were noise about zero where the CPU's were 0, and a slice through
    grid points came out as 1015 triangles on one and 883 on the other."""
    f32 = np.float32
    data = td.wavelet(8)
    x = data.positions().astype(f32)
    o, n = (f32(0.3), f32(0.2), f32(0.1)), np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    n = n.astype(f32)
    plane = td.implicit_values(data, td.Plane((0.3, 0.2, 0.1), (1.0, 2.0, 3.0))).values
    a, b, c = ((x[:, k] - o[k]) * n[k] for k in range(3))
    np.testing.assert_array_equal(plane.numpy(), (a + b) + c)
    sphere = td.implicit_values(data, td.Sphere((0.5, 0.25, 0.0), 3.0)).values
    d = x - np.array([0.5, 0.25, 0.0], f32)
    xx, yy, zz = d[:, 0] * d[:, 0], d[:, 1] * d[:, 1], d[:, 2] * d[:, 2]
    np.testing.assert_array_equal(sphere.numpy(), ((xx + yy) + zz) - f32(9.0))


def test_moving_a_function_compiles_nothing_new(backend):
    """Its parameters are instance values: runtime arguments, not constants."""
    from tack.runtime.dispatch import get_backend

    data = _two_hexes_and_a_pyramid()
    kernel = _implicit_values
    td.algorithms.implicit_values(data, td.Sphere((0, 0, 0), 1.0))
    variants = len(get_backend()._cache[kernel])
    for r in (0.5, 2.0, 3.0):
        values = td.algorithms.implicit_values(data, td.Sphere((1, 0, 0), r)).values.numpy()
        np.testing.assert_allclose(values, ((data.positions() - [1, 0, 0]) ** 2).sum(1) - r * r,
                                   rtol=1e-5, atol=1e-5)
    assert len(get_backend()._cache[kernel]) == variants


def test_loops_and_transforms_follow_the_datas_precision(f64_backend):
    """A selection loop holds its points in an array, as Planes does, and a
    transform passes the data's precision on to the function it holds."""
    data = td.uniform_grid((5, 2, 2), spacing=(0.1, 1, 1), dtype=tack.f64)
    x = data.positions()[:, 0]
    # A square about x = 0.1 to 0.3, y = -1 to 3: its value at x <= 0.2 is x - 0.1.
    loop = td.SelectionLoop([(0.1, -1, 0), (0.3, -1, 0), (0.3, 3, 0), (0.1, 3, 0)])
    got = td.implicit_values(data, loop).values.numpy()
    np.testing.assert_allclose(got[x <= 0.2], -(x[x <= 0.2] - 0.1), rtol=0, atol=1e-12)
    assert loop._matching(tack.f64, data.device) is loop._matching(tack.f64, data.device)
    assert loop.loop.dtype is tack.f32
    planes = td.Planes([(0.1, 0, 0)], [(1, 0, 0)])
    moved = td.Transformed(planes, [[1, 0, 0, 0.05], [0, 1, 0, 0], [0, 0, 1, 0]])
    got = td.implicit_values(data, moved).values.numpy()
    np.testing.assert_allclose(got, x + 0.05 - 0.1, rtol=0, atol=1e-12)
    assert moved._matching(tack.f64, data.device).function.planes.dtype is tack.f64


def _inside_by_numpy(x, y, loop):
    """Crossing count of a ray along +x: inside a simple loop (no point on a side)."""
    inside = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(loop, np.roll(loop, -1, axis=0)):
        crosses = (ay > y) != (by > y)
        at = ax + (y - ay) * (bx - ax) / np.where(by != ay, by - ay, 1.0)
        inside ^= crosses & (x < at)
    return inside


def test_a_loop_in_a_plane_off_the_grid_is_inside_where_it_is(backend):
    """A loop in the plane z = 0.3, not exact in binary: projecting a position onto
    it does not land on z = 0.3 exactly, so nothing may ask that it does (VTK's
    test of the loop's box did, and found every position outside). Alone, and
    turned by a transform into a plane no axis is normal to."""
    data = td.uniform_grid((13, 13, 5), origin=(-3.05, -3.1, -1.0), spacing=(0.5, 0.5, 0.5))
    x = data.positions().astype(np.float64)
    corners = np.array([(-2.1, -2.3), (2.2, -1.9), (0.3, 0.4), (2.4, 2.1), (-1.8, 2.6)])
    loop = np.hstack([corners, np.full((5, 1), 0.3)])
    values = td.implicit_values(data, td.SelectionLoop(loop)).values.numpy()
    expected = _inside_by_numpy(x[:, 0], x[:, 1], corners)
    np.testing.assert_array_equal(values < 0, expected)
    # Turned 30 degrees about x: positions into the loop's frame by the inverse.
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    world = loop @ turn.T
    moved = td.Transformed(td.SelectionLoop(loop), np.hstack([turn.T, np.zeros((3, 1))]))
    values = td.implicit_values(data, moved).values.numpy()
    frame = x @ turn                                     # turn.T applied to each row
    np.testing.assert_array_equal(values < 0, _inside_by_numpy(frame[:, 0], frame[:, 1],
                                                               corners))
    # The same loop given in the world, along its own normal.
    values = td.implicit_values(data, td.SelectionLoop(world)).values.numpy()
    np.testing.assert_array_equal(values < 0, _inside_by_numpy(frame[:, 0], frame[:, 1],
                                                               corners))


def test_other_loops_and_transforms_compile_nothing_new(backend):
    """A loop's length and a transform's matrix are runtime values."""
    from tack.runtime.dispatch import get_backend

    data = _two_hexes_and_a_pyramid()
    kernel = _implicit_values
    sphere = td.Sphere((0, 0, 0), 1.0)
    td.algorithms.implicit_values(data, td.SelectionLoop([(0, 0, 0), (1, 0, 0), (0, 1, 0)]))
    td.algorithms.implicit_values(data, td.Transformed(sphere, np.eye(4)))
    variants = len(get_backend()._cache[kernel])
    for n in (4, 5, 7):
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        loop = np.stack([np.cos(angles), np.sin(angles), np.zeros(n)], axis=1)
        td.algorithms.implicit_values(data, td.SelectionLoop(loop))
        moved = np.hstack([np.eye(3) * n, np.full((3, 1), 0.5 * n)])
        values = td.algorithms.implicit_values(data, td.Transformed(sphere, moved))
        expected = ((data.positions() * n + 0.5 * n) ** 2).sum(1) - 1.0
        np.testing.assert_allclose(values.values.numpy(), expected, rtol=1e-5, atol=1e-4)
    assert len(get_backend()._cache[kernel]) == variants


def _at_points(function, points, origin=(0.0, 0.0, 0.0), dtype=None):
    """``function``'s values at world ``points``, a cloud at ``origin``."""
    cloud = td.point_cloud(np.asarray(points, np.float64), origin=origin, dtype=dtype)
    return td.algorithms.implicit_values(cloud, function).values.numpy()


def test_a_point_beyond_a_large_loops_side_is_outside(backend):
    """A large loop's side tolerance is wide; outside the loop's bounds it does
    not make a point inside, as VTK's bounds test does not let it."""
    square = td.SelectionLoop([(0, 0, 0), (10000, 0, 0), (10000, 10000, 0), (0, 10000, 0)])
    np.testing.assert_array_equal(_at_points(square, [(10001, 5000, 0)]), [1.0])


def test_a_large_translation_loses_nothing(backend):
    """The translation moves the function in double precision, at a zero origin
    too, so the function sees small positions."""
    far = td.Transformed(td.Sphere((1e9, 0, 0), 1.0),
                         [[1, 0, 0, 1e9], [0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_array_equal(_at_points(far, [(0, 0, 0), (1, 0, 0), (2, 0, 0)]),
                                  [-1.0, 0.0, 3.0])


def test_a_point_over_a_loops_side_is_on_it_at_any_height(backend):
    """The projection lies on the loop's plane however far along the prism the
    position is."""
    square = td.SelectionLoop([(0, 0, 0.3), (1, 0, 0.3), (1, 1, 0.3), (0, 1, 0.3)])
    heights = [0.3, 1e3, 1e5, 1e7]
    np.testing.assert_array_equal(_at_points(square, [(1, 0.5, z) for z in heights]),
                                  np.zeros(len(heights)))


def test_a_loop_keeps_its_points_when_the_callers_array_changes(backend):
    points = np.array([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)], np.float64)
    square = td.SelectionLoop(points)
    points[:, 0] += 10
    for origin in [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]:
        np.testing.assert_array_equal(_at_points(square, [(2, 2, 0)], origin), [-2.0])


def test_a_loops_distance_is_not_capped(f64_backend):
    triangle = td.SelectionLoop([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    got = _at_points(triangle, [(2e19, 0, 0), (5e19, 0, 0)], dtype=tack.f64)
    np.testing.assert_allclose(got, [2e19 - 1, 5e19 - 1], rtol=1e-12)


@needs_vtk
@pytest.mark.parametrize("kind", KINDS)
def test_no_point_is_near_a_zero(kind):
    """The comparisons above need every grid point clearly on one side."""
    points = np.asarray(_grid(kind).points.data)
    for name, (_, theirs) in FUNCTIONS.items():
        f = theirs()
        nearest = min(abs(f.FunctionValue(p)) for p in points)
        assert nearest > 1e-3, f"{name} is {nearest} from a point of the {kind} grid"


def test_outside_is_strictly_above_zero(backend):
    """Outside a region is above zero, strictly: points on the plane are not
    outside, and a cell with corners on it is not wholly outside. (The bound was
    the f64 number after zero, which is zero in an f32 kernel.)"""
    data = td.rectilinear_grid([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    plane = td.Plane((0, 0, 0), (1, 0, 0))
    outside = td.extract_points(data, plane, inside=False)
    np.testing.assert_array_equal(outside.positions()[:, 0], 1.0)
    assert td.extract_points(data, plane).num_points == 4
    assert td.extract_geometry(data, plane, inside=False).num_cells == 0
    assert td.extract_geometry(data, plane, inside=False, boundary=True).num_cells == 1
    moved = td.Plane((-0.5, 0, 0), (1, 0, 0))
    assert td.extract_geometry(data, moved, inside=False).num_cells == 1


@tack.kernel
def _boundary_signs(values, out):
    for i in range(values.shape[0]):
        sign = 0
        if values[i] < 0.0:
            sign = -1
        if values[i] > 0.0:
            sign = 1
        out[i] = sign


def _check_zero_neighbors(dtype, record_property):
    fp = dtype.numpy_dtype.type
    neighbor = np.nextafter(fp(0), fp(1))
    normal = np.finfo(fp).tiny
    x = np.array([-1, -normal, -neighbor, -0., 0., neighbor, normal, 1], dtype=fp)
    pairs = np.array([[0, 1], [2, 3], [3, 4], [4, 5], [5, 6],
                      [6, 7], [2, 5], [0, 7], [1, 6]])
    top = td.UnstructuredTopology(np.full(len(pairs), td.shapes.LINE),
                                   np.arange(len(pairs) + 1) * 2, pairs.ravel(),
                                   num_points=len(x))
    data = td.DataSet(top, np.c_[x, np.zeros((len(x), 2), dtype=fp)], dtype=dtype)
    data.fields["point"] = td.point_ids(data)
    data.fields["cell"] = td.cell_ids(data)
    plane = td.Plane((0, 0, 0), (1, 0, 0))
    field = td.algorithms.implicit_values(data, plane)
    assert field.values.dtype is dtype

    # The plane is x. Only its subnormal neighbors may be flushed by device
    # arithmetic; normal values and both signed zeros have exact expectations.
    evaluated = field.values.numpy()
    ordinary = [0, 1, 3, 4, 6, 7]
    np.testing.assert_array_equal(evaluated[ordinary], x[ordinary])
    assert ((evaluated[2] == -neighbor and evaluated[5] == neighbor)
            or (evaluated[2] == 0 and evaluated[5] == 0))

    # Probe comparisons separately from the filters. Some devices preserve
    # subnormal storage but compare it as zero. Permit precisely that behavior,
    # and retain strict checks on zero and the smallest normal numbers.
    signs = tack.empty((len(x),), tack.i32)
    _boundary_signs(field.values, signs)
    compared = signs.numpy()
    np.testing.assert_array_equal(compared[ordinary], [-1, -1, 0, 0, 1, 1])
    neighbors = compared[[2, 5]].tolist()
    assert neighbors in ([-1, 1], [0, 0])
    flushed = neighbors == [0, 0]
    record_property("zero_neighbors", "flushed" if flushed else "preserved")

    # Literal entity ids are independent of the extraction/threshold kernels.
    inside_points = [0, 1, 2, 3, 4, 5] if flushed else [0, 1, 2, 3, 4]
    outside_points = [6, 7] if flushed else [5, 6, 7]
    zero_points = [2, 3, 4, 5] if flushed else [3, 4]
    cases = [(True, False, [0, 1, 2, 3, 6] if flushed else [0, 1, 2]),
             (True, True, [0, 1, 2, 3, 4, 6, 7, 8] if flushed else [0, 1, 2, 3, 6, 7, 8]),
             (False, False, [5] if flushed else [4, 5]),
             (False, True, [4, 5, 7, 8] if flushed else [3, 4, 5, 6, 7, 8])]
    for inside, expected in [(True, inside_points), (False, outside_points)]:
        out = td.extract_points(data, plane, inside=inside)
        np.testing.assert_array_equal(out.fields["point"].values.numpy(), expected)
    for inside, boundary, expected in cases:
        out = td.extract_geometry(data, plane, inside=inside, boundary=boundary)
        np.testing.assert_array_equal(out.fields["cell"].values.numpy(), expected)

    data.fields["x"] = field
    points = td.threshold_points(data, "x", 0., 0.)
    np.testing.assert_array_equal(points.fields["point"].values.numpy(), zero_points)
    zeros = td.threshold(data, "x", 0., 0.)
    np.testing.assert_array_equal(zeros.fields["cell"].values.numpy(),
                                  [1, 2, 3, 6] if flushed else [2])
    interval = td.threshold(data, "x", -float(normal), float(normal))
    np.testing.assert_array_equal(interval.fields["cell"].values.numpy(), [1, 2, 3, 4, 6, 8])


def test_zero_neighbors_f32(backend, record_property):
    _check_zero_neighbors(tack.f32, record_property)


def test_zero_neighbors_f64(f64_backend, record_property):
    _check_zero_neighbors(tack.f64, record_property)


def test_a_planes_old_component_names_warn():
    plane = td.Plane((1, 2, 3), (0, 0, 2))
    assert plane.origin == (1.0, 2.0, 3.0) and plane.normal == (0.0, 0.0, 1.0)
    for field in ("origin", "normal"):
        for k, axis in enumerate("xyz"):
            with pytest.warns(tack.TackDeprecationWarning, match="Plane.origin"):
                assert getattr(plane, field[0] + axis) == getattr(plane, field)[k]
