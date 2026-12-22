# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``integrate``: a dataset's measure and its fields' integrals by quadrature through
each cell's own map, held to closed forms -- polynomials over straight and curved
cells of every shape, fields of any order -- and over pieces; and ``cell_geometry``
of curved cells, which it measures."""

import sys

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import shapes
from tack.dataset.algorithms.integrate import quadrature
from tack.dataset.topology import uniform_cells

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def on_each_f64_backend(f64_backend):
    yield f64_backend


@tack.func
def _stretch(x):
    # x scaled by 1 + 0.3 y: the volume element 1 + 0.3 y, a curved map of order 2.
    return [x[0] * (1.0 + 0.3 * x[1]), x[1], x[2]]


@tack.func
def _cubic(x):
    return x[0] * x[0] * x[1] + 2.0 * x[2] * x[2] * x[2] - x[0] * x[1] * x[2]


def _cube(kind, n=3):
    grid = td.uniform_grid((n + 1,) * 3, spacing=(1.0 / n,) * 3, dtype=tack.f64)
    if kind == "hexahedra":
        return td.extract_cells(grid, np.arange(grid.num_cells))
    if kind == "tetrahedra":
        return td.tetrahedralize(grid)
    hexes = td.extract_cells(grid, np.arange(grid.num_cells)).topology.connectivity.numpy()
    conn = []
    for h in hexes.reshape(-1, 8):
        conn += [[h[0], h[1], h[3], h[4], h[5], h[7]], [h[1], h[2], h[3], h[5], h[6], h[7]]]
    types, offsets = uniform_cells(int(shapes.WEDGE), len(conn), tack.i32)
    topology = td.UnstructuredTopology(types, offsets,
                                       tack.array(np.array(conn, np.int32).reshape(-1)),
                                       num_points=grid.num_points)
    return td.DataSet(topology, grid.positions(), dtype=tack.f64)


@pytest.mark.parametrize("shape", [shapes.Line, shapes.Quad, shapes.Hexahedron,
                                   shapes.Triangle, shapes.Tetra, shapes.Wedge,
                                   shapes.Pyramid])
def test_quadrature_integrates_monomials(shape):
    """Each rule sums to its reference element's measure and integrates monomials of
    low degree exactly (the pyramid's element is the unit cube)."""
    points, weights = quadrature(shape, 4)
    volume = {shapes.Triangle: 0.5, shapes.Tetra: 1 / 6, shapes.Wedge: 0.5}.get(shape, 1.0)
    assert np.isclose(weights.sum(), volume, rtol=1e-14)
    x, y, z = points.T
    if shape is shapes.Tetra:
        np.testing.assert_allclose((weights * x * y * z).sum(), 1 / 720, rtol=1e-12)
    elif shape is shapes.Triangle:
        np.testing.assert_allclose((weights * x * x * y).sum(), 1 / 60, rtol=1e-12)
    elif shape is shapes.Wedge:
        np.testing.assert_allclose((weights * x * y * z * z).sum(), 1 / 72, rtol=1e-12)


@pytest.mark.parametrize("kind", ["hexahedra", "tetrahedra", "wedges"])
def test_a_cubic_over_straight_and_curved_cubes(kind):
    """The cube's volume and the integral of a cubic field (H1 of order 3, and as
    point data of order 1 its own interpolant's), then the cube stretched by x (1 +
    0.3 y) -- a curved geometry of order 2 -- whose volume is 1.15: exact to
    rounding."""
    data = _cube(kind)
    space = td.H1(data, order=3, basis="equispaced") if kind != "hexahedra" else \
        td.H1(data, order=3)
    data.fields["u"] = td.interpolate(data, _cubic, space)
    out = td.integrate(data)
    assert out.measure == pytest.approx(1.0, rel=1e-13)
    assert out.values["u"] == pytest.approx(1 / 6 + 0.5 - 1 / 8, rel=1e-12)
    curved = td.DataSet(data.topology, data.geometry.values)
    curved.geometry = td.interpolate(curved, _stretch, td.H1(curved, order=2,
                                                             **({} if kind == "hexahedra"
                                                                else {"basis": "equispaced"})),
                                     dtype=tack.vec3(tack.f64))
    assert td.integrate(curved).measure == pytest.approx(1.15, rel=1e-13)
    measures = td.cell_geometry(curved).measure.values.numpy()
    assert measures.sum() == pytest.approx(1.15, rel=1e-13)


@tack.func
def _full_bend(x):
    # Every coordinate of degree 2 along each axis: an order-2 map whose volume
    # element |det J| has degree 5 along each axis.
    return [x[0] + 0.08 * x[0] * x[0] * x[1] * x[1] * x[2] * x[2],
            x[1] + 0.06 * x[0] * x[0] * x[1] * x[2] * x[2],
            x[2] + 0.07 * x[0] * x[1] * x[1] * x[2] * x[2]]


def test_hexahedra_take_the_fewest_exact_points():
    """On hexahedra integrate takes the fewest Gauss points that are exact: an order-4
    DG field over a curved order-2 map has degree 4 + 5 along an axis, which 5
    points integrate exactly -- the same, to rounding, as 9 -- and 4 do not."""
    from tack.dataset.algorithms.integrate import (
        _cell_integrals,
        _per_axis,
        _points_per_axis,
        _tables,
    )

    data = _cube("hexahedra", n=2)
    data = td.DataSet(data.topology, data.geometry.values)
    data.geometry = td.interpolate(data, _full_bend, td.H1(data, order=2),
                                   dtype=tack.vec3(tack.f64))
    space = td.L2(data, order=4, basis="gauss_legendre")
    rng = np.random.default_rng(7)
    data.fields["u"] = td.Field(space, tack.array(rng.uniform(-1.0, 1.0, space.size)))
    assert _per_axis(shapes.Hexahedron, _points_per_axis(data, 4, shapes.Hexahedron)) == 5

    def by_rule(n):
        out = tack.zeros((data.num_cells,), tack.f64)
        group = next(g for g in data.launch_groups("cells", [data.fields["u"]]) if g.count)
        _cell_integrals(data.domain_view("cells", group), data.fields["u"].view(group),
                        *_tables(data, group.shape, n), out)
        return out.numpy().sum()

    value = td.integrate(data, fields=["u"]).values["u"]
    assert value == pytest.approx(by_rule(9), rel=1e-13, abs=1e-14)
    assert abs(by_rule(4) - by_rule(9)) > 1e-8


@pytest.mark.parametrize("space", [("L2", 2, "gauss_legendre"), ("L2", 3, None),
                                   ("L2", 5, "bernstein"), ("H1", 3, None),
                                   ("H1", 4, "bernstein")])
@pytest.mark.parametrize("width", [0, 3])
@pytest.mark.parametrize("curved", [True, False])
def test_sum_factorization_is_the_point_by_point_sum(space, width, curved, monkeypatch):
    """A field in a tensor basis on hexahedra (a scalar, a vector) is integrated by sum
    factorization, and on a curved geometry its measure element too: the same
    integrals, to rounding, as evaluating the field and the Jacobian at each
    point."""
    from tack.dataset.algorithms.integrate import (
        _cell_integrals,
        _points_per_axis,
        _tables,
        _tensor_integrals,
        _tensor_vector_integrals,
    )

    kind, order, basis = space
    data = _cube("hexahedra", n=2)
    data = td.DataSet(data.topology, data.geometry.values)
    if curved:
        data.geometry = td.interpolate(data, _full_bend, td.H1(data, order=2),
                                       dtype=tack.vec3(tack.f64))
    make = td.L2 if kind == "L2" else td.H1
    s = make(data, order=order, **({"basis": basis} if basis else {}))
    rng = np.random.default_rng(order)
    values = rng.uniform(-1.0, 1.0, (s.size, width) if width else s.size)
    data.fields["u"] = td.Field(s, tack.array(values, tack.vec3(tack.f64) if width
                                              else tack.f64))
    group = next(g for g in data.launch_groups("cells", [data.fields["u"]]) if g.count)
    n = _points_per_axis(data, order, shapes.Hexahedron)
    pointwise = tack.zeros((data.num_cells,), tack.vec3(tack.f64) if width else tack.f64)
    _cell_integrals(data.domain_view("cells", group), data.fields["u"].view(group),
                    *_tables(data, group.shape, n), pointwise)
    calls = []
    name, kernel = (("_tensor_vector_integrals", _tensor_vector_integrals) if width
                    else ("_tensor_integrals", _tensor_integrals))
    monkeypatch.setattr(sys.modules["tack.dataset.algorithms.integrate"], name,
                        lambda *a: (calls.append(type(a[3]).__name__), kernel(*a))[1])
    value = td.integrate(data, fields=["u"]).values["u"]
    assert calls == ["_TensorElements" if curved else "_PointElements"]
    np.testing.assert_allclose(value, pointwise.numpy().sum(axis=0), rtol=1e-13, atol=1e-14)


def test_a_curved_surface_and_cell_data():
    """A quad surface bent into a cylinder's quarter by an order-4 geometry has nearly
    the quarter's area (the interpolant's, to 1e-6), not the chords'; cell data
    integrates as value times measure."""
    grid = td.uniform_grid((5, 3), spacing=(0.25, 0.5), dtype=tack.f64)

    @tack.func
    def bend(x):
        a = 1.5707963267948966 * x[0]
        return [tack.cos(a), tack.sin(a), x[1]]

    data = td.extract_cells(grid, np.arange(grid.num_cells))
    flat = td.integrate(data).measure
    data.geometry = td.interpolate(data, bend, td.H1(data, order=4), dtype=tack.vec3(tack.f64))
    assert flat == pytest.approx(1.0)
    assert td.integrate(data).measure == pytest.approx(np.pi / 2, rel=1e-5)
    data.fields["c"] = td.Field(td.Constant(data), tack.array(np.arange(data.num_cells) + 1.0))
    measures = td.cell_geometry(data).measure.values.numpy()
    assert td.integrate(data, "c").values["c"] == pytest.approx(
        float((measures * (np.arange(data.num_cells) + 1.0)).sum()), rel=1e-13)


def test_vector_fields_and_pieces():
    """A vector field's integral is a tuple; over pieces with ghost cells each owned
    cell counts once, and the pieces sum to the whole's."""
    grid = td.uniform_grid((7, 7, 7), spacing=(1 / 6,) * 3, dtype=tack.f64)

    @tack.func
    def position(x):
        return [x[0], x[1] * x[1], 1.0]

    grid.fields["v"] = td.interpolate(grid, position, td.H1(grid), dtype=tack.vec3(tack.f64))
    whole = td.integrate(grid, "v")
    assert whole.values["v"] == pytest.approx((0.5, 1 / 3 + 1 / 216, 1.0), rel=1e-12)
    pieces = td.split(grid, (2, 2, 1), ghost_layers=1)
    split = td.integrate(pieces, "v")
    assert split.measure == pytest.approx(whole.measure, rel=1e-13)
    assert split.values["v"] == pytest.approx(whole.values["v"], rel=1e-13)


def test_polyhedra_take_cell_data():
    grid = td.uniform_grid((3, 3, 3), spacing=(0.5,) * 3, dtype=tack.f64)
    poly = td.as_polyhedra(td.extract_cells(grid, np.arange(8)))
    poly.fields["c"] = td.Field(td.Constant(poly), tack.array(np.full(8, 2.0)))
    out = td.integrate(poly, "c")
    assert out.measure == pytest.approx(1.0) and out.values["c"] == pytest.approx(2.0)


def _linear_at(x):
    return 1.0 + x[:, 0] + 2.0 * x[:, 1] - 3.0 * x[:, 2]


def test_point_fields_on_polyhedra_and_polygons():
    """A point field is linear on a polyhedron's sub-tetrahedra and a polygon's
    triangles, so a linear field integrates exactly: over the half-unit grid's
    eight polyhedra and over its top's polygons, scalar and vector. They were
    refused."""
    grid = td.uniform_grid((3, 3, 3), spacing=(0.5,) * 3, dtype=tack.f64)
    poly = td.as_polyhedra(td.extract_cells(grid, np.arange(8)))
    x = poly.positions()
    poly.fields["u"] = td.Field(td.H1(poly), tack.array(_linear_at(x)))
    vector = np.c_[_linear_at(x), x[:, 0], np.ones(len(x))]
    poly.fields["v"] = td.Field(td.H1(poly), tack.array(vector, tack.vec3(tack.f64)))
    out = td.integrate(poly, ["u", "v"])
    exact = 1.0 + 0.5 + 2 * 0.5 - 3 * 0.5             # the mean of u over the unit cube
    assert out.measure == pytest.approx(1.0)
    assert out.values["u"] == pytest.approx(exact, abs=1e-14)
    np.testing.assert_allclose(out.values["v"], [exact, 0.5, 1.0], atol=1e-14)
    top = td.as_polygons(td.extract_surface(grid))
    top.fields["u"] = td.Field(td.H1(top), tack.array(_linear_at(top.positions())))
    surface = td.integrate(top, "u")
    # Over the cube's six faces: area 6, and u's mean over them is its mean, 0.5.
    assert surface.measure == pytest.approx(6.0)
    assert surface.values["u"] == pytest.approx(6.0 * exact, abs=1e-13)


def _fan(x, loop):
    """A polygon's fan of triangles from its points' mean: their areas, signed by
    the polygon's Newell normal, and the triangles' corner means of x."""
    p = x[loop]
    m = p.mean(axis=0)
    n = np.sum(np.cross(p, np.roll(p, -1, axis=0)), axis=0)
    cross = np.cross(p - m, np.roll(p, -1, axis=0) - m)
    area = np.linalg.norm(cross, axis=1) / 2 * np.sign(cross @ n)
    return area, (m + p + np.roll(p, -1, axis=0)) / 3


def test_a_polygon_is_measured_as_its_fan():
    """A non-planar polygon is its fan of triangles from its points' mean, as Tack
    interpolates and locates in it: its area is the fan's, more than its projection
    onto its normal (which measured a contour's wrinkled free surface 1% small), and
    a linear field integrates exactly over the fan. A planar polygon whose mean is
    outside it (a U) still measures its own area: the fan's triangles are signed."""
    x = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.6], [0, 1, 0],                 # bent
                  [3, 0, 0], [6, 0, 0], [6, 3, 0], [5, 3, 0], [5, 1, 0], [4, 1, 0],
                  [4, 3, 0], [3, 3, 0]], np.float64)                            # a U
    loops = [[0, 1, 2, 3], list(range(4, 12))]
    top = td.PolygonalTopology([0, 4, 12], loops[0] + loops[1], num_points=len(x))
    data = td.DataSet(top, x, dtype=tack.f64)
    data.fields["u"] = td.Field(td.H1(data), tack.array(x[:, 0] + 2 * x[:, 2]))
    out = td.integrate(data, "u")
    areas = [_fan(x, loop)[0] for loop in loops]
    integral = sum((a * (c[:, 0] + 2 * c[:, 2])).sum() for a, c in (_fan(x, loop) for loop in loops))
    measures = td.cell_geometry(data).measure.values.numpy()
    np.testing.assert_allclose(measures, [a.sum() for a in areas], rtol=1e-13)
    assert out.measure == pytest.approx(sum(a.sum() for a in areas), rel=1e-13)
    assert out.values["u"] == pytest.approx(integral, rel=1e-13)
    projected = np.linalg.norm(np.sum(np.cross(x[loops[0]], np.roll(x[loops[0]], -1, axis=0)), axis=0)) / 2
    assert measures[0] > projected * 1.01
    assert measures[1] == pytest.approx(9.0 - 2.0, rel=1e-13)       # the U: 3 x 3 less 1 x 2


def _patch(q, f, n=64):
    """A bilinear quad's integrals of f(X) |Xu x Xv| (signed by its Newell normal),
    by n Gauss points an axis: the reference for four."""
    a, b, c, d = q
    unit = np.cross(c - a, d - b)
    unit /= np.linalg.norm(unit)
    r, w = np.polynomial.legendre.leggauss(n)
    r, w = (r + 1) / 2, w / 2
    total = 0.0
    for u, wu in zip(r, w):
        for v, wv in zip(r, w):
            cross = np.cross((1 - v) * (b - a) + v * (c - d), (1 - u) * (d - a) + u * (c - b))
            x = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d
            total = total + wu * wv * np.linalg.norm(cross) * np.sign(cross @ unit) * f(x)
    return total


def test_a_quad_is_measured_as_its_bilinear_patch():
    """A quad has a reference element, so it is its bilinear patch: a non-planar
    one's area, centroid and integrals are the patch's (by 4 x 4 Gauss points,
    1e-11 from a 64-point rule at this twist), neither its projection
    onto its normal (VTK's, smaller) nor the fan from its mean (larger). A planar
    quad that is not convex measures its own area: the element is signed."""
    x = np.array([[0, 0, 0], [1, 0, 0], [1.1, 0.9, 0.2], [-0.1, 1, 0],            # bent
                  [3, 0, 0], [5, 0, 0], [5, 2, 0], [4.5, 0.5, 0]], np.float64)   # a dart
    types = tack.array(np.full(2, shapes.QUAD, np.uint8))
    offsets = tack.array(np.array([0, 4, 8], np.int32))
    top = td.UnstructuredTopology(types, offsets, tack.array(np.arange(8, dtype=np.int32)),
                                  num_points=8)
    data = td.DataSet(top, x, dtype=tack.f64)
    # u on the bent quad alone: the dart's field integrals weigh by |det J|.
    data.fields["u"] = td.Field(td.H1(data), tack.array(np.r_[x[:4, 0] + 2 * x[:4, 2], np.zeros(4)]))
    out = td.integrate(data, "u")
    geometry = td.cell_geometry(data)
    measures = geometry.measure.values.numpy()
    bent = x[:4]
    area = _patch(bent, lambda p: 1.0)
    assert measures[0] == pytest.approx(area, rel=1e-10)
    np.testing.assert_allclose(geometry.centroid.values.numpy()[0],
                               _patch(bent, lambda p: p) / area, atol=1e-9)
    projected = np.linalg.norm(np.cross(bent[2] - bent[0], bent[3] - bent[1])) / 2
    assert projected < area * (1 - 1e-4) and _fan(x, [0, 1, 2, 3])[0].sum() > area * (1 + 1e-5)
    dart = x[4:, :2]
    shoelace = 0.5 * np.sum(dart[:, 0] * np.roll(dart[:, 1], -1) - np.roll(dart[:, 0], -1) * dart[:, 1])
    assert measures[1] == pytest.approx(shoelace, rel=1e-13)        # 2 x 2 less a notch
    assert out.measure == pytest.approx(area + shoelace, rel=1e-10)
    assert out.values["u"] == pytest.approx(_patch(bent, lambda p: p[0] + 2 * p[2]), rel=1e-10)


def test_only_the_meshs_own_dimension_counts():
    """A tetrahedron with a triangle, a line and a vertex beside it: the volume's
    integrals leave the lower-dimensional cells out, as VTK's vtkIntegrateAttributes
    does. A vertex failed (no quadrature rule)."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [3, 0, 0],
                       [2, 1, 0], [4, 4, 4]], np.float64)
    types = tack.array(np.array([shapes.TETRA, shapes.TRIANGLE, shapes.LINE, shapes.VERTEX],
                                np.uint8))
    offsets = tack.array(np.array([0, 4, 7, 9, 10], np.int32))
    conn = tack.array(np.array([0, 1, 2, 3, 4, 5, 6, 4, 5, 7], np.int32))
    data = td.DataSet(td.UnstructuredTopology(types, offsets, conn, num_points=8),
                      tack.array(points, tack.vec3(tack.f64)))
    data.fields["one"] = td.Field(td.H1(data), tack.array(np.ones(8)))
    out = td.integrate(data, "one")
    assert out.measure == pytest.approx(1 / 6) and out.values["one"] == pytest.approx(1 / 6)


def _slab():
    data = td.uniform_grid((5, 4, 3), spacing=(0.25, 0.5, 1.0))
    x = td.cell_centers(data).values.numpy()[:, 0].astype(np.float32)
    data.fields["x"] = td.Field(td.Constant(data), tack.array(x))
    return data, x


def test_integrate_takes_fields_by_name(backend):
    data, x = _slab()
    doubled = td.Field(td.Constant(data), tack.array(2 * x))
    out = td.integrate(data, {"twice": doubled, "x": "x"})
    by_name = td.integrate(data, "x").values["x"]
    np.testing.assert_allclose(out.values["twice"], 2 * by_name, rtol=1e-6)
    np.testing.assert_allclose(out.values["x"], by_name, rtol=1e-6)
    with pytest.raises(TypeError, match="pass"):
        td.integrate(data, [doubled])
    with pytest.raises(KeyError):
        td.integrate(data, {"y": "nosuch"})


def test_integrate_carries_fields_past_hidden_cells(backend):
    data, x = _slab()
    data.ghosts = td.Ghosts(cells=np.where(x < 0.5, td.Ghosts.HIDDENCELL, 0).astype(np.uint8),
                            points=None)
    given = td.Field(td.Constant(data), tack.array(x))
    out = td.integrate(data, {"given": given, "x": "x"})
    assert out.values["given"] == pytest.approx(out.values["x"], rel=1e-6)
    assert out.measure == pytest.approx(1.5)


def test_integrate_over_pieces_takes_names(backend):
    data, x = _slab()
    pieces = td.PartitionedDataSet([data])
    assert td.integrate(pieces, {"y": "x"}).values["y"] == pytest.approx(
        td.integrate(data, "x").values["x"])
    with pytest.raises(TypeError, match="partition"):
        td.integrate(pieces, {"g": td.Field(td.Constant(data), tack.array(x))})


@pytest.mark.parametrize("mixed", [False, True])
def test_point_and_cell_data_integrate_as_the_cells_quadratures_sum(mixed):
    """Point data (order 1) and cell data integrate as weighted sums of their values --
    each point's shape function's integral, each cell's measure, made once for every
    field -- and give what each cell's own quadrature summed gives: on a distorted
    mesh of hexahedra, with polyhedra beside them, and with ghost cells left out."""
    import importlib

    from test_mixed_cells import _located

    from tack.dataset.ghosts import Ghosts

    module = importlib.import_module("tack.dataset.algorithms.integrate")

    shaped, polyhedral, _, _, _ = _located(distorted=True)
    data = polyhedral if mixed else shaped
    marks = np.zeros(data.num_cells, np.uint8)
    marks[::7] = Ghosts.DUPLICATECELL
    data.ghosts = td.Ghosts(cells=tack.array(marks), points=None)
    x = data.positions()
    data.fields["v"] = td.Field(td.H1(data), tack.array(np.c_[x[:, 0] ** 2, np.cos(x[:, 1]),
                                                             x[:, 2]], tack.vec3(tack.f64)))
    got = td.integrate(data)
    owned = marks == 0
    measures = module._top_cells(data, tack.arrays.materialize(
        td.cell_geometry(data).measure.values))
    for name in ("f", "c", "v"):
        field = data.fields[name]
        per_cell = (module._mixed_cell_values(data, field, measures) if mixed
                    else module._cell_values(data, field)
                    if name != "c" else None)
        if per_cell is None:                       # cell data: value times measure
            expected = (field.values.numpy() * measures.numpy())[owned].sum()
        else:
            expected = np.asarray(per_cell.numpy(), np.float64)[owned].sum(axis=0)
        np.testing.assert_allclose(got.values[name], expected, rtol=1e-12)
    assert got.measure == pytest.approx(measures.numpy()[owned].sum(), rel=1e-12)


def test_values_left_out_add_nothing_even_when_not_finite():
    """A hidden cell's value, or a point's that only hidden cells use, weighs 0, and a
    NaN or an infinity there must not turn the sum NaN (value times 0 is NaN; Berk's
    review of #439). Two unit hexahedra, the second hidden."""
    data = td.uniform_grid((3, 2, 2))
    marks = np.array([0, td.Ghosts.HIDDENCELL], np.uint8)
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(np.array([1.0, np.nan])))
    x = data.positions()
    u = np.where(x[:, 0] > 1.5, np.inf, 2.0)       # the far points are the hidden cell's
    data.fields["u"] = td.Field(td.H1(data), tack.array(u))
    out = td.integrate(data)
    assert out.measure == pytest.approx(1.0)
    assert out.values["c"] == pytest.approx(1.0)
    assert out.values["u"] == pytest.approx(2.0)


# ── Weights by batches: the stored weights' bits ────────────────────

def _integrate_module():
    """``tack.dataset.algorithms.integrate`` the module, which the package's function of
    the same name hides."""
    import importlib

    return importlib.import_module("tack.dataset.algorithms.integrate")


def _stored(data, names):
    """What ``integrate`` gave while it stored its weights: the measure, and each named
    field's sum, from every cell's measure (``cell_geometry``, masked) and every
    corner's weight (``_stored_point_weights``), summed by ``_weighted_sum``."""
    module = _integrate_module()

    mask = module._owned_mask(data)
    measures = module._top_cells(data, tack.arrays.materialize(
        td.cell_geometry(data).measure.values))
    m = measures.numpy()
    masked = tack.array(np.where(mask.numpy() != 0, m, 0).astype(m.dtype))
    points = module._stored_point_weights(data, mask)
    out = {"measure": float(module._weighted_sum(measures, mask))}
    for name in names:
        field = data.fields[name]
        on_points = isinstance(field.space, td.H1)
        out[name] = module._weighted_sum(field.values, points if on_points else masked)
    return out


def _bits(value):
    return np.atleast_1d(np.asarray(value, np.float64)).view(np.uint64)


def _with_fields(data, seed=0):
    rng = np.random.default_rng(seed)
    x = data.positions()
    dtype = data.dtype.numpy_dtype
    data.fields["p"] = td.Field(td.H1(data), tack.array((np.sin(3 * x[:, 0]) + x[:, 1] * x[:, 2])
                                                        .astype(dtype)))
    data.fields["v"] = td.Field(td.H1(data), tack.array(
        np.c_[x[:, 0], np.cos(x[:, 1]), x[:, 2] ** 2].astype(dtype), tack.vec3(data.dtype)))
    data.fields["w"] = td.Field(td.H1(data), tack.array(rng.normal(size=data.num_points)))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        rng.normal(size=data.num_cells).astype(dtype)))
    return data


def _hidden(data, every, mark=td.Ghosts.HIDDENCELL):
    marks = np.zeros(data.num_cells, np.uint8)
    marks[::every] = mark
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8), points=None)
    return data


def _moved(data, amount, seed=1):
    x = data.positions()
    x = x + amount * np.random.default_rng(seed).uniform(-1, 1, x.shape)
    return td.DataSet(data.topology, tack.array(x.astype(data.dtype.numpy_dtype),
                                                tack.vec3(data.dtype)))


def _every_shape(dtype):
    """Hexahedra, wedges, tetrahedra and pyramids of a moved grid, with triangles,
    lines and quads among them (cells of lower dimension, which weigh nothing)."""
    grid = td.uniform_grid((6, 5, 4), spacing=(0.5, 0.4, 0.3), dtype=tack.f64)
    hexes = td.extract_cells(grid, np.arange(grid.num_cells)).topology.connectivity.numpy()
    types, conn = [], []
    for i, h in enumerate(hexes.reshape(-1, 8)):
        k = i % 5
        if k == 1:
            types += [shapes.WEDGE] * 2
            conn += [[h[0], h[1], h[3], h[4], h[5], h[7]], [h[1], h[2], h[3], h[5], h[6], h[7]]]
        elif k == 2:
            types += [shapes.TETRA] * 5
            conn += [[h[0], h[1], h[3], h[4]], [h[1], h[2], h[3], h[6]],
                     [h[1], h[4], h[5], h[6]], [h[3], h[4], h[6], h[7]],
                     [h[1], h[3], h[4], h[6]]]
        elif k == 3:
            types += [shapes.PYRAMID, shapes.TRIANGLE]
            conn += [[h[0], h[1], h[2], h[3], h[6]], [h[0], h[1], h[2]]]
        else:
            types += [shapes.HEXAHEDRON, shapes.LINE, shapes.QUAD]
            conn += [list(h), [h[0], h[6]], [h[0], h[1], h[2], h[3]]]
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in conn])]).astype(np.int32)
    topology = td.UnstructuredTopology(tack.array(np.array(types, np.uint8)),
                                       tack.array(offsets),
                                       tack.array(np.concatenate(conn).astype(np.int32)),
                                       num_points=grid.num_points)
    return _moved(td.DataSet(topology, grid.positions(), dtype=dtype), 0.03)


def _pole(n=300):
    """``2 n`` tetrahedra round an axis: its two ends have more than 256 links, which
    segment_reduce sums by chunks."""
    turn = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.vstack([[0, 0, 0], [0, 0, 1], np.c_[np.cos(turn), np.sin(turn), np.zeros(n)],
                   [[0, 0, -1]]])
    conn = []
    for i in range(n):
        a, b = 2 + i, 2 + (i + 1) % n
        conn += [[0, a, b, 1], [0, b, a, n + 2]]
    types, offsets = uniform_cells(int(shapes.TETRA), len(conn), tack.i32)
    topology = td.UnstructuredTopology(types, offsets,
                                       tack.array(np.array(conn, np.int32).ravel()),
                                       num_points=len(x))
    return td.DataSet(topology, tack.array(x, tack.vec3(tack.f64)))


_BATCHED = {
    "image f32, hidden cells": lambda: _hidden(td.uniform_grid(
        (13, 9, 7), spacing=(0.1, 0.37, 0.013), origin=(1.3, -2.1, 0.7), dtype=tack.f32), 3),
    "curvilinear f64": lambda: _hidden(_moved(td.uniform_grid((11, 9, 6), dtype=tack.f64),
                                              0.1), 4, td.Ghosts.DUPLICATECELL),
    "2D image": lambda: td.uniform_grid((21, 13), spacing=(0.3, 0.11), dtype=tack.f32),
    "line": lambda: td.uniform_grid((97,), spacing=(0.3,), dtype=tack.f64),
    "tetrahedra f32": lambda: _hidden(_moved(td.tetrahedralize(td.uniform_grid(
        (8, 7, 6), spacing=(0.3, 0.2, 0.1), dtype=tack.f32)), 0.01), 7),
    "every shape f32": lambda: _hidden(_every_shape(tack.f32), 6),
    "every shape f64": lambda: _every_shape(tack.f64),
    "a pole": _pole,
}


@pytest.mark.parametrize("corners", [64, 1])
@pytest.mark.parametrize("case", list(_BATCHED))
def test_weights_by_batches_are_the_stored_ones_bit_for_bit(case, corners, monkeypatch):
    """The measures and point weights made a batch at a time where the sums read them
    give the bits of every cell's measure and every corner's weight stored: on
    images and moved structured grids (their points' cells by index, the corners of
    a batch's cells stored), meshes of every shape with lower-dimensional cells among
    them (each point's weight summed on over stretches of cells), a pole of more
    than 256 links (summed by segment_reduce's chunks, each corner computed where it
    is read), and hidden cells; in chunks of 64 and batches of 100, so that every
    case takes several and chunks span batches, with stretches of cells of 64 and 1
    batches' corners (on a grid, a layer of points a batch)."""
    module = _integrate_module()

    monkeypatch.setattr(module, "_CHUNK", 64)
    monkeypatch.setattr(module, "_BATCH", 100)
    monkeypatch.setattr(module, "_GRID_CORNERS", corners)
    data = _with_fields(_BATCHED[case]())
    names = ["p", "v", "w", "c"]
    expected = _stored(data, names)
    for got in (td.integrate(data, names), td.integrate(data, names)):
        np.testing.assert_array_equal(_bits(got.measure), _bits(expected["measure"]))
        for name in names:
            np.testing.assert_array_equal(_bits(got.values[name]), _bits(expected[name]),
                                          err_msg=name)


@pytest.mark.parametrize("batch", [64, 1 << 20])
def test_a_hierarchy_by_batches_is_its_box_sets_stored_measures(batch, monkeypatch):
    """A hierarchy's box set has a group a box shape, whose ids interleave: each
    batch's cells of a group are found by ``_bounds``, and the sums are the stored
    measures' bits."""
    from test_box_set import hierarchy

    module = _integrate_module()

    monkeypatch.setattr(module, "_CHUNK", 32)
    monkeypatch.setattr(module, "_BATCH", batch)
    amr = hierarchy(3)
    data = amr.box_set()
    assert len([g for g in data.topology.groups() if g.count]) > 1
    names = [name for name, field in data.fields.items()
             if isinstance(field.space, td.Constant)]
    assert names
    expected = _stored(data, names)
    got = td.integrate(amr, names)
    np.testing.assert_array_equal(_bits(got.measure), _bits(expected["measure"]))
    for name in names:
        np.testing.assert_array_equal(_bits(got.values[name]), _bits(expected[name]))


def test_integrate_keeps_only_cell_geometry_and_its_peak_is_a_batch(monkeypatch):
    """What ``integrate`` keeps is ``cell_geometry``'s fields, with the mesh, as before;
    no point links derived for an image, and, once those are kept, a peak of a
    batch's point weights, the corners of a batch's cells and the chunk sums, not
    every corner's weight nor a masked copy of the measures (plan
    ``filters-memory.md`` D8)."""
    module = _integrate_module()

    monkeypatch.setattr(module, "_BATCH", module._CHUNK)
    data = _with_fields(td.uniform_grid((48, 48, 48), dtype=tack.f32))
    names = ["p", "v", "c"]
    tack.sync()
    before = tack.memory_info().live
    td.integrate(data, names)                       # compiled, cell_geometry kept
    tack.sync()
    kept = data.geometry.__dict__["_mesh_kept"][1]
    assert list(kept) == ["cell_geometry"]
    geometry = kept["cell_geometry"]
    held = sum(f.values.numpy().nbytes for f in geometry)
    live = tack.memory_info().live
    assert live - before <= held + 4096             # constant tables beside it
    tack.reset_peak_memory()
    td.integrate(data, names)
    tack.sync()
    peak = tack.memory_info().peak - live
    batch = 4 * module._BATCH
    chunk_sums = 8 * 3 * (data.num_points // module._CHUNK + 1)
    assert peak <= batch * (1 + 2 * module._GRID_CORNERS) + 3 * chunk_sums + 4096, peak
    assert peak < 4 * data.num_cells                # every cell's measure, in f32
    assert tack.memory_info().live == live
    assert data.topology._current()._point_links is None
    assert td.cell_geometry(data) is geometry
