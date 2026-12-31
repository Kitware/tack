# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Units, the field dictionary and complex values, handled on the expression's tree before
code generation, so the kernels compute over real fields with the conversions in place.
Units are Tack's: Field.unit, DataSet.unit and tack.dataset.units."""

import numpy as np
import pytest
from _expr_checks import assert_close, values, vector_array

import tack
import tack.dataset as td
import tack.expr as fx
from tack.dataset import units as U


@tack.func
def f_x(x):
    return x[0] + 0.5


@tack.func
def f_y(x):
    return x[1] * x[1] + 0.25


@tack.func
def f_v(x):
    return tack.vec3(x[1] + 1.0, x[0] * x[2], 2.0 - x[0])


@pytest.fixture
def data(backend):
    d = td.uniform_grid((5, 4, 3), origin=(0.2, 0.3, 0.4), spacing=(0.25, 0.2, 0.3))
    h2 = td.H1(d, order=2)
    for name, f in (("p", f_x), ("q", f_y), ("u_real", f_x), ("u_imag", f_y)):
        d.fields[name] = td.interpolate(d, f, h2)
    for name in ("U", "W_re", "W_im"):
        d.fields[name] = td.interpolate(d, f_v, h2, dtype=tack.vec3())
    return d


def with_unit(data, name, unit):
    f = data.fields[name]
    data.fields[name] = td.Field(f.space, f.values, unit)


def test_units_meet_where_they_are_added(data):
    p = values("p", data, at="points")
    q = values("q", data, at="points")
    got = fx.evaluate("p", data, at="points", fields={"p": "kPa"}, units="Pa")
    assert_close(got.values.numpy(), p * 1e3)
    assert got.unit == "Pa"
    got = fx.evaluate("p + 1[atm]", data, at="points", fields={"p": "kPa"}, units="kPa")
    assert_close(got.values.numpy(), p + 101.325)
    got = fx.evaluate("p + q", data, at="points", fields={"p": "kPa", "q": "Pa"})
    assert_close(got.values.numpy(), p + q * 1e-3)
    assert got.unit == "kPa"
    got = fx.evaluate("p * q", data, at="points", fields={"p": "kPa", "q": "mm"})
    assert_close(got.values.numpy(), p * q)
    assert U.same(got.unit, U.canonical("kPa*mm"))
    got = fx.evaluate("mod(p, 300[Pa])", data, at="points", fields={"p": "kPa"})
    assert_close(got.values.numpy(), np.mod(p, 0.3))
    assert got.unit == "kPa"
    got = fx.evaluate("p > 0.7", data, at="points", fields={"p": "kPa"})
    assert_close(got.values.numpy(), (p > 0.7).astype(float))


def test_a_fields_own_unit(data):
    with_unit(data, "p", "kPa")
    with_unit(data, "q", "Pa")
    p, q = values("p", data, at="points"), values("q", data, at="points")
    got = fx.evaluate("2 * p - q", data, at="points")
    assert_close(got.values.numpy(), 2 * p - q * 1e-3)
    assert got.unit == "kPa"
    got = (data.fields["p"] * 2 + data.fields["q"]).eval(data, at="points", units="Pa")
    assert_close(got.values.numpy(), p * 2000 + q)
    with pytest.raises(fx.ExprError, match="do not match"):
        fx.evaluate("p + coordsX", data, fields=fx.FieldDictionary(length="m"))


def test_components_and_coordinates_keep_their_units(data):
    with_unit(data, "U", "mm/s")
    for text in ("U_Z", "U[2]", "dot(U, kHat)"):
        got = fx.evaluate(text, data, at="points")
        assert got.unit == U.canonical("mm/s"), text
        assert_close(got.values.numpy(), values(text, data, at="points"))
    grid = td.uniform_grid((4, 3, 2), origin=(0.2, 0.3, 0.4), spacing=(0.5, 0.5, 0.5), unit="mm")
    for text in ("coordsX", "coords[0]", "mag(coords)", "coords"):
        got = fx.evaluate(text, grid, at="points")
        assert got.unit == "mm", text
        assert_close(got.values.numpy(), values(text, grid, at="points"))
    assert fx.evaluate("coordsX", grid, at="points", units="m").unit == "m"
    assert fx.evaluate("coordsX", td.uniform_grid((4, 3, 2)), at="points").unit is None


def test_space_time_coordinate_expressions():
    grid = td.uniform_grid((2, 2, 2), spacing=(5, 3, .25), unit=("m", "m", "s"))
    grid.fields["survey"] = grid.geometry
    for expr in ("coordsZ", "coords[2]", "survey_Z", "survey[2]"):
        time = fx.evaluate(expr, grid, at="points", units="ms")
        assert time.unit == "ms"
        assert_close(time.values.numpy(), 1000 * grid.world_positions()[:, 2])
    assert fx.evaluate("coords", grid, at="points").unit == grid.axis_units
    with pytest.raises(fx.ExprError, match="common unit"):
        fx.evaluate("mag(coords)", grid, at="points")


@pytest.fixture
def mixed_vectors(backend):
    grid = td.uniform_grid((2, 2, 2), unit=("m", "m", "s"))
    space = td.H1(grid)
    for name, row, units in (("offset", [1, 2, 3], grid.axis_units),
                             ("other", [100, .002, 3000], ("cm", "km", "ms"))):
        grid.fields[name] = td.Field(space, vector_array(np.tile(row, (space.size, 1))), units)
    return grid


@pytest.mark.parametrize(("expr", "expected", "units"), [
    ("2 * offset", [2, 4, 6], ("m", "m", "s")),
    ("offset * 2", [2, 4, 6], ("m", "m", "s")),
    ("offset + other", [2, 4, 6], ("m", "m", "s")),
    ("offset - other", [0, 0, 0], ("m", "m", "s")),
    ("other + offset", [200, .004, 6000], ("cm", "km", "ms")),
    ("2 * (offset + other) / 4", [1, 2, 3], ("m", "m", "s")),
    ("offset / 2[s]", [.5, 1, 1.5], ("m/s", "m/s", "dimensionless")),
])
def test_mixed_vector_arithmetic(mixed_vectors, expr, expected, units):
    got = fx.evaluate(expr, mixed_vectors, at="points")
    assert got.unit == units
    assert_close(got.values.numpy(), np.tile(expected, (mixed_vectors.num_points, 1)))


def test_mixed_vector_incompatible_units(mixed_vectors):
    with_unit(mixed_vectors, "other", ("cm", "km", "m"))
    for op in ("+", "-"):
        with pytest.raises(fx.ExprError, match=r"component 2.*\bm\b.*\bs\b"):
            fx.evaluate(f"offset {op} other", mixed_vectors, at="points")
    with pytest.raises(fx.ExprError, match="common unit"):
        fx.evaluate("mag(2 * offset)", mixed_vectors, at="points")


def test_mixed_vector_temperature_difference_and_unknown(mixed_vectors):
    with_unit(mixed_vectors, "offset", ("degC", None, "s"))
    with_unit(mixed_vectors, "other", ("K", "km", "ms"))
    diff = (mixed_vectors.fields["offset"] - mixed_vectors.fields["other"]).eval(mixed_vectors, at="points")
    assert diff.unit == ("K", None, "s")
    assert_close(diff.values.numpy(), np.tile([174.15, 1.998, 0], (mixed_vectors.num_points, 1)))


def test_shared_unit_on_one_vector(mixed_vectors):
    with_unit(mixed_vectors, "offset", "m")
    with_unit(mixed_vectors, "other", ("cm", "km", "mm"))
    for expr, unit, row in (("offset + other", "m", [2, 4, 6]),
                           ("other - offset", ("cm", "km", "mm"), [0, 0, 0])):
        got = fx.evaluate(expr, mixed_vectors, at="points")
        assert got.unit == unit
        assert_close(got.values.numpy(), np.tile(row, (mixed_vectors.num_points, 1)))


def test_compiled_and_stored_mixed_arithmetic(mixed_vectors):
    grid = mixed_vectors
    for expr in (grid.fields["offset"] + grid.fields["other"], fx.ref("offset") + fx.ref("other")):
        got = expr.compile(grid, at="points")(grid)
        assert got.unit == ("m", "m", "s")
        assert_close(got.values.numpy(), np.tile([2, 4, 6], (grid.num_points, 1)))
        lazy = expr.z.field(grid, units="ms")
        stored = lazy.space.stored(lazy, grid)
        assert stored.unit == "ms"
        assert_close(stored.values.numpy(), np.full(grid.num_points, 6000))


def test_mixed_arithmetic_inside_device_functions(mixed_vectors):
    @tack.kernel
    def sample(cells, expression, out):
        for c in cells:
            out[cells.entity_id(c)] = expression.value(cells, c, cells.parametric_center())

    grid = mixed_vectors
    expr = (fx.ref("offset") + fx.ref("other")).y
    for fn in (expr.function(grid), fx.function("(offset + other)[1]", grid)):
        out = tack.zeros((grid.num_cells,))
        fx.for_each(sample, grid, fn, out)
        assert_close(out.numpy(), np.full(grid.num_cells, 4))


def test_mixed_vector_targets(mixed_vectors):
    grid = mixed_vectors
    with_unit(grid, "offset", ("degC", "cm", "s"))
    got = fx.evaluate("offset", grid, at="points", units=("degF", "mm", "ms"))
    assert got.unit == U.for_components(("degF", "mm", "ms"), 3)
    assert_close(got.values.numpy(), np.tile([33.8, 20, 3000], (grid.num_points, 1)))
    with_unit(grid, "offset", ("m", "cm", "km"))
    got = fx.evaluate("offset * 2", grid, at="points", units="m")
    assert got.unit == "m"
    assert_close(got.values.numpy(), np.tile([2, .04, 6000], (grid.num_points, 1)))
    with pytest.raises(fx.ExprError, match="component 2"):
        fx.evaluate("offset * 2", grid, units=("cm", "m", "s"))
    with pytest.raises(fx.ExprError, match="three-vector"):
        fx.evaluate("offset[0]", grid, units=("m", "m", "m"))
    with_unit(grid, "offset", ("m", None, "km"))
    with pytest.raises(fx.ExprError, match="component 1.*unknown"):
        fx.evaluate("offset * 2", grid, units="m")


def test_mixed_vector_literals_and_choices(mixed_vectors):
    grid = mixed_vectors
    for expr in ("offset + {100[cm], .002[km], 3000[ms]}", "if(0, offset, 2 * other)",
                 "if(1, offset * 2, other)"):
        got = fx.evaluate(expr, grid, at="points")
        assert got.unit == ("m", "m", "s")
        assert_close(got.values.numpy(), np.tile([2, 4, 6], (grid.num_points, 1)))
    row = fx.evaluate("{offset, other, offset}[1]", grid, at="points")
    assert row.unit == grid.fields["other"].unit
    assert_close(row.values.numpy(), grid.fields["other"].values.numpy())
    got = fx.evaluate("{1[m], 2[cm], 3[mm]}", grid, at="points")
    assert got.unit == "m"
    assert_close(got.values.numpy(), np.tile([1, .02, .003], (grid.num_points, 1)))
    with_unit(grid, "offset", ("m", None, "cm"))
    rebuilt = fx.evaluate("{offset_X, offset_Y, offset_Z}", grid, at="points")
    assert rebuilt.unit == ("m", None, "cm")
    assert_close(rebuilt.values.numpy(), grid.fields["offset"].values.numpy())
    for expr in ("if(1, offset, 2)", "{offset, 1, 2}", "{offset, other, offset}[3]"):
        with pytest.raises(fx.ExprError):
            fx.evaluate(expr, grid)
    with_unit(grid, "offset", ("m", "degC", "s"))
    with pytest.raises(fx.ExprError, match="component 1.*offset zero"):
        fx.evaluate("2 * offset", grid)


def test_complex_parts_come_before_a_component(data):
    """U_Z with U_Z_re and U_Z_im stored is the complex field, as the binder reads it,
    not U's Z component."""
    h2 = data.fields["U"].space
    data.fields["U_Z_re"] = td.interpolate(data, f_x, h2)
    data.fields["U_Z_im"] = td.interpolate(data, f_y, h2)
    with pytest.raises(fx.ExprError, match="complex"):
        fx.evaluate("U_Z", data, at="points")


def test_mismatches_and_unknowns(data):
    with pytest.raises(fx.ExprError, match="do not match"):
        fx.evaluate("p + q", data, fields={"p": "Pa", "q": "m"})
    with pytest.raises(fx.ExprError, match="dimensionless"):
        fx.evaluate("exp(p)", data, fields={"p": "Pa"})
    got = fx.evaluate("p + q", data, fields={"p": "Pa"})
    assert got.unit is None
    with pytest.raises(fx.ExprError, match="unknown"):
        fx.evaluate("p + q", data, fields={"p": "Pa"}, units="Pa")
    with pytest.raises(fx.ExprError, match="not m/s"):
        fx.evaluate("p", data, fields={"p": "Pa"}, units="m/s")
    got = fx.evaluate("sin(p)", data, fields={"p": "deg"})
    assert_close(got.values.numpy(), values("sin(p * pi / 180)", data))


def test_derivatives_divide_by_the_geometry_unit(data):
    d = fx.FieldDictionary(length="mm").define("p", "kPa").define("U", "mm/s")
    got = fx.evaluate("grad(p)", data, fields=d, units="Pa/m")
    assert_close(got.values.numpy(), values("grad(p)", data) * 1e6)
    got = fx.evaluate("div(U)", data, fields=d, units="1/s")
    assert_close(got.values.numpy(), values("div(U)", data))
    got = fx.evaluate("laplacian(p * p)", data, fields=d, units="Pa^2/m^2")
    assert_close(got.values.numpy(), values("laplacian(p * p)", data) * 1e12, tol=1e-3)
    got = fx.evaluate("mag(coords)", data, fields=d, units="m")
    assert_close(got.values.numpy(), values("mag(coords)", data) * 1e-3)
    assert fx.evaluate("grad(p)", data, fields={"p": "kPa"}).unit is None


def test_offset_units(data):
    p = values("p", data, at="points")
    d = fx.FieldDictionary(length="m").define("p", "degC").define("q", "K")
    got = fx.evaluate("p", data, at="points", fields=d, units="K")
    assert_close(got.values.numpy(), p + 273.15)
    got = fx.evaluate("p", data, at="points", fields=d, units="degF")
    assert_close(got.values.numpy(), p * 1.8 + 32.0)
    got = fx.evaluate("grad(p)", data, fields=d)
    assert U.same(got.unit, "K/m")
    assert_close(got.values.numpy(), values("grad(p)", data))
    got = fx.evaluate("q - p", data, at="points", fields=d)
    assert_close(got.values.numpy(), values("q", data, at="points") - (p + 273.15))
    assert got.unit == "K"


def test_cgns_names_are_tack_kinds():
    """fx.cgns() and tack.dataset.kinds list the same CGNS names, in units of the same
    dimensions and of the same rank, so the two cannot drift apart."""
    from tack.dataset import kinds

    entries = fx.cgns().entries
    parts = {p for e in entries.values() if e.components for p in e.components}
    ranks = {None: "scalar", 3: "vector", 6: "symmetric tensor"}
    named = {}
    for name, entry in entries.items():
        if name in parts:
            continue
        kind = td.Kind(name)
        assert kind.rank == ranks[len(entry.components) if entry.components else None], name
        assert U.same_dimensions(entry.unit, kind.reference_unit), name
        named[name] = kind
    totals = {name for name in kinds.names() if td.Kind(name).extent == "extensive"}
    assert set(named) == set(kinds.names()) - totals


def test_a_dictionary_maps_names_to_storage(data):
    data.fields["PRESSURE"] = data.fields["p"]
    for k, c in enumerate("XYZ"):
        U_ = data.fields["U"]
        data.fields[f"Velocity{c}"] = td.Field(U_.space, tack.array(U_.values.numpy()[:, k].copy()))
    names = fx.cgns()
    p = values("p", data, at="points")
    got = fx.evaluate("Pressure - 101.325[kPa]", data, at="points", fields=names)
    assert_close(got.values.numpy(), p - 101325.0)
    assert got.unit == "Pa"
    got = fx.evaluate("pressure", data, at="points", fields=names.with_units(Pressure="psi"), units="Pa")
    assert_close(got.values.numpy(), p * 6894.757293168361)
    got = fx.evaluate("mag(Velocity) * Density", data, at="points", fields=names.with_sources(Density="q"))
    assert_close(got.values.numpy(), values("mag(U) * q", data, at="points"))
    assert U.same(got.unit, "kg/(m^2*s)")
    with pytest.raises(fx.ExprError, match="do not match"):
        fx.evaluate("Pressure + VelocityX", data, fields=names)


@pytest.mark.parametrize(("text", "ref"), [
    ("abs(u)", "sqrt(u_real^2 + u_imag^2)"),
    ("phase(u, pi / 3)", "u_real * cos(pi / 3) - u_imag * sin(pi / 3)"),
    ("real(u * (1 + 2j))", "u_real - 2 * u_imag"),
    ("imag(u / (1 + 2j))", "(u_imag - 2 * u_real) / 5"),
    ("imag(conj(u) * u)", "0 * u_real"),
    ("arg(u)", "atan2(u_imag, u_real)"),
    ("real(exp(2j * u))", "exp(-2 * u_imag) * cos(2 * u_real)"),
    ("mag(W)", "sqrt(mag2(W_re) + mag2(W_im))"),
    ("real(dot(W, W))", "dot(W_re, W_re) - dot(W_im, W_im)"),
    ("mag(imag(cross(W, U)))", "mag(cross(W_im, U))"),
    ("real(grad(u))[0] + imag(laplacian(u * u))", "grad(u_real)[0] + laplacian(2 * u_real * u_imag)"),
    ("real(complex(p, q) * u)", "p * u_real - q * u_imag"),
])
def test_complex_values(data, text, ref):
    assert_close(fx.evaluate(text, data).values.numpy(), values(ref, data), tol=1e-3)


def test_complex_results_and_units(data):
    with pytest.raises(fx.ExprError, match="the result is complex"):
        fx.evaluate("u + 1", data)
    with pytest.raises(fx.ExprError, match="real values"):
        fx.evaluate("u > 1", data)
    got = fx.evaluate("abs(u)", data, fields={"u": "mm"}, units="m")
    assert_close(got.values.numpy(), values("sqrt(u_real^2 + u_imag^2)", data) * 1e-3)
    u = data.fields["u_real"] + 1j * data.fields["u_imag"]
    assert_close(fx.phase(u, 0.5).eval(data).values.numpy(), values("u_real * cos(0.5) - u_imag * sin(0.5)", data))


def test_units_on_every_entry_point(data):
    p, q = values("p", data, at="points"), values("q", data, at="points")
    lazy = fx.field("p * 2", data, fields={"p": "kPa"}, units="Pa")
    assert lazy.unit == "Pa"
    data.fields["e"] = lazy
    sampled = td.probe(data, td.uniform_grid((3, 3, 3), origin=(0.4, 0.5, 0.5), spacing=(0.1, 0.1, 0.1)),
                       fields=["e"])
    assert sampled.fields["e"].unit == "Pa"
    got = sampled.fields["e"].values.numpy()
    ref = td.probe(data, td.uniform_grid((3, 3, 3), origin=(0.4, 0.5, 0.5), spacing=(0.1, 0.1, 0.1)),
                   fields=["p"]).fields["p"].values.numpy() * 2000.0
    assert_close(got, ref)
    surface = td.contour(data, fx.field("p", data, fields={"p": "kPa"}, units="Pa"), 900.0)
    plain = td.contour(data, "p", 0.9)
    assert surface.num_cells == plain.num_cells
    many = fx.compile_many({"a": data.fields["p"] * 2, "b": "q + p"}, data, at="points",
                           fields={"p": "kPa", "q": "Pa"}, units={"a": "Pa"})
    out = many(data)
    assert_close(out["a"].values.numpy(), p * 2000.0)
    assert_close(out["b"].values.numpy(), q + p * 1e3)   # in the first known unit, q's
    assert out["a"].unit == "Pa" and out["b"].unit == "Pa"


def test_complex_results_as_two_fields(data):
    re, im = fx.evaluate_complex("u * (1 + 2j)", data)
    assert_close(re.values.numpy(), values("u_real - 2 * u_imag", data))
    assert_close(im.values.numpy(), values("2 * u_real + u_imag", data))
    re, im = fx.evaluate_complex("u", data, at="points", fields={"u": "mm"}, units="m")
    assert re.unit == "m" and im.unit == "m"
    assert_close(im.values.numpy(), values("u_imag", data, at="points") * 1e-3)
    u = data.fields["u_real"] + 1j * data.fields["u_imag"]
    re, im = (u * u).eval_complex(data)
    assert_close(re.values.numpy(), values("u_real^2 - u_imag^2", data))
    assert_close(im.values.numpy(), values("2 * u_real * u_imag", data))
    re, im = fx.evaluate_complex("grad(u)", data)
    assert_close(re.values.numpy(), values("grad(u_real)", data))
