# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""tack.expr's parameters, and the derivatives of expressions with respect to them, forward and back."""

import numpy as np
import pytest

import tack
import tack.dataset as td
import tack.expr as fx

TEXTS = [
    "a * coordsX + b / (2 + coordsY) - a / b", "(a + coordsX)^2 * b", "pow(2 + coordsX, a)", "sin(a * coordsX) * cos(b)",
    "exp(a * coordsX) + ln(b + coordsY^2)", "sqrt(a + coordsX^2) * tanh(b * coordsZ)", "atan2(a + coordsX, b + 2)",
    "asin(a * coordsX) + acos(b * coordsY) + atan(a * b)", "min(a * coordsX, b * coordsY) + max(a, coordsZ)",
    "abs(a * coordsX - b)", "mod(coordsX + a, 0.4 * b + 0.2)", "clamp(a * coordsX, -0.1, b * 0.3)",
    "coordsX > a ? a * coordsY : b * coordsZ", "if(coordsX > 0, a, b) * coordsY", "dot({a, b, a * b}, coords)",
    "mag(cross({a, 1, b}, coords))", "dot(norm(coords + {a, b, 0}), {1, b, a})", "mag2(a * coords + {0, b, 0})",
    "(coords * {a, b, 1})[1] - a", "sinh(a * coordsX) + cosh(b) + log10(a + 2) + tan(a)",
    # with a gradient in space: a gyroid's distance, and each rule of the mixed derivative
    "(sin(a * coordsX) * cos(b * coordsY) + sin(b * coordsY)) / mag(grad(sin(a * coordsX) * cos(b * coordsY) + sin(b * coordsY)))",
    "dot(grad(exp(a * coordsX) / (b + coordsY^2)), {a, 1, 1})", "grad(mag(coords * a + {b, 0, 3}))[0]",
    "grad(min(a * coordsX, -b * coordsY^2))[1]", "grad(atan2(a * coordsX, 2 + b * coordsY) - pow(2 + coordsX, a))[0]",
    "grad(clamp(a * coordsX^2, -0.1, b * 0.3))[0]", "mag2(grad(norm(coords + {a, 2, b})[0] + mod(a * coordsZ, 0.3)))",
    "grad(ln(a + coordsX^2) * tanh(b * coordsX) - abs(a * coordsX) + (coordsY > a ? b * coordsX^2 : a))[0]",
]


def _points(n=400, dtype=tack.f64, seed=1):
    points = np.random.default_rng(seed).uniform(-1, 1, (n, 3)).astype(dtype.numpy_dtype)
    return points, td.point_cloud(tack.array(points, dtype=tack.vec3(dtype)))


def test_a_sphere_moves_with_its_radius_and_center():
    points, data = _points()
    compiled = fx.compile_many({"d": "mag(coords - {a, b, 0}) - r"}, data, at="points",
                               parameters={"r": 0.5, "a": 0.1, "b": -0.2}, rates=True)
    got = compiled(data, rates=[{"r": 1}, {"a": 1}, {"a": 2, "b": -3, "r": 1}])
    out = points - [0.1, -0.2, 0]
    far = np.linalg.norm(out, axis=1)
    normal = out / far[:, None]
    np.testing.assert_allclose(got["d"].values.numpy(), far - 0.5, atol=1e-12)
    np.testing.assert_allclose(got["rate(d)"].values.numpy(),
                               np.stack([-np.ones(len(far)), -normal[:, 0], -2 * normal[:, 0] + 3 * normal[:, 1] - 1], axis=1),
                               atol=1e-12)


def test_a_box_moves_with_its_sides_inside_and_out():
    """Inside, the length of max(q, 0) is 0 everywhere, and has no say."""
    points, data = _points()
    text = {"qx": "abs(coordsX) - x", "qy": "abs(coordsY) - y", "qz": "abs(coordsZ) - z",
            "d": "mag({max(qx, 0), max(qy, 0), max(qz, 0)}) + min(max(qx, max(qy, qz)), 0)"}
    got = fx.compile_many(text, data, at="points", outputs=["d"], parameters={"x": 0.6, "y": 0.5, "z": 0.4},
                          rates=True)(data, rates=[{"x": 1}, {"y": 1}, {"z": 1}])
    q = np.abs(points) - [0.6, 0.5, 0.4]
    inside = (q < 0).all(axis=1)
    assert inside.sum() > 20
    over = np.maximum(q, 0)
    outside = over / np.maximum(np.linalg.norm(over, axis=1), 1e-300)[:, None]
    want = -np.where(inside[:, None], q == q.max(axis=1, keepdims=True), outside)
    np.testing.assert_allclose(got["rate(d)"].values.numpy(), want, atol=1e-12)


@pytest.mark.parametrize("text", TEXTS)
def test_rates_match_differences(text):
    points, data = _points()
    at = {"a": 0.37, "b": 0.71}
    compiled = fx.compile_many({"v": text}, data, at="points", parameters=at, rates=True)
    rates = compiled(data, rates=[{"a": 1}, {"b": 1}, {"a": 0.5, "b": -2}])["rate(v)"].values.numpy()

    def differences(h):
        return np.stack([(compiled(data, parameters={n: at[n] + h})["v"].values.numpy()
                          - compiled(data, parameters={n: at[n] - h})["v"].values.numpy()) / (2 * h) for n in "ab"], axis=1)

    two = differences(1e-5), differences(5e-6)
    smooth = np.abs(two[0] - two[1]).max(axis=1) < 1e-6  # no corner between the two sides
    assert smooth.mean() > 0.98
    np.testing.assert_allclose(rates[smooth][:, :2], two[1][smooth], atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(rates[:, 2], rates[:, 0] * 0.5 - 2 * rates[:, 1], atol=1e-12)


def test_names_carry_their_rates():
    points, data = _points(dtype=tack.f32)
    text = {"r": "mag(coords) * s", "shell": "abs(r - 1) - w", "unused": "shell * 3"}
    got = fx.compile_many(text, data, at="points", outputs=["shell", "r"], parameters={"s": 2.0, "w": 0.1},
                          rates=True)(data, rates=[{"s": 1}, {"w": 1}])
    assert list(got) == ["shell", "r", "rate(shell)", "rate(r)"]
    far = np.linalg.norm(points, axis=1)
    np.testing.assert_allclose(got["rate(shell)"].values.numpy(),
                               np.stack([np.sign(2 * far - 1) * far, -np.ones(len(far)), 0 * far], axis=1), atol=1e-5)


def test_parameters_change_without_compiling():
    _, data = _points()
    compiled = fx.compile_many({"v": "a * coordsX + b"}, data, at="points", parameters={"a": 1.0, "b": 0.0})
    source = compiled.source
    for a, b in ((1.0, 0.0), (3.0, -1.0)):
        want = fx.evaluate(f"{a} * coordsX + {b}", data, at="points").values.numpy()
        np.testing.assert_allclose(compiled(data, parameters={"a": a, "b": b})["v"].values.numpy(), want, atol=1e-12)
    assert compiled.source == source


@pytest.mark.parametrize("at", ["points", "cells"])
def test_fields_do_not_move_with_the_parameters(at):
    data = td.uniform_grid((5, 4, 3))
    values = np.random.default_rng(2).random(data.num_points if at == "points" else data.num_cells, dtype=np.float32)
    data.fields["p"] = td.Field(td.H1(data) if at == "points" else td.Constant(data), tack.array(values))
    got = fx.compile_many({"v": "k * p^2 + p"}, data, at=at, parameters={"k": 2.0}, rates=True)(data, rates=[{"k": 1}])
    np.testing.assert_allclose(got["rate(v)"].values.numpy()[:, 0], values**2, rtol=1e-5)
    np.testing.assert_allclose(got["v"].values.numpy(), 2 * values**2 + values, rtol=1e-5)


def test_what_it_refuses():
    _, data = _points()
    with pytest.raises(ValueError, match="there are none"):
        fx.compile_many({"v": "coordsX"}, data, at="points", rates=True)
    with pytest.raises(fx.ExprError, match="scalar"):
        fx.compile_many({"v": "a * coords"}, data, at="points", parameters={"a": 1}, rates=True)
    with pytest.raises(fx.ExprError, match="not implemented"):
        fx.compile_many({"v": "div(a * coords)"}, data, at="points", parameters={"a": 1}, rates=True)
    plain = fx.compile_many({"v": "a * coordsX"}, data, at="points", parameters={"a": 1})
    with pytest.raises(ValueError, match="rates=True"):
        plain(data, rates=[{"a": 1}])
    with pytest.raises(ValueError, match="not parameters"):
        plain(data, parameters={"b": 1})
    moving = fx.compile_many({"v": "a * coordsX"}, data, at="points", parameters={"a": 1}, rates=True)
    with pytest.raises(ValueError, match="3 directions"):
        moving(data, rates=[{"a": 1}] * 4)


@pytest.mark.parametrize("text", TEXTS)
def test_back_is_the_weighted_sum_of_the_rates(text):
    points, data = _points()
    at, weights = {"a": 0.37, "b": 0.71}, np.random.default_rng(5).normal(size=len(points))
    rates = fx.compile_many({"v": text}, data, at="points", parameters=at, rates=True)(
        data, rates=[{"a": 1}, {"b": 1}])["rate(v)"].values.numpy()
    got, _ = fx.compile_vjp({"v": text}, data, at)(data, {"v": weights})
    want = weights @ rates[:, :2]
    np.testing.assert_allclose([got["a"], got["b"]], want, rtol=1e-11, atol=1e-11 * np.abs(weights[:, None] * rates).sum())


def test_back_through_names_and_fields():
    """Two sums at once, a name read twice, and a field's own derivative at each point."""
    points, data = _points()
    f = np.random.default_rng(3).normal(size=len(points))
    data.fields["f"] = td.Field(td.H1(data), tack.array(f))
    text = {"r": "mag(coords) * s", "v": "r * r * f + abs(f) * s", "w": "min(r, f)"}
    one, two = np.random.default_rng(4).normal(size=(2, len(points)))
    back = fx.compile_vjp(text, data, {"s": 1.5}, outputs=["v", "w"], fields=["f"])
    slopes, by_field = back(data, {"v": one, "w": td.Field(td.H1(data), tack.array(two))})
    far = np.linalg.norm(points, axis=1)
    less = 1.5 * far <= f
    np.testing.assert_allclose(slopes["s"], (one * (3 * far**2 * f + np.abs(f)) + two * less * far).sum(), rtol=1e-12)
    np.testing.assert_allclose(by_field["f"].values.numpy(), one * (2.25 * far**2 + 1.5 * np.sign(f)) + two * ~less, atol=1e-12)
    again, _ = back(data, {"v": one, "w": two}, parameters={"s": 0.5})
    assert again["s"] != slopes["s"]


def test_back_costs_the_same_for_many_parameters():
    """A thousand numbers, each with its own derivative, from one launch."""
    points, data = _points(5000, tack.f32)
    names = {f"p{k}": 0.001 * k for k in range(1000)}
    text = {"s0": "0"} | {f"s{k + 1}": f"s{k} + sin(p{k} * coordsX)" for k in range(1000)}
    got, _ = fx.compile_vjp(text, data, names, outputs=["s1000"])(data, {"s1000": np.ones(len(points))})
    x = points[:, 0].astype(float)
    np.testing.assert_allclose([got[f"p{k}"] for k in (0, 400, 999)],
                               [(np.cos(0.001 * k * x) * x).sum() for k in (0, 400, 999)], rtol=1e-4, atol=0.02)


def test_what_back_refuses():
    points, data = _points()
    back = fx.compile_vjp({"v": "a * coordsX"}, data, {"a": 1.0})
    with pytest.raises(ValueError, match="shape"):
        back(data, {"v": np.ones(3)})
    with pytest.raises(ValueError, match="weights are for"):
        back(data, {"w": np.ones(len(points))})
    with pytest.raises(fx.ExprError, match="scalar"):
        fx.compile_vjp({"v": "a * coords"}, data, {"a": 1.0})
    with pytest.raises(ValueError, match="outputs"):
        fx.compile_vjp({"v": "a"}, data, {"a": 1.0}, outputs=["w"])


ZERO = {"sqrt(a)": lambda a: 0.5 / np.sqrt(a), "mag({a, 0, 0})": lambda a: 1.0, "sqrt(a * a)": lambda a: 1.0,
        "mag({a, 0, 0} * coordsX) + 2 * a": None, "atan2(a, a)": None, "sqrt(max(a, 0)) + 3 * a": None}


@pytest.mark.parametrize("dtype", [tack.f32, tack.f64])
@pytest.mark.parametrize("text", ZERO)
def test_the_zero_of_a_length_has_the_derivative_zero(text, dtype):
    """Each mode against the stated value, and not only against the other."""
    _, data = _points(8, dtype)
    want = {"mag({a, 0, 0} * coordsX) + 2 * a": 2.0, "sqrt(max(a, 0)) + 3 * a": 3.0}.get(text, 0.0)
    rates = fx.compile_many({"v": text}, data, at="points", parameters={"a": 0.0}, rates=True)(data, rates=[{"a": 1}])
    np.testing.assert_array_equal(rates["rate(v)"].values.numpy()[:, 0], np.full(8, want))
    assert fx.compile_vjp({"v": text}, data, {"a": 0.0})(data, {"v": np.ones(8)})[0] == {"a": 8 * want}


@pytest.mark.parametrize("text", [t for t, slope in ZERO.items() if slope])
@pytest.mark.parametrize("a, dtype", [(1e-12, tack.f32), (1e-36, tack.f32), (1e-12, tack.f64), (1e-70, tack.f64), (1e-300, tack.f64)])
def test_beside_the_zero_it_is_the_derivative(text, a, dtype):
    if text != "sqrt(a)" and a < {tack.f32: 1e-18, tack.f64: 1e-150}[dtype]:
        pytest.skip("its square is 0 in this precision")
    _, data = _points(8, dtype)
    want = ZERO[text](a)
    rates = fx.compile_many({"v": text}, data, at="points", parameters={"a": a}, rates=True)(data, rates=[{"a": 1}])
    np.testing.assert_allclose(rates["rate(v)"].values.numpy()[:, 0], want, rtol=1e-5)
    np.testing.assert_allclose(fx.compile_vjp({"v": text}, data, {"a": a})(data, {"v": np.ones(8)})[0]["a"], 8 * want, rtol=1e-5)


@pytest.mark.parametrize("named, written_out", [
    ({"q": "a * coordsX", "v": "grad(q)[0]"}, "grad(a * coordsX)[0]"),
    ({"r": "mag(coords - {a, 0, 2})", "q": "r * r + b * r", "v": "q / mag(grad(q))"},
     "(mag(coords - {a, 0, 2})^2 + b * mag(coords - {a, 0, 2})) / mag(grad(mag(coords - {a, 0, 2})^2 + b * mag(coords - {a, 0, 2})))"),
    ({"p": "{a * coordsX^2, b * coordsY, 1}", "q": "p[0] * p[1]", "v": "dot(grad(q), p)"},
     "dot(grad(a * coordsX^2 * b * coordsY), {a * coordsX^2, b * coordsY, 1})"),
])
def test_grad_of_a_name_is_that_of_its_expression(named, written_out):
    points, data = _points()
    at, w = {"a": 0.37, "b": 0.71}, np.random.default_rng(5).normal(size=len(points))
    names = [n for n in "ab" if any(n in t for t in named.values())]
    at = {n: at[n] for n in names}
    found = []
    for text in (named, {"v": written_out}):
        plain = fx.compile_many(text, data, at="points", outputs=["v"], parameters=at)(data)["v"]
        moving = fx.compile_many(text, data, at="points", outputs=["v"], parameters=at, rates=True)(data, rates=[{n: 1} for n in names])
        back, _ = fx.compile_vjp(text, data, at, outputs=["v"])(data, {"v": w})
        found.append((plain.values.numpy(), moving["v"].values.numpy(), moving["rate(v)"].values.numpy(), [back[n] for n in names]))
        np.testing.assert_allclose(back["a"], w @ found[-1][2][:, 0], rtol=1e-10)
    for mine, its in zip(*found):
        np.testing.assert_allclose(mine, its, rtol=1e-10, atol=1e-10)


def test_a_name_means_in_its_expression_what_it_did_there():
    """An expression may read the field its own name then hides."""
    points, data = _points()
    data.fields["q"] = td.Field(td.H1(data), tack.array(np.ones(len(points))))
    got = fx.compile_many({"q": "a * coordsX", "r": "q * q", "q2": "grad(r)[0]"}, data, at="points", outputs=["q2"],
                          parameters={"a": 3.0})(data)
    np.testing.assert_allclose(got["q2"].values.numpy(), 18 * points[:, 0], atol=1e-12)


def test_the_workspace_is_bounded():
    from tack.expr._reverse import COPIES, WORKSPACE

    _, data = _points(8)
    few, many = (fx.compile_vjp({"v": "p0 * coordsX"}, data, {f"p{k}": 1.0 for k in range(n)}) for n in (10, 50_000))
    assert few.copies(10**6, tack.f64) == COPIES and few.copies(8, tack.f64) == 8
    assert 8 * 50_000 * many.copies(10**6, tack.f64) <= WORKSPACE


def test_grad_of_a_parameter_without_rates():
    points, data = _points()
    got = fx.compile_many({"v": "grad(a * coordsX^2)[0]"}, data, at="points", parameters={"a": 2.0})
    np.testing.assert_allclose(got(data)["v"].values.numpy(), 4 * points[:, 0], atol=1e-12)


BRANCHES = {
    "a > 0 ? sqrt(a) : sqrt(-a)": lambda a, x: np.full(len(x), 0.5 / np.sqrt(a)),
    "if(a > 0, sqrt(a), sqrt(-a))": lambda a, x: np.full(len(x), 0.5 / np.sqrt(a)),
    "coordsX > 0 ? sqrt(a * coordsX) : sqrt(-a * coordsX)": lambda a, x: 0.5 * np.sqrt(np.abs(x) / a),
    "mag(a > 0 ? {sqrt(a), 0, 0} : {sqrt(-a), 0, 0})": lambda a, x: np.full(len(x), 0.5 / np.sqrt(a)),
    "grad(a > 0 ? sqrt(a) * coordsX : sqrt(-a) * coordsX)[0]": lambda a, x: np.full(len(x), 0.5 / np.sqrt(a)),
}


@pytest.mark.parametrize("text", BRANCHES)
def test_the_branch_not_taken_has_no_say(text):
    """Where the other branch is NaN, as sqrt(-a) is for a > 0, each mode gives the branch taken's derivative."""
    points, data = _points(8)
    want = BRANCHES[text](1.0, points[:, 0])
    rates = fx.compile_many({"v": text}, data, at="points", parameters={"a": 1.0}, rates=True)(data, rates=[{"a": 1}])
    np.testing.assert_allclose(rates["rate(v)"].values.numpy()[:, 0], want, rtol=1e-12)
    weights = np.random.default_rng(6).normal(size=8)
    back, _ = fx.compile_vjp({"v": text}, data, {"a": 1.0})(data, {"v": weights})
    np.testing.assert_allclose(back["a"], weights @ want, rtol=1e-12)


POWERS = {"a^0": 0.0, "pow(a, 0)": 0.0, "a^0 + 2 * a": 2.0, "(a * coordsX)^0": 0.0, "a^1": 1.0,
          "grad(a^0 * coordsX)[0]": 0.0, "grad(a^1 * coordsX)[0]": 1.0}


@pytest.mark.parametrize("text", POWERS)
def test_a_zero_exponent_at_zero(text):
    """a^0 is 1 everywhere, so its derivative is 0, at a = 0 too."""
    _, data = _points(8)
    rates = fx.compile_many({"v": text}, data, at="points", parameters={"a": 0.0}, rates=True)(data, rates=[{"a": 1}])
    np.testing.assert_array_equal(rates["rate(v)"].values.numpy()[:, 0], np.full(8, POWERS[text]))
    assert fx.compile_vjp({"v": text}, data, {"a": 0.0})(data, {"v": np.ones(8)})[0] == {"a": 8 * POWERS[text]}


def test_back_refuses_what_compile_many_refuses():
    _, data = _points(8)
    data.fields["p"] = td.Field(td.H1(data), tack.array(np.ones(8)), "Pa")
    data.fields["temp"] = td.Field(td.H1(data), tack.array(np.ones(8)), "K")
    with pytest.raises(NotImplementedError, match="units"):
        fx.compile_many({"v": "a * (p + temp)"}, data, at="points", parameters={"a": 1.0}, rates=True)
    with pytest.raises(NotImplementedError, match="units"):
        fx.compile_vjp({"v": "a * (p + temp)"}, data, {"a": 1.0})


def test_back_names_each_field_once_and_only_fields():
    _, data = _points(8)
    data.fields["u"] = td.Field(td.H1(data), tack.array(np.ones(8)))
    data.fields["w"] = td.Field(td.H1(data), tack.array(np.ones(8)))
    _, by_field = fx.compile_vjp({"v": "a * u"}, data, {"a": 2.0}, fields=["u", "w"])(data, {"v": np.ones(8)})
    np.testing.assert_array_equal(by_field["u"].values.numpy(), np.full(8, 2.0))
    np.testing.assert_array_equal(by_field["w"].values.numpy(), np.zeros(8))  # read nowhere: a real zero
    with pytest.raises(ValueError, match="once"):
        fx.compile_vjp({"v": "a * u"}, data, {"a": 2.0}, fields=["u", "u"])
    with pytest.raises(ValueError, match="no field named 'nope'"):
        fx.compile_vjp({"v": "a * u"}, data, {"a": 2.0}, fields=["nope"])


def _line():
    """Points at x = -1, 0 and 1 on the x axis."""
    return td.point_cloud(tack.array(np.array([[-1.0, 0, 0], [0, 0, 0], [1.0, 0, 0]]), dtype=tack.vec3(tack.f64)))


def _both_modes(text, parameters, names):
    """Each parameter's derivative at each point, forward (a unit rate) and reverse (a unit weight there)."""
    data = _line()
    rates = fx.compile_many({"v": text}, data, at="points", parameters=parameters, rates=True)(
        data, rates=[{n: 1} for n in names])["rate(v)"].values.numpy()
    back = fx.compile_vjp({"v": text}, data, parameters)
    reverse = np.array([[back(data, {"v": np.eye(3)[k]})[0][n] for n in names] for k in range(3)])
    return rates[:, :len(names)], reverse


@pytest.mark.parametrize("text", ["c * (coordsX * a)^b", "c * (coordsX * a)^2"])
def test_a_negative_base_with_a_whole_exponent(text):
    """(-2)^2 is 4: its derivatives are finite there, with the exponent a parameter too."""
    forward, reverse = _both_modes(text, {"a": 2.0, "b": 2.0, "c": 3.0}, ["c", "a"])
    want = np.array([[4.0, 12.0], [0.0, 0.0], [4.0, 12.0]])
    np.testing.assert_allclose(forward, want, rtol=1e-12)
    np.testing.assert_allclose(reverse, want, rtol=1e-12)


@pytest.mark.parametrize("text", ["abs(coordsX / a)^0.5", "abs(coordsX / a)^b", "pow(abs(coordsX / a), b)",
                                  "sqrt(abs(coordsX / a))"])
def test_a_zero_base_below_an_exponent_of_one(text):
    """At a zero base an exponent below 1 has the square root's convention: 0, not NaN."""
    forward, reverse = _both_modes(text, {"a": 2.0, "b": 0.5}, ["a"])
    want = np.array([[-0.5 / 2 ** 1.5], [0.0], [-0.5 / 2 ** 1.5]])
    np.testing.assert_allclose(forward, want, rtol=1e-12)
    np.testing.assert_allclose(reverse, want, rtol=1e-12)


def test_the_exponents_derivative_at_a_zero_base():
    """d(u^b)/db = u^b log(u), 0 where u is 0."""
    forward, reverse = _both_modes("abs(coordsX / a)^b", {"a": 2.0, "b": 0.5}, ["b"])
    want = np.array([[np.sqrt(0.5) * np.log(0.5)], [0.0], [np.sqrt(0.5) * np.log(0.5)]])
    np.testing.assert_allclose(forward, want, rtol=1e-12)
    np.testing.assert_allclose(reverse, want, rtol=1e-12)
