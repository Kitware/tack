# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""compile_many: several expressions in one kernel give what one kernel each gives."""

import numpy as np
import pytest
from _expr_checks import vector_array

import tack
import tack.dataset as td
import tack.expr as fx

pytestmark = pytest.mark.quick

SETS = {
    "points": {"cp": "2 * pressure / 0.0064", "ke": "0.5 * mag2(velocity)", "u2": "velocity * pressure"},
    "cells": {"vorticity": "mag(curl(velocity))", "q": "qcrit(velocity)",
              "helicity": "dot(velocity, curl(velocity))", "dp": "grad(pressure * speed)",
              "pc": "cells(pressure) + 1"},
    "L2 order 1": {"vorticity": "mag(curl(velocity))", "w": "velocity * 2 - coords"},
}


@pytest.fixture
def data(backend):
    rng = np.random.default_rng(3)
    d = td.uniform_grid((20, 16, 12), spacing=(0.1, 0.1, 0.1))
    n = d.num_points
    d.fields["velocity"] = td.Field(td.H1(d), vector_array(rng.random((n, 3), dtype=np.float32) - 0.5))
    d.fields["pressure"] = td.Field(td.H1(d), tack.array(rng.random(n, dtype=np.float32)))
    d.fields["speed"] = td.magnitude(d, "velocity")
    return d


@pytest.mark.parametrize("where", list(SETS))
def test_one_kernel_matches_one_kernel_each(data, where):
    at = td.L2(data, order=1) if where.startswith("L2") else where
    exprs = SETS[where]
    fields = fx.compile_many(exprs, data, at=at)(data)
    for name, text in exprs.items():
        got, ref = fields[name].values.numpy(), fx.evaluate(text, data, at=at).values.numpy()
        np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6, err_msg=f"{name} = {text}")


def test_world_gradients_are_shared(data):
    source = fx.compile_many(SETS["cells"], data).source
    assert source.count("_world_gradient(dom, ") == 5


def test_an_output_passed_in_is_filled_in_place(data):
    out = {"cp": tack.empty((data.num_points,))}
    filled = fx.compile_many(SETS["points"], data, at="points")(data, out=out)
    assert filled["cp"].values is out["cp"]


def test_expressions_use_the_names_before_them(data):
    exprs = {"r": "mag(coords - {1, 0.8, 0.6})", "shell": "abs(r - 0.4) - 0.1",
             "both": "min(shell, r - 0.1) - 0.5 * max(0.2 - abs(shell - r), 0)^2"}
    got = fx.compile_many(exprs, data, at="points", outputs=["both", "shell"])(data)
    assert list(got) == ["both", "shell"]
    r = "mag(coords - {1, 0.8, 0.6})"
    shell = f"(abs({r} - 0.4) - 0.1)"
    for name, text in {"shell": shell, "both": f"min({shell}, {r} - 0.1) - 0.5 * max(0.2 - abs({shell} - {r}), 0)^2"}.items():
        np.testing.assert_array_equal(got[name].values.numpy(), fx.evaluate(text, data, at="points").values.numpy())


def test_a_name_is_computed_once_however_often_it_is_read(data):
    exprs = {"a0": "mag(coords)"} | {f"a{k}": f"min(a{k - 1}, a{k - 1} * a{k - 1})" for k in range(1, 30)}
    compiled = fx.compile_many(exprs, data, at="points", outputs=["a29"])
    assert compiled.source.count("\n") < 100
    assert np.isfinite(compiled(data)["a29"].values.numpy()).all()


def test_a_name_hides_a_field(data):
    got = fx.compile_many({"pressure": "2 + 0 * speed", "q": "pressure * 3"}, data, at="points", outputs=["q"])(data)
    assert (got["q"].values.numpy() == 6).all()


def test_outputs_are_names_of_expressions(data):
    for outputs in (["nothing"], []):
        with pytest.raises(ValueError, match="outputs"):
            fx.compile_many({"a": "pressure"}, data, at="points", outputs=outputs)
    with pytest.raises(NotImplementedError):
        fx.compile_many({"a": "pressure"}, data, at="points", units="Pa", outputs=["a"])


@pytest.mark.parametrize("where", ["points", "cells"])
def test_more_constants_than_a_call_takes(data, where):
    """They go in one array; with other numbers the kernel is the same."""
    def total(step):
        return {f"a{k}": ("pressure" if where == "points" else "cells(pressure)") if k == 0 else f"a{k - 1} + {k * step} * 0.5"
                for k in range(700)}

    first, second = (fx.compile_many(total(step), data, at=where, outputs=["a699"]) for step in (0.001, 0.002))
    assert len(first.consts) > 1024 and first.source == second.source
    base = fx.evaluate("pressure" if where == "points" else "cells(pressure)", data, at=where).values.numpy()
    for compiled, step in ((first, 0.001), (second, 0.002)):
        np.testing.assert_allclose(compiled(data)["a699"].values.numpy(), base + 0.5 * step * 699 * 350, rtol=1e-4)



@pytest.mark.parametrize("at", ["cells", "points"])
@pytest.mark.parametrize("text, want", [("grad(q)[0]", 2.0), ("grad(q * 1)[0]", 2.0), ("laplacian(q)", 0.0)])
def test_a_derivative_of_a_name_is_its_expressions_not_the_field_it_hides(at, text, want):
    """q, the field, is 7 x; q, the name, is 2 x, whose derivative is 2."""
    if at == "points" and text == "laplacian(q)":
        pytest.skip("laplacian() is for cell and node expressions")
    data = td.uniform_grid((2, 2, 2), dtype=tack.f64)
    data.fields["q"] = td.Field(td.H1(data), tack.array(7 * data.geometry.values.numpy().reshape(-1, 3)[:, 0]))
    got = fx.compile_many({"q": "2 * coordsX", "r": text}, data, at=at, outputs=["r"])(data)["r"].values.numpy()
    np.testing.assert_array_equal(got, np.full(len(got), want))
    with pytest.raises(fx.ExprError, match="a name defined before it"):
        fx.compile_many({"q": "2 * coordsX", "r": "points(q)"}, data, at="cells", outputs=["r"])
