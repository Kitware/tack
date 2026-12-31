# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""mod() is numpy.remainder and % is numpy.fmod, exactly, in every way an expression is compiled."""

import numpy as np
import pytest

import tack
import tack.dataset as td
import tack.expr as fx

pytestmark = pytest.mark.quick

PAIRS = [(67108864.0, 3.0), (1.0, 0.1), (7.0, 3.0), (-7.0, 3.0), (7.0, -3.0), (-7.0, -3.0), (5.5, 2.0), (-5.5, 2.0),
         (5.5, -2.0), (6.0, 3.0), (-6.0, 3.0), (0.3, 0.1), (-1e-30, 3.0), (1e-30, -3.0)]


@pytest.mark.parametrize("dtype", [tack.f32, tack.f64])
@pytest.mark.parametrize("a, b", PAIRS)
def test_remainders_are_numpys(a, b, dtype):
    data = td.uniform_grid((2, 2, 2), dtype=dtype)
    ta, tb = dtype.numpy_dtype.type(a), dtype.numpy_dtype.type(b)
    for text, want in ((f"mod({a!r}, {b!r})", np.remainder(ta, tb)), (f"{a!r} % {b!r}", np.fmod(ta, tb))):
        plain = fx.evaluate(text, data, at="points").values.numpy()
        named = fx.compile_many({"m": text, "v": "m + 0 * coordsX"}, data, at="points", outputs=["v"])(data)
        # inside a derivative: d/dx of m x is m, the derivative path's value
        inside = fx.evaluate(f"grad(({text}) * coordsX)[0]", data, at="cells").values.numpy()
        second = fx.evaluate(f"grad(grad(({text}) * coordsX * coordsX)[0])[0]", data, at="cells").values.numpy()
        for got in (plain, named["v"].values.numpy(), inside, second / 2):
            np.testing.assert_array_equal(got, np.full(len(got), want, dtype.numpy_dtype), err_msg=text)


@pytest.mark.parametrize("b", [0.7, -0.7])
def test_the_derivative_by_the_divisor(b):
    """d mod(x, b) / db is -floor(x / b) away from the jumps, whatever b's sign."""
    data = td.uniform_grid((9, 2, 2), spacing=(0.37, 1.0, 1.0), origin=(-1.6, 0.0, 0.0), dtype=tack.f64)
    x = data.geometry.values.numpy().reshape(-1, 3)[:, 0]
    moving = fx.compile_many({"v": "mod(coordsX, b)"}, data, at="points", parameters={"b": b}, rates=True)
    rates = moving(data, rates=[{"b": 1}])["rate(v)"].values.numpy()[:, 0]
    np.testing.assert_allclose(rates, -np.floor(x / b), atol=1e-12)
    weights = np.random.default_rng(7).normal(size=len(x))
    back, _ = fx.compile_vjp({"v": "mod(coordsX, b)"}, data, {"b": b})(data, {"v": weights})
    np.testing.assert_allclose(back["b"], weights @ -np.floor(x / b), rtol=1e-12)
