# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The reference's Kernel API pages of the kernel language: everything the compiler lowers
has an entry, and each entry's example compiles and gives what its text says. (The pages of
dataset views are tack-dataset's ``test_kernel_api.py``'s.)"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

import tack
from tack import random as rnd
from tack.lang.call_bindings import _METHODS
from tack.lang.lowering.values import MATH_BUILTINS

ROOT = Path(__file__).resolve().parents[3]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


api = _load(ROOT / "docs" / "_ext" / "kernel_api.py")
ENTRIES = {shown: entry
           for page in ("language", "math", "vectors", "parallel", "random")
           for found in api.page_entries(page).values() for entry, shown, _ in found}
ELEMENTARY = set(api.methods("Math"))


@pytest.fixture(autouse=True)
def _cpu():
    before = tack.get_default_device()
    tack.set_default_device("cpu")
    yield
    tack.set_default_device(before)


def _example(name, tmp_path):
    path = tmp_path / "example.py"
    path.write_text("import tack\n" + ENTRIES[name].example, encoding="utf-8")
    return _load(path).example


# ── Everything has an entry ─────────────────────────────────────────

def test_every_math_builtin_has_an_entry():
    assert ELEMENTARY == MATH_BUILTINS - {"fabs"}            # abs says it is fabs too


def test_every_value_method_has_an_entry():
    documented = (set(api.methods("Vector")) | set(api.methods("Matrix"))
                  | set(api.methods("Texture")))
    assert documented == _METHODS


def test_every_function_only_kernels_can_call_has_an_entry():
    missing = []
    for name in tack.__all__:
        function = getattr(tack, name)
        if "inside a ``@tack.kernel``" in (getattr(function, "__doc__", "") or "") \
                and getattr(function, "__module__", "") == "tack" and f"tack.{name}" not in ENTRIES:
            missing.append(name)
    assert missing == []


def test_every_function_of_math_and_random_has_an_entry():
    from tack.lang.func import Func
    for module in (tack.math, rnd):
        functions = {n for n, v in vars(module).items()
                     if isinstance(v, Func) or n.startswith("np_")}
        assert {f"{module.__name__}.{n}" for n in functions} <= set(ENTRIES)


# ── Each example gives what its text says ───────────────────────────

X = np.array([-1.5, 0.25, 0.5, 3.0], np.float32)
V = np.array([[3, 0, 4], [-1, 2, 2], [0.5, 0.25, 1]], np.float32)
M = np.array([[[2, 1], [0, 4]], [[1, 2], [3, 5]]], np.float32)
LENGTHS = np.linalg.norm(V, axis=1)

#: By entry: the example's arrays before ``out``, and what ``out`` must hold.
EXPECTED = {
    "range": ([], [0, 0, 1, 3]),
    "len": ([X], X[::-1]),
    "print": ([X], X),
    "any": ([V], [0, 1, 0]),
    "all": ([V], [0, 0, 1]),
    "tack.identity": ([], [6, 6]),
    "tack.local_array": ([np.array([5, 1, 9, 2, 7], np.float32)], [-9, 5, 2, 7, -9]),
    "tack.local_array_like": ([X], 1 + X + X ** 2 + X ** 3),
    "tack.math.fract": ([X], X - np.floor(X)),
    "tack.math.mix": ([X], 10 * (1 - X) + 20 * X),
    "tack.math.clamp": ([X], np.clip(X, -1, 1)),
    "tack.math.saturate": ([X], np.clip(X, 0, 1)),
    "tack.math.step": ([X], [0, 0, 1, 1]),
    "tack.math.smoothstep": ([np.array([-2, -1, 0, 1], np.float32)], [0, 0, 0.5, 1]),
    "tack.math.sign": ([np.array([-2, 0, 3], np.float32)], [-1, 0, 1]),
    "tack.math.length": ([V], LENGTHS),
    "tack.math.distance": ([V], np.linalg.norm(V - [1, 0, 0], axis=1)),
    "tack.math.normalize": ([V], V[:, 2] / LENGTHS),
    "tack.vec2": ([X], np.hypot(X, 1)),
    "tack.vec3": ([X], X + 3),
    "tack.vec4": ([X], np.maximum(np.abs(X), 1)),
    "tack.mat2": ([X], np.sin(X)),
    "tack.mat3": ([X], 6 * X),
    "tack.mat4": ([X], X + 2),
    "tack.mat": ([X], X + 1),
    "v.dot": ([V], V[:, 2]),
    "v.cross": ([V], np.linalg.norm(np.cross(V, [1, 0, 0]), axis=1)),
    "v.norm": ([V], LENGTHS),
    "v.norm_sqr": ([V], [1, 1, 0]),
    "v.normalized": ([V], V[:, 2] / LENGTHS),
    "v.sum": ([V], V.sum(1)),
    "v.min": ([V], V.min(1)),
    "v.max": ([V], np.abs(V).max(1)),
    "v.outer_product": ([V], LENGTHS ** 2),
    "m.transpose": ([M], M[:, 1, 0]),
    "m.trace": ([M], [6, 6]),
    "m.determinant": ([M], [8, -1]),
    "m.inverse": ([M], np.linalg.solve(M, np.ones((2, 2, 1)))[:, 0, 0]),
}


def _array(host):
    dtype = {2: lambda: tack.vec3(), 3: lambda: tack.mat2()}.get(host.ndim)
    return tack.array(host, dtype()) if dtype else tack.array(host)


@pytest.mark.parametrize("name", list(EXPECTED))
def test_each_example_gives_what_it_says(name, tmp_path):
    inputs, expected = EXPECTED[name]
    out = tack.full((len(expected),), -9.0)
    _example(name, tmp_path)(*(_array(x) for x in inputs), out)
    tack.sync()
    np.testing.assert_allclose(out.numpy(), expected, rtol=2e-6, atol=1e-6)


def test_the_examples_of_atomics(tmp_path):
    counts = tack.zeros((3,), tack.i32)
    _example("tack.atomic_add", tmp_path)(tack.array([0, 2, 2, 1, 2]), counts)
    assert counts.numpy().tolist() == [1, 1, 3]
    group, x = tack.array([0, 1, 0, 1]), tack.array([4.0, -1.0, 2.0, 8.0])
    low, high = tack.full((2,), 1e9), tack.full((2,), -1e9)
    _example("tack.atomic_min", tmp_path)(group, x, low)
    _example("tack.atomic_max", tmp_path)(group, x, high)
    assert low.numpy().tolist() == [2, -1] and high.numpy().tolist() == [4, 8]


def test_the_examples_of_ndindex_select_and_textures(tmp_path):
    grid = tack.empty((2, 3), tack.i32)
    _example("tack.ndindex", tmp_path)(grid)
    assert grid.numpy().tolist() == [[0, 1, 2], [10, 11, 12]]
    out = tack.empty((3,), tack.vec3())
    _example("tack.select", tmp_path)(_array(V), out)
    np.testing.assert_array_equal(out.numpy(), np.maximum(V, 0))
    volume = np.arange(24, dtype=np.float32)                 # x + 4 y + 12 z
    out = tack.empty((4,))
    _example("tex.sample", tmp_path)(tack.texture3d(tack.array(volume), (4, 3, 2)), out)
    np.testing.assert_allclose(out.numpy(), np.arange(4) + 4 + 6, atol=1e-5)


def test_the_examples_of_random_numbers(tmp_path):
    n, frame = 1000, 7
    seeds = rnd.np_seed(np.arange(n), frame)
    first, second = rnd.np_uniform(seeds)
    expected = {
        "advance": (rnd.np_advance(seeds) >> 8).astype(np.float32) / 2 ** 24,
        "seed": first,
        "uniform": 0.5 * (first + rnd.np_uniform(second)[0]),
        "normal": 10 + 2 * rnd.np_normal(seeds)[0],
        "direction2": np.ones(n),
        "direction3": rnd.np_direction3(seeds)[0][:, 2],
    }
    for name, values in expected.items():
        out = tack.empty((n,))
        _example(f"tack.random.{name}", tmp_path)(out, frame)
        np.testing.assert_allclose(out.numpy(), values, rtol=1e-5, atol=2e-6, err_msg=name)
    np.testing.assert_allclose(np.linalg.norm(rnd.np_direction2(seeds)[0], axis=1), 1, rtol=1e-6)


#: Those that need a GPU's workgroups, over two groups: ``out`` from ``x``, by group.
WORKGROUP = {
    "tack.block_sum": lambda x: np.repeat(x.sum(1), 256),
    "tack.block_min": lambda x: np.repeat(x.min(1), 256),
    "tack.block_max": lambda x: np.repeat(x.max(1), 256),
    "tack.shared_like": lambda x: np.repeat(x[:, 0], 256),
    "tack.barrier": lambda x: np.roll(x, -1, axis=1).ravel(),
    "tack.shared": lambda x: x[:, ::-1].ravel(),
    "tack.thread_id": lambda x: np.tile(np.arange(256), 2),
}


def _gpu():
    for kind in ("metal", "cuda", "hip", "level_zero"):
        try:
            if tack.device_count(kind):
                return kind
        except Exception:      # a backend not installed here
            continue
    return None


@pytest.mark.parametrize("name", list(WORKGROUP))
def test_the_workgroup_examples_run_on_a_gpu_and_are_refused_on_the_cpu(name, tmp_path):
    example = _example(name, tmp_path)
    host = np.random.default_rng(1).integers(0, 100, 512).astype(np.float32)

    def run(device):
        with tack.device(device):
            x, out = tack.array(host), tack.empty((512,))
            arrays = {"tack.shared": [x], "tack.thread_id": [out]}.get(name, [x, out])
            example(*arrays)
            return arrays[-1].numpy()

    with pytest.raises(RuntimeError, match="(?i)workgroup"):
        run("cpu")
    gpu = _gpu()
    if gpu is None:
        pytest.skip("no GPU here")
    np.testing.assert_allclose(run(gpu), WORKGROUP[name](host.reshape(2, 256)))


def test_every_entry_but_the_elementary_functions_has_an_example_tested_here():
    tested = (set(EXPECTED) | set(WORKGROUP) | {"tack.atomic_add", "tack.atomic_min",
              "tack.atomic_max", "tack.ndindex", "tack.select", "tex.sample"}
              | {f"tack.random.{n}" for n in ("advance", "seed", "uniform", "normal",
                                              "direction2", "direction3")})
    mirrors = {n for n in ENTRIES if n.startswith("tack.random.np_")}
    assert set(ENTRIES) - ELEMENTARY - mirrors == tested


# ── The elementary functions, and what the pages say in passing ─────

@tack.kernel
def _elementary(x, y, out):
    for i in range(len(x)):
        out[i, 0] = abs(x[i])
        out[i, 1] = min(x[i], y[i], 0.5)
        out[i, 2] = max(x[i], y[i], 0.5)
        out[i, 3] = floor(x[i])
        out[i, 4] = ceil(x[i])
        out[i, 5] = sqrt(y[i])
        out[i, 6] = pow(y[i], x[i])
        out[i, 7] = exp(x[i])
        out[i, 8] = exp2(x[i])
        out[i, 9] = log(y[i])
        out[i, 10] = log2(y[i])
        out[i, 11] = log10(y[i])
        out[i, 12] = sin(x[i])
        out[i, 13] = cos(x[i])
        out[i, 14] = tan(x[i])
        out[i, 15] = asin(x[i] / 4.0)
        out[i, 16] = acos(x[i] / 4.0)
        out[i, 17] = atan(x[i])
        out[i, 18] = atan2(x[i], y[i] - 1.0)
        out[i, 19] = sinh(x[i])
        out[i, 20] = cosh(x[i])
        out[i, 21] = tanh(x[i])


def test_the_elementary_functions_compute_what_their_entries_say():
    y = np.array([0.5, 2, 1, 0.25], np.float32)
    out = tack.empty((4, 22))
    _elementary(tack.array(X), tack.array(y), out)
    half = np.float32(0.5)
    expected = [np.abs(X), np.minimum(np.minimum(X, y), half), np.maximum(np.maximum(X, y), half),
                np.floor(X), np.ceil(X), np.sqrt(y), y ** X, np.exp(X), np.exp2(X), np.log(y),
                np.log2(y), np.log10(y), np.sin(X), np.cos(X), np.tan(X), np.arcsin(X / 4),
                np.arccos(X / 4), np.arctan(X), np.arctan2(X, y - 1), np.sinh(X), np.cosh(X),
                np.tanh(X)]
    assert len(expected) == len(ELEMENTARY)
    np.testing.assert_allclose(out.numpy(), np.array(expected).T, rtol=2e-5, atol=1e-6)


@tack.kernel
def _said(v, cell, grid, out):
    for i in range(1):
        out[0] = v[0].normalized(1.0).norm()                 # v / (length + eps)
        out[1] = v[1].norm(4.0)                              # the root of eps
        out[2] = v[1].normalized(1.0).norm()                 # zero stays zero
        out[3] = int(-1.5)                                   # toward zero
        out[4] = int(floor(-1.5))
        out[5] = tack.vec3(2.0).sum()
        out[6] = tack.mat2(1.0, 2.0, 3.0, 4.0)[1, 0]         # row by row
        a = tack.mat2([1.0, 2.0], [3.0, 4.0])
        out[7] = (a * a)[0, 1]                               # by component
        out[8] = (a @ a)[0, 1]
        out[9] = a.norm_sqr() + a.sum()
        out[10] = grid[cell[0]] + grid[4]
        out[11] = (~5 & 7) + (1 << 3)
        out[12] = math.pi


def test_what_the_pages_say_in_passing():
    out = tack.empty((13,))
    _said(tack.array(np.array([[3, 0, 4], [0, 0, 0]], np.float32), tack.vec3()),
          tack.array(np.array([[1, 2]], np.int32), tack.vec2(tack.i32)),
          tack.array(np.arange(6, dtype=np.float32).reshape(2, 3)), out)
    np.testing.assert_allclose(
        out.numpy(), [5 / 6, 2, 0, -1, -2, 6, 3, 4, 10, 40, 9, 10, math.pi], rtol=1e-6)
