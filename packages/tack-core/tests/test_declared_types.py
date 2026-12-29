# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Types written in kernels: ``total: tack.f64 = 0``, ``x.dtype(0)``."""

import numpy as np
import pytest
from compiler_tools import require_clang

import tack
from tack.lang.source_validation import UnsupportedSyntaxError

pytestmark = pytest.mark.quick

FLOATS = [tack.f32, tack.f64]
ALL = [tack.i8, tack.u8, tack.i16, tack.u16, tack.i32, tack.u32, tack.i64, tack.u64, *FLOATS]
REAL = tack.f64


def _supported(*dtypes):
    from tack.runtime.dispatch import get_backend
    if any(getattr(d, "scalar_dtype", d) not in get_backend().supported_dtypes for d in dtypes):
        pytest.skip("the device lacks the type")


# ── x.dtype(v) ──────────────────────────────────────────────────────

@tack.kernel
def _zero_and_third(x, zeros, thirds):
    for i in range(x.shape[0]):
        zeros[i] = x.dtype(0)
        thirds[i] = x.dtype(i + 1) / 3


@pytest.mark.parametrize("dtype", FLOATS)
def test_a_conversion_takes_an_arrays_type(backend, dtype):
    _supported(dtype)
    x = tack.array(np.array([np.inf, np.nan, 1.0], dtype.numpy_dtype))
    zeros, thirds = tack.empty((3,), dtype), tack.empty((3,), dtype)
    _zero_and_third(x, zeros, thirds)
    assert np.array_equal(zeros.numpy(), [0, 0, 0])         # x - x is NaN for these
    expected = np.arange(1, 4).astype(dtype.numpy_dtype) / dtype.numpy_dtype.type(3)
    assert np.array_equal(thirds.numpy(), expected)


@tack.kernel
def _wrapped(x, values, out):
    for i in range(out.shape[0]):
        out[i] = x.dtype(values[i])


@pytest.mark.parametrize("dtype", ALL)
def test_a_conversion_is_the_named_types(backend, dtype):
    _supported(dtype)
    values = tack.array(np.array([3, 100, 77], np.int32))
    out = tack.empty((3,), dtype)
    _wrapped(tack.empty((1,), dtype), values, out)
    assert np.array_equal(out.numpy(), values.numpy().astype(dtype.numpy_dtype))


def test_a_conversion_narrows_as_a_cast_does(backend):
    values = tack.array(np.array([300, -1], np.int32))
    out = tack.empty((2,), tack.i32)
    _wrapped(tack.empty((1,), tack.u8), values, out)
    assert np.array_equal(out.numpy(), [44, 255])


@tack.func
def _mean(values, n):
    total = values.dtype(0)
    for k in range(n):
        total += values[k]
    return total / n


@tack.kernel
def _means(a, b, out):
    for i in range(1):
        buf = tack.local_array_like(a, 4)
        for k in range(4):
            buf[k] = a[k] * 2
        out[0] = _mean(a, 4)
        out[1] = _mean(b, 4)
        out[2] = _mean(buf, 4)


def test_a_function_takes_the_type_of_whatever_array_it_is_given(backend):
    """A stored array, one per call, and a local array."""
    a = tack.array(np.arange(4, dtype=np.float32))
    b = tack.array(np.arange(4, 8, dtype=np.int32))
    out = tack.empty((3,), tack.f32)
    _means(a, b, out)
    assert np.array_equal(out.numpy(), [1.5, 5.5, 3.0])


@tack.kernel
def _vector_sums(v, out):
    for i in range(out.shape[0]):
        total: v.dtype = 0
        largest = v.scalar_dtype(0)
        for k in range(v.shape[0]):
            total += v[k]
            largest = max(largest, v[k].x)
        out[i] = total * largest


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("element", [tack.vec2, tack.vec3, tack.mat3])
def test_a_vector_arrays_type_is_its_elements(backend, layout, element):
    if element is tack.mat3:
        pytest.skip("a matrix has no .x")
    kind = element(tack.f32)
    host = np.arange(4 * kind.size, dtype=np.float32).reshape(4, *kind.shape)
    v = tack.array(host, kind, layout=layout)
    out = tack.empty((1,), kind)
    _vector_sums(v, out)
    assert np.array_equal(out.numpy()[0], host.sum(axis=0) * host[:, 0].max())


@tack.kernel
def _matrix_sum(m, out):
    for i in range(out.shape[0]):
        total: m.dtype = 0
        for k in range(m.shape[0]):
            total += m[k]
        out[i] = total @ tack.vec3(1.0, 0.0, 0.0)


def test_a_matrix_arrays_type_too(backend):
    host = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    out = tack.empty((1,), tack.vec3(tack.f32))
    _matrix_sum(tack.array(host, tack.mat3(tack.f32)), out)
    assert np.array_equal(out.numpy()[0], host.sum(axis=0)[:, 0])


@tack.kernel
def _of_locals(x, out):
    for i in range(x.shape[0]):
        value = x[i]
        zero = value.dtype(0)
        pair = tack.vec2(value, value)
        none: pair.dtype = 1
        out[i] = zero + none.x / 3


@pytest.mark.parametrize("dtype", FLOATS)
def test_a_locals_type(backend, dtype):
    _supported(dtype)
    out = tack.empty((2,), dtype)
    _of_locals(tack.array(np.array([np.inf, 2.0], dtype.numpy_dtype)), out)
    assert np.array_equal(out.numpy(), np.full(2, dtype.numpy_dtype.type(1) / 3))


# ── Declared locals ─────────────────────────────────────────────────

@tack.kernel
def _accumulate_f32(x, out):
    for i in range(out.shape[0]):
        total: tack.f32 = 0
        for k in range(x.shape[0]):
            total += x[k]
        out[i] = total


@tack.kernel
def _accumulate_f64(x, out):
    for i in range(out.shape[0]):
        total: REAL = 0
        for k in range(x.shape[0]):
            total += x[k]
        out[i] = total


def test_a_declared_local_keeps_its_type(backend):
    """Without the declaration its type is the join of its assignments."""
    _supported(tack.f64)
    values = np.full(1000, 0.1)
    out = tack.empty((1,), tack.f64)
    _accumulate_f32(tack.array(values), out)                 # f64 values, an f32 sum
    total = np.float32(0)
    for v in values:
        total = np.float32(np.float64(total) + v)
    assert out.numpy()[0] == total
    _accumulate_f64(tack.array(values.astype(np.float32)), out)      # f32 values, an f64 sum
    assert out.numpy()[0] == np.cumsum(values.astype(np.float32).astype(np.float64))[-1]


@tack.kernel
def _bytes(out):
    for i in range(out.shape[0]):
        n: tack.u8 = 250
        n += i
        a: tack.i8 = 0
        b: tack.i8 = 0
        a, b = 200, i
        out[i] = n + a * 1000 + b * 100000


def test_every_way_of_assigning_converts(backend):
    out = tack.empty((10,), tack.i32)
    _bytes(out)
    n = np.arange(250, 260).astype(np.uint8).astype(np.int32)
    assert np.array_equal(out.numpy(), n - 56 * 1000 + np.arange(10) * 100000)


@tack.kernel
def _components(x, out):
    for i in range(out.shape[0]):
        v: tack.vec3(tack.i32) = 0
        v.x = x[0]
        v[1] += x[1]
        v = v + tack.vec3(0.75, 0.75, 0.75)
        out[i] = v


def test_a_declared_vectors_components_convert(backend):
    out = tack.empty((1,), tack.vec3(tack.f32))
    _components(tack.array(np.array([1.9, 2.9], np.float32)), out)
    assert np.array_equal(out.numpy()[0], [1, 2, 0])


@tack.kernel
def _shape_only(x, out):
    for i in range(out.shape[0]):
        v: tack.vec3 = 0
        w: "tack.vec3" = 1
        out[i] = v + x[i] + w / 3


@pytest.mark.parametrize("dtype", FLOATS)
def test_a_vector_type_without_a_component_type_takes_the_precision_it_meets(backend, dtype):
    _supported(dtype)
    x = tack.array(np.zeros((1, 3), dtype.numpy_dtype), tack.vec3(dtype))
    out = tack.empty((1,), tack.vec3(dtype))
    _shape_only(x, out)
    assert np.array_equal(out.numpy()[0], np.full(3, dtype.numpy_dtype.type(1) / 3))


@tack.func
def _halves(x):
    h: tack.f32 = x / 2
    return h


@tack.kernel
def _two_calls(a, b, out):
    for i in range(out.shape[0]):
        h = 1.0
        out[i] = _halves(a[i]) + _halves(b[i]) + h


def test_a_functions_declared_local_is_its_own(backend):
    out = tack.empty((2,), tack.f32)
    _two_calls(tack.array(np.array([1, 3], np.int32)),
               tack.array(np.array([1.0, 2.0], np.float32)), out)
    assert np.array_equal(out.numpy(), [2.0, 3.5])


def test_a_declaration_changes_only_the_types(no_debug):
    """A redundant one generates the code the kernel had."""
    @tack.kernel
    def plain(x, out):
        for i in range(out.shape[0]):
            total = 0.0
            for k in range(x.shape[0]):
                total += x[k]
            out[i] = total

    @tack.kernel
    def declared(x, out):
        for i in range(out.shape[0]):
            total: x.dtype = 0.0
            for k in range(x.shape[0]):
                total += x[k]
            out[i] = total

    device = tack.device("cpu")
    args = tack.zeros(4, tack.f64, device=device), tack.zeros(4, tack.f64, device=device)

    def body(kernel):
        source = tack.inspect(kernel, *args, mode="optimized")
        return source.replace("declared", "plain").split("!0 =")[0]
    assert body(plain) == body(declared)


# ── What is refused ─────────────────────────────────────────────────

def _refused(kernel, *args):
    with pytest.raises((UnsupportedSyntaxError, TypeError)) as error:
        kernel(*args)
    return str(error.value)


def test_mistakes_name_the_source():
    x, out = tack.zeros(2, tack.f32), tack.zeros(2, tack.f32)

    @tack.kernel
    def vector_into_scalar(x, out):
        for i in range(out.shape[0]):
            t: tack.f32 = 0
            t = tack.vec3(1.0, 2.0, 3.0)
            out[i] = t
    assert "'t' at line 5, column 9 is a scalar, tack.f32, and is given a 3-vector" in \
        _refused(vector_into_scalar, x, out)

    @tack.kernel
    def wrong_width(x, out):
        for i in range(out.shape[0]):
            v: tack.vec3 = tack.vec2(1.0, 2.0)
            out[i] = v.x
    assert "is a 3-vector and is given a 2-vector" in _refused(wrong_width, x, out)

    @tack.kernel
    def not_a_type(x, out):
        for i in range(out.shape[0]):
            t: float = 0
            out[i] = t
    assert "'float' is not a type a kernel's local can have" in _refused(not_a_type, x, out)

    @tack.kernel
    def twice(x, out):
        for i in range(out.shape[0]):
            t: tack.f32 = 0
            t: tack.i32 = 0
            out[i] = t
    assert "declared tack.f32 before: a local has one type" in _refused(twice, x, out)

    @tack.kernel
    def valueless(x, out):
        for i in range(out.shape[0]):
            t: tack.f32  # noqa: F842
            out[i] = 0
    assert "a declared local needs a value" in _refused(valueless, x, out)

    @tack.kernel
    def element(x, out):
        for i in range(out.shape[0]):
            out[i]: tack.f32 = 0
    assert "not for an element" in _refused(element, x, out)


# ── GPU code ────────────────────────────────────────────────────────

@tack.kernel
def _every_kind(v, x, out, n, s):
    for i in range(n):
        lanes = tack.local_array_like(x, 2)
        lanes[0] = s.dtype(n)                       # a packed scalar's type
        total: v.dtype = 0
        part = lanes.dtype(1)
        for k in range(n):
            total += v[k] * part
        out[i] = total * lanes[0] + _halves(x.dtype(i))


def _gpu_ir():
    """The kernel as a GPU backend prepares it: scalars packed, then typed."""
    from tack.lang.inspect_kernel import _prepare_ir
    from tack.lang.ir_pack_scalars import pack_scalars
    from tack.lang.ir_type_annotate import annotate_types
    vectors = tack.zeros(2, tack.vec3(tack.f32), device="cpu")
    args = (vectors, tack.zeros(2, tack.i32, device="cpu"), vectors, 2, 0.5)
    ir_func, effective = _prepare_ir(_every_kind, args)
    pack_scalars(ir_func, effective)
    annotate_types(ir_func)
    return ir_func


@pytest.mark.parametrize("dialect", ["cuda", "hip", "msl", "opencl"])
def test_every_generator_sees_plain_casts(dialect, no_debug):
    import importlib
    module = importlib.import_module(f"tack.codegen.{dialect}_gen")
    source = getattr(module, f"generate_{dialect}_source")(_gpu_ir())
    assert "typeof" not in source and "None" not in source


def test_the_opencl_compiles(tmp_path, no_debug):
    from test_opencl_compilation import _assert_compiles

    from tack.codegen.opencl_gen import generate_opencl_source
    _assert_compiles(require_clang(), generate_opencl_source(_gpu_ir()), tmp_path)
