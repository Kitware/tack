# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Types written in kernels: ``total: tack.f64 = 0``, ``x.dtype(0)``."""

import dataclasses
import typing

import numpy as np
import pytest
from compiler_tools import require_clang

import tack
from tack.lang.source_validation import UnsupportedSyntaxError
from tack.runtime.dispatch import get_backend

pytestmark = pytest.mark.quick

FLOATS = [tack.f32, tack.f64]
ALL = [tack.i8, tack.u8, tack.i16, tack.u16, tack.i32, tack.u32, tack.i64, tack.u64, *FLOATS]
REAL = tack.f64


def _supported(*dtypes):
    from tack.runtime.dispatch import get_backend
    if any(getattr(d, "scalar_dtype", d) not in get_backend().supported_dtypes for d in dtypes):
        pytest.skip("the device lacks the type")


def _variants(kernel):
    """How many variants of ``kernel`` the CPU device has, built or read from disk."""
    from tack.runtime import dispatch
    with tack.device("cpu"):
        return len(dispatch.get_backend()._cache.get(kernel, ()))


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


# ── Kernel parameters ───────────────────────────────────────────────

@tack.kernel
def _scaled(x, out, s: tack.f64, n: tack.i64):
    for i in range(out.shape[0]):
        out[i] = tack.i64(s) + n + x[i]


def test_a_declared_scalar_keeps_its_type_whatever_the_arrays_are(backend):
    """An f64 with no f64 array was f32, so 16777217 arrived as 16777216."""
    _supported(tack.f64)
    x, out = tack.zeros(2, tack.i32), tack.zeros(2, tack.i64)
    _scaled(x, out, 16777217.0, 1)
    assert np.array_equal(out.numpy(), [16777218, 16777218])
    _scaled(x, out, 5, 2**40)                                 # an integer is a float too
    assert np.array_equal(out.numpy(), [5 + 2**40] * 2)


def test_an_integers_value_no_longer_picks_the_variant():

    @tack.kernel
    def declared(out, n: tack.i64):
        for i in range(out.shape[0]):
            out[i] = n

    @tack.kernel
    def plain(out, n):
        for i in range(out.shape[0]):
            out[i] = n
    out = tack.zeros(2, tack.i64, device="cpu")
    for kernel, variants in ((declared, 1), (plain, 2)):
        for n in (1, 2**40, 3, 2**41):
            kernel(out, n)
            assert out.numpy()[0] == n
        assert _variants(kernel) == variants


@tack.kernel
def _byte(out, b: tack.u8):
    for i in range(out.shape[0]):
        out[i] = b


def test_a_value_outside_the_declared_type_is_refused_every_call(backend):
    out = tack.zeros(1, tack.i32)
    for good, bad in ((3, 300), (200, -1), (3, 256)):       # repeats take the fast path
        _byte(out, good)
        assert out.numpy()[0] == good
        assert f"'b' is declared tack.u8, which does not hold {bad}" in _refused(_byte, out, bad)
    assert "is declared tack.u8 and is given the float 3.0" in _refused(_byte, out, 3.0)
    assert "a scalar, and is given an array" in _refused(_byte, out, out)


@tack.kernel
def _hints(out, a: float, n: int):
    for i in range(out.shape[0]):
        out[i] = a / 2 + n / 2


def test_plain_hints_say_the_kind_and_leave_the_width(backend):
    out = tack.zeros(1, tack.f32)
    _hints(out, 1, 3)
    assert out.numpy()[0] == 2.0
    assert "'n' is declared int and is given the float 3.0" in _refused(_hints, out, 1.0, 3.0)


@tack.kernel
def _along(origin: tack.vec3, steps: tack.vec3(tack.i32), turn: tack.mat3, out):
    for i in range(steps[0] * steps.y):
        out[i] = turn @ (origin + i * steps) + origin.x


@pytest.mark.parametrize("dtype", FLOATS)
def test_vectors_pass_by_value(backend, dtype):
    _supported(dtype)
    turn = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]])
    origin = np.array([0.1, 0.2, 0.3])
    for given in (tuple(origin), list(origin), origin):
        out = tack.empty((6,), tack.vec3(dtype))
        _along(given, (2, 3, 4), turn, out)
        x = origin.astype(dtype.numpy_dtype)
        points = x + np.arange(6, dtype=dtype.numpy_dtype)[:, None] * np.array(
            [2, 3, 4], dtype.numpy_dtype)
        np.testing.assert_allclose(out.numpy(), points[:, [1, 0, 2]] + x[0],
                                   rtol=8 * np.finfo(dtype.numpy_dtype).eps)


def test_a_vector_of_another_width_is_refused(backend):
    out = tack.empty((6,), tack.vec3(tack.f32))
    eye = np.eye(3)
    assert "'origin' is declared tack.vec(3, ...) and is given (1.0, 2.0)" in \
        _refused(_along, (1.0, 2.0), (1, 1, 1), eye, out)
    assert "passed by value: give it a tuple" in _refused(_along, 1.0, (1, 1, 1), eye, out)
    assert "'steps[1]' is declared tack.i32 and is given the float 1.5" in \
        _refused(_along, (1, 2, 3), (1, 1.5, 1), eye, out)
    assert "expects 4 arguments, got 3" in _refused(_along, (1, 2, 3), (1, 1, 1), out)


@tack.kernel
def _shifts_its_origin(x, out, origin: tack.vec2, s: tack.f32):
    for i in range(out.shape[0]):
        origin += tack.vec2(i, 0)
        s = s * x[i]
        out[i] = origin.x + origin.y + s


def test_a_declared_parameter_is_reassigned_per_iteration(backend):
    out = tack.empty((3,), tack.f32)
    _shifts_its_origin(tack.array(np.ones(3, np.float32)), out, (1, 2), 4)
    assert np.array_equal(out.numpy(), [7, 8, 9])


@tack.kernel
def _returns(x, origin: tack.vec3, s: tack.f64) -> tack.f64:
    for i in range(x.shape[0]):
        x[i] = origin.z
    return origin.x + s


def test_a_returned_expression_reads_them(backend):
    _supported(tack.f64)
    x = tack.zeros(2, tack.f64)
    assert _returns(x, (1.5, 2, 3), 0.1) == 1.6
    assert np.array_equal(x.numpy(), [3, 3])


@tack.kernel
def _classed(mesh: "_Model", out):
    for i in range(out.shape[0]):
        out[i] = mesh.scale


@tack.kernel
def _nonsense(out, n: "nonsense"):
    for i in range(out.shape[0]):
        out[i] = n


def test_a_class_is_checked_and_what_is_no_type_refused(backend):
    out = tack.zeros(1, tack.f32)
    _classed(_Model(2.0), out)
    assert out.numpy()[0] == 2.0
    assert "'mesh' is declared _Model and is given a float" in _refused(_classed, 2.0, out)
    assert "the annotation of 'n', nonsense, is not a type" in _refused(_nonsense, out, 1)


def test_inspect_takes_them(backend):
    out = tack.empty((6,), tack.vec3(tack.f32))
    assert "origin__0" in tack.inspect(_along, (0, 0, 0), (1, 1, 1), np.eye(3), out, mode="ir")


# ── Device functions ────────────────────────────────────────────────

@tack.func
def _length(v: tack.vec3, scale: tack.f64) -> tack.f64:
    return v.norm() * scale


@tack.kernel
def _lengths(v, s, out):
    for i in range(out.shape[0]):
        out[i] = _length(v[i], s)


def test_a_device_functions_parameters(backend):
    _supported(tack.f64)
    out = tack.empty((1,), tack.f64)
    v3 = tack.array(np.array([[3, 4, 0]], np.float32), tack.vec3(tack.f32))
    _lengths(v3, 2, out)
    assert out.numpy()[0] == 10
    v2 = tack.array(np.array([[3, 4]], np.float32), tack.vec2(tack.f32))
    assert "'v' of '_length'" in _refused(_lengths, v2, 2, out)
    assert "is a 3-vector and is given a 2-vector" in _refused(_lengths, v2, 2, out)


# ── Device classes ──────────────────────────────────────────────────

@tack.device_class
@dataclasses.dataclass
class _Model:
    scale: float
    bias: float = 0.0


@tack.device_class
@dataclasses.dataclass
class _Frame:
    origin: tack.vec3
    offset: tack.f64
    count: tack.i64 = 1
    MARK = 7

    @tack.func
    def at(self, x):
        return x - self.origin

    @tack.func
    def component(self, k):
        return self.origin[k]


@tack.kernel
def _framed(frame, x, out, offsets):
    for i in range(out.shape[0]):
        out[i] = frame.at(x[i]) + frame.component(i) + frame.origin.dot(frame.origin)
        offsets[i] = tack.i64(frame.offset) + frame.count + frame.MARK


def test_declared_fields(backend):
    _supported(tack.f64)
    x = tack.array(np.ones((3, 3), np.float32), tack.vec3(tack.f32))
    out, offsets = tack.empty((3,), tack.vec3(tack.f32)), tack.empty((3,), tack.i64)
    for count in (1, 2**40, 5):
        _framed(_Frame((1, 2, 3.0), 16777217.0, count), x, out, offsets)
        assert np.array_equal(out.numpy(), np.array([0, -1, -2]) + np.arange(1, 4)[:, None] + 14)
        assert np.array_equal(offsets.numpy(), [16777217 + count + 7] * 3)
    assert "_Frame.origin is declared tack.vec(3, ...) and holds (1, 2)" in \
        _refused(_framed, _Frame((1, 2), 1.0), x, out, offsets)
    assert "is given the float 1.5" in _refused(_framed, _Frame((1, 2, 3), 1.0, 1.5),
                                                x, out, offsets)


@tack.kernel
def _biased(m, out):
    for i in range(out.shape[0]):
        out[i] = m.scale + m.bias


def test_a_dataclasses_default_is_not_compiled_in():
    out = tack.zeros(1, tack.f64, device="cpu")
    for k in range(5):
        _biased(_Model(1.0, k * 0.1), out)
        assert out.numpy()[0] == 1.0 + k * 0.1
    assert _variants(_biased) == 1


@tack.device_class
class _Tuned:
    SCALE: float = 3            # constants still, and the first a float
    TAPS: int = 2

    def __init__(self, gain):
        self.gain = gain

    gain: "float"               # deferred, as every hint is under __future__'s annotations


@tack.device_class
class _Retuned(_Tuned):
    SCALE = 5                   # declared by the base


@tack.kernel
def _tuned(m, out):
    for i in range(out.shape[0]):
        taps = tack.local_array(tack.f32, m.TAPS)
        taps[0] = 2**30 * m.SCALE
        taps[1] = m.gain * 2**30 * 4
        out[i] = taps[0] + taps[1]


@tack.device_class
@dataclasses.dataclass
class _Counted:
    n: int
    limit: typing.ClassVar[int] = 3


@tack.kernel
def _counted(m, out):
    for i in range(out.shape[0]):
        out[i] = m.n / 2 + m.limit


def test_a_fields_plain_hints_say_the_kind_and_leave_the_width(backend):
    """As a parameter's do. Held as an integer, each product here wraps to another value."""
    out = tack.zeros(1, tack.f32)
    for gain in (1, 1.0, True):
        _tuned(_Tuned(gain), out)
        assert out.numpy()[0] == 7 * 2.0**30
    _tuned(_Retuned(1), out)
    assert out.numpy()[0] == 9 * 2.0**30
    _counted(_Counted(5), out)
    assert out.numpy()[0] == 5.5
    _biased(_Model(16777217, 1), out)
    assert out.numpy()[0] == 2**24                  # an f32 sum: the integers' is 2**24 + 2
    if tack.f64 in get_backend().supported_dtypes:
        wide = tack.zeros(1, tack.f64)              # f64 as the call's floats are
        _biased(_Model(2**53 - 1, 1), wide)
        assert wide.numpy()[0] == 2.0**53


def test_a_field_of_another_kind_is_refused_every_call(backend):
    out = tack.zeros(1, tack.f32)
    assert "_Model.bias is declared float and holds a tuple" in \
        _refused(_biased, _Model(1.0, (1.0, 2.0)), out)
    assert "_Model.scale is declared float and holds a Array" in _refused(_biased, _Model(out), out)
    assert "not a Python number" in _refused(_biased, _Model(np.float32(1)), out)
    counted = _Counted(1)
    for _ in range(2):
        _counted(counted, out)
        counted.n = 2.5
        assert "_Counted.n is declared int and holds the float 2.5" in \
            _refused(_counted, counted, out)
        counted.n = 1
    tuned = _Tuned(1.0)
    tuned.TAPS = 2.0                                # an instance's constant
    assert "_Tuned.TAPS is declared int and holds the float 2.0" in _refused(_tuned, tuned, out)


def test_plain_hints_compile_one_variant_for_either_number():
    out = tack.zeros(1, tack.f32, device="cpu")

    @tack.kernel
    def biased(m, out):
        for i in range(out.shape[0]):
            out[i] = m.scale + m.bias

    for scale in (1, 1.5, True, 2**40):
        biased(_Model(scale), out)
        assert out.numpy()[0] == np.float32(scale)
    assert _variants(biased) == 1


@tack.device_class
class _Averager:
    def __init__(self, values, real):
        self.values = values
        self.real = real

    @tack.func
    def mean(self):
        total: self.real = 0
        for k in range(self.values.shape[0]):
            total += self.values[k]
        return total / self.real(self.values.shape[0])


@tack.kernel
def _averaged(a, out):
    for i in range(out.shape[0]):
        out[i] = a.mean()


def test_a_type_held_as_an_attribute(backend):
    """What `_to_f32`/`_to_f64` functions held as attributes were for."""
    _supported(tack.f64)
    values = np.array([1, 2, 2], np.int32)
    out = tack.empty((1,), tack.f64)
    for real in (tack.f32, tack.f64, tack.f32):              # it is part of the key
        _averaged(_Averager(tack.array(values), real), out)
        assert out.numpy()[0] == real.numpy_dtype.type(5) / real.numpy_dtype.type(3)


@tack.kernel
def _implicit_sum(a, out):
    for i in range(out.shape[0]):
        total: a.dtype = 0
        for k in range(len(a)):
            total += a[k]
        out[i] = total


def test_implicit_arrays_have_a_dtype_too(backend):
    out = tack.empty((1,), tack.i64)
    _implicit_sum(tack.arrays.CountingArray(5, 1, 2), out)
    assert out.numpy()[0] == 25
    points = tack.arrays.UniformCoordinates((2, 2, 2), dtype=tack.f32)
    out = tack.empty((1,), tack.vec3(tack.f32))
    _implicit_sum(points, out)                               # the element type: a vector
    assert np.array_equal(out.numpy()[0], [4, 4, 4])


# ── GPU code ────────────────────────────────────────────────────────

@tack.kernel
def _every_kind(frame, v, x, out, origin: tack.vec3, n: tack.i32, s: tack.f32):
    for i in range(n):
        lanes = tack.local_array_like(x, 2)
        lanes[0] = s.dtype(n)                       # a packed scalar's type
        total: v.dtype = 0
        part = lanes.dtype(1)
        for k in range(n):
            total += v[k] * part
        out[i] = total + origin * lanes[0] + frame.origin[i] + _halves(x.dtype(i))


def _gpu_ir():
    """The kernel as a GPU backend prepares it: scalars packed, then typed."""
    from tack.lang.inspect_kernel import _prepare_ir
    from tack.lang.ir_pack_scalars import pack_scalars
    from tack.lang.ir_type_annotate import annotate_types
    vectors = tack.zeros(2, tack.vec3(tack.f32), device="cpu")
    args = (_Offset((1.0, 2.0, 3.0)), vectors, tack.zeros(2, tack.i32, device="cpu"), vectors,
            (1.0, 2.0, 3.0), 2, 0.5)
    ir_func, effective = _prepare_ir(_every_kind, args)
    pack_scalars(ir_func, effective)
    annotate_types(ir_func)
    return ir_func


@tack.device_class
class _Offset:
    origin: tack.vec3

    def __init__(self, origin):
        self.origin = origin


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
