# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for GPU statistics and analysis (tack.algorithms.stats)."""

import numpy as np
import pytest

import tack
from tack.algorithms import absmax, count_nonzero, dot, histogram, norm, std, var

pytestmark = pytest.mark.quick      # the inner-loop set; see CLAUDE.md, Tests

# --- array.mean() ---

def test_mean(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, 2, 3, 4], dtype=np.float32))
    assert f.mean() == pytest.approx(2.5)


def test_mean_large(backend):
    n = 10000
    f = tack.empty((n,))
    tack.copyto(f, np.ones(n, dtype=np.float32) * 7.0)
    assert f.mean() == pytest.approx(7.0, rel=1e-5)


# --- var / std ---

def test_var(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, 2, 3, 4], dtype=np.float32))
    expected = np.var([1, 2, 3, 4])
    assert var(f) == pytest.approx(expected, rel=1e-4)


def test_std(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, 2, 3, 4], dtype=np.float32))
    expected = np.std([1, 2, 3, 4])
    assert std(f) == pytest.approx(expected, rel=1e-4)


def test_var_constant(backend):
    """Variance of constant array is 0."""
    f = tack.empty((100,))
    f.fill(5.0)
    assert var(f) == pytest.approx(0.0, abs=1e-4)


# --- norm ---

def test_norm_l2(backend):
    f = tack.empty((3,))
    tack.copyto(f, np.array([3, 4, 0], dtype=np.float32))
    assert norm(f, ord=2) == pytest.approx(5.0, rel=1e-5)


def test_norm_l1(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, -2, 3, -4], dtype=np.float32))
    assert norm(f, ord=1) == pytest.approx(10.0, rel=1e-4)


def test_norm_linf(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, -5, 3, 2], dtype=np.float32))
    assert norm(f, ord=float('inf')) == pytest.approx(5.0, rel=1e-5)


# --- absmax ---

def test_absmax(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, -7, 3, 2], dtype=np.float32))
    assert absmax(f) == pytest.approx(7.0, rel=1e-5)


def test_absmax_positive(backend):
    f = tack.empty((3,))
    tack.copyto(f, np.array([1, 2, 3], dtype=np.float32))
    assert absmax(f) == pytest.approx(3.0, rel=1e-5)


# --- count_nonzero ---

def test_count_nonzero(backend):
    f = tack.empty((6,))
    tack.copyto(f, np.array([0, 1, 0, 0, 5, 3], dtype=np.float32))
    assert count_nonzero(f) == 3


def test_count_nonzero_all(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, 2, 3, 4], dtype=np.float32))
    assert count_nonzero(f) == 4


def test_count_nonzero_none(backend):
    f = tack.empty((4,))
    f.fill(0.0)
    assert count_nonzero(f) == 0


# --- dot ---

def test_dot_basic(backend):
    a = tack.empty((3,))
    b = tack.empty((3,))
    tack.copyto(a, np.array([1, 2, 3], dtype=np.float32))
    tack.copyto(b, np.array([4, 5, 6], dtype=np.float32))
    # 1*4 + 2*5 + 3*6 = 32
    assert dot(a, b) == pytest.approx(32.0, rel=1e-4)


def test_dot_orthogonal(backend):
    """Dot product of orthogonal vectors is 0."""
    a = tack.empty((3,))
    b = tack.empty((3,))
    tack.copyto(a, np.array([1, 0, 0], dtype=np.float32))
    tack.copyto(b, np.array([0, 1, 0], dtype=np.float32))
    assert dot(a, b) == pytest.approx(0.0, abs=1e-6)


# --- histogram ---

def test_histogram_uniform(backend):
    """Uniform distribution should have roughly equal bin counts."""
    n = 10000
    f = tack.empty((n,))
    tack.copyto(f, np.linspace(0, 1, n, dtype=np.float32))
    counts, edges = histogram(f, bins=10, range=(0, 1))

    counts_np = counts.numpy()
    assert counts_np.shape == (10,)
    assert edges.shape == (11,)
    assert int(counts_np.sum()) == n
    # Each bin should have ~1000
    for c in counts_np:
        assert 900 < c < 1100


def test_histogram_single_value(backend):
    """All values in one bin."""
    f = tack.empty((100,))
    f.fill(0.5)
    counts, edges = histogram(f, bins=10, range=(0, 1))
    counts_np = counts.numpy()
    assert int(counts_np.sum()) == 100
    # All in the middle bin
    assert counts_np[5] == 100


def test_histogram_auto_range(backend):
    """Range is auto-detected from data."""
    f = tack.empty((4,))
    tack.copyto(f, np.array([10, 20, 30, 40], dtype=np.float32))
    counts, edges = histogram(f, bins=3)
    counts_np = counts.numpy()
    assert int(counts_np.sum()) == 4
    assert edges[0] == pytest.approx(10.0)
    assert edges[-1] == pytest.approx(40.0)


# --- End-to-end workflow ---

def test_analysis_workflow(backend):
    """Full analysis pipeline: create data, compute stats, histogram."""
    n = 1000
    np.random.seed(42)
    data_np = np.random.randn(n).astype(np.float32)
    f = tack.empty((n,))
    tack.copyto(f, data_np)

    # Stats
    assert f.mean() == pytest.approx(np.mean(data_np), rel=1e-3)
    assert var(f) == pytest.approx(np.var(data_np), rel=1e-2)
    assert norm(f, ord=2) == pytest.approx(np.linalg.norm(data_np), rel=1e-3)

    # Histogram
    counts, edges = histogram(f, bins=20, range=(-3, 3))
    assert int(counts.numpy().sum()) <= n  # some may be outside range
    assert edges[0] == pytest.approx(-3.0)
    assert edges[-1] == pytest.approx(3.0)


# --- an explicit n covers only the first n elements ---

def test_var_and_std_of_a_prefix_use_the_prefix_mean(backend):
    """The mean came from the whole array, so var([1,-2,3,-4], n=2) was 2.5."""
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, -2, 3, -4], dtype=np.float32))
    assert var(f, n=2) == pytest.approx(np.var([1, -2]), rel=1e-6)
    assert std(f, n=3) == pytest.approx(np.std([1, -2, 3]), rel=1e-6)


def test_var_of_no_elements_is_nan(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.arange(4, dtype=np.float32))
    assert np.isnan(var(f, n=0))
    assert np.isnan(std(f, n=0))


def test_histogram_of_a_prefix_takes_its_range_from_the_prefix(backend):
    f = tack.empty((6,))
    tack.copyto(f, np.array([0, 1, 2, 3, 100, -100], dtype=np.float32))
    counts, edges = histogram(f, bins=4, n=4)
    assert edges[0] == 0.0 and edges[-1] == 3.0
    np.testing.assert_array_equal(counts.numpy(), [1, 1, 1, 1])


def test_histogram_of_no_elements_needs_a_range(backend):
    f = tack.empty((4,))
    with pytest.raises(ValueError, match="explicit range"):
        histogram(f, n=0)
    counts, _ = histogram(f, bins=3, range=(0.0, 1.0), n=0)
    np.testing.assert_array_equal(counts.numpy(), [0, 0, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_histogram_on_the_cpu_counts_what_the_atomics_counted(dtype, monkeypatch):
    """The CPU bins block by block into rows of its own, summed per bin: the
    counts are the atomics' exactly, out-of-range values in the end bins, for
    a prefix that ends inside a block."""
    from tack.algorithms import stats
    rng = np.random.default_rng(7)
    size = stats._BLOCK * stats._MIN_BLOCKS * 2
    values = rng.normal(0.0, 40.0, size).astype(dtype)
    with tack.device("cpu"):
        data = tack.array(values)
        n = size - 123
        rows, edges = histogram(data, bins=100, range=(-50.0, 50.0), n=n)
        monkeypatch.setattr(stats, "_MIN_BLOCKS", 1 << 62)
        atomics, _ = histogram(data, bins=100, range=(-50.0, 50.0), n=n)
    np.testing.assert_array_equal(rows.numpy(), atomics.numpy())
    assert int(rows.numpy().sum()) == n
    assert rows.numpy()[0] > 0 and rows.numpy()[-1] > 0


def test_histogram_on_the_cpu_bins_without_atomics(monkeypatch):
    """Atomics on a few hundred bins put every CPU worker on the same cache
    lines: 3x slower than VTK's vtkImageHistogram on an M1 Max's 8 cores.
    With enough elements the CPU never calls them."""
    from tack.algorithms import stats

    def refuse(*args):
        raise AssertionError("the CPU binned with atomics")

    monkeypatch.setattr(stats, "_histogram_kernel", refuse)
    values = np.random.default_rng(3).random(stats._BLOCK * stats._MIN_BLOCKS, dtype=np.float32)
    with tack.device("cpu"):
        counts, _ = histogram(tack.array(values), bins=256, range=(0.0, 1.0))
    expected = np.clip(((values - np.float32(0.0)) * np.float32(256.0)).astype(np.int32), 0, 255)
    np.testing.assert_array_equal(counts.numpy(), np.bincount(expected, minlength=256))


@pytest.mark.parametrize("call", [
    lambda a, b, n: var(a, n=n),
    lambda a, b, n: std(a, n=n),
    lambda a, b, n: norm(a, ord=1, n=n),
    lambda a, b, n: norm(a, ord=2, n=n),
    lambda a, b, n: absmax(a, n=n),
    lambda a, b, n: count_nonzero(a, n=n),
    lambda a, b, n: histogram(a, range=(0.0, 1.0), n=n),
    lambda a, b, n: dot(a, b, n=n),
], ids=["var", "std", "norm1", "norm2", "absmax", "count_nonzero", "histogram", "dot"])
def test_a_count_past_any_array_is_refused(backend, call):
    """Every kernel reads [0, n); a count past an array used to read beyond it."""
    a = tack.empty((8,))
    b = tack.empty((4,))
    a.fill(1.0)
    b.fill(1.0)
    with pytest.raises(ValueError, match="outside"):
        call(a, b, 9)
    with pytest.raises(ValueError, match="outside"):
        call(a, b, -1)


def test_dot_refuses_a_shorter_second_array(backend):
    a = tack.empty((8,))
    b = tack.empty((4,))
    a.fill(1.0)
    b.fill(1.0)
    with pytest.raises(ValueError, match="outside"):
        dot(a, b)
    assert dot(a, b, n=4) == pytest.approx(4.0)


def test_statistics_reduce_vector_arrays_over_all_components(backend):
    """A vector array is reduced over its components in storage order; the
    kernels used to receive vector elements and fail IR verification."""
    v = tack.empty((4,), tack.vec(2, tack.f32))
    tack.copyto(v, np.arange(8, dtype=np.float32).reshape(4, 2))
    assert dot(v, v) == 140.0
    assert norm(v, ord=2) == pytest.approx(np.sqrt(140.0))
    assert var(v) == pytest.approx(5.25)
    assert absmax(v) == 7.0
    assert count_nonzero(v) == 7
    counts, _ = histogram(v, bins=2, range=(0.0, 8.0))
    np.testing.assert_array_equal(counts.numpy(), [4, 4])


# --- precision, exceptional values and empty ranges ---

def _f64(values):
    f = tack.empty((len(values),), tack.f64)
    tack.copyto(f, np.asarray(values, np.float64))
    return f


def test_f64_statistics_accumulate_in_f64(f64_backend):
    """An f64 input is summed in f64: f32 accumulation lost these outright."""
    big = 1e8 + np.arange(1000.0)
    assert var(_f64(big)) == pytest.approx((1000 ** 2 - 1) / 12, rel=1e-12)
    tiny = np.r_[1.0, np.full(4000, 1e-9)]
    assert norm(_f64(tiny), ord=1) == pytest.approx(1.0 + 4e-6, rel=1e-13)
    assert dot(_f64(big), _f64(np.ones(1000))) == pytest.approx(big.sum(), rel=1e-15)
    assert norm(_f64(big)) == pytest.approx(np.linalg.norm(big), rel=1e-14)


def test_integer_inputs_convert_before_multiplying(backend):
    """i32 products past 2^31 do not wrap: each value converts to the
    floating precision first."""
    a = tack.empty((3,), tack.i32)
    tack.copyto(a, np.full(3, 100_000, np.int32))
    assert dot(a, a) == pytest.approx(3e10, rel=1e-6)
    assert norm(a) == pytest.approx(np.sqrt(3e10), rel=1e-6)


def test_count_nonzero_counts_nan_and_not_negative_zero(backend):
    f = tack.empty((5,))
    tack.copyto(f, np.array([0.0, -0.0, np.nan, 1.0, -2.0], np.float32))
    assert count_nonzero(f) == 3


def test_count_nonzero_counts_in_i64(backend, monkeypatch):
    """The count is a scan of the 0/1 flags into i64, not an i32 atomic: the
    scan's own tests carry i32 counts past 2^31."""
    from tack.algorithms import scan

    seen = []
    real = scan.exclusive_scan
    monkeypatch.setattr(scan, "exclusive_scan",
                        lambda a, out, n, **k: seen.append(out.dtype) or real(a, out, n, **k))
    f = tack.empty((4,))
    tack.copyto(f, np.array([1, 0, 2, 3], np.float32))
    assert count_nonzero(f) == 3 and seen == [tack.i64]


def test_statistics_of_no_elements(backend):
    f = tack.empty((4,))
    tack.copyto(f, np.ones(4, np.float32))
    assert norm(f, n=0) == 0.0 and norm(f, ord=1, n=0) == 0.0
    assert absmax(f, n=0) == 0.0 and dot(f, f, n=0) == 0.0 and count_nonzero(f, n=0) == 0
    with pytest.raises(ValueError, match="Unsupported norm order"):
        norm(f, ord=3, n=0)


@pytest.mark.parametrize("dtype, value", [(tack.i64, 2**62), (tack.u64, 2**63),
                                          (tack.i32, 2**30)], ids=["i64", "u64", "i32"])
def test_var_of_integers_does_not_wrap_the_mean(backend, dtype, value):
    """The mean of integers summed in their own width wrapped to 0 (the outside
    review's 1-e): var of four equal 2^62 gave 2e37, of 2^63 infinity."""
    f = tack.empty((4,), dtype)
    tack.copyto(f, np.full(4, value, dtype.numpy_dtype))
    assert var(f) == 0.0


def test_n_counts_vectors_of_a_vector_array(backend):
    """``n`` is the first n elements, vectors for a vector array: it was read
    as scalar components after flattening, so ``norm(v, n=2)`` took 2/3 of
    the first vector (1.0 here, not 7.42)."""
    values = np.arange(12, dtype=np.float32).reshape(4, 3)
    v = tack.array(values, dtype=tack.vec3())
    assert norm(v, n=2) == pytest.approx(np.linalg.norm(values[:2]))
    assert var(v, n=3) == pytest.approx(np.var(values[:3]))
    assert absmax(v, n=1) == 2
    assert dot(v, v, n=2) == pytest.approx(float((values[:2] ** 2).sum()))
    with pytest.raises(ValueError, match="outside"):
        norm(v, n=5)



# --- weighted histogram ---

def _weighted_inputs(n=50_003, seed=4):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=n).astype(np.float32), rng.random(n).astype(np.float32))


def test_weighted_histogram_sums_each_bins_weights(backend):
    """Each bin is its elements' weights summed, in f64 where the device has it,
    with values outside the range in the end bins, as the counts have them (#582)."""
    from tack.runtime.dispatch import get_backend

    x, w = _weighted_inputs()
    sums, edges = histogram(tack.array(x), bins=24, range=(-2.5, 2.5), weights=tack.array(w))
    wide = get_backend().supports_f64
    assert sums.dtype == (tack.f64 if wide else tack.f32)
    assert sums.shape == (24,) and edges.shape == (25,)
    index = np.clip(((x.astype(np.float64) + 2.5) * (24 / 5.0)).astype(int), 0, 23)
    want = np.bincount(index, weights=w.astype(np.float64), minlength=24)
    np.testing.assert_allclose(sums.numpy(), want, rtol=1e-12 if wide else 2e-6)
    counts, _ = histogram(tack.array(x), bins=24, range=(-2.5, 2.5))
    ones, _ = histogram(tack.array(x), bins=24, range=(-2.5, 2.5),
                        weights=tack.full((len(x),), 1.0, tack.f32))
    np.testing.assert_array_equal(ones.numpy(), counts.numpy())


def test_weighted_histogram_is_the_same_bits_everywhere(backend):
    """Blocks of a fixed size sum their weights in element order, then the blocks
    in order, without atomics: the same bits on every backend and thread count."""
    from tack.runtime.cpu import CPUBackend
    from tack.runtime.dispatch import as_device, get_backend

    x, w = _weighted_inputs(200_017)
    args = {"bins": 40, "range": (-3.0, 3.0)}
    here, _ = histogram(tack.array(x), weights=tack.array(w), **args)
    if get_backend().supports_f64:
        serial = tack.device("cpu", num_threads=1)
    else:
        # A device without f64 sums in f32: held to a CPU without it.
        class _NoF64(CPUBackend):
            def __init__(self):
                super().__init__(num_threads=1)
                self.supported_dtypes = frozenset(d for d in self.supported_dtypes
                                                  if d is not tack.f64)

            @property
            def memory_domain(self):
                return ("cpu", 4)

        serial = as_device(_NoF64())
    there, _ = histogram(tack.array(x, device=serial), weights=tack.array(w, device=serial),
                         **args)
    np.testing.assert_array_equal(here.numpy(), there.numpy())


def test_weighted_histogram_of_large_weights_keeps_its_precision(backend):
    """Large weights over millions of elements, nearly all in one bin: the sums are
    f64 wherever the device has it, and the blocks are summed in a tree, so the bin
    is NumPy's f64 sum to rounding. Summed in f32 block after block, AMR-Wind's
    temperature (about 300 over 183M cells) moved a weighted entropy by 7e-4."""
    from tack.runtime.dispatch import get_backend

    rng = np.random.default_rng(7)
    n = 3_000_017
    x = np.where(rng.random(n) < 0.999, 0.05, rng.random(n)).astype(np.float32)
    w = (295.0 + 10.0 * rng.random(n)).astype(np.float32)
    sums, _ = histogram(tack.array(x), bins=16, range=(0.0, 1.0), weights=tack.array(w))
    index = np.clip((x.astype(np.float64) * 16).astype(int), 0, 15)
    want = np.bincount(index, weights=w.astype(np.float64), minlength=16)
    rtol = 1e-12 if get_backend().supports_f64 else 1e-6
    np.testing.assert_allclose(sums.numpy(), want, rtol=rtol)


def test_weighted_histogram_in_f64(f64_backend):
    x, w = _weighted_inputs()
    sums, _ = histogram(tack.array(x), bins=8, range=(-2.0, 2.0),
                        weights=tack.array(w.astype(np.float64)))
    index = np.clip(((x.astype(np.float64) + 2.0) * 2.0).astype(int), 0, 7)
    assert sums.dtype == tack.f64
    np.testing.assert_allclose(sums.numpy(), np.bincount(index, weights=w, minlength=8),
                               rtol=1e-12)


def test_weighted_histogram_refuses_integer_weights_and_takes_no_elements(backend):
    x = tack.array(np.zeros(3, np.float32))
    with pytest.raises(TypeError, match="f32 or f64"):
        histogram(x, bins=2, range=(0, 1), weights=tack.array(np.ones(3, np.int32)))
    with pytest.raises(ValueError, match="outside"):
        histogram(x, bins=2, range=(0, 1), weights=tack.array(np.ones(2, np.float32)))
    sums, _ = histogram(tack.empty((0,), tack.f32), bins=3, range=(0, 1),
                        weights=tack.empty((0,), tack.f32))
    np.testing.assert_array_equal(sums.numpy(), np.zeros(3))
