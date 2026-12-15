# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Statistics and analysis on tack arrays.

Each statistic forms its terms -- |x|, x², (x - mean)², a·b, x ≠ 0 -- in a
temporary array, in the precision of its inputs (f64 if any is f64,
otherwise f32), and reduces that array with ``Array.sum()`` or
``Array.max()``. They therefore follow the array-reduction contract: f64
inputs accumulate in f64, and the error budget and repeatability are those
of array reductions. ``count_nonzero`` scans its 0/1 flags into i64. (They used to combine into a
one-element f32 or i32 accumulator with atomics: f64 data was summed in
f32, counts wrapped past 2^31, and the order of the additions was
whatever order the launches arrived in.) ``histogram``'s counts are exact
integers whatever the order. A GPU bins with one atomic per element; the
CPU gives each block of elements its own row of counts and sums the rows,
since atomics on a few hundred bins put every worker on the same few cache
lines: about 6x slower than private rows on 8 cores of an M1 Max (256^3
f32 values, 256 bins), and 3x slower than VTK's vtkImageHistogram.
"""

import tack
from tack.runtime.dispatch import on_inputs_device

# ================================================================
# KERNELS
# ================================================================
# ``one`` is 1.0 in the accumulation precision: a float scalar takes f64
# when an array argument is f64, so ``x * one`` converts an f32 or integer
# input once, before any arithmetic, to the precision of ``out``.

@tack.kernel
def _converted(data, one, out, n):
    """x[i] in the accumulation precision."""
    for i in range(n):
        out[i] = data[i] * one


@tack.kernel
def _squared_diffs(data, mean_val, one, out, n):
    """(x[i] - mean)²."""
    for i in range(n):
        diff = data[i] * one - mean_val
        out[i] = diff * diff


@tack.kernel
def _abs_values(data, one, out, n):
    """|x[i]|."""
    for i in range(n):
        out[i] = abs(data[i] * one)


@tack.kernel
def _squares(data, one, out, n):
    """x[i]²."""
    for i in range(n):
        x = data[i] * one
        out[i] = x * x


@tack.kernel
def _nonzero(data, out, n):
    """1 where x[i] != 0 (a NaN is nonzero; -0.0 is zero), else 0."""
    for i in range(n):
        out[i] = 1 if data[i] != 0.0 else 0


@tack.kernel
def _products(a, b, one, out, n):
    """a[i]·b[i]."""
    for i in range(n):
        out[i] = (a[i] * one) * (b[i] * one)


@tack.func
def _bin_of(val, lo, inv_bin_width, n_bins):
    """The bin of ``val``: below the range the first, above it the last."""
    b = int((val - lo) * inv_bin_width)
    if b < 0:
        b = 0
    if b >= n_bins:
        b = n_bins - 1
    return b


@tack.kernel
def _histogram_kernel(data, counts, lo, inv_bin_width, n_bins, n):
    """Bin data into histogram using atomics."""
    for i in range(n):
        tack.atomic_add(counts, _bin_of(data[i], lo, inv_bin_width, n_bins), 1)


# On the CPU, a block of at least _BLOCK elements, and of 16 per bin, counts
# into a row of its own: zeroing and summing the rows then costs at most a
# sixteenth of the binning. Fewer than _MIN_BLOCKS blocks would leave
# workers idle, and there the atomics are used: few elements, or many bins
# to spread them.
_BLOCK = 4096
_MIN_BLOCKS = 64


@tack.kernel
def _histogram_rows(data, rows, lo, inv_bin_width, n_bins, block, n_blocks, n):
    """Bin block ``b`` of the elements into row ``b`` of ``rows``, in order."""
    for b in range(n_blocks):
        row = b * n_bins
        for t in range(n_bins):
            rows[row + t] = 0
        for i in range(b * block, min(b * block + block, n)):
            k = row + _bin_of(data[i], lo, inv_bin_width, n_bins)
            rows[k] += 1


# A weighted histogram sums each block's weights into a row of its own, in element
# order, then the rows pairwise in a fixed tree, on every backend: float atomics
# would add a bin's weights in whatever order threads arrive, so its sum would
# differ between runs and backends. The block and the tree are the same everywhere,
# so the sums are the same bits. They are made in f64 wherever the device has it:
# f32 sums of AMR-Wind's temperature (183M cells, about 300 each) moved a weighted
# entropy by 7e-4 of itself, and a tree in place of a running sum over the blocks
# keeps the error to the log of their number on a device that has only f32.
_WEIGHTED_BLOCK = 1024


@tack.kernel
def _weighted_rows(data, weights, rows, lo, inv_bin_width, n_bins, block, n_blocks, n):
    """Sum block ``b``'s weights by bin into row ``b`` of ``rows``, in element order."""
    for b in range(n_blocks):
        row = b * n_bins
        for t in range(n_bins):
            rows[row + t] = 0
        for i in range(b * block, min(b * block + block, n)):
            k = row + _bin_of(data[i], lo, inv_bin_width, n_bins)
            rows[k] += weights[i]


@tack.kernel
def _first_row(rows, sums):
    for t in range(sums.shape[0]):
        sums[t] = rows[t]


@tack.kernel
def _pair_weighted_rows(rows, n_bins, n_blocks, stride):
    """One level of the tree: row ``2 p stride`` takes row ``(2 p + 1) stride``, where
    there is one, bin by bin."""
    for p, t in tack.ndindex((n_blocks + 2 * stride - 1) // (2 * stride), n_bins):
        a = 2 * p * stride
        b = a + stride
        if b < n_blocks:
            rows[a * n_bins + t] += rows[b * n_bins + t]


@tack.kernel
def _sum_rows(rows, counts, n_bins, n_blocks):
    """Each bin's count: its entries in every row, summed."""
    for t in range(n_bins):
        s = 0
        for b in range(n_blocks):
            s += rows[b * n_bins + t]
        counts[t] = s


# ================================================================
# PUBLIC API
# ================================================================

def _storage_view(a):
    if a.layout == "soa":
        from tack.lang.array import array
        a = array(a, layout="aos")
    return a._scalar_view()


def _count(n, *arrays):
    """Resolve and check the element count, and flatten vector arrays.

    Every kernel reads [0, n) scalar elements. A vector array is reduced
    over all its scalar components in storage order through a storage view, since the kernels index scalars and a
    vector element in `a[i] * b[i]` has no scalar meaning.
    An SOA array is first copied to one interleaved buffer, so its
    components pair with another array's as an interleaved array's do,
    and a vector implicit array is computed into one first. A given ``n``
    counts elements, vectors for a vector array, so it is scaled by the
    vectors' width. Returns ``(n, *arrays)`` with the views substituted.
    """
    from tack.arrays import materialize, width_of

    widths = {width_of(f) for f in arrays} - {None}
    if len(widths) > 1:
        raise ValueError(f"vector arrays of different widths: {sorted(widths)}")
    flat = tuple(_storage_view(f) if hasattr(f, '_vector_n') else f
                 for f in (materialize(f) if width_of(f) else f for f in arrays))
    n = flat[0].size if n is None else int(n) * (widths.pop() if widths else 1)
    for f in flat:
        if not 0 <= n <= f.size:
            raise ValueError(
                f"n={n} is outside [0, {f.size}] for an array of {f.size} elements")
    return (n, *flat)


@on_inputs_device
def _prefix(data, n):
    """The first n elements of data, as an array the host reductions accept."""
    if n == data.size:
        return data
    from tack.algorithms.copy import copy
    head = tack.empty((n,), data.dtype)
    copy(data, head, n)
    return head


def _precision(*arrays):
    """The accumulation precision of a statistic of ``arrays``: f64 if any is f64."""
    return tack.f64 if any(f.dtype is tack.f64 for f in arrays) else tack.f32


@on_inputs_device
def var(data, n=None):
    """Computes the population variance of an array, ``sum((x - mean)**2) / n``.

    Parameters
    ----------
    data : tack.Array or tack.arrays implicit array
        Values to read.
    n : int, optional
        Number of elements to read; by default the whole array.

    Returns
    -------
    float
        The variance, formed in the data's precision (f64 for f64 data,
        otherwise f32).

    Raises
    ------
    ValueError
        If ``n`` is outside ``[0, size]``.

    Notes
    -----
    Two passes over the elements: the mean by ``Array.sum()``, then the
    squared differences, summed by ``Array.sum()``. An empty range gives NaN,
    as ``Array.mean()`` does.
    """
    n, data = _count(n, data)
    if n == 0:
        return float('nan')
    if data.dtype in (tack.f32, tack.f64):
        mean_val = _prefix(data, n).sum() / n
    else:
        # An integer sum wraps (2^62 four times is 0): the values convert
        # first, as every other term does.
        mean_val = _terms(_converted, n, data).sum() / n
    terms = tack.empty((n,), _precision(data))
    _squared_diffs(data, mean_val, 1.0, terms, n)
    return terms.sum() / n


@on_inputs_device
def std(data, n=None):
    """Computes the population standard deviation of an array.

    Parameters
    ----------
    data : tack.Array or tack.arrays implicit array
        Values to read.
    n : int, optional
        Number of elements to read; by default the whole array.

    Returns
    -------
    float
        The square root of ``var(data, n)``.

    Raises
    ------
    ValueError
        If ``n`` is outside ``[0, size]``.
    """
    from math import sqrt
    return sqrt(var(data, n))


def _terms(kernel, n, *arrays):
    """``kernel``'s terms over the first n elements, in the arrays' precision."""
    terms = tack.empty((n,), _precision(*arrays))
    kernel(*arrays, 1.0, terms, n)
    return terms


@on_inputs_device
def norm(data, ord=2, n=None):
    """Computes a vector norm of an array.

    Parameters
    ----------
    data : tack.Array or tack.arrays implicit array
        Values to read.
    ord : int or float, optional
        1 for the sum of absolute values, 2 (default) for the Euclidean norm,
        ``inf`` for the greatest absolute value.
    n : int, optional
        Number of elements to read; by default the whole array.

    Returns
    -------
    float
        The norm, in the data's precision (f64 for f64 data, otherwise f32).

    Raises
    ------
    ValueError
        If ``ord`` is not 1, 2 or ``inf``, or ``n`` is outside ``[0, size]``.

    Notes
    -----
    An empty range gives 0.0.
    """
    if ord not in (1, 2, float('inf')):
        raise ValueError(f"Unsupported norm order: {ord}")
    n, data = _count(n, data)
    if n == 0:
        return 0.0
    if ord == 1:
        return _terms(_abs_values, n, data).sum()
    if ord == 2:
        from math import sqrt
        return sqrt(_terms(_squares, n, data).sum())
    return _terms(_abs_values, n, data).max()


@on_inputs_device
def absmax(data, n=None):
    """Finds the greatest absolute value of an array.

    Parameters
    ----------
    data : tack.Array or tack.arrays implicit array
        Values to read.
    n : int, optional
        Number of elements to read; by default the whole array.

    Returns
    -------
    float
        The greatest absolute value.

    Raises
    ------
    ValueError
        If ``n`` is outside ``[0, size]``.

    Notes
    -----
    An empty range gives 0.0.
    """
    return norm(data, float('inf'), n)


@on_inputs_device
def count_nonzero(data, n=None):
    """Counts the nonzero elements of an array.

    Parameters
    ----------
    data : tack.Array or tack.arrays implicit array
        Values to read.
    n : int, optional
        Number of elements to read; by default the whole array.

    Returns
    -------
    int
        The number of nonzero elements.

    Raises
    ------
    ValueError
        If ``n`` is outside ``[0, size]``.

    Notes
    -----
    The 0/1 flags are scanned into i64 on the device, so the count is exact
    past 2**31 and only the total comes back to the host.
    """
    from tack.algorithms.scan import exclusive_scan

    n, data = _count(n, data)
    if n == 0:
        return 0
    flags = tack.empty((n,), tack.i32)
    _nonzero(data, flags, n)
    return int(exclusive_scan(flags, tack.empty((n,), tack.i64), n))


@on_inputs_device
def dot(a, b, n=None):
    """Computes the dot product of two arrays, ``sum(a[i] * b[i])``.

    Parameters
    ----------
    a : tack.Array or tack.arrays implicit array
        First operand.
    b : tack.Array or tack.arrays implicit array
        Second operand.
    n : int, optional
        Number of elements to read; by default the whole arrays.

    Returns
    -------
    float
        The dot product, in f64 if either array is f64, otherwise f32.

    Raises
    ------
    ValueError
        If ``n`` is outside ``[0, size]`` for either array, or the arrays are
        vectors of different widths.

    Notes
    -----
    An empty range gives 0.0.
    """
    n, a, b = _count(n, a, b)
    if n == 0:
        return 0.0
    return _terms(_products, n, a, b).sum()


@on_inputs_device
def histogram(data, bins=10, range=None, n=None, weights=None):
    """Computes a histogram of an array's values.

    Parameters
    ----------
    data : tack.Array or tack.arrays implicit array
        Values to count, of any element type.
    bins : int, optional
        Number of bins, at least 1 (default 10).
    range : tuple of (float, float), optional
        The ``(min, max)`` the bins divide; by default the least and greatest
        of the elements read.
    n : int, optional
        Number of elements to read; by default the whole array.
    weights : tack.Array or tack.arrays implicit array, optional
        A floating-point weight per element, on ``data``'s device: each bin is
        then the sum of its elements' weights rather than their count, made in
        f64 wherever the device has it (f32 otherwise), whatever the weights'
        type.

    Returns
    -------
    counts : tack.Array
        An i32 array of ``bins`` counts, or with ``weights`` an array of
        ``bins`` sums, f64 where the device has it, else f32.
    bin_edges : numpy.ndarray
        The ``bins + 1`` f64 bin edges.

    Raises
    ------
    ValueError
        If ``bins`` is below 1, the range is not finite or its minimum is
        above its maximum, no elements are read without a ``range``, or
        ``weights`` has fewer elements than are read.
    TypeError
        If ``weights`` is not of a floating-point type.

    Notes
    -----
    Values below the range are counted in the first bin and values above it
    in the last, unlike ``numpy.histogram``, which drops them. Weighted sums
    are the same bits on every backend with f64 (and on every one without):
    each block of 1024 elements (or 16 a bin) sums its weights in element
    order, then the blocks are summed pairwise in a fixed tree, without
    atomics.
    """
    import numpy as np
    if weights is not None:
        n, data, weights = _count(n, data, weights)
        if getattr(weights, "dtype", None) not in (tack.f32, tack.f64):
            raise TypeError(f"histogram's weights are f32 or f64, not "
                            f"{getattr(weights, 'dtype', type(weights).__name__)}: "
                            "convert them with astype")
    else:
        n, data = _count(n, data)
    if int(bins) < 1:
        raise ValueError(f"histogram needs at least 1 bin, not {bins}")
    if range is None:
        if n == 0:
            raise ValueError("histogram of no elements needs an explicit range")
        head = _prefix(data, n)
        lo = float(head.min())
        hi = float(head.max())
        if not (np.isfinite(lo) and np.isfinite(hi)):
            # As numpy.histogram: bins cannot divide a range that is not finite.
            raise ValueError(f"autodetected range of [{lo}, {hi}] is not finite; "
                             "pass a finite range")
    else:
        lo, hi = float(range[0]), float(range[1])
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(f"histogram range [{lo}, {hi}] is not finite")
        if lo > hi:
            raise ValueError(f"histogram range [{lo}, {hi}] has its minimum above its maximum")

    # Avoid division by zero for constant arrays
    if hi == lo:
        hi = lo + 1.0

    bin_width = (hi - lo) / bins
    inv_bw = 1.0 / bin_width

    from tack.runtime.dispatch import get_backend

    bins = int(bins)
    edges = np.linspace(lo, hi, bins + 1)
    if weights is not None:
        wide = tack.f64 if get_backend().supports_f64 else tack.f32
        block = max(_WEIGHTED_BLOCK, 16 * bins)
        n_blocks = -(-n // block)
        if n_blocks == 0:
            sums = tack.empty((bins,), wide)
            sums.fill(0)
            return sums, edges
        rows = tack.empty((n_blocks * bins,), wide)
        _weighted_rows(data, weights, rows, lo, inv_bw, bins, block, n_blocks, n)
        stride = 1
        while stride < n_blocks:
            _pair_weighted_rows(rows, bins, n_blocks, stride)
            stride *= 2
        sums = tack.empty((bins,), wide)
        _first_row(rows, sums)
        return sums, edges
    counts = tack.empty((bins,), tack.i32)
    block = max(_BLOCK, 16 * bins)
    n_blocks = -(-n // block)
    if not get_backend().supports_workgroups and n_blocks >= _MIN_BLOCKS:
        rows = tack.empty((n_blocks * bins,), tack.i32)
        _histogram_rows(data, rows, lo, inv_bw, bins, block, n_blocks, n)
        _sum_rows(rows, counts, bins, n_blocks)
    else:
        counts.fill(0)
        _histogram_kernel(data, counts, lo, inv_bw, bins, n)
    return counts, edges
