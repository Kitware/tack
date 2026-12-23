# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Filters whose output is the size of their input need little beside it.
``tetrahedralize`` counts pieces that repeat a point by batches and checks none on a
structured grid; ``statistics`` adds each power of the values without an array of
each (one, reused, where its sums are NumPy's)."""

import gc
import importlib

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import shapes
from tack.dataset.algorithms import _refine
from tack.dataset.topology import uniform_cells

pytestmark = pytest.mark.quick


def _peak(run):
    """``(peak, held)``: what ``run()`` allocates at most, and what its result holds."""
    run()
    gc.collect()
    tack.sync()
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = run()
    tack.sync()
    peak = tack.memory_info().peak - live
    held = tack.memory_info().live - live
    del out
    gc.collect()
    return peak, held


def _collapsed():
    """Hexahedra of a grid, every third with its top face pinched to a point: some
    of their tetrahedra repeat a point."""
    grid = td.uniform_grid((6, 5, 4), dtype=tack.f64)
    conn = td.extract_cells(grid, np.arange(grid.num_cells)).topology.connectivity.numpy()
    conn = conn.reshape(-1, 8).copy()
    conn[::3, 4:] = conn[::3, 4:5]
    types, offsets = uniform_cells(int(shapes.HEXAHEDRON), len(conn), tack.i32)
    data = td.DataSet(td.UnstructuredTopology(types, offsets,
                                              tack.array(conn.reshape(-1).astype(np.int32)),
                                              num_points=grid.num_points),
                      grid.geometry.values)
    data.fields["c"] = td.Field(td.Constant(data),
                                tack.array(np.arange(data.num_cells, dtype=np.float64)))
    return data


@pytest.mark.parametrize("batch", [1, 3, 256])
def test_pieces_repeating_a_point_are_left_out_in_order(batch, monkeypatch):
    """The tetrahedra of distinct points, in their order, whatever the batches: the
    ones a flag a piece and its compaction kept."""
    data = _collapsed()
    monkeypatch.setattr(_refine, "_BATCH", batch)
    out = td.tetrahedralize(data)
    monkeypatch.setattr(_refine, "_BATCH", 1 << 30)
    one = td.tetrahedralize(data)
    rows = out.topology.connectivity.numpy().reshape(-1, 4)
    assert all(len(set(r)) == 4 for r in rows)
    assert 0 < out.num_cells < 6 * data.num_cells
    np.testing.assert_array_equal(rows, one.topology.connectivity.numpy().reshape(-1, 4))
    np.testing.assert_array_equal(out.fields["c"].values.numpy(),
                                  one.fields["c"].values.numpy())


def test_a_structured_grid_is_split_beside_its_tetrahedra():
    """A structured grid's corners are distinct points, so its tetrahedra are not
    checked: the peak is the tetrahedra, each one's cell (``Pieces``) and each cell's
    start."""
    data = td.uniform_grid((30, 30, 30), dtype=tack.f32)
    n = data.num_cells
    size = data.id_dtype.bits // 8                   # i64 under --ids=i64
    peak, held = _peak(lambda: td.tetrahedralize(data))
    assert 0 <= held - 5 * n * 4 * size < 4096        # the tetrahedra's ids
    assert peak <= held + (5 * n + n) * size + (1 << 16), (peak, held)


def _field(n=200_000, seed=0):
    data = td.uniform_grid((n, 1, 1), dtype=tack.f32)
    rng = np.random.default_rng(seed)
    data.fields["u"] = td.Field(td.H1(data), tack.array(rng.normal(3, 2, n).astype(np.float32)))
    data.fields["w"] = td.Field(td.H1(data), tack.array(rng.random(n).astype(np.float32)))
    return data


def _reference(values, weights=None):
    """The moments as statistics summed them: an array of each power, NumPy's sum."""
    n = len(values)
    if weights is None:
        total = float(values.sum())
        mean = np.float32(total / n)
        d = values - mean
        d2 = d * d
        return total, mean, [float(p.sum()) for p in (d2, d2 * d, d2 * d2)]
    wx, w2 = weights * values, weights * weights
    total_weight, total = float(weights.sum()), float(wx.sum())
    mean = np.float32(total / total_weight)
    d = values - mean
    d2 = d * d
    wd2 = weights * d2
    return total, mean, [float(p.sum()) for p in (wd2, wd2 * d, wd2 * d2)], float(w2.sum())


def test_statistics_sums_the_same_bits_with_one_array(backend):
    """The moments' sums are the same bits as summing an array of each power: on the
    CPU through one array reused for every power, on a GPU added as each is computed;
    the CPU's are NumPy's sums of the arrays."""
    data = _field()
    s = td.statistics(data, "u")
    w = td.statistics(data, "u", weights="w")
    assert s.n == w.n == data.num_points
    if tack.get_default_device().type == "cpu":
        u = data.fields["u"].values.numpy()
        weights = data.fields["w"].values.numpy()
        total, _, (m2, m3, m4) = _reference(u)
        assert (s.sum, s.m2, s.m3, s.m4) == (total, m2, m3, m4)
        total, _, (m2, m3, m4), _ = _reference(u, weights)
        assert (w.sum, w.m2, w.m3, w.m4) == (total, m2, m3, m4)


def test_statistics_keeps_at_most_one_copy_of_the_field():
    """statistics of a scalar field holds one array of the field's size at most (three,
    one a power, and two more with weights, before)."""
    data = _field()
    n = data.num_points
    peak, _ = _peak(lambda: td.statistics(data, "u"))
    assert peak <= 4 * n + (1 << 16), peak
    peak, _ = _peak(lambda: td.statistics(data, "u", weights="w"))
    assert peak <= 4 * n + (1 << 16), peak


@pytest.mark.parametrize("weighted", [False, True])
def test_terms_added_as_they_are_computed_are_the_arrays_sums(weighted):
    """A GPU's path, run here: each chunk's compensated sum of the terms as they are
    computed is the same bits as the chunk's sum of an array of them."""
    st = importlib.import_module("tack.dataset.algorithms.statistics")

    data = _field(10_000)
    values = data.fields["u"].values
    weights = data.fields["w"].values if weighted else values
    n = values.shape[0]
    chunks = -(-n // st._SUM_CHUNK)
    for what in (st._WX, st._W2, *st._POWERS) if weighted else st._POWERS:
        fused = tack.empty((chunks,), tack.f32)
        st._term_partial_sums(values, weights, int(weighted), 3.25, what, n, st._SUM_CHUNK,
                              fused)
        terms = tack.empty((n,), tack.f32)
        st._terms(values, weights, int(weighted), 3.25, what, terms)
        stored = tack.empty((chunks,), tack.f32)
        st._partial_sums(terms, n, st._SUM_CHUNK, stored)
        np.testing.assert_array_equal(fused.numpy().view(np.uint32),
                                      stored.numpy().view(np.uint32))
