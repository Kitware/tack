# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Filters whose output is the size of their input need little beside it.
``tetrahedralize`` counts pieces that repeat a point by batches and checks none on a
structured grid."""

import gc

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
    peak, held = _peak(lambda: td.tetrahedralize(data))
    assert 0 <= held - 5 * n * 4 * 4 < 4096           # the tetrahedra's ids
    assert peak <= held + 5 * n * 4 + n * 4 + (1 << 16), (peak, held)
