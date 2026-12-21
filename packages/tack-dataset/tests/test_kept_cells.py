# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Kept cells counted first (``algorithms/_extract.py``; the filters' memory plan's
D6): the cells a flag keeps, read by id and written by chunks of ``_CHUNK``, the
points they use flagged as bytes and renumbered by a search in their chunk. The
output is what a plain NumPy compaction gives -- cells and points in order, fields
carried -- on every kind of topology, over chunk boundaries, in plain and debug
mode; and the call holds little more than its output."""

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset.algorithms._extract import _CHUNK, _Every, _keep_cells

pytestmark = pytest.mark.quick

_HEX = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_QUAD = ((0, 0), (1, 0), (1, 1), (0, 1))


@pytest.fixture(params=["plain", "debug"])
def mode(request):
    tack.set_debug(request.param == "debug")
    yield request.param
    tack.set_debug(False)


def _rows(data):
    """Each cell's point ids, by NumPy."""
    t = data.topology
    if isinstance(t, td.StructuredTopology):
        dims = t.point_dims
        if len(dims) == 1:
            return [np.array([c, c + 1]) for c in range(dims[0] - 1)]
        nx, ny = dims[0], dims[1]
        if len(dims) == 2:
            return [np.array([i + a + (j + b) * nx for a, b in _QUAD])
                    for j in range(ny - 1) for i in range(nx - 1)]
        return [np.array([i + a + (j + b + (k + c) * ny) * nx for a, b, c in _HEX])
                for k in range(dims[2] - 1) for j in range(ny - 1) for i in range(nx - 1)]
    offsets = tack.arrays.to_host(t.offsets)
    connectivity = tack.arrays.to_host(t.connectivity)
    return [connectivity[offsets[c]:offsets[c + 1]] for c in range(t.num_cells)]


def _expected(data, flags, keep_points=None):
    """``(cells, points, connectivity)`` a compaction keeps, by NumPy."""
    rows = _rows(data)
    cells = np.flatnonzero(flags)
    used = np.zeros(data.num_points, bool)
    for c in cells:
        used[rows[c]] = True
    if keep_points is not None:
        used |= keep_points.astype(bool)
    points = np.flatnonzero(used)
    new = np.full(data.num_points, -1, np.int64)
    new[points] = np.arange(points.size)
    connectivity = (np.concatenate([new[rows[c]] for c in cells]) if cells.size
                    else np.zeros(0, np.int64))
    return cells, points, connectivity


def _with_fields(data):
    p = data.positions()
    data.fields["s"] = td.Field(td.H1(data), tack.array((p[:, 0] - 0.7 * p[:, 1])
                                                        .astype(np.float32)))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        np.random.default_rng(data.num_cells).random(data.num_cells).astype(np.float32)))
    return data


def _mixed_shapes(id_dtype=None):
    """Tetrahedra and hexahedra in a shuffled order, types stored: cells of two sizes."""
    tets = td.tetrahedralize(td.uniform_grid((7, 6, 5)))
    hexes = td.uniform_grid((7, 6, 5))
    rows = _rows(tets) + _rows(hexes)
    types = np.r_[np.full(tets.num_cells, 10), np.full(hexes.num_cells, 12)].astype(np.uint8)
    order = np.random.default_rng(5).permutation(len(rows))
    sizes = np.array([len(rows[c]) for c in order])
    topology = td.UnstructuredTopology(
        types[order], np.r_[0, np.cumsum(sizes)], np.concatenate([rows[c] for c in order]),
        num_points=hexes.num_points, id_dtype=id_dtype)
    return td.DataSet(topology, hexes.geometry.values)


_DATA = {
    "image": lambda: td.uniform_grid((13, 11, 9), spacing=(0.3, 0.2, 0.25)),
    "image-i64": lambda: td.DataSet(td.StructuredTopology((13, 11, 9), id_dtype=tack.i64),
                                    td.uniform_grid((13, 11, 9)).geometry.values),
    "image-2d": lambda: td.uniform_grid((40, 30), spacing=(0.3, 0.2)),
    "image-1d": lambda: td.uniform_grid((700,), spacing=(0.01,)),
    "tetrahedra": lambda: td.tetrahedralize(td.uniform_grid((7, 6, 5))),
    "mixed-shapes": _mixed_shapes,
    "mixed-shapes-i64": lambda: _mixed_shapes(tack.i64),
}


def _flags(n, how):
    rng = np.random.default_rng(n)
    if how == "some":
        return (rng.random(n) < 0.3).astype(np.uint8)
    if how == "few":
        flags = np.zeros(n, np.uint8)
        flags[rng.choice(n, 3, replace=False)] = 1
        return flags
    return np.full(n, 1 if how == "all" else 0, np.uint8)


def _positions(data):
    """The positions as the device computes them (an image's by its spacing)."""
    return tack.arrays.to_host(data.geometry.values)


def _check(out, data, cells, points, connectivity):
    assert (out.num_cells, out.num_points) == (cells.size, points.size)
    assert out.topology.id_dtype == data.id_dtype
    np.testing.assert_array_equal(np.asarray(tack.arrays.to_host(out.topology.connectivity),
                                             np.int64), connectivity)
    # An image's kept points are gathered from positions computed in f32, which
    # NumPy computes otherwise: within an f32 ulp.
    np.testing.assert_allclose(_positions(out), _positions(data)[points], rtol=0,
                               atol=1e-6)
    np.testing.assert_array_equal(out.fields["s"].values.numpy(),
                                  data.fields["s"].values.numpy()[points])
    np.testing.assert_array_equal(out.fields["c"].values.numpy(),
                                  data.fields["c"].values.numpy()[cells])
    types = tack.arrays.to_host(out.topology.types)
    if isinstance(data.topology, td.UnstructuredTopology):
        np.testing.assert_array_equal(types, tack.arrays.to_host(data.topology.types)[cells])
    offsets = tack.arrays.to_host(out.topology.offsets)
    sizes = [len(r) for r in _rows(data)]
    np.testing.assert_array_equal(offsets, np.r_[0, np.cumsum(np.take(sizes, cells))])


@pytest.mark.parametrize("name", list(_DATA))
@pytest.mark.parametrize("how", ["some", "few", "none", "all"])
def test_kept_cells_are_a_compaction_in_order(name, how, mode):
    """The cells kept in order, each a run of its points renumbered to the points used,
    which keep their order; fields carried: what NumPy's compaction gives, on
    structured grids of 1 to 3 dimensions and unstructured cells of one size or two,
    i32 and i64 ids, over several chunks."""
    data = _with_fields(_DATA[name]())
    assert data.num_cells > 2 * int(_CHUNK)
    flags = _flags(data.num_cells, how)
    out = _keep_cells(data, tack.array(flags))
    _check(out, data, *_expected(data, flags))


@pytest.mark.parametrize("name", ["image", "mixed-shapes"])
def test_flags_may_be_implicit_and_of_any_integer_type(name):
    """A flag computed where it is read (an implicit array) keeps what the same flags
    stored keep, and so do i32 flags."""
    data = _with_fields(_DATA[name]())
    flags = (np.arange(data.num_cells) % 7 == 0).astype(np.uint8)
    expected = _expected(data, flags)
    _check(_keep_cells(data, _Every(7, data.num_cells)), data, *expected)
    _check(_keep_cells(data, tack.array(flags.astype(np.int32))), data, *expected)
    _check(td.mask(data, 7), data, *expected)


@pytest.mark.parametrize("bit", [td.Ghosts.HIDDENCELL, td.Ghosts.REFINEDCELL])
@pytest.mark.parametrize("name", ["image", "mixed-shapes"])
def test_hidden_and_refined_cells_are_never_kept(name, bit, mode):
    data = _with_fields(_DATA[name]())
    marks = (np.random.default_rng(3).random(data.num_cells) < 0.25).astype(np.uint8) * bit
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    flags = _flags(data.num_cells, "some")
    out = _keep_cells(data, tack.array(flags))
    _check(out, data, *_expected(data, flags & (marks == 0)))
    np.testing.assert_array_equal(out.ghosts.cells.numpy(),
                                  marks[np.flatnonzero(flags & (marks == 0))])


def test_points_kept_besides_the_cells_join_them_in_order(mode):
    data = _with_fields(_DATA["mixed-shapes"]())
    flags = _flags(data.num_cells, "few")
    extra = np.zeros(data.num_points, np.uint8)
    extra[[0, 5, data.num_points - 1]] = 1
    out = _keep_cells(data, tack.array(flags), keep_points=tack.array(extra))
    _check(out, data, *_expected(data, flags, extra))


@pytest.mark.parametrize("kind", ["polyhedra", "polygons", "mixed"])
def test_polyhedral_cells_keep_the_points_and_cells_of_their_shapes(kind, mode):
    """A polyhedral, polygonal or mixed topology's kept cells (over several chunks of
    cells and of faces) use the points the same cells of shapes use, in order."""
    shaped = td.uniform_grid((9, 8, 7) if kind != "polygons" else (40, 30))
    shaped = td.DataSet(td.UnstructuredTopology(
        np.full(shaped.num_cells, 12 if kind != "polygons" else 9, np.uint8),
        np.arange(0, len(_rows(shaped)) * len(_rows(shaped)[0]) + 1, len(_rows(shaped)[0])),
        np.concatenate(_rows(shaped)), num_points=shaped.num_points), shaped.geometry.values)
    if kind == "polyhedra":
        data = td.as_polyhedra(shaped)
    elif kind == "polygons":
        data = td.as_polygons(shaped)
    else:
        from test_mixed_cells import _mixed

        data = td.DataSet(_mixed(shaped.topology, range(0, shaped.num_cells, 3)),
                          shaped.geometry.values)
    flags = _flags(data.num_cells, "some")
    out = _keep_cells(data, tack.array(flags))
    expected = _keep_cells(shaped, tack.array(flags))
    assert (out.num_cells, out.num_points) == (expected.num_cells, expected.num_points)
    np.testing.assert_array_equal(_positions(out), _positions(expected))
    assert len(td.check_winding(out)) == 0


@pytest.mark.parametrize("d", [2, 3])
def test_cells_of_a_hierarchy_are_its_boxes_cells_appended(d):
    """Of a hierarchy's box set, whose boxes are of several shapes: what each box keeps
    (refined cells left out), appended in the boxes' order."""
    from test_box_set import _boxes, hierarchy

    amr = hierarchy(d)
    whole = td.mask(amr, 1)
    parts = [td.mask(b, 1) for b in _boxes(amr)]
    np.testing.assert_array_equal(whole.positions(), np.concatenate([p.positions()
                                                                     for p in parts]))
    assert whole.num_cells == sum(p.num_cells for p in parts) > 0
    starts = np.cumsum([0] + [p.num_points for p in parts])[:-1]
    np.testing.assert_array_equal(
        np.asarray(tack.arrays.to_host(whole.topology.connectivity), np.int64),
        np.concatenate([np.asarray(p.topology.connectivity.numpy(), np.int64) + s
                        for p, s in zip(parts, starts)]))
    np.testing.assert_array_equal(whole.fields["c"].values.numpy(),
                                  np.concatenate([p.fields["c"].values.numpy() for p in parts]))


@pytest.mark.parametrize("run", ["extract_cells", "threshold", "mask", "hidden"])
def test_a_small_selection_holds_about_its_output(run):
    """A few cells of a grid of 216,000: the call's peak is its output and a byte a
    cell and a point (the stored flags, the points used), not arrays of ids a cell or
    a point; nothing is left once the output is gone."""
    data = td.uniform_grid((61, 61, 61), dtype=tack.f32)
    data.fields["s"] = td.Field(td.H1(data), tack.array(
        np.arange(data.num_points, dtype=np.float32)))
    if run == "hidden":
        marks = np.zeros(data.num_cells, np.uint8)
        marks[::2] = td.Ghosts.HIDDENCELL
        data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    filters = {"extract_cells": lambda: td.extract_cells(data, np.arange(0, 3000, 3)),
               "threshold": lambda: td.threshold(data, "s", 0.0, 5000.0),
               "mask": lambda: td.mask(data, 200),
               "hidden": lambda: td.extract_cells(data, np.arange(0, 3000, 3))}
    filters[run]()                                     # compiled before it is measured
    tack.sync()                 # Metal holds a launch's arrays until it completes
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = filters[run]()
    peak = tack.memory_info().peak - live
    t = out.topology
    output = sum(tack.arrays.size_of(a) * a.dtype.numpy_dtype.itemsize for a in (t.connectivity,)
                 if isinstance(a, tack.Array)) + 16 * (out.num_points + out.num_cells)
    stored_flags = data.num_cells if run != "mask" else 0
    assert peak <= output + stored_flags + data.num_points + 64 * 1024, (peak, output)
    del out, t
    tack.sync()
    assert tack.memory_info().live == live
