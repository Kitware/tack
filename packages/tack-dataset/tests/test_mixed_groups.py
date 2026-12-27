# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's cells read in place by shape (``UnstructuredTopology.groups``; the
filters' memory plan's D4): each type's cells found by counting the types, listed
in increasing id, and read through the topology's own offsets and connectivity,
never gathered into rows. The groups are what NumPy finds, each view's points the
stored connectivity's, the filters' outputs what gathered rows give, bit for bit, in
plain and debug mode; and a topology keeps only the ids, which one call drops.

The groups' tests are in the quick tier; the filters', which compile every filter's
kernels twice (plain and debug), are not."""

import gc

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.arrays import ConstantArray, CountingArray
from tack.dataset import views
from tack.dataset.topology import uniform_cells
from tack.dataset.views import DomainGroup

# A hexahedron's corners (VTK's order) on the unit cube, and its cell split ways.
_HEX = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_WEDGES = ((0, 1, 2, 4, 5, 6), (0, 2, 3, 4, 6, 7))
_TETS = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
_SIDES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))  # outward


@pytest.fixture(params=["plain", "debug"])
def mode(request):
    tack.set_debug(request.param == "debug")
    yield request.param
    tack.set_debug(False)


def _shapes(dims=(6, 5, 4), id_dtype=None, seed=0, only=None):
    """A grid's hexahedra, each kept, cut into two wedges, six pyramids (to a point
    added at its centre) or six tetrahedra (every one, with ``only=3``), the cells
    shuffled: four shapes in no order, with a point field, a vector and a cell
    field."""
    nx, ny, nz = dims
    rng = np.random.default_rng(seed)
    points = [(i, j, k) for k in range(nz) for j in range(ny) for i in range(nx)]
    rows, types = [], []
    for k in range(nz - 1):
        for j in range(ny - 1):
            for i in range(nx - 1):
                hexa = [i + a + (j + b + (k + c) * ny) * nx for a, b, c in _HEX]
                how = rng.integers(4) if only is None else only
                if how == 0:
                    rows.append(hexa)
                    types.append(12)
                elif how == 1:
                    rows += [[hexa[v] for v in w] for w in _WEDGES]
                    types += [13, 13]
                elif how == 2:
                    centre = len(points)
                    points.append((i + 0.5, j + 0.5, k + 0.5))
                    # Each side's base wound towards the apex, as VTK's pyramid is.
                    rows += [[hexa[v] for v in reversed(side)] + [centre] for side in _SIDES]
                    types += [14] * 6
                else:
                    rows += [[hexa[v] for v in t] for t in _TETS]
                    types += [10] * 6
    order = rng.permutation(len(rows))
    rows = [rows[c] for c in order]
    sizes = np.array([len(r) for r in rows])
    x = np.asarray(points, np.float32) * np.float32(0.25)
    x += rng.random(x.shape).astype(np.float32) * np.float32(0.05)
    topology = td.UnstructuredTopology(np.asarray(types, np.uint8)[order],
                                       np.r_[0, np.cumsum(sizes)], np.concatenate(rows),
                                       num_points=len(points), id_dtype=id_dtype)
    data = td.DataSet(topology, x)
    data.fields["s"] = td.Field(td.H1(data), tack.array(
        (np.sin(3 * x[:, 0]) * np.cos(2 * x[:, 1]) + x[:, 2]).astype(np.float32)))
    data.fields["v"] = td.Field(td.H1(data), tack.array(
        np.stack([-x[:, 1], x[:, 0], x[:, 2] ** 2], 1).astype(np.float32), tack.vec3(tack.f32)))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        rng.random(data.num_cells).astype(np.float32)))
    return data


def _in_runs(data):
    """``data``'s cells reordered into one run of each type (a file's cells grouped
    by type), fields carried."""
    t = data.topology
    types, offsets, connectivity = (_host(a) for a in (t.types, t.offsets, t.connectivity))
    order = np.argsort(types, kind="stable")
    rows = [connectivity[offsets[c]:offsets[c + 1]] for c in order]
    topology = td.UnstructuredTopology(types[order], np.r_[0, np.cumsum([len(r) for r in rows])],
                                       np.concatenate(rows), num_points=t.num_points,
                                       id_dtype=t.id_dtype)
    out = td.DataSet(topology, data.geometry.values)
    for name, f in data.fields.entries():
        on_cells = isinstance(f.space, td.Constant)
        values = tack.array(_host(f.values)[order]) if on_cells else f.values
        out.fields[name] = td.Field(td.Constant(out) if on_cells else td.H1(out), values)
    return out


def _host(values):
    return np.asarray(tack.arrays.to_host(values))


@tack.kernel
def _points_of(cells, rows, ids):
    for c in cells:
        for j in range(cells.NUM_POINTS):
            rows[cells.index(c), j] = cells.point_id(c, j)
        ids[cells.index(c)] = cells.entity_id(c)


def _read(group, id_dtype):
    """``(ids, rows)``: the group's cells' ids and points as its view reads them."""
    rows = tack.empty((group.count, group.shape.NUM_POINTS), id_dtype)
    ids = tack.empty((group.count,), id_dtype)
    if group.count:
        _points_of(group.view(), rows, ids)
    return ids.numpy(), rows.numpy()


def _check_groups(topology):
    """Each type's group: its cells in increasing id, and a shape's points read
    through its view as the stored connectivity has them."""
    types = _host(topology.types)
    offsets = _host(topology.offsets)
    connectivity = _host(topology.connectivity)
    groups = topology.groups()
    assert [int(g.shape.ID) for g in groups] == sorted({int(t) for t in types})
    start = 0
    for group in groups:
        expected = np.flatnonzero(types == int(group.shape.ID))
        assert group.count == expected.size and group.start == start
        start += group.count
        np.testing.assert_array_equal(_host(group.args[-2] if issubclass(
            group.kind, views._MixedPolyhedra) else group.args[1]), expected)
        if not group.shape.REFERENCE:
            continue
        ids, rows = _read(group, topology.id_dtype)
        np.testing.assert_array_equal(ids, expected)
        k = group.shape.NUM_POINTS
        np.testing.assert_array_equal(rows, connectivity[offsets[expected][:, None]
                                                         + np.arange(k)])
    return groups


@pytest.mark.quick
@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64])
def test_shuffled_shapes_are_listed_by_type_in_increasing_id(mode, id_dtype):
    data = _shapes(id_dtype=id_dtype)
    groups = _check_groups(data.topology)
    assert {g.shape.__name__ for g in groups} == {"Tetra", "Hexahedron", "Wedge", "Pyramid"}
    for group in groups:
        # Read in place: the topology's own arrays, nothing gathered.
        assert group.kind is views._ListedCells
        assert group.args[0] is data.topology.connectivity
        assert group.args[3] is data.topology.offsets


@pytest.mark.quick
def test_cells_in_runs_of_a_type_keep_no_ids(mode):
    """A type's cells in one run (a file's cells grouped by type, as the M6's are):
    its ids a ``CountingArray`` from the run's first, nothing stored."""
    data = _in_runs(_shapes())
    tack.sync()
    gc.collect()                            # earlier tests' arrays in reference cycles
    before = tack.memory_info().live
    groups = _check_groups(data.topology)
    for group in groups:
        assert isinstance(group.args[1], CountingArray)
    tack.sync()
    if mode == "plain":                     # debug mode keeps a few bytes a kernel
        assert tack.memory_info().live == before


@pytest.mark.quick
@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64])
def test_listed_across_many_chunks(id_dtype):
    """More cells than a chunk of the listing holds, and than a chunk of the type
    count: every type's cells, in order, across their boundaries."""
    from tack.dataset.topology import _SHAPE_CHUNK

    rng = np.random.default_rng(7)
    sizes = {10: 4, 12: 8, 13: 6, 14: 5}
    for n in (1, int(_SHAPE_CHUNK) - 1, int(_SHAPE_CHUNK) + 1, 9001):
        types = rng.choice(list(sizes), n).astype(np.uint8)
        if n > 1000:
            types[:3000] = 13                       # a run of one type, then a mix
        counts = np.array([sizes[int(t)] for t in types])
        offsets = np.r_[0, np.cumsum(counts)]
        connectivity = rng.integers(0, 50, offsets[-1])
        _check_groups(td.UnstructuredTopology(types, offsets, connectivity, num_points=50,
                                              id_dtype=id_dtype))


@pytest.mark.quick
@pytest.mark.parametrize("types", ["constant", "stored"])
def test_one_shape_with_offsets_of_its_own_is_read_in_place(mode, types):
    """Cells of one type whose offsets are stored (a VTK mesh of one type): read
    through the offsets, the ids a CountingArray; nothing is stored."""
    tets = _shapes(only=3).topology
    n = tets.num_cells
    kinds = ConstantArray(10, n, dtype=tack.u8) if types == "constant" else np.full(n, 10,
                                                                                   np.uint8)
    topology = td.UnstructuredTopology(kinds, tets.offsets, tets.connectivity,
                                       num_points=tets.num_points)
    gc.collect()                            # earlier tests' arrays in reference cycles
    before = tack.memory_info().live
    (group,) = _check_groups(topology)
    assert group.kind is views._ListedCells
    assert isinstance(group.args[1], CountingArray)
    # Nothing kept: the group holds the topology's own arrays and implicit ids.
    assert all(a is topology.offsets or a is topology.connectivity for a in group.args
               if isinstance(a, tack.Array))
    tack.sync()
    if mode == "plain":                     # debug mode keeps a few bytes a kernel
        assert tack.memory_info().live == before


@pytest.mark.quick
def test_uniform_offsets_share_the_connectivity_as_rows():
    tets = _shapes(only=3).topology
    topology = td.UnstructuredTopology(*uniform_cells(10, tets.num_cells, tets.id_dtype),
                                       tets.connectivity, num_points=tets.num_points)
    (group,) = topology.groups()
    assert group.kind is views._Cells
    assert group.args[0]._buffer is tets.connectivity._buffer
    assert isinstance(group.args[1], CountingArray)
    np.testing.assert_array_equal(_read(group, tets.id_dtype)[1],
                                  _host(tets.connectivity).reshape(-1, 4))


@pytest.mark.quick
def test_polyhedra_beside_shapes():
    from test_mixed_cells import _mixed

    data = _shapes(dims=(4, 4, 3))
    chosen = range(0, data.num_cells, 7)
    mixed = _mixed(data.topology, chosen)
    groups = _check_groups(mixed)
    (polyhedra,) = [g for g in groups if g.kind is views._MixedPolyhedra]
    np.testing.assert_array_equal(_host(polyhedra.args[-2]), np.array(list(chosen)))
    # The shapes' groups read the mixed topology's arrays.
    for group in groups:
        if group.kind is views._ListedCells:
            assert group.args[0] is mixed.connectivity


@pytest.mark.quick
def test_an_empty_mesh_has_no_groups():
    for idt in (tack.i32, tack.i64):
        topology = td.UnstructuredTopology(np.zeros(0, np.uint8), np.zeros(1, np.int64),
                                           np.zeros(0, np.int64), id_dtype=idt)
        assert topology.groups() == []


@pytest.mark.quick
def test_a_cell_of_the_wrong_point_count_is_refused(mode):
    types = np.array([10, 12, 10], np.uint8)
    offsets = np.array([0, 4, 12, 17])                     # the last tetrahedron has 5
    with pytest.raises(ValueError, match="1 cells have a point count"):
        td.UnstructuredTopology(types, offsets, np.arange(17) % 9).groups()
    with pytest.raises(ValueError, match="point count"):
        td.UnstructuredTopology(ConstantArray(10, 3, dtype=tack.u8),
                                CountingArray(4, step=5), np.arange(15) % 9).groups()
    with pytest.raises(ValueError, match="point count"):
        td.UnstructuredTopology(ConstantArray(10, 2, dtype=tack.u8), np.array([0, 4, 9]),
                                np.arange(9) % 9).groups()


# ── Filters read in place compute what gathered rows give ─────────────────────

@tack.kernel
def _gather(ids, offsets, connectivity, rows):
    for c in range(rows.shape[0]):
        for j in range(rows.shape[1]):
            rows[c, j] = connectivity[offsets[ids[c]] + j]


def _gathered(data):
    """``data`` again, its topology's groups rows gathered from the connectivity (the
    layout before D4): what reading in place must compute alike."""
    t = data.topology
    twin = td.UnstructuredTopology(t.types, t.offsets, t.connectivity, num_points=t.num_points,
                                   id_dtype=t.id_dtype)
    groups = []
    for g in t.groups():
        rows = tack.empty((g.count, g.shape.NUM_POINTS), t.id_dtype)
        _gather(g.args[1], t.offsets, t.connectivity, rows)
        groups.append(DomainGroup(views._Cells, g.shape, (rows, g.args[1], g.count), g.count,
                                  g.start))
    twin._groups = groups
    out = td.DataSet(twin, data.geometry.values)
    for name, f in data.fields.entries():
        space = td.H1(out) if isinstance(f.space, td.H1) else td.Constant(out)
        out.fields[name] = td.Field(space, f.values)
    return out


def _same(a, b):
    """Bit for bit on the CPU. A GPU compiles the in-place read into another kernel,
    and its compiler may contract a sum differently (Level Zero in debug mode did, by
    an ulp), which the floating-point baseline permits: floats there within 2 ulp."""
    if np.issubdtype(np.asarray(a).dtype, np.floating) and tack.get_default_device().type != "cpu":
        np.testing.assert_array_max_ulp(a, b, maxulp=2)
    else:
        np.testing.assert_array_equal(a, b)


def _arrays(result):
    """Every array of a filter's result, on the host, in a fixed order."""
    if isinstance(result, td.DataSet):
        t = result.topology
        found = [_host(getattr(t, name)) for name in ("types", "offsets", "connectivity")
                 if hasattr(t, name)]
        found.append(_host(result.geometry.values))
        for name, f in sorted(result.fields.entries(), key=lambda e: str(e[0])):
            found.append(_host(f.values))
        return found
    if isinstance(result, td.Field):
        return [_host(result.values)]
    if isinstance(result, (tuple, list)):
        return [a for r in result for a in _arrays(r)]
    if isinstance(result, dict):
        return [a for k in sorted(result) for a in _arrays(result[k])]
    return [np.asarray(result)]


def _filters(data):
    x = _host(data.geometry.values)
    lo, hi = x.min(0), x.max(0)
    c = tuple(float(v) for v in (lo + hi) / 2)
    s = _host(data.fields["s"].values)
    value = float(np.median(s))
    probes = (lo + np.random.default_rng(1).random((300, 3)) * (hi - lo)).astype(np.float32)
    return {
        "contour": lambda d: td.contour(d, "s", value),
        "slice": lambda d: td.slice(d, td.Plane(c, (0.2, 0.3, 1.0))),
        "threshold": lambda d: td.threshold(d, "s", value, float(s.max())),
        "probe": lambda d: td.probe(d, probes),
        "clip": lambda d: td.clip(d, td.Plane(c, (1.0, 0.2, 0.1))),
        "gradients": lambda d: td.gradients(d, "s"),
        "gradients_points": lambda d: td.gradients(d, "v", at="points"),
        "cell_quality": lambda d: td.cell_quality(d),
        "cell_centers": lambda d: td.cell_centers(d),
        "extract_cells": lambda d: td.extract_cells(d, np.arange(0, d.num_cells, 5)),
    }


FILTERS = list(_filters(_shapes(dims=(3, 3, 3))))


@pytest.mark.parametrize("name", FILTERS)
def test_filters_read_in_place_compute_as_from_gathered_rows(mode, name):
    data = _shapes()
    call = _filters(data)[name]
    ours = _arrays(call(data))
    theirs = _arrays(call(_gathered(data)))
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        _same(a, b)


@pytest.mark.parametrize("name", ["contour", "clip", "gradients_points", "cell_centers"])
def test_filters_over_runs_of_a_type_compute_as_from_gathered_rows(name):
    data = _in_runs(_shapes())
    call = _filters(data)[name]
    for a, b in zip(_arrays(call(data)), _arrays(call(_gathered(data))), strict=True):
        _same(a, b)


# ── What a topology keeps ────────────────────────────────────────────────────

@pytest.mark.quick
def test_only_the_ids_are_kept_and_one_call_drops_them():
    # Once on another mesh first: debug mode's per-thread bounds arrays are made on
    # first use and kept, and an earlier test's garbage must not be freed mid-count.
    warm = _shapes(dims=(9, 8, 7))
    td.contour(warm, "s", 0.5)
    del warm
    data = _shapes(dims=(9, 8, 7))
    topology = data.topology
    gc.collect()
    tack.sync()
    before = tack.memory_info().live
    tack.reset_peak_memory()
    topology.groups()
    tack.sync()
    ids = data.num_cells * np.dtype(topology.id_dtype.numpy_dtype).itemsize
    assert tack.memory_info().live - before == ids          # 4 bytes a cell, i32
    # The peak: the ids, one chunk count a cell's chunk and the type tables.
    assert tack.memory_info().peak - before < ids + data.num_cells + 64 * 1024
    out = td.contour(data, "s", 0.5)
    del out
    tack.sync()
    assert tack.memory_info().live - before == ids           # a filter leaves nothing else
    assert topology.release_groups() is topology
    tack.sync()
    assert tack.memory_info().live == before
    _check_groups(topology)                                   # counted again
