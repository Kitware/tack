# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``subdivide``'s lattice points numbered by their keys (``_ByKey``): where every cell
holding a point gives it the same bits, the keys used are flagged and scanned, with
nothing stored per (cell, node) entry and nothing sorted. The refined datasets --
points, cells, every field and ghost mark -- are the same bits as the sort of every
entry's key gives (``subdivide._BY_KEY`` off), on every family, level and geometry,
and through the filters that refine (threshold, clip, isovolume and an inexact
contour of high-order fields). The memory a subdivision needs is its output's."""

import gc
import importlib

import numpy as np
import pytest
from test_exact_crossings import _mesh as _crossing_mesh
from test_ghost_cells_high_order import _pieces as _ghost_pieces
from test_high_order import _cubic, _hexahedron_and_wedges, _hexes, _identity, _rotated
from test_pyramid_order2 import _mesh as _pyramid_mesh

import tack
import tack.dataset as td
from tack import arrays

pytestmark = pytest.mark.quick

# The module, which the package's function of its name hides.
sd = importlib.import_module("tack.dataset.algorithms.subdivide")


def _bits(values):
    a = np.ascontiguousarray(arrays.to_host(arrays.materialize(values)))
    return a.view(np.uint8)


def _same(a, b):
    """Datasets ``a`` and ``b`` the same bits: points, cells, fields, marks."""
    assert (a.num_points, a.num_cells) == (b.num_points, b.num_cells)
    np.testing.assert_array_equal(_bits(a.geometry.values), _bits(b.geometry.values))
    for name in ("types", "offsets", "connectivity"):
        np.testing.assert_array_equal(_bits(getattr(a.topology, name)),
                                      _bits(getattr(b.topology, name)))
    assert list(a.fields) == list(b.fields)
    for name in a.fields:
        assert type(a.fields[name].space) is type(b.fields[name].space)
        np.testing.assert_array_equal(_bits(a.fields[name].values),
                                      _bits(b.fields[name].values), err_msg=name)
    assert (a.ghosts is None) == (b.ghosts is None)
    if a.ghosts is not None:
        for kind in ("cells", "points"):
            x, y = getattr(a.ghosts, kind), getattr(b.ghosts, kind)
            assert (x is None) == (y is None)
            if x is not None:
                np.testing.assert_array_equal(_bits(x), _bits(y), err_msg=kind)


def _both(make):
    """``make()`` by key, and by the sort of every entry's key."""
    out = make()
    sd._BY_KEY = False
    try:
        sorted_ = make()
    finally:
        sd._BY_KEY = True
    return out, sorted_


def _pieces(out):
    return list(out) if isinstance(out, td.PartitionedDataSet) else [out]


def _check(make):
    out, sorted_ = _both(make)
    for a, b in zip(_pieces(out), _pieces(sorted_), strict=True):
        _same(a, b)
    return out


def _image(two=False):
    n = (6, 5) if two else (6, 5, 4)
    data = td.uniform_grid(n, spacing=(0.3,) * len(n), dtype=tack.f32)
    x = data.positions()
    w = (np.sin(3 * x[:, 0]) * np.cos(2 * x[:, 1]) + x[:, 2]).astype(np.float32)
    data.fields["w"] = td.Field(td.H1(data), tack.array(w))
    data.fields["v"] = td.Field(td.H1(data), tack.array(x.astype(np.float32), tack.vec3(tack.f32)))
    data.fields["c"] = td.Field(td.Values(data, "cells"),
                                tack.array(np.arange(data.num_cells, dtype=np.float32)))
    return data


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("two", [False, True])
def test_images(level, two):
    _check(lambda: td.subdivide(_image(two), level))


@pytest.mark.parametrize("level", [1, 2, 3])
def test_hexahedra_turned_every_way(f64_backend, level):
    data = _rotated(_hexes(), seed=2)
    data.fields["u"] = td.interpolate(data, _cubic, td.H1(data, order=3))
    data.fields["c"] = td.Field(td.Constant(data),
                                tack.array(np.arange(data.num_cells, dtype=np.float64)))
    _check(lambda: td.subdivide(data, level))


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("curved", [False, True])
@pytest.mark.parametrize("cells", ["hexahedra", "tetrahedra", "wedges", "quads", "triangles"])
def test_every_family_and_geometry(f64_backend, cells, curved, level):
    data = _crossing_mesh(cells, order=3, curved=curved)
    _check(lambda: td.subdivide(data, level))


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("kind", ["pyramids", "mixed", "conforming"])
def test_pyramids_and_mixed_meshes(f64_backend, kind, level):
    data = _pyramid_mesh(kind)
    data.fields["u"] = td.interpolate(data, _cubic, td.H1(data, order=2))
    _check(lambda: td.subdivide(data, level))


@pytest.mark.parametrize("level", [1, 2])
def test_marks_of_a_mesh_of_several_families(f64_backend, level):
    """Hexahedra beside pyramids with ghost marks: each family's marks, the
    hexahedra's numbered by key and the pyramids' by the sort above level 1, the
    marking kernels run over every family's cells."""
    data = _pyramid_mesh("conforming")
    data.fields["u"] = td.interpolate(data, _cubic, td.H1(data, order=2))
    rng = np.random.default_rng(3)
    data.ghosts = td.Ghosts(cells=tack.array((rng.random(data.num_cells) < 0.2).astype(np.uint8)),
                            points=tack.array((rng.random(data.num_points) < 0.3)
                                              .astype(np.uint8)))
    out = _check(lambda: td.subdivide(data, level))
    assert out.ghosts.points.numpy().any()


@pytest.mark.parametrize("level", [2, 3])
def test_hexahedra_beside_wedges(f64_backend, level):
    data = _hexahedron_and_wedges()
    data.fields["u"] = td.interpolate(data, _cubic, td.H1(data, order=level))
    _check(lambda: td.subdivide(data, level))


def test_an_l2_field_and_an_l2_geometry_take_their_own_ways(f64_backend):
    """An ``L2`` field's shared points are its evaluating cell's (the sort's); an
    ``L2`` geometry's points each entry's own."""
    data = _crossing_mesh("hexahedra", order=2, curved=False)
    data.fields["d"] = td.interpolate(data, _cubic, td.L2(data, order=2))
    _check(lambda: td.subdivide(data, 2))
    data = _crossing_mesh("tetrahedra", order=2, curved=False)
    data.geometry = td.interpolate(data, _identity, td.L2(data, order=1),
                                   dtype=tack.vec3(tack.f64))
    _check(lambda: td.subdivide(data, 2))


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("cells", ["hexahedra", "tetrahedra"])
def test_pieces_with_ghosts(f64_backend, cells, level):
    """Pieces of a curved mesh grown by a layer of ghosts: the lattice points' marks
    (a corner its point's, a point on an edge or face its first corner's by
    position, one inside a cell the cell's), as the sort gives them."""
    pieces = _ghost_pieces(cells)
    for piece in pieces:
        for name in ("w", "p"):                 # L2: the sort's alone
            piece.fields.pop(name)
    grown = td.ghost_cells(pieces)
    assert all(p.ghosts is not None and p.ghosts.points is not None for p in grown)
    _check(lambda: td.PartitionedDataSet([td.subdivide(p, level) for p in grown]))


@pytest.mark.parametrize("cells", ["hexahedra", "tetrahedra"])
def test_filters_that_refine(f64_backend, cells):
    """threshold, clip and isovolume of a high-order field cut the cells that hold
    its range's ends (the part beside the whole cells, its seam marked), and an
    inexact contour the cells that may hold the value."""
    data = _crossing_mesh(cells, order=3, curved=True)
    u = data.fields["u"].values.numpy()
    lo, hi = float(np.quantile(u, 0.3)), float(np.quantile(u, 0.7))
    _check(lambda: td.threshold(data, "u", lo, hi, subdivision=2))
    _check(lambda: td.clip(data, "u", lo, subdivision=2, exact=False))
    _check(lambda: td.isovolume(data, "u", lo, hi, subdivision=2, exact=False))
    _check(lambda: td.contour(data, "u", lo, subdivision=2, exact=False))


def test_its_memory_is_its_outputs():
    """Subdividing every cell of an image at level 1 stores nothing per (cell, node)
    entry: its peak is its output, each sub-cell's parent and a byte and an i32 a
    point. The sort of every entry's key needed about five times its output."""
    data = td.uniform_grid((40, 40, 40), dtype=tack.f32)
    data.fields["w"] = td.Field(td.H1(data), tack.array(
        np.arange(data.num_points, dtype=np.float32)))
    td.subdivide(data)
    gc.collect()
    tack.sync()
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = td.subdivide(data)
    tack.sync()
    peak = tack.memory_info().peak - live
    held = tack.memory_info().live - live
    size = data.id_dtype.bits // 8                   # i64 under --ids=i64
    assert peak <= held + 5 * data.num_points + size * data.num_cells + (1 << 16), \
        (peak, held)
    del out
    gc.collect()
    assert tack.memory_info().live == live


def _joined_by_hand(pieces):
    """``pieces`` end to end in NumPy, as ``box_set.appended`` joined them: positions
    rebased to the first's origin, each piece's ids after the points before it, the
    fields and marks one after another."""
    first = pieces[0]
    pieces = [first] + [p.rebased(first.origin) for p in pieces[1:]]
    base = np.cumsum([0] + [p.num_points for p in pieces])[:-1]
    out = {"x": np.concatenate([_host(p.geometry.values) for p in pieces]),
           "conn": np.concatenate([_host(p.topology.connectivity).astype(np.int64) + b
                                   for p, b in zip(pieces, base, strict=True)])}
    for name in first.fields:
        out[name] = np.concatenate([_host(p.fields[name].values) for p in pieces])
    for kind in ("cells", "points"):
        if first.ghosts is not None and getattr(first.ghosts, kind) is not None:
            out[kind] = np.concatenate([_host(getattr(p.ghosts, kind)) for p in pieces])
    return out


def _host(values):
    return np.asarray(arrays.to_host(arrays.materialize(values)))


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("d", [2, 3])
def test_a_hierarchy_is_joined_box_by_box(d, level):
    """``subdivide`` of a hierarchy sizes its output first and writes each box's into
    it as the box is cut: the same bits as cutting every box and joining them, and
    no more memory than the output and a box's."""
    from test_box_set import hierarchy

    amr = hierarchy(d)
    pieces = [td.subdivide(box, level) for _, box in amr]
    expected = _joined_by_hand(pieces)
    largest = max(sum(v.nbytes for v in (p.geometry.values, p.topology.connectivity,
                                         *(f.values for f in p.fields.values())))
                  for p in pieces)
    del pieces
    td.subdivide(amr, level, level_field=True)
    gc.collect()
    tack.sync()
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = td.subdivide(amr, level, level_field=True)
    tack.sync()
    peak = tack.memory_info().peak - live
    held = tack.memory_info().live - live
    got = {"x": _host(out.geometry.values),
           "conn": _host(out.topology.connectivity).astype(np.int64)}
    got.update({name: _host(f.values) for name, f in out.fields.items() if name != "level"})
    for kind in ("cells", "points"):
        if out.ghosts is not None and getattr(out.ghosts, kind) is not None:
            got[kind] = _host(getattr(out.ghosts, kind))
    assert got.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_array_equal(got[key].view(np.uint8), values.view(np.uint8),
                                      err_msg=key)
    levels = np.concatenate([np.full(box.num_cells * level ** d, lv) for lv, box in amr])
    np.testing.assert_array_equal(out.fields["level"].values.numpy(), levels)
    assert peak <= held + 2 * largest + (1 << 16), (peak, held, largest)


def test_ids_past_i32_at_twelve_a_cell(monkeypatch):
    """A topology sizes its ids by 12 a cell: a subdivision whose sub-cells pass that
    limit but whose connectivity (8 a hexahedron) does not takes i64 ids. It was
    given i32, which the topology refused. Here with the limit lowered, and i32 the
    narrowest type under ``--ids=i64`` too."""
    from tack.dataset import ids

    monkeypatch.setattr(ids, "_minimum", tack.i32)
    data = td.uniform_grid((5, 5, 5), dtype=tack.f32)          # 64 hexahedra, i32 ids
    monkeypatch.setattr(ids, "LIMIT", 10 * 64)                  # 8 a cell fits, 12 not
    assert data.id_dtype == tack.i32
    out = td.subdivide(data)
    assert out.topology.id_dtype == tack.i64
    assert out.num_cells == 64


def _boxes(data):
    """Each cell's bounding box from its points, ``(lo, hi)`` of shape (cells, 3)."""
    x = data.positions()
    offsets = arrays.to_host(arrays.materialize(data.topology.offsets)).astype(np.int64)
    ids = arrays.to_host(arrays.materialize(data.topology.connectivity)).astype(np.int64)
    lo = np.minimum.reduceat(x[ids], offsets[:-1])
    hi = np.maximum.reduceat(x[ids], offsets[:-1])
    return lo, hi


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.parametrize("cells", ["hexahedra", "tetrahedra", "wedges", "quads", "triangles",
                                   "pyramids"])
def test_cell_ids_name_each_sub_cells_cell(f64_backend, cells, level):
    """``td.cell_ids`` stored as a field reaches the output as each sub-cell's
    pedigree: every input cell gives the same number of sub-cells and each
    sub-cell's centre lies in the box of the cell it names (widened by 5%: a
    curved geometry's sub-cells bulge past their cell's corners; a neighbour's
    sub-cell would be out by at least a sixth of the cell)."""
    data = _pyramid_mesh("pyramids") if cells == "pyramids" else _crossing_mesh(cells, order=1)
    data.fields["cell"] = td.cell_ids(data)
    out = td.subdivide(data, level)
    ids = _host(out.fields["cell"].values).astype(np.int64)
    counts = np.bincount(ids, minlength=data.num_cells)
    assert counts.min() == counts.max() > 1 and counts.sum() == out.num_cells
    lo, hi = _boxes(data)
    sub_lo, sub_hi = _boxes(out)
    centre = (sub_lo + sub_hi) / 2
    margin = 0.05 * (hi - lo).max(axis=1, keepdims=True)
    assert ((centre >= (lo - margin)[ids]) & (centre <= (hi + margin)[ids])).all()
