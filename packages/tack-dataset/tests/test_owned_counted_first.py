# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Owned ids and point flags counted first (the AMR filters' memory plan, D9):

- ``owned_ids`` and ``owned_values`` read the marks where they are and count the
  owned entries by chunks, so only a count a chunk and the ids are stored;
- ``entropy`` reads a level's (or a piece's) values where they are, the marks
  beside them: its extrema and histogram skip what is not owned, and weighted bins
  read the values through the owned ids;
- ``extract_points`` evaluates the function where its flag is read, a byte a point.

Each gives what taking the owned values (or storing the function's values) gave,
bit for bit, and holds little more than its output."""

from importlib import import_module

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.algorithms import histogram
from tack.dataset import Ghosts
from tack.dataset.algorithms._extract import _select_points
from tack.dataset.algorithms.entropy import (
    _bits,
    _owned_extrema,
    _owned_histogram,
    _weighted_counts,
)
from tack.dataset.algorithms.extract_points import _inside, _stored_flags
from tack.dataset.ghosts import owned_ids

pytestmark = pytest.mark.quick

_SKIPPED = int(Ghosts.SKIPPED_CELLS)


def _marks(n, owned, seed=0):
    """``n`` cell marks: ``owned`` is "all", "none", "some" or "runs" (long stretches
    of each, across chunks)."""
    rng = np.random.default_rng(seed)
    marks = np.zeros(n, np.uint8)
    if owned == "none":
        marks[:] = Ghosts.REFINEDCELL
    elif owned == "some":
        marks[rng.random(n) < 0.4] = Ghosts.DUPLICATECELL
        marks[rng.random(n) < 0.1] = Ghosts.HIDDENCELL
    elif owned == "runs":
        for start in range(0, n, 1500):
            marks[start:start + 700] = Ghosts.REFINEDCELL
    return marks


@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 5000])
@pytest.mark.parametrize("owned", ["all", "none", "some", "runs"])
@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64])
def test_owned_ids_are_the_owned_entries_in_order(n, owned, id_dtype):
    marks = _marks(n, owned)
    ids = owned_ids(tack.array(marks, tack.u8), _SKIPPED, id_dtype)
    expected = np.flatnonzero((marks & _SKIPPED) == 0)
    if expected.size == n:
        assert ids is None
        return
    assert ids.dtype == id_dtype
    np.testing.assert_array_equal(ids.numpy(), expected)


def test_owned_values_take_the_owned_entries():
    """Of a dataset with marks, on its points and its cells."""
    data = td.uniform_grid((9, 8, 7), dtype=tack.f32)
    cells, points = _marks(data.num_cells, "some", 1), _marks(data.num_points, "some", 2)
    points = np.where(points != 0, int(Ghosts.DUPLICATEPOINT), 0).astype(np.uint8)
    data.ghosts = Ghosts(cells=tack.array(cells, tack.u8), points=tack.array(points, tack.u8))
    c = np.arange(data.num_cells, dtype=np.float32) * 0.5
    p = np.arange(data.num_points, dtype=np.float32) * 0.25
    data.fields["c"] = td.Field(td.Constant(data), tack.array(c))
    data.fields["p"] = td.Field(td.H1(data), tack.array(p))
    np.testing.assert_array_equal(td.owned_values(data, "c").numpy(),
                                  c[(cells & _SKIPPED) == 0])
    np.testing.assert_array_equal(td.owned_values(data, "p").numpy(),
                                  p[(points & int(Ghosts.SKIPPED_POINTS)) == 0])


def _values(n, dtype, kind, seed=3):
    rng = np.random.default_rng(seed)
    if dtype in (tack.i32, tack.i64):
        return rng.integers(-1000, 1000, n).astype(dtype.numpy_dtype)
    values = (rng.standard_normal(n) * 30.0).astype(dtype.numpy_dtype)
    if kind == "zeros":
        values[::3] = 0.0
        values[1::3] = -0.0
    return values


@pytest.mark.parametrize("n", [1, 4095, 4097, 300_000])
@pytest.mark.parametrize("owned", ["all", "some", "runs", "none"])
@pytest.mark.parametrize("dtype, kind", [(tack.f32, "plain"), (tack.f32, "zeros"),
                                         (tack.i32, "plain")])
def test_extrema_and_counts_in_place_are_of_the_owned_values_taken(n, owned, dtype, kind):
    """``_owned_extrema`` and ``_owned_histogram`` against the owned values taken and
    histogrammed (what entropy did): the same extrema, the same counts, over chunk
    boundaries and both of histogram's paths (300,000 values are rows on the CPU)."""
    if dtype is tack.i32 and kind == "zeros":
        pytest.skip("no signed zeros")
    marks = _marks(n, owned)
    values = _values(n, dtype, kind)
    owned_values = values[(marks & _SKIPPED) == 0]
    found = _owned_extrema(tack.array(values, dtype), tack.array(marks, tack.u8), _SKIPPED)
    if owned_values.size == 0:
        assert found is None
        return
    taken = tack.array(owned_values, dtype)
    assert found[0] == owned_values.size
    assert float(found[1]) == float(taken.min())
    assert float(found[2]) == float(taken.max())
    for bins in (1, 7, 300):
        value_range = (float(found[1]), float(found[2]) + (0.0 if bins != 7 else 3.0))
        counts, _ = histogram(taken, bins=bins, range=value_range)
        np.testing.assert_array_equal(
            _owned_histogram(tack.array(values, dtype), tack.array(marks, tack.u8), _SKIPPED,
                             bins, value_range),
            np.asarray(counts.numpy(), float))


def test_a_nan_among_the_owned_values_is_their_extrema():
    """As ``Array.min`` and ``max`` of the owned values give it; a NaN not owned is
    not seen."""
    values = np.arange(10_000, dtype=np.float32)
    marks = np.zeros(10_000, np.uint8)
    values[5000] = np.nan
    marks[5000] = Ghosts.REFINEDCELL
    found = _owned_extrema(tack.array(values), tack.array(marks, tack.u8), _SKIPPED)
    assert (found[0], float(found[1]), float(found[2])) == (9999, 0.0, 9999.0)
    marks[5000] = 0
    found = _owned_extrema(tack.array(values), tack.array(marks, tack.u8), _SKIPPED)
    assert np.isnan(found[1]) and np.isnan(found[2])


def _taken_entropy(amr, name, bins, weights):
    """Entropy as it was made: each level's owned values (and weights) taken by NumPy
    into arrays of their own, then histogrammed; what ``_amr_counts`` gave."""
    from tack.dataset.algorithms.statistics import _level_arrays, _level_groups, _per_piece

    given = _per_piece(amr._as_pieces(), name, weights, "entropy")
    taken = []
    for _, boxes in _level_groups(amr):
        values, marks, skipped, w = _level_arrays(boxes, given, amr.dimension)
        keep = (marks.numpy() & int(skipped)) == 0
        v = values.numpy()[keep]
        taken.append((tack.array(v, values.dtype),
                       None if w is None else tack.array(w.numpy()[keep], w.dtype)))
    lo = min(float(v.min()) for v, _ in taken if v.size)
    hi = max(float(v.max()) for v, _ in taken if v.size)
    total = 0
    for v, w in taken:
        if not v.size:
            total += np.zeros(bins)
        elif w is not None:
            total += _weighted_counts(v, w, bins, (lo, hi))
        else:
            counts, _ = histogram(v, bins=bins, range=(lo, hi))
            total += np.asarray(counts.numpy(), float)
    return _bits(total)


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("name, weights", [("c", None), ("p", None), ("c", "volume"),
                                           ("c", "w")])
@pytest.mark.parametrize("bins", [1, 7, 64])
def test_entropy_of_a_hierarchy_is_of_its_owned_values_taken(d, name, weights, bins):
    """Bit for bit, with and without weights: refined cells left out where they are."""
    from test_box_set import hierarchy

    amr = hierarchy(d)
    for _, box in amr:
        c = box.fields["c"].values.numpy()
        box.fields["w"] = td.Field(td.Constant(box), tack.array(
            (1.0 + np.abs(np.sin(c))).astype(np.float32)))
    assert td.entropy(amr, name, bins, weights) == _taken_entropy(amr, name, bins, weights)


def test_entropy_of_pieces_with_marks_is_of_their_owned_values_taken():
    """Pieces of an image with a ghost layer: each piece's histogram skips its ghosts
    where they are, the same counts as of the owned values taken."""
    whole = td.uniform_grid((23, 19, 11), dtype=tack.f32)
    rng = np.random.default_rng(5)
    whole.fields["c"] = td.Field(td.Constant(whole), tack.array(
        rng.standard_normal(whole.num_cells).astype(np.float32)))
    whole.fields["p"] = td.Field(td.H1(whole), tack.array(
        rng.standard_normal(whole.num_points).astype(np.float32)))
    pieces = td.split(whole, 4, ghost_layers=1)
    for name in ("c", "p"):
        values = np.concatenate([td.owned_values(p, name).numpy() for p in pieces])
        lo, hi = float(values.min()), float(values.max())
        expected = sum(np.asarray(histogram(td.owned_values(p, name), bins=9,
                                            range=(lo, hi))[0].numpy(), float)
                       for p in pieces)
        assert td.entropy(pieces, name, 9) == _bits(expected)
        assert td.entropy(pieces[0], name, 9) == _bits(np.asarray(
            histogram(td.owned_values(pieces[0], name), bins=9)[0].numpy(), float))


_FUNCTIONS = {
    "plane": lambda c: td.Plane(c, (1.0, 0.3, -0.2)),
    "sphere": lambda c: td.Sphere(c, 1.75),
    "cylinder": lambda c: td.Cylinder(c, (0.2, 0.1, 1.0), 1.3),
    "box": lambda c: td.Box(np.subtract(c, 1.1), np.add(c, (0.9, 1.3, 0.7))),
    "planes": lambda c: td.Planes([np.subtract(c, (1.0, 0, 0)), np.add(c, (1.2, 0, 0))],
                                  [(-1, 0.1, 0), (1, 0, 0.2)]),
    "union": lambda c: td.Union(td.Sphere(c, 0.9), td.Box(c, np.add(c, 2.0))),
    "difference": lambda c: td.Difference(td.Sphere(c, 2.0), td.Sphere(np.add(c, 0.5), 1.0)),
    "transformed": lambda c: td.Transformed(td.Cylinder(c, (0, 0, 1), 1.4),
                                            [[0, -1, 0, 0.3], [1, 0, 0, -0.2], [0, 0, 1, 0.1]]),
    "loop": lambda c: td.SelectionLoop(np.add(c, [(-1, -1, 0), (1.5, -1, 0), (0.2, 1.2, 0)]),
                                       (0, 0, 1)),
}


def _datasets(dtype):
    """An image off the origin (points on the sphere's surface exactly, at value 0),
    an unstructured mesh of it, and a hierarchy's box set."""
    from test_box_set import hierarchy

    image = td.uniform_grid((11, 9, 8), origin=(0.5, -0.25, 1.0), spacing=(0.25, 0.5, 0.5),
                            dtype=dtype)
    image.fields["s"] = td.Field(td.H1(image), tack.array(
        np.arange(image.num_points, dtype=dtype.numpy_dtype)))
    yield "image", image, (1.75, 2.25, 2.5)
    yield "mesh", td.tetrahedralize(image), (1.75, 2.25, 2.5)
    if dtype is tack.f32:
        yield "hierarchy", hierarchy(3), (2.0, 2.0, 1.5)


@pytest.mark.parametrize("dtype", [tack.f32, tack.f64])
@pytest.mark.parametrize("function", sorted(_FUNCTIONS))
@pytest.mark.parametrize("inside", [True, False])
def test_points_inside_are_those_of_the_stored_values(dtype, function, inside):
    """The function evaluated where its flag is read keeps the points its stored
    values kept: the same points, positions and fields, bit for bit."""
    if dtype is tack.f64 and not tack.get_default_device()._backend.supports_f64:
        pytest.skip("the device has no f64")              # Metal
    for what, data, center in _datasets(dtype):
        f = _FUNCTIONS[function](center)
        flags = _inside(data if what != "hierarchy" else data.box_set(), f, inside)
        assert flags.dtype == tack.u8, what
        ours = _select_points(data, _inside, (f, inside), None, None, False)
        stored = _select_points(data, _stored_flags, (f, inside), None, None, False)
        assert ours.num_points == stored.num_points, (what, function)
        np.testing.assert_array_equal(ours.positions(), stored.positions())
        for key in stored.fields:
            np.testing.assert_array_equal(tack.arrays.to_host(ours.fields[key].values),
                                          tack.arrays.to_host(stored.fields[key].values))


def test_a_sphere_through_points_keeps_them_inside_and_not_outside():
    """Points at value 0 are inside; inside and outside are every point once."""
    data = td.uniform_grid((5, 5, 5), dtype=tack.f32)
    sphere = td.Sphere((2.0, 2.0, 2.0), 1.0)
    inside = td.extract_points(data, sphere)
    outside = td.extract_points(data, sphere, inside=False)
    assert inside.num_points == 7
    assert inside.num_points + outside.num_points == data.num_points


def _peak(run):
    run()                                              # compiled before it is measured
    tack.sync()
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = run()
    tack.sync()
    peak = tack.memory_info().peak - live
    del out
    tack.sync()
    assert tack.memory_info().live == live
    return peak


def test_entropy_holds_a_count_a_chunk_not_ids_an_entry(monkeypatch):
    """Of a grid of 216,000 cells half of which another piece owns: no flag, id or
    copy an entry, only a few numbers a chunk; weighted, the owned ids."""
    data = td.uniform_grid((61, 61, 61), dtype=tack.f32)
    n = data.num_cells
    marks = np.zeros(n, np.uint8)
    marks[::2] = Ghosts.DUPLICATECELL
    data.ghosts = Ghosts(cells=tack.array(marks, tack.u8))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        np.sin(np.arange(n, dtype=np.float32))))
    peak = _peak(lambda: td.entropy(data, "c"))
    assert peak <= 64 * 1024, peak
    # Through owned_values, with ids stored: about the ids and the values taken.
    monkeypatch.setattr(import_module("tack.dataset.algorithms.entropy"), "_in_place", lambda data, field: None)
    taken = _peak(lambda: td.entropy(data, "c"))
    held = (data.id_dtype.bits // 8 + 4) * (n // 2)              # i64 ids under --ids=i64
    assert held <= taken <= held + 64 * 1024, taken


def test_extract_points_holds_about_its_output():
    """A few points of a grid of 226,981: the call's peak is its output, a byte a
    point and a count a chunk; no value a point."""
    data = td.uniform_grid((61, 61, 61), dtype=tack.f32)
    sphere = td.Sphere((30.0, 30.0, 30.0), 3.0)
    out = td.extract_points(data, sphere)
    kept = out.num_points
    assert 0 < kept < 200
    del out
    peak = _peak(lambda: td.extract_points(data, sphere))
    chunks = -(-data.num_points // 256)
    assert peak <= data.num_points + 8 * chunks + 32 * kept + 64 * 1024, peak


@pytest.mark.parametrize("d", [2, 3])
def test_image_boxes_volumes_are_one_value_a_box(d):
    """``weights="volume"`` of image boxes: each box's measure read at its cells, none
    stored a cell, the values a cell of each box's spacing gave."""
    from test_box_set import hierarchy

    from tack.dataset.algorithms.statistics import _volumes

    boxes = [box for _, box in hierarchy(d)]
    volumes = _volumes(boxes, d)
    assert not isinstance(volumes, tack.Array)
    expected = np.concatenate([np.full(b.num_cells, np.prod(
        np.asarray(b.geometry.values._spacing, np.float64)[:d]).astype(np.float32))
        for b in boxes])
    np.testing.assert_array_equal(tack.arrays.to_host(volumes), expected)
