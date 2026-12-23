# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A box's neighbours read in place (``tack.dataset._neighbours``, the AMR memory
plan's D5): at every entry of every box grown by ghost layers, the reader gives what
``ghost_cells`` fills there -- the box's own value, a sibling's, the coarser level's
by injection or linear weights, hidden where nothing holds it or its source is
hidden -- bit for bit, with its position; ``finite_differences`` of a hierarchy reads
its stencils so, and its peak is its output and tables a box."""

import importlib

import numpy as np
import pytest
from test_amr import amr_of, image
from test_amr_fluxes import _hidden_hierarchy, _nested

import tack
import tack.dataset as td

pytestmark = pytest.mark.quick

fd = importlib.import_module("tack.dataset.algorithms.finite_differences")

#: Three levels, ratio 2, in 2D and 3D (``test_box_set``'s), with cells and points
#: hidden by position in some boxes.
_SPECS = {
    2: [[((0, 0), (4, 8)), ((4, 0), (4, 8))],
        [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
        [((6, 6), (4, 4))]],
    3: [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
        [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2)), ((2, 2, 4), (2, 2, 2))],
        [((6, 6, 6), (4, 2, 2))]],
}


def _has_f64():
    return tack.get_default_device()._backend.supports_f64


def _skip_without_f64(name):
    """Skip a test of an f64 field where the default device has no f64 (Metal)."""
    if name.endswith("64") and not _has_f64():
        pytest.skip("the device has no f64")


def _fields(box, hide):
    """``box`` with an f64 point field ``p64`` and an f64 cell field ``c64`` (where
    the default device has f64), an integer cell field ``ci`` and a vector point
    field ``v``; with ``hide``, some cells and points hidden by position, so every
    box holding one marks it alike."""
    x = box.positions()
    c = td.cell_centers(box).values.numpy().reshape(-1, 3)
    if _has_f64():
        box.fields["p64"] = td.Field(td.H1(box), tack.array(np.sin(x[:, 0]) * x[:, 1] ** 2
                                                             + x[:, 2], tack.f64))
        box.fields["c64"] = td.Field(td.Constant(box), tack.array(np.cos(c[:, 1]) * c[:, 0]
                                                                  + c[:, 2] ** 3, tack.f64))
    box.fields["ci"] = td.Field(td.Constant(box), tack.array(
        (np.floor(c[:, 0] * 7 + c[:, 1] * 3) % 11).astype(np.int32)))
    v = np.stack([-x[:, 1], x[:, 0], 0.5 * x[:, 0] + 0.25], axis=1).astype(np.float32)
    box.fields["v"] = td.Field(td.H1(box), tack.array(v, tack.vec3()))
    if hide:
        hp = (np.round(x[:, 0] * 8) * 7 + np.round(x[:, 1] * 8) * 3 + np.round(x[:, 2] * 8)) % 9
        hc = (np.round(c[:, 0] * 8) * 5 + np.round(c[:, 1] * 8)) % 7
        box.ghosts = td.Ghosts(
            cells=tack.array(((hc == 0) * td.Ghosts.HIDDENCELL).astype(np.uint8), tack.u8),
            points=tack.array(((hp == 0) * td.Ghosts.HIDDENPOINT).astype(np.uint8), tack.u8))
    return box


def _hierarchy(case):
    if case in ("2d", "3d", "hidden 3d"):
        d = 2 if case == "2d" else 3
        levels = [[_fields(image(lo, cells, h), case.startswith("hidden"))
                   for lo, cells in level]
                  for level, h in zip(_SPECS[d], (1.0, 0.5, 0.25))]
        return amr_of(levels, [2, 2])
    if case == "ratio 4":
        whole = _nested("ratio 4")
    else:                                   # "hidden 2d": a third of the cells hidden
        whole = _hidden_hierarchy()
    return amr_of([[_fields(box, False) for box in level] for level in whole.levels],
                  whole.ratios)


_CASES = ["2d", "3d", "hidden 3d", "ratio 4", "hidden 2d"]


@tack.kernel
def _every_entry(where, starts, nboxes, values, hidden, positions):
    # Each entry of each box's grown grid: what the stencils read there.
    for e in range(values.shape[0]):
        lo = 0
        hi = nboxes - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= e:
                lo = mid
            else:
                hi = mid - 1
        b = lo
        local = e - starts[b]
        nx = where.grown[3 * b]
        ny = where.grown[3 * b + 1]
        q = [local % nx, (local // nx) % ny, local // (nx * ny)]
        values[e] = where.value(b, q)
        hidden[e] = where.hidden(b, q)
        positions[e] = where.position(b, q)


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("name", ["p", "c", "p64", "c64", "ci", "v"])
@pytest.mark.parametrize("layers", [1, 2])
def test_the_reader_gives_what_ghost_cells_fills(case, name, layers):
    """At every entry of every box grown by ``layers`` (its own, and its ghosts), the
    reader's value is the grown box set's (``amr.box_set(layers=n)``, which
    ``ghost_cells`` fills) where that is not hidden, its hidden mark is the grown
    set's, and its position the grown set's point or cell centre, bit for bit."""
    _skip_without_f64(name)
    amr = _hierarchy(case)
    own = amr.box_set([name])
    grown = amr.box_set([name], layers=layers)
    points = name in ("p", "p64", "v")
    kind = "points" if points else "cells"
    dtype = own.dtype
    where, width = fd._hierarchy_reading(amr, own, name, kind, layers, dtype)
    ext = where[0]
    sizes = np.prod(np.asarray(ext.grown.numpy()).reshape(-1, 3), axis=1)
    n = int(sizes.sum())
    assert n == (grown.num_points if points else grown.num_cells)
    starts = tack.array(np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64))
    expected = grown.fields[name].values.numpy().reshape(n, -1).astype(dtype.numpy_dtype)
    marks = getattr(grown.ghosts, kind).numpy()
    bit = td.Ghosts.HIDDENPOINT if points else td.Ghosts.HIDDENCELL
    hidden = (marks & bit) != 0
    centres = (grown.positions() if points
               else td.cell_centers(grown).values.numpy().reshape(-1, 3))
    for comp, reader in enumerate(where):
        values = tack.empty((n,), dtype)
        flags = tack.empty((n,), tack.i32)
        at = tack.empty((n,), tack.vec3(dtype))
        _every_entry(reader, starts, len(sizes), values, flags, at)
        np.testing.assert_array_equal(flags.numpy() != 0, hidden)
        np.testing.assert_array_equal(values.numpy()[~hidden], expected[~hidden, comp])
        np.testing.assert_array_equal(at.numpy().reshape(-1, 3), centres)
    if case.startswith("hidden"):
        assert hidden.any() and not hidden.all()


@pytest.mark.parametrize("case", ["hidden 3d", "ratio 4", "hidden 2d"])
@pytest.mark.parametrize("name", ["p", "c", "p64", "c64", "ci"])
@pytest.mark.parametrize("order, derivative", [(2, 1), (2, 2), (4, 1), (6, 1)])
def test_finite_differences_are_the_grown_boxes(case, name, order, derivative):
    """``finite_differences`` of hierarchies with hidden cells and points, ratio 4, f64
    and integer fields: each box's own points (cells) as the box grown by
    ``ghost_cells`` gives them, bit for bit (``test_box_set``'s test, on more)."""
    _skip_without_f64(name)
    amr = _hierarchy(case)
    d = amr.dimension
    ours = td.finite_differences(amr, name, order=order, derivative=derivative)
    points = name in ("p", "p64")
    grown = td.ghost_cells(amr, order // 2)
    expected = []
    for level in range(amr.num_levels):
        boxes = amr.boxes(level)
        for k, gbox in enumerate(grown.levels[level]):
            lo, hi = boxes[k]
            elo = grown._extents[level][k][0]
            theirs = td.finite_differences(gbox, name, order=order,
                                           derivative=derivative).values.numpy()
            extra = 1 if points else 0
            gdims = [n + extra if a < d else 1 for a, n in
                     enumerate(grown._extents[level][k][1] - elo)]
            odims = [n + extra if a < d else 1 for a, n in enumerate(hi - lo)]
            shift = [int(lo[a] - elo[a]) if a < d else 0 for a in range(3)]
            kk, jj, ii = np.meshgrid(*(np.arange(n) for n in odims[::-1]), indexing="ij")
            at = ((ii.reshape(-1) + shift[0]) + gdims[0] * ((jj.reshape(-1) + shift[1])
                                                            + gdims[1] * (kk.reshape(-1)
                                                                          + shift[2])))
            expected.append(theirs[at])
    np.testing.assert_array_equal(ours.values.numpy(), np.concatenate(expected))


def _many_boxes(n=8, cells=8):
    """A root of ``n**3`` boxes of ``cells**3`` cells and a level of boxes refining
    the middle eighth, ratio 2: many small boxes, as AMR-Wind's are."""
    root, fine = [], []
    for k in range(n):
        for j in range(n):
            for i in range(n):
                root.append(image((i * cells, j * cells, k * cells), (cells,) * 3, 1.0))
    half = n // 2
    for k in range(half):
        for j in range(half):
            for i in range(half):
                lo = tuple((n // 4 + a) * cells * 2 for a in (i, j, k))
                fine.append(image(lo, (cells * 2,) * 3, 0.5))
    return amr_of([root, fine], [2])


@pytest.mark.parametrize("name", ["c", "p"])
def test_finite_differences_of_many_boxes_cost_their_output(name):
    """No grown box set: past the first call (the box set, the box table), the peak of
    ``finite_differences`` is its output and small tables a box, not a ghost layer's
    copy of the field and its bookkeeping (2.9 GB a rank on AMR-Wind, for a 550 MB
    result). The tables (each box's siblings by region of its grown extent, its
    images, its places) are a kilobyte or so a box."""
    amr = _many_boxes()
    td.finite_differences(amr, name)                     # the box set and table, kept
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = td.finite_differences(amr, name)
    peak = tack.memory_info().peak - live
    output = out.values.nbytes
    nboxes = sum(len(level) for level in amr.levels)
    assert peak <= output + 2048 * nboxes + 64 * 1024, (peak, output, nboxes)
