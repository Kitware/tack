# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``clip`` and ``isovolume`` of an AMR hierarchy, read box by box and counted by
batches (``_clip_box_set``; ``docs/design/plans/amr-filters-memory.md``, D3): the
output of the structured clip that stores every cell's case and counts, and of the
two whole clips, bit for bit and in its order -- cells, connectivity, points, fields,
ghost marks and id types -- in working memory of about the output's size."""

import gc
import importlib
import os

import numpy as np
import pytest
from test_amr import amr_of, image
from test_box_set import hierarchy, layout, pytest_generate_tests  # noqa: F401

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

box_set = importlib.import_module("tack.dataset.algorithms._clip_box_set")
isovolume_module = importlib.import_module("tack.dataset.algorithms.isovolume")

pytestmark = pytest.mark.quick

#: The cuts, by name: field clips either way, a plane, a ranged field, a sphere's
#: inside (an implicit function's range, open below), a range thin against the cells.
CUTS = {
    "field": lambda a, **k: td.clip(a, "p", 1.2, **k),
    "field-inside": lambda a, **k: td.clip(a, "p", 1.2, inside=True, **k),
    "plane": lambda a, **k: td.clip(a, td.implicit.Plane((1.6, 1.1, 0.7), (0.3, 1.0, 0.2)),
                                    **k),
    "range": lambda a, **k: td.isovolume(a, "p", 0.9, 1.7, **k),
    "sphere": lambda a, **k: td.isovolume(a, td.implicit.Sphere((2.0, 2.0, 1.0), 1.5), -1e30,
                                          0.0, **k),
    "thin": lambda a, **k: td.isovolume(a, "p", 1.0, 1.01, **k),
    "nothing": lambda a, **k: td.isovolume(a, "p", 50.0, 60.0, **k),
}


def _before(run, *args, **kwargs):
    """``run(*args, **kwargs)`` as the structured clip and the two whole clips make it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(box_set, "_BOX_SETS", False)
        patch.setattr(isovolume_module, "_ABOVE", False)
        return run(*args, **kwargs)


def _arrays(out):
    if hasattr(out, "partitions"):
        out = out.partitions[0]
    t = out.topology
    found = {"types": t.types.numpy(), "offsets": t.offsets.numpy(),
             "connectivity": t.connectivity.numpy(), "positions": out.positions(),
             "ids": str(t.id_dtype), "lost": repr(out._ghosts_lost)}
    for name in out.fields:
        found[f"field {name}"] = out.fields[name].values.numpy()
    if out.ghosts is not None:
        for kind in ("cells", "points"):
            if getattr(out.ghosts, kind) is not None:
                found[f"ghost {kind}"] = getattr(out.ghosts, kind).numpy()
    return found


def assert_same(ours, theirs):
    """The two outputs' arrays alike: types, shapes and bytes."""
    a, b = _arrays(ours), _arrays(theirs)
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], str):
            assert a[key] == b[key], key
        else:
            assert (a[key].dtype, a[key].shape) == (b[key].dtype, b[key].shape), key
            assert a[key].tobytes() == b[key].tobytes(), key


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("cut", list(CUTS))
@pytest.mark.parametrize("kw", [{}, {"fields": ["c"]}, {"fields": []},
                                {"level_field": True}, {"level": 1, "fields": ["v"]}],
                         ids=["all", "c", "none", "levels", "level-1"])
def test_a_hierarchys_cut_is_the_stored_cases_bit_for_bit(d, cut, kw):
    """Of every layout of the boxes' values (views, tables, grown arrays), of every
    level or one, each cell's level or not, whatever fields are carried."""
    amr = hierarchy(d)
    ours = CUTS[cut](amr, **kw)
    assert (ours.num_cells > 0) == (cut != "nothing")
    assert_same(ours, _before(CUTS[cut], amr, **kw))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("cut", list(CUTS))
@pytest.mark.parametrize("by_points, batch, chunk", [
    (True, 3, None), (False, 3, 7), (False, 64, 5), (True, 64, None), (False, None, None)],
    ids=["points-3", "sorted-3", "sorted-64", "points-64", "sorted"])
def test_every_numbering_and_batch_size_gives_the_same_bits(d, cut, by_points, batch, chunk):
    """Points numbered by every point's marks or by sorting the slots used (in one
    chunk or many), boxes in batches of 3 (several a box, the last short), 64 (a GPU's)
    or 256 (the CPU's)."""
    make = hierarchy
    amr = make(d)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(box_set, "_BY_POINTS", by_points)
        patch.setattr(box_set, "_BATCH", batch)
        if chunk is not None:
            patch.setattr(box_set, "_SORT_CHUNK", chunk)
        ours = CUTS[cut](amr)
    assert_same(ours, _before(CUTS[cut], amr))


def _hidden(d, nan=False):
    """``test_box_set``'s hierarchy, a fifth of each box's cells hidden; with ``nan``,
    some point values NaN."""
    from test_box_set import SPECS, _with_vectors

    levels = []
    for lv, (level, h) in enumerate(zip(SPECS[d], (1.0, 0.5, 0.25))):
        boxes = []
        for k, (lo, cells) in enumerate(level):
            box = _with_vectors(image(lo, cells, h))
            rng = np.random.default_rng(100 * lv + k)
            box.ghosts = Ghosts(cells=tack.array(np.where(
                rng.random(box.num_cells) < 0.2, Ghosts.HIDDENCELL, 0).astype(np.uint8)))
            if nan:
                p = box.fields["p"].values.numpy().copy()
                p[rng.random(p.shape[0]) < 0.05] = np.nan
                box.fields["p"] = td.Field(td.H1(box), tack.array(p))
            boxes.append(box)
        levels.append(boxes)
    return amr_of(levels, [2, 2])


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("cut", list(CUTS))
def test_hidden_cells_and_nans_alike(d, nan, cut):
    amr = _hidden(d, nan)
    for kw in ({}, {"level_field": True}):
        assert_same(CUTS[cut](amr, **kw), _before(CUTS[cut], amr, **kw))


def test_the_lower_clip_leaves_out_the_cells_above_the_range():
    """Of a box set, the lower clip of a range leaves out the cells the upper clip
    drops whole; the upper clip of what is left is the two whole clips'."""
    from tack.dataset.algorithms.clip import _clip

    make = hierarchy
    data = make(3).box_set()
    whole = td.clip(data, "p", 0.9)
    part = _clip(data, "p", 0.9, False, None, above=1.7)
    assert 0 < part.num_cells < whole.num_cells
    assert part.num_points < whole.num_points
    assert_same(td.clip(part, "p", 1.7, inside=True), td.clip(whole, "p", 1.7, inside=True))


def test_a_lower_clip_too_large_for_i32_ids_is_made_whole(monkeypatch):
    """Where the whole lower clip's ids would be i64 but the part's i32, the part is
    not made: the upper clip of it would have narrower ids than the two whole clips."""
    from tack.dataset.algorithms.clip import _clip

    make = hierarchy
    data = make(3).box_set()
    whole = td.clip(data, "p", 0.9)
    monkeypatch.setattr(box_set, "_widens", lambda odt, cells: True)
    assert_same(_clip(data, "p", 0.9, False, None, above=1.7), whole)
    assert_same(td.isovolume(make(3), "p", 0.9, 1.7),
                _before(td.isovolume, make(3), "p", 0.9, 1.7))


def _large(n=24, fields=3):
    """Three levels (ratio 2) of four by two by one ``n``-cell cubes, each level's in
    the middle of the one below, sibling boxes sharing faces; ``fields`` f32 cell
    fields. A level's domain is ``(4n, 2n, n)`` cells of its own spacing at level 0."""
    rng = np.random.default_rng(5)
    levels = []
    for level, lo in ((0, (0, 0, 0)), (1, (2 * n, n, n // 2)), (2, (6 * n, 3 * n, 3 * n // 2))):
        boxes = []
        for k in range(4):
            for j in range(2):
                box = image((lo[0] + k * n, lo[1] + j * n, lo[2]), (n, n, n), 1.0 / 2 ** level)
                for f in range(fields):
                    box.fields[f"f{f}"] = td.Field(td.Constant(box), tack.array(
                        rng.random(box.num_cells).astype(np.float32)))
                boxes.append(box)
        levels.append(boxes)
    return amr_of(levels, [2, 2])


def _peak(run):
    """``run()``'s output and the bytes it allocated beyond what was live, at its
    peak and held by the output."""
    run()                                              # compiled before it is measured
    gc.collect()
    tack.sync()
    live = tack.memory_info().live
    tack.reset_peak_memory()
    out = run()
    tack.sync()
    return out, tack.memory_info().peak - live, tack.memory_info().live - live


@pytest.mark.parametrize("cut", ["sphere", "plane"])
def test_working_memory_is_about_the_output(cut):
    """A ball's isovolume holds the range's values (four bytes a point) and about its
    output; a half-space's clip its output and its points' interpolation map. The
    stored cases' and the two whole clips' need far more."""
    amr = _large()
    points = sum(box.num_points for _, box in amr)
    if cut == "sphere":
        def run():
            return td.isovolume(amr, td.implicit.Sphere((48.0, 24.0, 12.0), 5.0), -1e30, 0.0)
    else:
        def run():
            return td.clip(amr, td.implicit.Plane((48.0, 24.0, 12.0), (1.0, 0.0, 0.0)), 0.0)
    out, peak, output = _peak(run)
    assert 0 < out.num_cells
    if cut == "sphere":
        assert peak <= 4 * points + 3 * output + (1 << 20), (peak, output)
    else:
        assert peak <= 1.3 * output + (1 << 20), (peak, output)
    del out
    _, before, _ = _before(_peak, run)
    assert peak < (before / 4 if cut == "sphere" else before), (peak, before)


def test_cuts_over_mpi_ranks_are_the_stored_cases_bit_for_bit(mpiexec):
    """Over 2 and 3 ranks, a rank holding no boxes among the cases
    (``_clip_box_set_mpi.py``)."""
    from tack.runtime.dispatch import get_backend

    script = os.path.join(os.path.dirname(__file__), "_clip_box_set_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script, get_backend().name)
        assert run.returncode == 0 and run.stdout.count("ok:") == 2, run.stdout + run.stderr
