# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``AMRDataSet.from_arrays``: a hierarchy of one array a field is the one the same boxes'
``DataSet``s make, through the constructor or, of leaves alone, ``from_leaves``."""

import os

import numpy as np
import pytest
from test_amr_box_store import _agree, _by_boxes, _made, _results, _tree
from test_amr_leaves import _DEALS, _EXTENSIVE, _FIELDS, _NESTED, _leaf, _SecondCPU, _stripped
from test_amr_leaves import _made as _boxes_of

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset._box_store import store_of
from tack.runtime import dispatch

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


_KINDS = {"m": _EXTENSIVE, "n": _EXTENSIVE}
_KEYS = {name: (name, td.H1) if name == "p" else name for name in _FIELDS}
_LIKE = _leaf((0, 0), (1, 1), 1.0)              # the fields' element types


def _arrays(levels, d, device=None):
    """What ``from_arrays`` takes of ``levels``' boxes."""
    boxes = [np.array([(b.topology.offset, np.add(b.topology.offset, b.topology.point_dims) - 1)
                       for b in given], np.int64).reshape(-1, 2, d) for given in levels]
    every = [box for given in levels for box in given]
    fields = {}
    for name in _FIELDS:
        like = _LIKE.fields[name].values
        parts = [box.fields[name].values.numpy() for box in every]
        whole = np.concatenate(parts) if parts else like.numpy()[:0]
        fields[_KEYS[name]] = tack.array(whole, like.dtype, device=device)
    return boxes, fields


def _from_arrays(levels, ratios, d, **kwargs):
    boxes, fields = _arrays(levels, d)
    return td.AMRDataSet.from_arrays(boxes, fields, (1.0,) * d, ratios=ratios, dtype=tack.f64,
                                     units={"c": "K"}, kinds=_KINDS, **kwargs)


def _same_boxes(ours, theirs):
    assert ours.num_levels == theirs.num_levels and ours.ratios == theirs.ratios
    assert ours.domain == theirs.domain and ours.dimension == theirs.dimension
    for level in range(ours.num_levels):
        np.testing.assert_array_equal(ours.boxes(level), theirs.boxes(level))
        np.testing.assert_array_equal(ours.added(level), theirs.added(level))
        assert len(ours.levels[level]) == len(theirs.levels[level])
    for (_, box), (_, other) in zip(ours, theirs):
        assert box.topology.point_dims == other.topology.point_dims
        assert box.topology.offset == other.topology.offset
        assert box.topology.id_dtype == other.topology.id_dtype
        assert box.dtype == other.dtype and box._frame() == other._frame()
        np.testing.assert_array_equal(box.world_positions(), other.world_positions())
        assert [n for n, _ in box.fields.entries()] == [n for n, _ in other.fields.entries()]
        for (name, field), (_, wanted) in zip(box.fields.entries(), other.fields.entries()):
            assert type(field.space) is type(wanted.space), name
            assert (field.unit, field.kind) == (wanted.unit, wanted.kind), name
            assert field.values.dtype == wanted.values.dtype, name
            np.testing.assert_array_equal(field.values.numpy(), wanted.values.numpy(), name)
        for on in ("cells", "points"):
            np.testing.assert_array_equal(getattr(box.ghosts, on).numpy(),
                                          getattr(other.ghosts, on).numpy())


@pytest.mark.parametrize("case", list(_NESTED))
def test_a_nested_hierarchy_is_the_constructors(case):
    boxes, ratios = _NESTED[case]
    d = len(boxes[0][0][0])

    def ours():
        return _from_arrays(_boxes_of(boxes, ratios), ratios, d)

    amr = ours()
    assert store_of(amr) is not None and _made(amr) == 0
    _same_boxes(amr, td.AMRDataSet(_boxes_of(boxes, ratios), ratios))
    if d == 3:
        _agree(_results(ours()), _results(_by_boxes(ours())))


@pytest.mark.parametrize("case", ["octree", *_NESTED])
def test_leaves_are_completed_as_from_leaves_completes_them(case):
    if case == "octree":
        (levels, ratios), d = _tree(), 3
    else:
        given, ratios = _NESTED[case]
        levels, d = _boxes_of(_stripped(given, ratios), ratios), len(given[0][0][0])
    amr = _from_arrays(levels, ratios, d, leaves=True)
    assert store_of(amr) is not None and _made(amr) <= 1
    assert any(amr.added(level).any() for level in range(amr.num_levels))
    _same_boxes(amr, td.AMRDataSet.from_leaves(levels, ratios))
    if d == 3:
        _agree(_results(_from_arrays(levels, ratios, d, leaves=True)),
               _results(td.AMRDataSet.from_leaves(levels, ratios)))


def _two(**kwargs):
    """Two blocks of 2 x 3 x 4 cells side by side, and a finer one of their size."""
    block = np.array([2, 3, 4])
    lo = [np.array([[0, 0, 0], [2, 0, 0]]), np.array([[2, 0, 2]])]
    boxes = [np.stack([at, at + block], 1) for at in lo]
    given = {"spacing": (0.5, 0.25, 1.0), "ratios": (2,), **kwargs}
    fields = given.pop("fields", {"a": tack.array(np.arange(72.0, dtype=np.float32))})
    return td.AMRDataSet.from_arrays(given.pop("boxes", boxes), fields, **given)


@pytest.mark.parametrize("leaves", [False, True])
def test_the_arrays_are_shared(leaves):
    """Of leaves with nothing missing too."""
    whole = tack.array(np.arange(72.0).reshape(3, 4, 3, 2))     # blocks as Athena++ stores them
    amr = _two(fields={"a": whole}, leaves=leaves)
    box = amr.levels[0][1]
    assert box.fields["a"].values.numpy()[0] == 24.0
    whole.fill(7.0)
    assert (box.fields["a"].values.numpy() == 7.0).all()
    assert (amr.box_set().fields["a"].values.numpy() == 7.0).all()
    assert store_of(amr) is not None


def test_completing_leaves_leaves_the_arrays_alone():
    levels, ratios = _tree()
    boxes, fields = _arrays(levels, 3)
    before = {key: values.numpy().copy() for key, values in fields.items()}
    amr = td.AMRDataSet.from_arrays(boxes, fields, (1.0,) * 3, ratios=ratios, leaves=True)
    amr.levels[2][0].fields["c"].values.fill(-1.0)
    for key, values in fields.items():
        np.testing.assert_array_equal(values.numpy(), before[key])


def test_arrays_that_are_not_one_buffer_are_copied():
    x, y = (tack.array(np.arange(72.0) + k) for k in (0, 100))
    amr = _two(fields={"v": tack.soa(x, y), "x": tack.arrays.ExtractComponent(tack.soa(x, y), 1),
                       "i": tack.arrays.ConstantArray(3, 72)})
    box = amr.levels[1][0]
    assert store_of(amr) is not None
    np.testing.assert_array_equal(box.fields["v"].values.numpy(),
                                  np.stack([np.arange(48, 72.0), np.arange(148, 172.0)], 1))
    np.testing.assert_array_equal(box.fields["x"].values.numpy(), np.arange(148, 172.0))
    np.testing.assert_array_equal(box.fields["i"].values.numpy(), 3)


def test_where_and_when_it_is():
    far = (4.0e6, 5.0e5, 0.0)
    amr = _two(origin=far, unit="m", time=2.5, time_unit="s", dtype=tack.f32,
               units={"a": "km/s"})
    box = amr.levels[1][0]
    assert box.origin == far and box.unit == "m" and (box.time, box.time_unit) == (2.5, "s")
    assert box.dtype == tack.f32 and box.fields["a"].unit == "km/s"
    # Single precision keeps a quarter of a metre 4000 km out.
    np.testing.assert_array_equal(box.world_positions()[:2],
                                  np.add(far, [[0.5, 0, 1.0], [0.75, 0, 1.0]]))
    assert amr.box_set().origin == far


def test_a_name_on_cells_and_on_points():
    n = 3 * 3 * 4 * 5
    amr = _two(fields={"a": tack.zeros(72), ("a", td.H1): tack.ones(n)},
               units={("a", td.H1): "m", ("a", td.Constant): "s"})
    box = amr.levels[0][0]
    assert box.fields["a", td.H1].unit == "m" and box.fields["a", td.Constant].unit == "s"
    assert box.fields["a", td.H1].values.numpy().sum() == 60
    assert _two(fields={"a": tack.zeros(72), ("a", td.H1): tack.ones(n)},
                units={"a": "m"}).levels[0][0].fields["a", td.H1].unit == "m"


@pytest.mark.parametrize("d", [1, 2])
def test_fewer_dimensions(d):
    """Boxes of two or three axes; no level 1; no fields."""
    boxes = np.array([[[0] * d, [4] * d]])
    amr = td.AMRDataSet.from_arrays([boxes, []], {}, 0.5 if d == 1 else (0.5, 0.25), ratios=[2])
    assert amr.dimension == d and len(amr.boxes(1)) == 0
    again = td.AMRDataSet.from_arrays([amr.boxes(0), amr.boxes(1)], {}, (0.5, 0.25)[:d],
                                      ratios=amr.ratios)
    _same_boxes(amr, again)
    want = td.uniform_grid((5,) * d, spacing=(0.5, 0.25)[:d]).world_positions()
    np.testing.assert_array_equal(amr.levels[0][0].world_positions(), want)


def _refusals():
    one = [np.array([[[0, 0, 0], [2, 3, 4]]])]
    a = {"a": tack.zeros(24)}
    second = dispatch.as_device(_SecondCPU())
    return {
        "a value each": (ValueError, "72 cells", {"fields": {"a": tack.zeros(71)}}),
        "points as cells": (ValueError, r"td\.H1", {"fields": {"a": tack.zeros(180)}}),
        "a host array": (TypeError, "ndarray", {"fields": {"a": np.zeros(72)}}),
        "a space": (TypeError, "td.Constant", {"fields": {("a", td.L2): tack.zeros(72)}}),
        "a field twice": (ValueError, "two fields", {
            "fields": {"a": tack.zeros(72), ("a", td.Constant): tack.zeros(72)}}),
        "a unit of nothing": (KeyError, "units names 'b'", {"units": {"b": "m"}}),
        "a kind of another unit": (ValueError, "field 'a'", {"kinds": {"a": "Pressure"},
                                                            "units": {"a": "m"}}),
        "a box with no cells": (ValueError, "no cells", {
            "boxes": [np.array([[[0, 0, 0], [2, 0, 4]]])], "ratios": ()}),
        "boxes of floats": (ValueError, "integer array", {
            "boxes": [one[0].astype(float)], "fields": a, "ratios": ()}),
        "boxes past the spacing": (ValueError, "extend along an axis", {
            "boxes": one, "fields": a, "ratios": (), "spacing": (1.0, 1.0)}),
        "no boxes": (ValueError, "needs a box", {"boxes": [[]], "fields": {}, "ratios": ()}),
        "no levels": (ValueError, "at least one level", {"boxes": [], "ratios": ()}),
        "no ratio": (ValueError, "ratios", {"ratios": ()}),
        "a spacing of zero": (ValueError, "positive", {"spacing": (1.0, 0.0, 1.0)}),
        "no origin": (ValueError, "origin", {"origin": (1.0,)}),
        "overlapping boxes": (ValueError, "overlap", {
            "boxes": [np.repeat(one[0], 3, axis=0)], "ratios": ()}),
        "not nested": (ValueError, "nested", {
            "boxes": [one[0], one[0] + 10], "fields": {"a": tack.zeros(48)}}),
        "two devices": (ValueError, "device", {
            "fields": {"a": tack.zeros(72), "b": tack.zeros(72, device=second)}}),
        "another device": (ValueError, "device", {"device": second}),
        "an extensive point field": (ValueError, "extensive point field", {
            "boxes": [[], one[0] * 2], "fields": {("a", td.H1): tack.zeros(5 * 7 * 9)},
            "kinds": {"a": _EXTENSIVE}, "leaves": True}),
    }


@pytest.mark.parametrize("what", list(_refusals()))
def test_what_it_refuses(what):
    error, match, given = _refusals()[what]
    with pytest.raises(error, match=match):
        _two(**given)


def test_it_is_on_the_arrays_device():
    second = dispatch.as_device(_SecondCPU())
    amr = _two(fields={"a": tack.zeros(72, device=second)})
    assert store_of(amr).devices == [second]
    assert amr.levels[0][0].device == second and amr.box_set().device == second
    assert _two(fields={}, device=second).levels[0][0].device == second


# -- over MPI ranks ---------------------------------------------------------------------

def check_ranks(world):
    """On every rank, for each deal of the leaves: what ``from_leaves`` makes of this
    rank's; and refused alike on every rank where one gives something else."""
    levels, ratios = _tree()
    for deal in _DEALS:
        mine = [[box for k, box in enumerate(given)
                 if _DEALS[deal](level, k, world.size) == world.rank]
                for level, given in enumerate(levels)]

        def ours(mine=mine):
            return _from_arrays(mine, ratios, 3, leaves=True, world=world)

        def theirs(mine=mine):
            return td.AMRDataSet.from_leaves(mine, ratios, world=world)

        amr = ours()
        assert (store_of(amr) is not None) == any(len(level) for level in amr.levels), deal
        _same_boxes(amr, theirs())
        _agree(_results(ours()), _results(theirs()))
        # The completed hierarchy given whole: the constructor's.
        whole = [list(level) for level in theirs().levels]
        again = _from_arrays(whole, ratios, 3, world=world)
        assert not any(again.added(level).any() for level in range(3))
        _same_boxes(again, td.AMRDataSet(whole, ratios, world=world))
        _agree(_results(again), _results(td.AMRDataSet(whole, ratios, world=world)))
    if world.size == 1:
        return
    boxes, fields = _arrays(mine, 3)
    last = world.rank == world.size - 1
    for match, change in {
            "same spacing": {"spacing": (2.0,) * 3},
            "same fields": {"units": {"c": "m"}},
            "values; this rank's": {"fields": {"c": tack.zeros(1)}}}.items():
        given = {"boxes": boxes, "fields": fields, "spacing": (1.0,) * 3, "ratios": ratios}
        with pytest.raises(ValueError, match=match):
            td.AMRDataSet.from_arrays(**{**given, **(change if last else {})}, world=world)


def test_one_process_is_a_world_of_one():
    check_ranks(tc.World())


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_give_their_arrays(mpiexec, ranks):
    run = mpiexec(ranks, os.path.join(os.path.dirname(__file__), "_amr_from_arrays_mpi.py"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("ok") == ranks
