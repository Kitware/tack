# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A hierarchy kept as a table of boxes (``_box_store``): what reads the table gives what
reading the ``DataSet``s gives, without making them, and an edited box is read as it is."""

import copy
import os

import numpy as np
import pytest
from test_amr_leaves import _DEALS, _FIELDS, _leaf, _octree, _SecondCPU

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


def _tree(kind="image"):
    """A 3D octree's leaves, blocks of 4 cells a side, and the ratios."""
    tree, _ = _octree(3, 4, 2, 3)
    return [[_leaf(tuple(4 * a for a in p), (4, 4, 4), 0.5 ** level, kind)
             for p in sorted(tree[level])] for level in range(3)], (2, 2)


def _completed(world=None, deal=None, second=None):
    """An octree's hierarchy from its leaves, dealt to the ranks, every other one on the
    device ``second``."""
    levels, ratios = _tree()
    if second is not None:
        levels = [[box.to_device(second) if k % 2 else box for k, box in enumerate(given)]
                  for given in levels]
    if world is None:
        return td.AMRDataSet.from_leaves(levels, ratios)
    mine = [[box for k, box in enumerate(given)
             if _DEALS[deal](level, k, world.size) == world.rank]
            for level, given in enumerate(levels)]
    return td.AMRDataSet.from_leaves(mine, ratios, world=world)


def _by_boxes(amr):
    """The same hierarchy of ``DataSet``s, with no table."""
    out = copy.copy(amr)
    out.__dict__ = {k: v for k, v in amr.__dict__.items()
                    if not k.startswith(("_box_set", "_advection", "_probe", "_store"))}
    out.levels = tuple(td.PartitionedDataSet(list(level), amr.world) for level in amr.levels)
    assert store_of(out) is None
    return out


def _check(make):
    """``make()``'s results as it is, and with its boxes in no table: two hierarchies,
    since averaging writes into the one read."""
    _agree(_results(make()), _results(_by_boxes(make())))


def _made(amr):
    return len(amr._store._made)


def _set_arrays(data):
    out = {name: field.values.numpy() for name, field in data.fields.entries()}
    out["cells"], out["points"] = data.ghosts.cells.numpy(), data.ghosts.points.numpy()
    out["positions"] = data.world_positions()
    return out


def _surface(amr, field="c"):
    """A contour's triangles' corners, in an order of their own (a table changes none of
    the values, but nothing promises the order)."""
    mesh = td.contour(amr, field, 0.7)
    x = mesh.world_positions()[mesh.topology.connectivity.numpy()].reshape(-1, 9)
    return x[np.lexsort(x.T)] if len(x) else x


def _results(amr):
    """Everything that reads the table: box sets, a contour of cells, averages."""
    out = {"set": _set_arrays(amr.box_set()), "contour": {"c": _surface(amr)}}
    for level in range(amr.num_levels):
        out[f"level {level}"] = _set_arrays(amr.box_set(level=level))
    options = amr.box_set(fields=("c", "p"), level=0, level_field="level",
                          refined="refined")
    out["options"] = _set_arrays(options)
    for name in ("c", "m", "p"):
        td.average_down(amr, name)
    out["averaged"] = {f"{k} {name}": box.fields[name].values.numpy()
                       for k, (_, box) in enumerate(amr) for name in _FIELDS}
    return out


def _agree(ours, theirs):
    assert ours.keys() == theirs.keys()
    for what in ours:
        assert ours[what].keys() == theirs[what].keys(), what
        for name, values in ours[what].items():
            np.testing.assert_array_equal(values, theirs[what][name], err_msg=f"{what} {name}")


def test_the_table_gives_what_the_boxes_give():
    amr = _completed()
    assert store_of(amr) is not None and _made(amr) == 0
    _check(_completed)


def test_the_filters_make_one_box_at_most():
    amr = _completed()
    amr.box_set()
    amr.box_set(level=1)
    td.contour(amr, "c", 0.7)
    td.average_down(amr, "c")
    assert _made(amr) <= amr.num_levels
    assert len(amr.levels[2]) == len(amr.boxes(2)) and _made(amr) <= amr.num_levels
    said = repr(amr.levels[2])
    assert _made(amr) <= amr.num_levels
    assert said == repr(_by_boxes(amr).levels[2])
    list(amr)
    assert _made(amr) == sum(len(level) for level in amr.levels)
    assert store_of(amr) is not None            # made, not edited


def test_a_box_is_made_once_however_it_is_asked_for():
    amr = _completed()
    level = amr.levels[2]
    one = level[1]
    assert one is level[1] is list(level)[1] is level[:3][1] is level[1 - len(level)]
    assert [box for lv, box in amr if lv == 2] == list(level)
    with pytest.raises(IndexError):
        level[len(level)]
    # A view of the table's array: writing it writes the hierarchy's.
    one.fields["c"].values.fill(5.0)
    first = int(amr._store.level_starts[2]) + 1
    assert (amr._store.one(amr._store.fields[0], first).numpy() == 5.0).all()
    assert store_of(amr) is not None
    _agree({"set": _set_arrays(amr.box_set())}, {"set": _set_arrays(_by_boxes(amr).box_set())})


def _doubled(box, name):
    return td.Field(td.Constant(box), tack.array(box.fields[name].values.numpy() * 2),
                    unit=box.fields[name].unit)


_EDITS = {
    "a field": lambda box: box.fields.__setitem__("c", _doubled(box, "c")),
    "a field's values": lambda box: setattr(box.fields["c"], "values",
                                            _doubled(box, "c").values),
    "marks": lambda box: setattr(box, "ghosts", td.Ghosts(
        cells=tack.full((box.num_cells,), td.Ghosts.DUPLICATECELL, tack.u8),
        points=tack.full((box.num_points,), 0, tack.u8))),
}


@pytest.mark.parametrize("every", [False, True], ids=["one box", "every box"])
@pytest.mark.parametrize("edit", list(_EDITS))
@pytest.mark.parametrize("used", [False, True], ids=["fresh", "used"])
def test_an_edited_box_is_read_as_it_is(edit, every, used):
    def edited():
        amr = _completed()
        if used:
            amr.box_set()
            td.contour(amr, "c", 0.7)
        for box in [box for _, box in amr] if every else [amr.levels[2][1]]:
            _EDITS[edit](box)
        assert store_of(amr) is None
        assert "read box by box" in repr(amr)
        return amr

    _check(edited)
    before, after = _completed().box_set(), edited().box_set()
    name = "c" if edit != "marks" else None
    was, now = [(d.fields[name].values if name else d.ghosts.cells).numpy()
                for d in (before, after)]
    assert not np.array_equal(was, now)         # the edit is read, not the table


def test_what_else_is_replaced_on_a_box_is_seen():
    for name, value in {"origin": (1.0, 0.0, 0.0), "time": 2.0,
                        "global_ids": None}.items():
        amr = _completed()
        box = amr.levels[1][0]
        if name == "global_ids":
            value = td.GlobalIds(cells=tack.arange(box.num_cells, dtype=tack.i64))
        setattr(box, name, value)
        assert store_of(amr) is None, name
    amr = _completed()
    amr.levels[1][0].fields["new"] = _doubled(amr.levels[1][0], "c")
    assert store_of(amr) is None
    amr = _completed()
    del amr.levels[1][0].fields["c"]
    assert store_of(amr) is None


def test_with_field_keeps_the_table():
    amr, other = _completed(), _by_boxes(_completed())

    def twice(hierarchy):
        whole = hierarchy.box_set()
        return td.Field(td.Constant(whole), tack.array(whole.fields["c"].values.numpy() * 2),
                        unit="K")

    for name in ("d", "c"):
        got = amr.with_field(name, twice(amr))
        want = other.with_field(name, twice(other))
        assert store_of(got) is not None and store_of(want) is None
        _agree({"set": _set_arrays(got.box_set())}, {"set": _set_arrays(want.box_set())})
        _agree(_results(got), _results(want))
    assert "d" not in amr.levels[0][0].fields


def test_what_a_table_does_not_hold_keeps_its_boxes():
    def leaves(change=None, kind="image"):
        given, ratios = _tree(kind)
        if change is not None:
            change(given[-1][0])
        return td.AMRDataSet.from_leaves(given, ratios)

    assert store_of(leaves()) is not None
    assert store_of(leaves(kind="rectilinear")) is None
    assert store_of(leaves(lambda box: setattr(box, "global_ids", td.GlobalIds(
        cells=tack.arange(box.num_cells, dtype=tack.i64))))) is None
    # A hierarchy made of DataSets has them already.
    assert store_of(td.AMRDataSet([[_leaf((0, 0), (4, 4), 1.0)]], ())) is None


def test_a_table_on_two_devices():
    second = dispatch.as_device(_SecondCPU())
    amr, one = _completed(second=second), _completed()
    assert len(store_of(amr).devices) == 2
    td.average_down(amr, "c")
    td.average_down(one, "c")
    assert _made(amr) <= 1
    for (_, box), (_, other) in zip(amr, one):
        for name in _FIELDS:
            np.testing.assert_array_equal(box.fields[name].values.numpy(),
                                          other.fields[name].values.numpy())
        np.testing.assert_array_equal(box.ghosts.cells.numpy(), other.ghosts.cells.numpy())
    assert {box.device for _, box in amr} == set(store_of(amr).devices)


# -- over MPI ranks ---------------------------------------------------------------------

def check_ranks(world):
    """On every rank, for each deal of the leaves: the table's results are the boxes', also
    where only one rank's boxes are read one by one, since it edited one."""
    for deal in _DEALS:
        def edited(deal=deal):
            amr = _completed(world, deal)
            if world.rank == world.size - 1 and any(len(level) for level in amr.levels):
                _EDITS["a field"](next(box for _, box in amr))
                assert store_of(amr) is None
            return amr

        amr = _completed(world, deal)
        assert (store_of(amr) is not None) == any(len(level) for level in amr.levels), deal
        _check(lambda deal=deal: _completed(world, deal))
        _check(edited)


def test_one_process_is_a_world_of_one():
    check_ranks(tc.World())


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_read_their_tables(mpiexec, ranks):
    run = mpiexec(ranks, os.path.join(os.path.dirname(__file__), "_amr_box_store_mpi.py"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("ok") == ranks
