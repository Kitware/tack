# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A hierarchy kept as a table of boxes (``_box_store``): what reads the table gives what
reading the ``DataSet``s gives, without making them, and an edited box is read as it is."""

import copy
import gc
import os
import weakref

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


def _check(make, layers=()):
    """``make()``'s results as it is, and with its boxes in no table: two hierarchies,
    since averaging writes into the one read. ``layers``: the ghost layers to grow."""
    _agree(_results(make(), layers), _results(_by_boxes(make()), layers))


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


def _box_arrays(amr):
    out = {}
    for k, (level, box) in enumerate(amr):
        at = f"{level} {k}"
        out[f"{at} offset"] = np.array([box.topology.offset, box.topology.point_dims])
        out[f"{at} positions"] = box.world_positions()
        out[f"{at} cells"] = box.ghosts.cells.numpy()
        out[f"{at} points"] = box.ghosts.points.numpy()
        out[f"{at} frame"] = np.array([repr((box.unit, box.time, box.time_unit, box.dtype,
                                             box.id_dtype))])
        for name, field in box.fields.entries():
            out[f"{at} {name}"] = field.values.numpy()
            out[f"{at} {name}'s"] = np.array([f"{field.space!r} {field.unit}"])
    return out


def _double(amr, name):
    """Every value of a field the boxes own twice what it was, their ghosts' left as
    they are."""
    on = "cells" if name != "p" else "points"
    ghost = td.Ghosts.DUPLICATECELL if on == "cells" else td.Ghosts.DUPLICATEPOINT
    for _, box in amr:
        values, marks = box.fields[name].values, getattr(box.ghosts, on).numpy()
        now = values.numpy()
        tack.copyto(values, np.where((marks & ghost) != 0, now, 2 * now).astype(now.dtype))


def _ghosted(amr, layers):
    """What ``ghost_cells`` makes, refreshed after a change too."""
    grown = td.ghost_cells(amr, layers)
    out = {"grown": _box_arrays(grown), "grown set": _set_arrays(amr.box_set(layers=layers)),
           "the grown's set": _set_arrays(grown.box_set())}
    for name in ("c", "p"):
        _double(grown, name)
        td.update_ghosts(grown, name)
    out["refreshed"] = _box_arrays(grown)
    td.average_down(grown, "c")
    out["averaged"] = _box_arrays(grown)
    return out


def _points(amr, n):
    low, high = np.asarray(amr.domain, float)
    return low + (high - low) * np.random.default_rng(5).random((n, 3))


def _pieces_arrays(data):
    """Every array of a dataset or of pieces."""
    out = {}
    for k, piece in enumerate([data] if isinstance(data, td.DataSet) else data):
        out[f"{k} positions"] = piece.world_positions()
        for name, field in piece.fields.entries():
            out[f"{k} {name}"] = field.values.numpy()
            out[f"{k} {name}'s"] = np.array([f"{field.space!r} {field.unit}"])
    return out


def _numbers(amr):
    out = {}
    for name, weights in (("c", None), ("c", "volume"), ("c", "m"), ("n", None), ("p", None),
                          ("p", "p")):
        for what, call, given in (("statistics", td.statistics, (name, weights)),
                                  ("entropy", td.entropy, (name, 7, weights))):
            try:
                got = call(amr, *given)
            except ValueError as error:         # of no values, where every cell is a ghost
                got = error
            out[f"{what} {name} {weights}"] = np.array([repr(got)])
    return out


def _reads(amr, velocity="v"):
    """What reads the boxes' values where they are: statistics, entropy, ``probe``,
    ``voxelize`` and advection."""
    grid = td.uniform_grid((7, 6, 5), spacing=(1.1, 1.3, 1.7), dtype=tack.f64)
    seeds = _points(amr, 40)
    return {"numbers": _numbers(amr), "probe": _pieces_arrays(td.probe(amr, _points(amr, 300))),
            "probe of some": _pieces_arrays(td.probe(amr, seeds, fields=["p", "label"])),
            "voxels": _pieces_arrays(td.voxelize(amr, grid, samples=2)),
            "advected": _pieces_arrays(td.advect(amr, velocity, seeds, 0.05, 20)),
            "paths": _pieces_arrays(td.streamlines(amr, velocity, seeds, 0.05, 20))}


def _results(amr, layers=()):
    """Everything that reads the table: box sets, a contour of cells, ghosts, averages,
    statistics, probes and advection."""
    out = {"set": _set_arrays(amr.box_set()), "contour": {"c": _surface(amr)}} | _reads(amr)
    for n in layers:
        out |= {f"{n} {what}": values for what, values in _ghosted(amr, n).items()}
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
    _check(_completed, layers=(1, 2))


def test_the_filters_make_one_box_at_most():
    amr = _completed()
    amr.box_set()
    amr.box_set(level=1)
    td.contour(amr, "c", 0.7)
    td.average_down(amr, "c")
    grown = td.ghost_cells(amr, 1)
    td.update_ghosts(grown, "c", "p")
    grown.box_set()
    amr.box_set(layers=2)
    _reads(amr)
    assert store_of(grown) is not None and _made(grown) <= amr.num_levels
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

    _check(edited, layers=() if every or used else (1,))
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


def test_advection_by_a_velocity_on_points():
    def moving(amr):
        whole = amr.box_set()
        x = whole.world_positions()
        v = np.stack([np.sin(x[:, 1]), np.cos(x[:, 0]), 0.1 * x[:, 2]], 1)
        return amr.with_field("w", td.Field(td.H1(whole), tack.array(v, tack.vec3(tack.f64))))

    ours, theirs = moving(_completed()), moving(_by_boxes(_completed()))
    assert store_of(ours) is not None and store_of(theirs) is None
    _agree(_reads(ours, "w"), _reads(theirs, "w"))
    assert _made(ours) == 1


def test_a_search_is_kept_when_a_box_is_edited():
    """The search is the boxes' alone; the values and marks are read at each call."""
    amr = _completed()
    _reads(amr)
    search = amr._lattice_search
    _EDITS["a field"](amr.levels[2][1])
    assert store_of(amr) is None
    got = _reads(amr)
    assert amr._lattice_search is search
    fresh = _by_boxes(_completed())
    _EDITS["a field"](fresh.levels[2][1])
    _agree(got, _reads(fresh))


@pytest.mark.parametrize("call, error", [
    (lambda amr: td.statistics(amr, "v"), TypeError),
    (lambda amr: td.entropy(amr, "v"), TypeError),
    (lambda amr: td.statistics(amr, "nothing"), KeyError),
    (lambda amr: td.statistics(amr, "p", weights="volume"), TypeError),
    (lambda amr: td.statistics(amr, "c", weights="p"), TypeError),
    (lambda amr: td.statistics(amr, "c", weights="v"), TypeError),
    (lambda amr: td.probe(amr, np.zeros((1, 3)), fields=["nothing"]), KeyError),
    (lambda amr: td.advect(amr, "nothing", np.zeros((1, 3)), 0.1, 2), KeyError),
])
def test_a_table_refuses_what_the_boxes_do(call, error):
    with pytest.raises(error) as ours:
        call(_completed())
    with pytest.raises(error) as theirs:
        call(_by_boxes(_completed()))
    assert str(ours.value) == str(theirs.value)


@pytest.mark.parametrize("edit", list(_EDITS))
def test_an_edited_grown_box_is_refreshed_as_it_is(edit):
    def refreshed(amr):
        grown = td.ghost_cells(amr, 1)
        _EDITS[edit](grown.levels[2][1])
        assert store_of(grown) is None
        td.update_ghosts(grown, "c")
        return {"refreshed": _box_arrays(grown)}

    _agree(refreshed(_completed()), refreshed(_by_boxes(_completed())))


def test_some_fields_grow():
    for fields in ([], ["p"], [("c", td.Constant), "p"]):
        got = td.ghost_cells(_completed(), 1, fields=fields)
        want = td.ghost_cells(_by_boxes(_completed()), 1, fields=fields)
        assert store_of(got) is not None and store_of(want) is None
        _agree({"grown": _box_arrays(got)}, {"grown": _box_arrays(want)})
    with pytest.raises(KeyError, match="nothing"):
        td.ghost_cells(_completed(), 1, fields=["nothing"])
    with pytest.raises(ValueError, match="already has ghost cells"):
        td.ghost_cells(td.ghost_cells(_completed(), 1), 1)


def test_hidden_cells_ghosts_are_hidden():
    """A ghost of a hidden cell is hidden, by the marks the table holds."""
    def grown(by_boxes):
        levels, ratios = _tree()
        for given in levels:
            for box in given[::3]:
                marks = np.zeros(box.num_cells, np.uint8)
                marks[::5] = td.Ghosts.HIDDENCELL
                box.ghosts = td.Ghosts(cells=tack.array(marks))
        amr = td.AMRDataSet.from_leaves(levels, ratios)
        assert store_of(amr) is not None
        return td.ghost_cells(_by_boxes(amr) if by_boxes else amr, 1)

    ours = _box_arrays(grown(False))
    _agree({"grown": ours}, {"grown": _box_arrays(grown(True))})
    both = td.Ghosts.HIDDENCELL | td.Ghosts.DUPLICATECELL
    assert any(((v & both) == both).any() for k, v in ours.items() if k.endswith("cells"))


@pytest.mark.parametrize("table", [True, False], ids=["table", "boxes"])
def test_grown_boxes_let_go_of_the_hierarchy(table):
    amr = _completed() if table else _by_boxes(_completed())
    grown = td.ghost_cells(amr, 1)
    held = weakref.ref(amr._store if table else amr.levels[1][0])
    del amr
    gc.collect()
    assert held() is None
    td.update_ghosts(grown, "c")


def test_a_tables_ghosts_are_the_cpus_on_every_device(backend):
    boxes = [np.array([[[0, 0, 0], [4, 4, 4]], [[4, 0, 0], [8, 4, 4]]]),
             np.array([[[2, 2, 2], [6, 6, 4]], [[6, 2, 2], [10, 6, 4]]])]
    # Whole numbers, and weights of eighths: exact, so the same bits however they sum.
    rng = np.random.default_rng(3)
    c, p = (rng.integers(0, 100, n).astype(np.float32) for n in (2 * 64 + 2 * 32, 2 * 125 + 2 * 75))

    def grown():
        amr = td.AMRDataSet.from_arrays(
            boxes, {"c": tack.array(c), ("p", td.H1): tack.array(p)}, (1.0,) * 3, ratios=(2,),
            dtype=tack.f32)
        out = td.ghost_cells(amr, 1)
        assert store_of(out) is not None
        for name in ("c", "p"):
            _double(out, name)
            td.update_ghosts(out, name)
        return {"grown": _box_arrays(out)}

    with tack.device("cpu"):
        expected = grown()
    _agree(grown(), expected)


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
    # Read box by box, a level's boxes being on both.
    apart = _by_boxes(_completed(second=second))
    _agree({"numbers": _numbers(_completed(second=second))}, {"numbers": _numbers(apart)})
    probed = [_pieces_arrays(td.probe(a, _points(a, 100)))
              for a in (_completed(second=second), apart)]
    _agree({"probe": probed[0]}, {"probe": probed[1]})
    td.average_down(amr, "c")
    td.average_down(one, "c")
    grown = [td.ghost_cells(hierarchy, 1) for hierarchy in (amr, one)]
    assert _made(amr) <= 1
    for hierarchy in grown:
        td.update_ghosts(hierarchy, "c", "p")
    assert _made(grown[0]) <= 1
    _agree(*({"grown": _box_arrays(hierarchy)} for hierarchy in grown))
    assert {box.device for _, box in grown[0]} == set(store_of(amr).devices)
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
        _check(lambda deal=deal: _completed(world, deal), layers=(1,))
        _check(edited, layers=(1,))
    # One rank's boxes become grids: their ghosts read the other ranks' positions.
    if world.size > 1:
        def mixed():
            amr = _completed(world, "turns")
            for _, box in amr if world.rank == world.size - 1 else ():
                x = box.positions().reshape(*box.topology.point_dims[::-1], 3)
                box.geometry = td.Field(td.H1(box), tack.arrays.CartesianProduct(
                    x[0, 0, :, 0], x[0, :, 0, 1], x[:, 0, 0, 2], dtype=box.dtype))
            return amr

        assert (store_of(mixed()) is None) == (world.rank == world.size - 1)
        got, want = td.ghost_cells(mixed(), 1), td.ghost_cells(_by_boxes(mixed()), 1)
        assert store_of(got) is None
        _agree({"grown": _box_arrays(got)}, {"grown": _box_arrays(want)})


def test_one_process_is_a_world_of_one():
    check_ranks(tc.World())


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_read_their_tables(mpiexec, ranks):
    run = mpiexec(ranks, os.path.join(os.path.dirname(__file__), "_amr_box_store_mpi.py"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("ok") == ranks
