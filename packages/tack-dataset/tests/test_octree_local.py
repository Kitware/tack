# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Local forests (plan ``octrees.md``, D8): a rank's part of an octree made whole
by its missing ancestors and ``REMOTECELL`` placeholders, cut by trees, along the
curve and leaf by leaf; the parts' visible leaves are the whole's, once each, and
no filter reads a placeholder."""

import os

import numpy as np
import pytest
from test_octree_topology import CASES, IDS, _boxes

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick

CUTS = ["by trees", "along the curve", "every third leaf"]


def _with_field(octree):
    c = octree.centers()
    s = np.sin(2 * c[:, 0]) + np.cos(3 * c[:, 1]) + 0.5 * c[:, 2]
    s[~octree.is_leaf] = np.nan
    octree.fields = {"s": tack.array(s.astype(np.float32))}
    return octree


def parts(whole, cut, count=3):
    """The whole's leaves dealt to ``count`` ranks: whole trees each, runs of the
    pre-order (a space-filling curve's cut, through trees), or every ``count``-th
    leaf."""
    leaf = np.flatnonzero(whole.is_leaf)
    if cut == "by trees":
        return [leaf[whole._tree[leaf] % count == r] for r in range(count)]
    if cut == "along the curve":
        return np.array_split(leaf, count)
    return [leaf[r::count] for r in range(count)]


def local(whole, part, world=None):
    """Part ``part`` (node indices of ``whole``'s leaves) as a local forest."""
    hidden = (whole.marks.numpy()[part] & Ghosts.HIDDENCELL) != 0
    return td.OctreeDataSet(whole.roots, whole._tree[part], whole._level[part], whole._key[part],
                            fields={n: v.numpy()[part] for n, v in whole.fields.items()},
                            mask=hidden, world=world, units=whole.units, partial=True)


def _keys(octree, which=None):
    which = np.ones(octree.num_nodes, bool) if which is None else which
    return {(int(t), int(lv), int(k)) for t, lv, k in
            zip(octree._tree[which], octree._level[which], octree._key[which])}


def _remote(octree):
    return (octree.marks.numpy() & Ghosts.REMOTECELL) != 0


def _visible(octree):
    return octree.is_leaf & ((octree.marks.numpy() & Ghosts.HIDDENCELL) == 0)


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_local_forest_is_its_part_made_whole(name, make, cut, backend):
    whole = _with_field(make())
    seen = set()
    total = 0
    for part in parts(whole, cut):
        octree = local(whole, part)
        remote = _remote(octree)
        marks = octree.marks.numpy()
        # Placeholders are leaves, hidden, and nodes of the whole forest.
        assert ((marks[remote] & Ghosts.HIDDENCELL) != 0).all()
        assert octree.is_leaf[remote].all()
        assert _keys(octree) <= _keys(whole)
        # The part's own leaves are the leaves that are not placeholders, values and
        # marks as given; the rebuilt ancestors are the rest.
        own = octree.is_leaf & ~remote
        assert _keys(octree, own) == _keys(whole, np.isin(np.arange(whole.num_nodes), part))
        mine = dict(zip(zip(octree._tree, octree._level, octree._key),
                        octree.fields["s"].numpy()))
        for n in part:
            k = (whole._tree[n], whole._level[n], whole._key[n])
            assert mine[k] == whole.fields["s"].numpy()[n]
        # No placeholder covers one of the part's leaves.
        lo, hi = _boxes(octree)
        for r in np.flatnonzero(remote):
            inside = own & (octree._tree == octree._tree[r]) & (lo >= lo[r]).all(axis=1) & \
                (hi <= hi[r]).all(axis=1)
            assert not inside.any(), r
        visible = _keys(octree, _visible(octree))
        assert not (visible & seen)
        seen |= visible
        total += td.statistics(octree, "s").n
    # The parts' visible leaves are the whole's, each once.
    assert seen == _keys(whole, _visible(whole))
    assert total == td.statistics(whole, "s").n
    if cut != "by trees":                            # cut through trees: placeholders
        assert any(_remote(local(whole, p)).any() for p in parts(whole, cut))


def test_without_partial_a_part_is_refused():
    whole = CASES[1][1]()
    part = parts(whole, "along the curve")[1]
    with pytest.raises(ValueError, match="no parent"):
        td.OctreeDataSet(whole.roots, whole._tree[part], whole._level[part], whole._key[part])


def test_from_cells_makes_the_same_local_forest():
    from test_octrees import ramses_like

    # RAMSES gives leaf cells: a rank's third of them, by position.
    roots, levels, centres, rho, _ = ramses_like(3, trees=(3, 2, 2))
    whole = td.OctreeDataSet.from_cells(roots, levels, centres, fields={"rho": rho})
    cells = np.arange(len(levels))[len(levels) // 3: 2 * len(levels) // 3]
    mine = td.OctreeDataSet.from_cells(roots, levels[cells], centres[cells],
                                       fields={"rho": rho[cells]}, partial=True)
    leaves = whole._found(centres[cells] - np.asarray(roots.origin)).numpy()
    expected = local(whole, leaves)
    assert _keys(mine) == _keys(expected)
    assert _keys(mine, _remote(mine)) == _keys(expected, _remote(expected))
    assert _remote(mine).any()


@pytest.mark.parametrize("cut", CUTS[1:])
@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_filters_never_read_a_placeholder(name, make, cut, backend):
    whole = _with_field(make())
    for part in parts(whole, cut):
        octree = local(whole, part)
        remote = _remote(octree)
        # The dual grid's cells are of visible leaves alone (a point a leaf, in the
        # nodes' order), and the whole's.
        dual = td.dual_grid(octree)
        leaf = np.flatnonzero(octree.is_leaf)
        corners = 1 << octree.dimension
        cells = leaf[np.asarray(dual.topology.connectivity.numpy()).reshape(-1, corners)]
        assert not remote[cells].any()
        whole_dual = td.dual_grid(whole)
        whole_leaf = np.flatnonzero(whole.is_leaf)
        whole_cells = whole_leaf[np.asarray(whole_dual.topology.connectivity.numpy())
                                 .reshape(-1, corners)]
        named = {tuple((int(octree._tree[n]), int(octree._level[n]), int(octree._key[n]))
                       for n in cell) for cell in cells}
        whole_named = {tuple((int(whole._tree[n]), int(whole._level[n]), int(whole._key[n]))
                             for n in cell) for cell in whole_cells}
        assert named <= whole_named
        # A gradient is NaN at a placeholder; a threshold keeps it a placeholder.
        g = td.gradients(octree, "s").fields["gradient"].numpy().reshape(-1, 3)
        assert np.isnan(g[remote]).all()
        kept = td.threshold(octree, "s", -10.0, 10.0)
        np.testing.assert_array_equal(_remote(kept), remote)


@pytest.mark.parametrize("cut", ["along the curve", "every third leaf"])
@pytest.mark.parametrize("name,make", CASES[:2], ids=IDS[:2])
def test_a_placeholder_written_to_vtk_is_hidden(name, make, cut):
    pytest.importorskip("vtkmodules")
    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset

    whole = _with_field(make())
    for part in parts(whole, cut):
        octree = local(whole, part)
        remote = _remote(octree)
        back = vtk_to_dataset(dataset_to_vtk(octree))
        hidden = (back.marks.numpy() & Ghosts.HIDDENCELL) != 0
        by_key = dict(zip(zip(back._tree, back._level, back._key), hidden))
        for n in np.flatnonzero(remote):
            assert by_key[(octree._tree[n], octree._level[n], octree._key[n])]


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_filters_that_make_octrees_keep_placeholders(name, make, backend):
    whole = _with_field(make())
    part = parts(whole, "along the curve")[1]
    octree = local(whole, part)
    remote = _remote(octree)
    lo, hi = _boxes(octree)
    own = octree.is_leaf & ~remote
    for depth in range(octree.finest + 1):
        limited = td.limit_depth(octree, depth)
        keep = octree._level <= depth
        got = dict(zip(zip(limited._tree, limited._level, limited._key), _remote(limited)))
        for n in np.flatnonzero(keep):
            k = (octree._tree[n], octree._level[n], octree._key[n])
            if octree.is_leaf[n] or octree._level[n] < depth:
                assert got[k] == remote[n], (depth, k)
            else:
                # A node cut to a leaf is another rank's when none of its leaves is here.
                under = own & (octree._tree == octree._tree[n]) & \
                    (lo >= lo[n]).all(axis=1) & (hi <= hi[n]).all(axis=1)
                assert got[k] == (not under.any()), (depth, k)
    # A box around everything keeps every node, placeholders as they were.
    corner, size = (np.asarray(a.numpy(), np.float64).reshape(-1, 3) for a in octree.geometry())
    origin = np.asarray(octree.origin)
    d = octree.dimension
    box = td.extract_box(octree, (corner.min(axis=0) + origin - 1)[:d],
                         ((corner + size).max(axis=0) + origin + 1)[:d])
    np.testing.assert_array_equal(_remote(box), remote)


def test_local_forests_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_octree_local_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr


@pytest.mark.parametrize("large", [False, True])
def test_rows_packed_or_not_give_the_same_sets(large):
    """A local forest's set operations on (tree, key) rows: packed into one int64 a row
    where they fit, compared as rows where they do not, with the same results."""
    from tack.dataset.octree import _packing, _rows_absent, _unique_rows

    rng = np.random.default_rng(3)
    scale = 1 << 40 if large else 1000
    rows = rng.integers(0, 50, (400, 2)) * scale
    present = np.concatenate([rows[::3], rng.integers(0, 50, (100, 2)) * scale])
    assert (_packing(rows[:, 0], rows[:, 1]) is None) == large
    unique = _unique_rows(rows[:, 0], rows[:, 1])
    np.testing.assert_array_equal(unique, np.unique(rows, axis=0))
    absent = _rows_absent(unique, np.unique(present, axis=0))
    expected = np.array(sorted(set(map(tuple, unique.tolist()))
                               - set(map(tuple, present.tolist()))), np.int64).reshape(-1, 2)
    np.testing.assert_array_equal(absent, expected)


def test_a_part_given_a_node_twice_is_refused():
    """A rank's part is completed (ancestors, placeholders) and checked only for a node
    given twice, which completion cannot mend."""
    whole = _with_field(CASES[1][1]())
    leaf = np.flatnonzero(whole.is_leaf)[:20]
    twice = np.concatenate([leaf, leaf[:1]])
    with pytest.raises(ValueError, match="given twice"):
        td.OctreeDataSet(whole.roots, whole._tree[twice], whole._level[twice], whole._key[twice],
                         partial=True)


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_part_completed_by_runs_is_completed_by_rows(name, make, cut):
    """A part's ancestors and placeholders found level by level on packed, sorted
    nodes are those the rows give, in or out of pre-order."""
    from tack.dataset import octree as module

    whole = make()
    for part in parts(whole, cut):
        for given in (part, np.random.default_rng(1).permutation(part)):
            tree, level, key = whole._tree[given], whole._level[given], whole._key[given]
            fast = module._completed(tree, level, key, {}, None, None, None, whole.dimension)
            packed = module._completion_packed
            module._completion_packed = lambda *a: None
            try:
                slow = module._completed(tree, level, key, {}, None, None, None,
                                         whole.dimension)
            finally:
                module._completion_packed = packed
            assert _rows(fast[0], fast[1], fast[2]) == _rows(slow[0], slow[1], slow[2])
            assert len(fast[0]) == len(slow[0])
            # As many placeholders (``remote`` is None where none is made).
            assert (0 if fast[5] is None else fast[5].sum()) == \
                (0 if slow[5] is None else slow[5].sum())


def _rows(tree, level, key):
    return set(zip(np.asarray(tree).tolist(), np.asarray(level).tolist(),
                   np.asarray(key).tolist()))
