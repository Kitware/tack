# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree's topology (plan ``octrees.md``, D1 and D2): parents, subtree ends,
the children table, neighbourhoods, face neighbours and faces, each held to brute
force over the nodes' boxes on the finest lattice; and ``with_fields``."""

import copy

import numpy as np
import pytest
from test_octrees import ramses_like

import tack
import tack.dataset as td
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts

try:
    from vtkmodules.vtkFiltersSources import vtkRandomHyperTreeGridSource

    from tack.interop.vtk import vtk_to_dataset
except ImportError:
    vtkRandomHyperTreeGridSource = None

pytestmark = pytest.mark.quick


def _ramses(d, trees=(3, 2, 2)):
    roots, levels, centres, rho, _ = ramses_like(d=d, trees=trees)
    return td.OctreeDataSet.from_cells(roots, levels, centres, fields={"rho": rho})


def _without_a_tree(d):
    """A RAMSES-like octree missing one tree, so a root's neighbour can be a root
    cell with no nodes, and with some leaves hidden."""
    whole = _ramses(d)
    keep = whole._tree != 1
    hidden = (np.arange(whole.num_nodes) % 5 == 0)[keep]
    return td.OctreeDataSet(whole.roots, whole._tree[keep], whole._level[keep],
                            whole._key[keep], fields={"rho": whole.fields["rho"].numpy()[keep]},
                            mask=hidden)


def _random(dims, seed=7):
    source = vtkRandomHyperTreeGridSource(dimensions=dims, max_depth=5, seed=seed,
                                          split_fraction=0.45)
    source.Update()
    return vtk_to_dataset(source.GetOutput())


def _octrees():
    out = [("ramses 2D", lambda: _ramses(2)), ("ramses 3D", lambda: _ramses(3)),
           ("a tree missing 2D", lambda: _without_a_tree(2)),
           ("a tree missing 3D", lambda: _without_a_tree(3))]
    if vtkRandomHyperTreeGridSource is not None:
        out += [("random 3D", lambda: _random((4, 3, 3))),
                ("random 2D", lambda: _random((4, 3, 1)))]
    return out


CASES = _octrees()
IDS = [c[0] for c in CASES]


def _boxes(octree):
    """Each node's box on the finest level's lattice over every root, host ``(n, 3)``
    int64 ``lo`` and ``hi`` (a 2D octree's z from 0 to 1)."""
    d, finest = octree.dimension, octree.finest
    nx, ny, _ = ([n - 1 for n in octree.roots.topology.point_dims] + [1])[:3]
    tree, level, key = octree._tree, octree._level, octree._key
    index = np.zeros((len(key), 3), np.int64)
    for b in range(int(level.max()) + 1 if len(level) else 0):
        for a in range(d):
            index[:, a] |= ((key >> np.uint64(d * b + a)) & np.uint64(1)).astype(np.int64) << b
    root = np.stack([tree % nx, (tree // nx) % ny, tree // (nx * ny)], axis=1)
    step = (np.int64(1) << (finest - level)).astype(np.int64)
    lo = (root << finest) + index * step[:, None]
    hi = lo + step[:, None]
    if d == 2:
        lo[:, 2], hi[:, 2] = 0, 1
    return lo, hi


def _holder(lo, hi, level, place, most):
    """The deepest node no deeper than ``most`` whose box holds lattice cell
    ``place``, or -1."""
    holds = (lo <= place).all(axis=1) & (place < hi).all(axis=1) & (level <= most)
    found = np.flatnonzero(holds)
    return int(found[np.argmax(level[found])]) if len(found) else -1


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_parents_subtrees_and_children_are_the_keys(name, make, backend):
    octree = make()
    d = octree.dimension
    tree, level, key = octree._tree, octree._level, octree._key
    where = {(int(t), int(lv), int(k)): n for n, (t, lv, k) in enumerate(zip(tree, level, key))}
    expected = np.array([where[(int(t), int(lv) - 1, int(k) >> d)] if lv else -1
                         for t, lv, k in zip(tree, level, key)])
    parent = octree.parents()
    assert parent.dtype == tack.i64 and parent.device == octree.device
    np.testing.assert_array_equal(parent.numpy(), expected)

    end = ot.subtree_ends(octree).numpy()
    lo, hi = _boxes(octree)
    for n in range(octree.num_nodes):
        inside = (tree == tree[n]) & (level > level[n]) & (lo >= lo[n]).all(axis=1) & \
            (hi <= hi[n]).all(axis=1)
        assert np.array_equal(np.flatnonzero(inside), np.arange(n + 1, end[n])), n

    number, table = octree.children()
    refined = np.flatnonzero(~octree.is_leaf)
    assert table.shape == (len(refined), 1 << d)
    number, table = number.numpy(), table.numpy().reshape(len(refined), 1 << d)
    np.testing.assert_array_equal(number[refined] - 1, np.arange(len(refined)))
    for n in refined:
        for j, c in enumerate(table[number[n] - 1]):
            # Child j: its parent's key << d | j.
            assert (tree[c], level[c], key[c]) == (tree[n], level[n] + 1, (key[n] << d) | j)
    assert table[:, 0].tolist() == (refined + 1).tolist()
    np.testing.assert_array_equal(ot.nodes_per_level(octree),
                                  np.bincount(level, minlength=octree.finest + 2))


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_neighbourhoods_and_face_neighbours_are_the_nodes_around(name, make, backend):
    # At each offset of each node: the node at its level there, or the coarser
    # leaf holding the place, or -1 beyond the roots (or in a root cell with no
    # tree) -- by brute force over the nodes' lattice boxes.
    octree = make()
    d = octree.dimension
    span = 3 ** d
    lo, hi = _boxes(octree)
    level = octree._level
    rows = ot.neighbourhoods(octree).numpy().reshape(-1, span)
    faces = octree.face_neighbours()
    assert faces.shape == (octree.num_nodes, 2 * d) and faces.dtype == tack.i32
    faces = faces.numpy().reshape(-1, 2 * d)
    rng = np.random.default_rng(3)
    for n in rng.choice(octree.num_nodes, size=min(200, octree.num_nodes), replace=False):
        side = hi[n] - lo[n]
        for o in range(span):
            step = np.array([o % 3 - 1, (o // 3) % 3 - 1, o // 9 - 1 if d == 3 else 0])
            assert rows[n, o] == _holder(lo, hi, level, lo[n] + step * side, level[n]), (n, o)
        assert rows[n, span // 2] == n
        for f in range(2 * d):
            stride = 3 ** (f // 2)
            assert faces[n, f] == rows[n, span // 2 + (stride if f % 2 else -stride)], (n, f)


def _brute_faces(octree):
    """Every face once, as (small, large, direction): between two leaves sharing a
    face of positive measure, the smaller one's square (the lower one's between
    equals); on the domain's boundary, large -1."""
    d = octree.dimension
    leaves = np.flatnonzero(octree.is_leaf)
    lo, hi = (b[leaves] for b in _boxes(octree))
    level = octree._level[leaves]
    nx, ny, nz = ([n - 1 for n in octree.roots.topology.point_dims] + [1])[:3]
    extent = np.array([nx, ny, nz]) << octree.finest
    all_lo, all_hi = _boxes(octree)
    found = set()
    for axis in range(d):
        others = [a for a in range(d) if a != axis]
        touch = hi[:, None, axis] == lo[None, :, axis]          # a's upper face on b's lower
        for a in others:
            touch &= (np.minimum(hi[:, None, a], hi[None, :, a]) >
                      np.maximum(lo[:, None, a], lo[None, :, a]))
        for a, b in zip(*np.nonzero(touch)):
            if level[a] >= level[b]:                            # a is the smaller (or equal)
                found.add((leaves[a], leaves[b], 2 * axis + 1))
            else:
                found.add((leaves[b], leaves[a], 2 * axis))
        for c in range(len(leaves)):
            for upper in (0, 1):
                # No leaf across: the domain's boundary, or a root cell without a tree.
                place = lo[c].copy()
                place[axis] = hi[c, axis] if upper else lo[c, axis] - 1
                if place[axis] < 0 or place[axis] >= extent[axis] or \
                        _holder(all_lo, all_hi, octree._level, place, level[c]) < 0:
                    found.add((leaves[c], -1, 2 * axis + upper))
    return found


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_the_faces_are_every_shared_face_once(name, make, backend):
    octree = make()
    got = ot.faces(octree)
    rows = list(zip(got.small.numpy().tolist(), got.large.numpy().tolist(),
                    got.direction.numpy().tolist()))
    assert len(rows) == len(set(rows))
    assert set(rows) == _brute_faces(octree)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_the_faces_tile_every_leafs_surface(name, make, backend):
    # Each leaf's faces in each direction (as the small side, or the large side of
    # smaller ones) add up to its own face's measure.
    octree = make()
    d = octree.dimension
    lo, hi = _boxes(octree)
    size = (hi - lo)[:, :d].astype(np.float64)
    got = ot.faces(octree)
    small, large, direction = (a.numpy() for a in (got.small, got.large, got.direction))
    covered = np.zeros((octree.num_nodes, 2 * d))
    area = np.prod(size, axis=1)
    for s, g, f in zip(small, large, direction):
        face = area[s] / size[s, f // 2]
        covered[s, f] += face
        if g >= 0:
            covered[g, f ^ 1] += face
    leaves = np.flatnonzero(octree.is_leaf)
    expected = area[leaves, None] / np.repeat(size[leaves], 2, axis=1)
    np.testing.assert_allclose(covered[leaves], expected)


def test_the_topology_is_made_once():
    octree = _ramses(3)
    assert octree.parents() is octree.parents()
    assert octree.children().children.numpy().tolist() == \
        octree.children().children.numpy().tolist()
    assert ot.children(octree) is ot.children(octree)
    assert ot.face_neighbours(octree) is ot.face_neighbours(octree)
    assert ot.faces(octree) is ot.faces(octree)
    assert ot.neighbourhoods(octree) is not ot.neighbourhoods(octree)     # not kept


def test_hidden_leaves_keep_their_topology():
    # A mask hides leaves from reductions; the structure, and so its topology,
    # is the same.
    whole = _ramses(3)
    masked = td.OctreeDataSet(whole.roots, whole._tree, whole._level, whole._key,
                              mask=np.arange(whole.num_nodes) % 3 == 0)
    assert ((masked.marks.numpy() & Ghosts.HIDDENCELL) != 0).any()
    for a, b in ((whole.parents(), masked.parents()),
                 (whole.face_neighbours(), masked.face_neighbours()),
                 (whole.children().children, masked.children().children)):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


# -- with_fields -------------------------------------------------------------------


def _two_fields():
    roots, levels, centres, rho, temperature = ramses_like(d=3)
    return td.OctreeDataSet.from_cells(roots, levels, centres,
                                       fields={"rho": rho, "T": temperature},
                                       units={"rho": "g/cm**3", "T": "K"})


def test_a_view_has_its_own_fields_and_shares_the_structure():
    octree = _two_fields()
    view = octree.with_fields(["T"])
    assert isinstance(view, td.OctreeDataSet)
    assert list(view.fields) == ["T"] and view.units == {"T": "K"}
    assert view.fields["T"] is octree.fields["T"]
    assert list(octree.fields) == ["rho", "T"]                  # the octree's are untouched
    assert view.num_nodes == octree.num_nodes and view.tree is octree.tree
    # What is derived from the structure is made once, on whichever is asked first.
    assert view.face_neighbours().numpy().tolist() == octree.face_neighbours().numpy().tolist()
    assert ot.face_neighbours(view) is ot.face_neighbours(octree)
    assert octree.geometry() is view.geometry()
    # A view of a view is a view of the octree.
    inner = view.with_fields([])
    assert inner.__dict__["_base"] is octree and inner.fields == {}
    # Reductions read the view's fields.
    assert td.statistics(view, "T") == td.statistics(octree, "T")
    with pytest.raises(KeyError):
        td.statistics(view, "rho")


def test_a_view_refuses_fields_the_octree_has_not():
    with pytest.raises(KeyError, match="'p'"):
        _two_fields().with_fields(["rho", "p"])


def test_a_copy_of_a_view_is_an_octree_of_its_own():
    octree = _two_fields()
    view = octree.with_fields(["rho"])
    copied = copy.copy(view)
    assert type(copied) is td.OctreeDataSet
    assert list(copied.fields) == ["rho"]
    copied.marks = tack.zeros_like(copied.marks)                # a filter's own marks
    assert copied.marks is not octree.marks and view.marks is octree.marks
