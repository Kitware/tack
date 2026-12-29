# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``AMRDataSet.from_leaves``: a hierarchy completed from its leaves alone.

The main check strips a nested hierarchy of every cell a finer box covers and
completes what is left: the leaves come back bit for bit, and each refined cell
and point holds what ``average_down`` puts there in the original. Random octrees
of blocks check the added boxes against the tree's internal nodes."""

import itertools
import os

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset import Ghosts
from tack.dataset._amr_leaves import _disjoint, _joined, _order, _without
from tack.runtime import dispatch
from tack.runtime.cpu import CPUBackend

pytestmark = pytest.mark.quick


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


_EXTENSIVE = td.Kind(extent="extensive")


def _axis(index, h, kind):
    """The coordinate of a level's points ``index``: even, or stretched (rectilinear)."""
    x = np.asarray(index, np.float64) * h
    return x if kind == "image" else x + 0.05 * x * x


def _leaf(lo, cells, h, kind="image", fields=True, dtype=tack.f64):
    """A box of ``cells`` from ``lo`` on the lattice of spacing ``h``. Its fields: ``c``
    (cells), ``v`` (cell vectors), ``m`` (an extensive cell field), ``n`` (an
    extensive count), ``label`` (integer cells) and ``p`` (points), values that
    depend on the place alone."""
    d = len(cells)
    dims = tuple(n + 1 for n in cells)
    topology = td.StructuredTopology(dims, offset=tuple(lo))
    if kind == "image":
        geometry = tack.arrays.UniformCoordinates(
            dims, origin=tuple(np.asarray(lo) * h), spacing=(h,) * d, dtype=dtype)
    else:
        geometry = tack.arrays.CartesianProduct(
            *[_axis(np.arange(lo[a], lo[a] + dims[a]), h, kind) for a in range(d)], dtype=dtype)
    box = td.DataSet(topology, geometry)
    if fields:
        at = np.stack(np.meshgrid(*[np.arange(lo[a], lo[a] + cells[a]) for a in range(d)],
                                  indexing="ij"), -1).transpose(*range(d - 1, -1, -1), d)
        at = at.reshape(-1, d)
        x = (at + 0.5) * h
        c = np.sin(3.0 * x[:, 0]) + x[:, 1] ** 2
        box.fields["c"] = td.Field(td.Constant(box), tack.array(c), unit="K")
        box.fields["v"] = td.Field(td.Constant(box), tack.array(
            np.stack([c, 2 * c, c - 1], 1).astype(np.float32), tack.vec3(tack.f32)))
        box.fields["m"] = td.Field(td.Constant(box), tack.array(c * h ** d), kind=_EXTENSIVE)
        box.fields["n"] = td.Field(td.Constant(box), tack.full((box.num_cells,), 1, tack.i32),
                                   kind=_EXTENSIVE)
        label = (at * np.array([1, 100, 10000])[:d]).sum(axis=1)
        box.fields["label"] = td.Field(td.Constant(box), tack.array(label.astype(np.int32)))
        points = box.world_positions()
        box.fields["p"] = td.Field(td.H1(box), tack.array(points[:, 0] * 3 + points[:, 1]))
    return box


_FIELDS = ("c", "v", "m", "n", "label", "p")

#: Nested hierarchies as boxes ``(lo, cells)`` a level, and their ratios.
_NESTED = {
    "2d": ([[((0, 0), (4, 8)), ((4, 0), (4, 8))],
            [((2, 2), (4, 4)), ((6, 2), (2, 4)), ((2, 10), (8, 4))],
            [((6, 6), (4, 4))]], (2, 2)),
    "3d": ([[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
            [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
            [((6, 6, 6), (4, 2, 2))]], (2, 2)),
    "r4": ([[((0, 0), (4, 4)), ((4, 0), (4, 4)), ((0, 4), (8, 4))],
            [((4, 4), (8, 4)), ((12, 4), (4, 8)), ((16, 16), (8, 4))]], (4,)),
}


def _stripped(boxes, ratios):
    """The leaves' boxes of a nested hierarchy: each less what finer boxes cover."""
    out = []
    for level, given in enumerate(boxes):
        d = len(given[0][0])
        covers = []
        if level + 1 < len(boxes):
            r = ratios[level]
            for lo, cells in boxes[level + 1]:
                c = np.zeros((2, 3), np.int64)
                c[1] = 1
                c[0, :d] = np.asarray(lo) // r
                c[1, :d] = (np.asarray(lo) + cells) // r
                covers.append(c)
        left = []
        for lo, cells in given:
            b = np.zeros((2, 3), np.int64)
            b[1] = 1
            b[0, :d], b[1, :d] = lo, np.asarray(lo) + cells
            left += [(tuple(int(v) for v in p[0, :d]), tuple(int(v) for v in (p[1] - p[0])[:d]))
                     for p in _without(b, covers, d)]
        out.append(left)
    return out


def _made(boxes, ratios, kind="image", **kwargs):
    levels, h = [], 1.0
    for level, given in enumerate(boxes):
        levels.append([_leaf(lo, cells, h, kind, **kwargs) for lo, cells in given])
        if level < len(ratios):
            h /= ratios[level]
    return levels


def _by_index(amr, name, on="cells"):
    """``{(level, index): value}`` of a field over every cell (or point) of the hierarchy."""
    out = {}
    for level, box in amr:
        extent = [n - 1 if on == "cells" else n for n in box.topology.point_dims]
        values = box.fields[name].values.numpy()
        for k, index in enumerate(itertools.product(*[range(n) for n in reversed(extent)])):
            at = tuple(int(i + o) for i, o in zip(reversed(index), box.topology.offset))
            out[(level, at)] = values[k]
    return out


def _one_stretch(arrays):
    return tack.arrays._joined_view(arrays) is not None


@pytest.mark.parametrize("kind", ["image", "rectilinear"])
@pytest.mark.parametrize("name", list(_NESTED))
def test_a_stripped_hierarchy_comes_back(name, kind):
    boxes, ratios = _NESTED[name]
    whole = td.AMRDataSet(_made(boxes, ratios, kind), ratios)
    for field in ("c", "v", "m", "n", "p"):
        td.average_down(whole, field)
    leaves = _made(_stripped(boxes, ratios), ratios, kind)
    amr = td.AMRDataSet.from_leaves(leaves, ratios)

    assert amr.domain == whole.domain and amr.ratios == whole.ratios
    for level, given in enumerate(leaves):
        added = amr.added(level)
        assert not added[:len(given)].any() and added[len(given):].all()
        for box, leaf in zip(amr.levels[level], given):
            assert box.topology.offset == leaf.topology.offset
            for field in _FIELDS:
                np.testing.assert_array_equal(box.fields[field].values.numpy(),
                                              leaf.fields[field].values.numpy())
        for box, new in zip(amr.levels[level], added):
            refined = (box.ghosts.cells.numpy() & Ghosts.REFINEDCELL) != 0
            assert refined.all() if new else not refined.any()
        for field in _FIELDS:
            assert _one_stretch([box.fields[field].values for box in amr.levels[level]])
    for field in ("c", "v", "m", "n"):
        ours, theirs = _by_index(amr, field), _by_index(whole, field)
        assert ours.keys() == theirs.keys()
        for key in ours:
            np.testing.assert_allclose(ours[key], theirs[key], rtol=1e-6)
    ours, theirs = _by_index(amr, "p", "points"), _by_index(whole, "p", "points")
    assert ours.keys() == theirs.keys()
    for key in ours:
        np.testing.assert_allclose(ours[key], theirs[key], rtol=1e-12)
    for (_, box) in amr:                    # the points are where the leaves' are
        points = box.world_positions()
        np.testing.assert_allclose(box.fields["p"].values.numpy(),
                                   points[:, 0] * 3 + points[:, 1], rtol=1e-12)


@pytest.mark.parametrize("name", list(_NESTED))
def test_a_label_is_the_fine_cell_at_the_low_corner(name):
    boxes, ratios = _NESTED[name]
    amr = td.AMRDataSet.from_leaves(_made(_stripped(boxes, ratios), ratios), ratios)
    labels = _by_index(amr, "label")
    refined = {}
    for level, box in amr:
        marks = box.ghosts.cells.numpy()
        extent = [n - 1 for n in box.topology.point_dims]
        for k, index in enumerate(itertools.product(*[range(n) for n in reversed(extent)])):
            at = tuple(int(i + o) for i, o in zip(reversed(index), box.topology.offset))
            refined[(level, at)] = bool(marks[k] & Ghosts.REFINEDCELL)
    assert any(refined.values())
    for (level, at), covered in refined.items():
        if covered:
            fine = (level + 1, tuple(i * ratios[level] for i in at))
            assert labels[(level, at)] == labels[fine]


def test_what_a_field_is_reaches_the_added_boxes():
    boxes, ratios = _NESTED["2d"]
    leaves = _made(_stripped(boxes, ratios), ratios)
    for given in leaves:
        for box in given:
            box.time, box.time_unit = 2.5, "s"
    amr = td.AMRDataSet.from_leaves(leaves, ratios)
    for level, pieces in enumerate(amr.levels):
        for box, new in zip(pieces, amr.added(level)):
            if new:
                assert box.fields["c"].unit == "K" and box.time == 2.5
                assert box.fields["m"].kind.extent == "extensive"
                assert box.fields["n"].values.dtype == tack.i32


def test_the_leaves_are_left_as_they_were():
    boxes, ratios = _NESTED["2d"]
    leaves = _made(_stripped(boxes, ratios), ratios)
    arrays = [box.fields["c"].values for given in leaves for box in given]
    amr = td.AMRDataSet.from_leaves(leaves, ratios)
    assert all(box.fields["c"].values is a
               for box, a in zip((b for given in leaves for b in given), arrays))
    amr.levels[0][0].fields["c"].values.fill(-1.0)
    assert (leaves[0][0].fields["c"].values.numpy() != -1.0).all()


def test_a_nested_hierarchy_gains_nothing():
    boxes, ratios = _NESTED["2d"]
    amr = td.AMRDataSet.from_leaves(_made(boxes, ratios), ratios)
    same = td.AMRDataSet(_made(boxes, ratios), ratios)
    for level in range(3):
        np.testing.assert_array_equal(amr.boxes(level), same.boxes(level))
        assert not amr.added(level).any() and not same.added(level).any()


# -- octrees of blocks ------------------------------------------------------------------

def _octree(d, n, depth, seed, root=2):
    """The leaves of a random octree of blocks of ``n`` cells, 2:1 across faces, edges
    and corners, and its internal nodes: two lists of sets of ``p``, a level each."""
    rng = np.random.default_rng(seed)
    leaves = [set(itertools.product(range(root), repeat=d))] + [set() for _ in range(depth)]
    nodes = [set() for _ in range(depth + 1)]
    around = [o for o in itertools.product((-1, 0, 1), repeat=d) if any(o)]

    def split(level, p):
        if p not in leaves[level]:
            return
        for o in around:                    # what would be two levels coarser, first
            q = tuple(a + b for a, b in zip(p, o))
            up = tuple(a // 2 for a in q)
            if level and up in leaves[level - 1]:
                split(level - 1, up)
        leaves[level].discard(p)
        nodes[level].add(p)
        for c in itertools.product((0, 1), repeat=d):
            leaves[level + 1].add(tuple(2 * a + b for a, b in zip(p, c)))

    for level in range(depth):
        for p in sorted(leaves[level]):
            if rng.random() < 0.4:
                split(level, p)
    while not leaves[-1]:
        split(depth - 1, sorted(leaves[depth - 1])[0])
    return leaves, nodes


@pytest.mark.parametrize("d, n, depth", [(2, 8, 4), (2, 16, 3), (3, 8, 2), (3, 16, 2)])
@pytest.mark.parametrize("seed", [0, 1])
def test_an_octree_gains_its_internal_nodes(d, n, depth, seed):
    tree, nodes = _octree(d, n, depth, seed)
    levels = [[_leaf(tuple(n * a for a in p), (n,) * d, 0.5 ** level, fields=False)
               for p in sorted(tree[level])] for level in range(depth + 1)]
    amr = td.AMRDataSet.from_leaves(levels, (2,) * depth)
    amr._check_nesting()                # which from_leaves does not check of its own boxes
    leaf_cells = added_cells = 0
    for level in range(depth + 1):
        boxes, added = amr.boxes(level), amr.added(level)
        assert ((boxes[:, 1] - boxes[:, 0])[:, :d] == n).all()
        assert {tuple(int(v) // n for v in b[0, :d]) for b in boxes[added]} == nodes[level]
        assert added.sum() == len(nodes[level])
        leaf_cells += int((~added).sum()) * n ** d
        added_cells += int(added.sum()) * n ** d
    # The leaves of a tree of m internal nodes and r roots number r + m (2^d - 1).
    assert added_cells * (2 ** d - 1) < leaf_cells


def test_a_hole_in_an_octree_stays_one():
    """Three of a block's four children: a parent over all four would hold cells nothing
    is known of, so the parents cover the three alone."""
    leaves = [[_leaf((8, 0), (8, 8), 1.0)],
              [_leaf(lo, (8, 8), 0.5) for lo in ((0, 0), (8, 0), (0, 8))]]
    amr = td.AMRDataSet.from_leaves(leaves, (2,))
    amr._check_nesting()
    added = amr.boxes(0)[amr.added(0)]
    assert _cells(added, 2) == {(x, y) for x in range(8) for y in range(8) if x < 4 or y < 4}
    assert amr.added(0).tolist() == [False, True, True]


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("odd", [False, True])
def test_a_completed_hierarchy_nests(d, odd):
    """Refined parts of random boxes, split at random places, on the ratio's multiples
    (whose parents take no search) or anywhere: the boxes made nest."""
    rng = np.random.default_rng(10 * d + odd)
    for _ in range(6):
        tiles = [np.stack([np.array(at), np.array(at) + 6]) for at in
                 itertools.product(*[range(0, 18, 6)] * d)]
        leaves = [[], []]
        for tile in tiles:
            box = np.array([[0] * 3, [1] * 3])
            box[:, :d] = tile
            if rng.random() < 0.5:
                leaves[0].append(box)
                continue
            part = box.copy()
            lo = rng.integers(0, 5, d)
            part[0, :d] += lo
            part[1, :d] = part[0, :d] + rng.integers(1, 7 - lo)
            leaves[0].extend(_without(box, [part], d))
            fine = part.copy()
            fine[:, :d] *= 2
            a = int(rng.integers(d))
            at = int(rng.integers(fine[0, a] + 1, fine[1, a]))
            at = at if odd else at // 2 * 2
            if at > fine[0, a]:
                left, right = fine.copy(), fine.copy()
                left[1, a] = right[0, a] = at
                leaves[1] += [left, right]
            else:
                leaves[1].append(fine)
        if not leaves[1]:
            continue
        amr = td.AMRDataSet.from_arrays([np.array(b).reshape(-1, 2, 3) for b in leaves], {},
                                        (1.0,) * d, ratios=(2,), leaves=True)
        amr._check_nesting()
        assert len(_cells(amr.boxes(0), d)) == 18 ** d


def test_a_level_without_leaves_takes_the_finer_lattice():
    """Leaves on level 2 alone: both coarser levels are all added."""
    for kind in ("image", "rectilinear"):
        leaves = [[], [], [_leaf((8 * i, 8 * j), (8, 8), 0.25, kind) for j in range(4)
                           for i in range(4)]]
        amr = td.AMRDataSet.from_leaves(leaves, (2, 2))
        assert [len(amr.boxes(level)) for level in range(3)] == [1, 4, 16]
        assert amr.added(0).all() and amr.added(1).all() and not amr.added(2).any()
        for _, box in amr:
            points = box.world_positions()
            np.testing.assert_allclose(box.fields["p"].values.numpy(),
                                       points[:, 0] * 3 + points[:, 1], rtol=1e-12)


def test_the_filters_take_a_completed_octree():
    """Each region counts once, the contour of a completed hierarchy closes, and the
    ghost cells beside a finer region hold its averages."""
    tree, _ = _octree(3, 8, 2, 3)
    levels = [[_leaf(tuple(8 * a for a in p), (8,) * 3, 0.5 ** level / 8, dtype=tack.f32)
               for p in sorted(tree[level])] for level in range(3)]
    centre, radius = 1.0, 0.7
    for given in levels:
        for box in given:
            x = td.cell_centers(box).values.numpy().reshape(-1, 3)
            r = np.sqrt(((x - centre) ** 2).sum(axis=1)) - radius
            box.fields["r"] = td.Field(td.Constant(box), tack.array(r.astype(np.float32)))
    amr = td.AMRDataSet.from_leaves(levels, (2, 2))
    total = sum(float(b.fields["m"].values.numpy().sum()) for g in levels for b in g)
    owned = sum(float(b.fields["m"].values.numpy()[
        (b.ghosts.cells.numpy() & Ghosts.REFINEDCELL) == 0].sum()) for _, b in amr)
    np.testing.assert_allclose(owned, total, rtol=1e-12)

    surface = td.contour(td.dual_grid(amr), "r", 0.0)
    triangles = _triangles(surface)
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    assert len(triangles) and (count == 2).all()

    values = _by_index(amr, "c")
    grown = td.ghost_cells(amr, 1)
    checked = 0
    for level, box in grown:
        marks = box.ghosts.cells.numpy()
        c = box.fields["c"].values.numpy()
        extent = [m - 1 for m in box.topology.point_dims]
        for k, index in enumerate(itertools.product(*[range(m) for m in reversed(extent)])):
            at = tuple(int(i + o) for i, o in zip(reversed(index), box.topology.offset))
            if marks[k] & Ghosts.DUPLICATECELL and (level, at) in values:
                assert c[k] == values[(level, at)]
                checked += 1
    assert checked


def _triangles(surface):
    return surface.topology.connectivity.numpy().reshape(-1, 3)


def test_regions_are_the_leaves_as_one_mesh():
    """``connected_components`` of a completed octree finds the regions its leaves have:
    cells of the 3D field above a value, joined by hand through their touching boxes."""
    tree, _ = _octree(2, 8, 3, 5)
    levels = [[_leaf(tuple(8 * a for a in p), (8, 8), 0.5 ** level) for p in sorted(tree[level])]
              for level in range(4)]
    rng = np.random.default_rng(1)
    for given in levels:
        for box in given:
            box.fields["q"] = td.Field(td.Constant(box), tack.array(rng.random(64)))
    amr = td.AMRDataSet.from_leaves(levels, (2, 2, 2))
    region = td.connected_components(amr, within=("q", 0.7, 1.0))
    found = amr.with_field("region", region.fields["region"])
    lo, hi, labels = [], [], []
    for level, box in found:
        q = box.fields["q"].values.numpy()
        taken = ((box.ghosts.cells.numpy() & Ghosts.REFINEDCELL) == 0) & (q >= 0.7)
        ij = np.stack(np.meshgrid(np.arange(8), np.arange(8)), -1).reshape(-1, 2)
        size = 2 ** (3 - level)
        at = (ij + np.asarray(box.topology.offset))[taken] * size
        lo.append(at)
        hi.append(at + size)
        got = box.fields["region"].values.numpy()
        assert (got[~taken] == -1).all()
        labels.append(got[taken])
    lo, hi, labels = np.concatenate(lo), np.concatenate(hi), np.concatenate(labels)
    root = np.arange(len(lo))
    touch = ((lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None])).all(axis=2)
    while True:
        new = np.where(touch, root[None], len(lo)).min(axis=1)
        if (new == root).all():
            break
        root = new
    pairs = set(zip(root.tolist(), labels.tolist()))
    assert len(pairs) == len(np.unique(root)) == len(np.unique(labels)) > 1


def _single(kind):
    """``_NESTED["2d"]``'s leaves with single-precision fields, on the current device."""
    boxes, ratios = _NESTED["2d"]
    levels = _made(_stripped(boxes, ratios), ratios, kind, fields=False, dtype=tack.f32)
    rng = np.random.default_rng(4)
    for given in levels:
        for box in given:
            cells, points = box.num_cells, box.num_points
            for name, on, values, extent in (
                    ("c", td.Constant, rng.random(cells).astype(np.float32), None),
                    ("m", td.Constant, rng.random(cells).astype(np.float32), _EXTENSIVE),
                    ("n", td.Constant, rng.integers(0, 9, cells).astype(np.int32), _EXTENSIVE),
                    ("label", td.Constant, rng.integers(0, 9, cells).astype(np.int32), None),
                    ("p", td.H1, rng.random(points).astype(np.float32), None)):
                box.fields[name] = td.Field(on(box), tack.array(values), kind=extent)
    return levels, ratios


def _same(a, b):
    for (_, ours), (_, theirs) in zip(a, b, strict=True):
        assert ours.topology.offset == theirs.topology.offset
        for name in ("c", "m", "n", "label", "p"):
            np.testing.assert_allclose(ours.fields[name].values.numpy(),
                                       theirs.fields[name].values.numpy(), rtol=1e-6)


@pytest.mark.parametrize("kind", ["image", "rectilinear"])
def test_every_device_completes_a_hierarchy_alike(backend, kind):
    with tack.device("cpu"):
        levels, ratios = _single(kind)
        expected = td.AMRDataSet.from_leaves(levels, ratios)
    levels, ratios = _single(kind)
    got = td.AMRDataSet.from_leaves(levels, ratios)
    assert all(box.device == tack.device(backend) for _, box in got)
    _same(got, expected)


class _SecondCPU(CPUBackend):
    """A CPU backend posing as another device's: its arrays are not the default's."""

    display_name = "second device"

    @property
    def memory_domain(self):
        return ("cpu", 1)


def test_leaves_on_two_devices():
    """An added box is on its first child's device, its values from children on both."""
    second = dispatch.as_device(_SecondCPU())
    levels, ratios = _single("image")
    expected = td.AMRDataSet.from_leaves(levels, ratios)
    moved = [[box.to_device(second) if k % 2 else box for k, box in enumerate(given)]
             for given in levels]
    got = td.AMRDataSet.from_leaves(moved, ratios)
    assert len({id(box.device) for _, box in got}) == 2
    _same(got, expected)


# -- over MPI ranks ---------------------------------------------------------------------

def _tree_leaves(kind):
    tree, _ = _octree(2, 8, 3, 7)
    return [[_leaf(tuple(8 * a for a in p), (8, 8), 0.5 ** level, kind)
             for p in sorted(tree[level])] for level in range(4)], (2, 2, 2)


#: How the leaves are dealt: a box's rank from its level, its place there and the
#: number of ranks. "levels": a rank has one level's leaves, so none on some pairs of
#: levels. "one": every rank but the last has none.
_DEALS = {"turns": lambda level, k, ranks: k % ranks,
          "levels": lambda level, k, ranks: level % ranks,
          "one": lambda level, k, ranks: ranks - 1}


def completed_across(world):
    """This rank's boxes of each case completed over ``world``: ``{(case, deal, level, lo,
    hi): (added, marks, fields)}``."""
    out = {}
    cases = {f"{name} {kind}": (_made(_stripped(*_NESTED[name]), _NESTED[name][1], kind),
                                _NESTED[name][1])
             for name in _NESTED for kind in ("image", "rectilinear")}
    cases["octree"] = _tree_leaves("image")
    for name, (levels, ratios) in cases.items():
        for deal, rank_of in _DEALS.items():
            mine = [[box for k, box in enumerate(given)
                     if rank_of(level, k, world.size) == world.rank]
                    for level, given in enumerate(levels)]
            amr = td.AMRDataSet.from_leaves(mine, ratios, world=world)
            for level, pieces in enumerate(amr.levels):
                first = amr._first[level]
                added = amr.added(level)
                assert len(added) == len(amr.boxes(level))
                assert not added[first:first + len(mine[level])].any()
                assert added[first + len(mine[level]):first + len(pieces)].all()
                for k, box in enumerate(pieces):
                    lo, hi = amr.boxes(level)[first + k].tolist()
                    out[(name, deal, level, tuple(lo), tuple(hi))] = (
                        bool(added[first + k]), box.ghosts.cells.numpy(), box.world_positions(),
                        {n: box.fields[n].values.numpy() for n in _FIELDS})
    return out


def refused_across(world):
    """What one rank's leaves alone are wrong in is refused on every rank."""
    box = _leaf((8 * world.rank, 0), (4, 4), 1.0, fields=world.rank == 0)
    fine = _leaf((16 * world.rank + 8, 0), (4, 4), 0.5, fields=world.rank == 0)
    with pytest.raises(ValueError, match="the same fields"):
        td.AMRDataSet.from_leaves([[box], [fine]], (2,), world=world)
    coarse = _leaf((8 * world.rank, 0), (4, 4), 1.0, fields=False)
    if world.rank == 0:
        coarse = td.DataSet(coarse.topology, coarse.positions())
    fine = _leaf((16 * world.rank + 8, 0), (8, 8), 0.5, fields=False)
    with pytest.raises(ValueError, match="image or rectilinear"):
        td.AMRDataSet.from_leaves([[coarse], [fine]], (2,), world=world)


def check_across(parts):
    """The ranks' boxes together are one process's: the same boxes, each on one rank, with
    the same marks, places and values (sums in another order of boxes aside)."""
    whole = completed_across(tc.World())
    together = {}
    for part in parts:
        assert not together.keys() & part.keys()
        together.update(part)
    assert together.keys() == whole.keys()
    for key, (added, marks, points, fields) in together.items():
        other = whole[key]
        assert added == other[0], key
        np.testing.assert_array_equal(marks, other[1], err_msg=str(key))
        np.testing.assert_allclose(points, other[2], rtol=1e-12, err_msg=str(key))
        for name in _FIELDS:
            np.testing.assert_allclose(fields[name], other[3][name], rtol=1e-6,
                                       atol=1e-7, err_msg=f"{name} {key}")


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_complete_one_process_s_hierarchy(mpiexec, ranks):
    run = mpiexec(ranks, os.path.join(os.path.dirname(__file__), "_amr_leaves_mpi.py"))
    assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr


# -- the boxes added --------------------------------------------------------------------

def _boxes(rows):
    out = np.zeros((len(rows), 2, 3), np.int64)
    out[:, 1] = 1
    for k, (lo, hi) in enumerate(rows):
        out[k, 0, :len(lo)], out[k, 1, :len(hi)] = lo, hi
    return out


def _cells(boxes, d):
    found = [c for b in boxes for c in itertools.product(*[range(b[0, a], b[1, a])
                                                           for a in range(d)])]
    assert len(found) == len(set(found))
    return set(found)


def test_boxes_that_share_a_face_are_joined():
    tiles = _boxes([((2 * i, 2 * j), (2 * i + 2, 2 * j + 2)) for i in range(4) for j in range(3)])
    assert _joined(tiles, 2).tolist() == _boxes([((0, 0), (8, 6))]).tolist()
    ell = _boxes([((0, 0), (2, 2)), ((2, 0), (4, 2)), ((0, 2), (2, 4))])
    assert len(_joined(ell, 2)) == 2 and _cells(_joined(ell, 2), 2) == _cells(ell, 2)
    # With a number a box, the least of those each joined box is made of.
    joined, first = _joined(ell, 2, np.array([7, 5, 3]))
    assert joined.tolist() == _joined(ell, 2).tolist()
    for box, k in zip(joined, first):
        assert k == min(n for part, n in zip(ell, (7, 5, 3))
                        if (box[0] <= part[0]).all() and (part[1] <= box[1]).all())


@pytest.mark.parametrize("reach", [5, 2 ** 40])
def test_rows_are_ordered_as_lexsort_does(reach):
    """By one packed key where the ranges fit in 64 bits, else by ``np.lexsort``."""
    rng = np.random.default_rng(1)
    columns = [rng.integers(-reach, reach, 200) for _ in range(3)]
    np.testing.assert_array_equal(_order(columns), np.lexsort(columns))
    assert _order([np.zeros(0, np.int64)] * 2).size == 0


@pytest.mark.parametrize("d", [1, 2, 3])
def test_overlapping_boxes_are_made_disjoint(d):
    rng = np.random.default_rng(d)
    lo = rng.integers(0, 8, (12, d))
    boxes = _boxes([(a, a + s) for a, s in zip(lo, rng.integers(1, 5, (12, d)))])
    every = {c for b in boxes for c in itertools.product(*[range(b[0, a], b[1, a])
                                                           for a in range(d)])}
    assert _cells(_disjoint(boxes, d), d) == every
    assert _cells(_joined(_disjoint(boxes, d), d), d) == every


def test_fine_boxes_that_share_a_coarse_cell_give_one_parent():
    """Two boxes split a coarse cell between them (odd seams), over nothing: their
    coarsened boxes overlap, and the parent covers the cell once."""
    leaves = [[_leaf((4, 0), (4, 4), 1.0)],
              [_leaf((0, 0), (3, 8), 0.5), _leaf((3, 0), (5, 8), 0.5)]]
    amr = td.AMRDataSet.from_leaves(leaves, (2,))
    assert amr.boxes(0)[amr.added(0)].tolist() == _boxes([((0, 0), (4, 4))]).tolist()
    whole = td.AMRDataSet([[_leaf((0, 0), (8, 4), 1.0)], leaves[1]], (2,))
    td.average_down(whole, "c")
    ours, theirs = _by_index(amr, "c"), _by_index(whole, "c")
    for key in theirs:
        np.testing.assert_allclose(ours[key], theirs[key], rtol=1e-12)


# -- what is refused --------------------------------------------------------------------

def test_hierarchies_that_cannot_be_completed_are_refused():
    make = td.AMRDataSet.from_leaves
    coarse = _leaf((0, 0), (4, 4), 1.0)
    with pytest.raises(ValueError, match="overlap"):
        make([[coarse, _leaf((3, 0), (4, 4), 1.0)]])
    with pytest.raises(ValueError, match="lies partly on box 0 of level 0"):
        make([[coarse], [_leaf((6, 0), (4, 4), 0.5)]], (2,))
    with pytest.raises(ValueError, match="cover only part of some cells"):
        make([[coarse], [_leaf((8, 0), (3, 4), 0.5)]], (2,))
    with pytest.raises(ValueError, match="not on lattices"):
        make([[coarse], [_leaf((8, 0), (4, 4), 0.4)]], (2,))
    curved = td.DataSet(coarse.topology, coarse.positions())
    with pytest.raises(ValueError, match="image or rectilinear"):
        make([[curved], [_leaf((8, 0), (4, 4), 0.5, fields=False)]], (2,))
    with pytest.raises(ValueError, match="the same fields.*'c'"):
        make([[coarse], [_leaf((8, 0), (4, 4), 0.5, fields=False)]], (2,))
    with pytest.raises(ValueError, match="at least one level"):
        make([])


def test_fields_that_cannot_be_averaged_are_refused():
    def leaves(space, **kwargs):
        boxes = [_leaf((0, 0), (4, 4), 1.0, fields=False), _leaf((8, 0), (4, 4), 0.5, fields=False)]
        for box in boxes:
            target = space(box)
            box.fields["q"] = td.Field(target, tack.zeros(target.size, tack.f64), **kwargs)
        return [[boxes[0]], [boxes[1]]]

    with pytest.raises(ValueError, match="extensive point field.*'q'"):
        td.AMRDataSet.from_leaves(leaves(td.H1, kind=_EXTENSIVE), (2,))
    with pytest.raises(TypeError, match="'q' is in L2"):
        td.AMRDataSet.from_leaves(leaves(lambda box: td.L2(box, 1)), (2,))
