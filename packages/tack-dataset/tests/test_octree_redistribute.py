# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree's leaves redistributed into kd regions (plan ``octree-redistribution.md``):
``td.kd_cuts`` and ``td.redistribute`` of a rank's local forest. The cuts lie on a
lattice and are the same on every rank however the forest was cut; every leaf
belongs to the region its centre lies in, once, its values and marks with it; a
leaf a plane crosses is a ``DUPLICATECELL`` copy in the other regions it meets,
beside the ghost ring. Ranks are simulated by threads (``test_octree_ghosts``'
``_run``), and run under ``mpiexec`` (``_octree_redistribute_mpi.py``)."""

import os

import numpy as np
import pytest
from test_octree_ghosts import _run
from test_octree_local import CUTS, _with_field, local, parts
from test_octree_topology import CASES, IDS, _boxes

import tack.dataset as td
from tack.dataset.algorithms._octree_redistribute import _at, _lattice, regions_of
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick

_REMOTE = int(Ghosts.REMOTECELL)
_DUPLICATE = int(Ghosts.DUPLICATECELL)
_HIDDEN = int(Ghosts.HIDDENCELL)


def _world_boxes(octree):
    """Each node's box in world coordinates, ``(n, 3)`` ``lo`` and ``hi``, from its
    lattice box (a 2D octree's z its plane's)."""
    lo, hi = _boxes(octree)
    finest = octree.finest
    dims, axes, origin = _lattice(octree)
    out = []
    for corner in (lo, hi):
        world = np.zeros((len(corner), 3))
        for a in range(3):
            if a < octree.dimension:
                world[:, a] = _at(axes[a], corner[:, a] >> finest,
                                  corner[:, a] & ((1 << finest) - 1), finest)
            else:
                world[:, a] = axes[a][0]
        out.append(world + origin)
    return out


def _rows(tree, level, key):
    return {(int(t), int(lv), int(k)) for t, lv, k in zip(tree, level, key)}


def _redistributed(whole, cut, count=3, cuts_parts=None):
    """Every rank's redistributed forest of ``whole`` cut by ``cut``."""
    def run(world):
        part = local(whole, parts(whole, cut, count)[world.rank], world)
        return td.redistribute(part, td.kd_cuts(part, cuts_parts))
    return _run(count, run)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_the_cuts_are_the_same_on_every_rank_however_the_forest_is_cut(name, make):
    """``kd_cuts`` gives every rank the same planes, whatever partition it starts from;
    its regions tile the roots' box, and every plane lies on a quarter root."""
    whole = _with_field(make())
    seen = []
    for cut in CUTS:
        cuts = _run(3, lambda world, cut=cut: td.kd_cuts(
            local(whole, parts(whole, cut)[world.rank], world)))
        assert all(c == cuts[0] for c in cuts)
        seen.append(cuts[0])
    assert all(c == seen[0] for c in seen)
    cuts = seen[0]
    regions = np.array(cuts.regions)
    d = whole.dimension
    dims, axes, origin = _lattice(whole)
    lo = np.array([axes[a][0] + origin[a] for a in range(3)])
    hi = np.array([axes[a][-1] + origin[a] for a in range(3)])
    sides = (regions[:, 1::2] - regions[:, ::2])[:, :d]
    assert np.isclose(sides.prod(axis=1).sum(), (hi - lo)[:d].prod())
    for a in range(len(regions)):
        overlap = np.clip(np.minimum(regions[a, 1::2], regions[:, 1::2])
                          - np.maximum(regions[a, ::2], regions[:, ::2]), 0, None)[:, :d]
        overlap[a] = 0
        assert overlap.prod(axis=1).max() == 0
    for axis, position, _, _ in cuts.tree:
        lines = axes[axis] + origin[axis]
        i = min(np.searchsorted(lines, position, side="right") - 1, len(lines) - 2)
        quarters = (position - lines[i]) / (lines[i + 1] - lines[i]) * 4
        assert np.isclose(quarters, round(quarters))


def test_a_level_puts_the_planes_on_its_lattice():
    """``level=0`` cuts between roots only; the leaves balance better on a finer
    lattice."""
    whole = _with_field(CASES[1][1]())                     # ramses 3D

    def run(world, level):
        part = local(whole, parts(whole, "along the curve")[world.rank], world)
        cuts = td.kd_cuts(part, level=level)
        moved = td.redistribute(part, cuts)
        m = moved.marks.numpy()
        return cuts, int((moved.is_leaf & ((m & (_REMOTE | _DUPLICATE)) == 0)).sum())

    roots = _run(3, lambda world: run(world, 0))
    dims, axes, origin = _lattice(whole)
    for axis, position, _, _ in roots[0][0].tree:
        assert np.isclose(np.abs(axes[axis] + origin[axis] - position).min(), 0)
    finer = _run(3, lambda world: run(world, 2))
    spread = [max(c for _, c in out) / np.mean([c for _, c in out]) for out in (roots, finer)]
    assert spread[1] <= spread[0]


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_each_leaf_belongs_to_the_region_its_centre_is_in(name, make, cut):
    """Every leaf of the whole forest is one rank's own leaf after the move, the rank
    holding the region its centre lies in, with its values and whether it is
    hidden."""
    whole = _with_field(make())
    out = _redistributed(whole, cut)
    cuts = out[0].cuts
    leaf = np.flatnonzero(whole.is_leaf)
    lo, hi = _world_boxes(whole)
    region = cuts.region_of((lo[leaf] + hi[leaf]) / 2)
    shares = np.array_split(np.arange(len(cuts.regions)), len(out))
    expected = {}
    for k, node in zip(region, leaf):
        rank = next(r for r, share in enumerate(shares) if k in share)
        expected[(int(whole._tree[node]), int(whole._level[node]), int(whole._key[node]))] = \
            (rank, float(whole.fields["s"].numpy()[node]),
             bool(whole.marks.numpy()[node] & _HIDDEN))
    got = {}
    for rank, forest in enumerate(out):
        marks = forest.marks.numpy()
        own = np.flatnonzero(forest.is_leaf & ((marks & (_REMOTE | _DUPLICATE)) == 0))
        values = forest.fields["s"].numpy()
        for node in own:
            row = (int(forest._tree[node]), int(forest._level[node]), int(forest._key[node]))
            assert row not in got
            got[row] = (rank, float(values[node]), bool(marks[node] & _HIDDEN))
    assert got == expected


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_leaf_a_plane_crosses_is_a_copy_in_the_other_regions(name, make):
    """A leaf whose box reaches into a region its centre is not in is there as a
    ``DUPLICATECELL`` copy, with its owner's value; the ring's ghosts beside it."""
    whole = _with_field(make())
    out = _redistributed(whole, "along the curve")
    cuts = out[0].cuts
    leaf = np.flatnonzero(whole.is_leaf)
    lo, hi = _world_boxes(whole)
    d = whole.dimension
    centre_region = cuts.region_of((lo[leaf] + hi[leaf]) / 2)
    shares = np.array_split(np.arange(len(cuts.regions)), len(out))
    rank_of = np.concatenate([np.full(len(share), r) for r, share in enumerate(shares)])
    crossing = 0
    for rank, forest in enumerate(out):
        marks = forest.marks.numpy()
        copies = forest.is_leaf & ((marks & _DUPLICATE) != 0)
        held = {(int(t), int(lv), int(k)): float(v) for t, lv, k, v in
                zip(forest._tree[copies], forest._level[copies], forest._key[copies],
                    forest.fields["s"].numpy()[copies])}
        for k in regions_of(cuts, forest.world)[rank]:
            box = np.asarray(cuts.regions[k])
            meets = np.all((lo[leaf, :d] < box[1::2][:d]) & (hi[leaf, :d] > box[::2][:d]),
                           axis=1)
            # Leaves owned by another rank's region: copies here.
            for node in leaf[meets & (rank_of[centre_region] != rank)]:
                row = (int(whole._tree[node]), int(whole._level[node]), int(whole._key[node]))
                assert held[row] == float(whole.fields["s"].numpy()[node])
                crossing += 1
    if whole.finest > 2:
        assert crossing > 0


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_the_ring_comes_with_the_leaves(name, make):
    """Every leaf that touches, by a face, an edge or a corner, one a rank holds in
    its regions (its own, or a copy of one crossing into them) is on that rank too:
    the ring a reconstruction reads near the regions' edges, sent with the leaves
    rather than probed for."""
    whole = _with_field(make())
    out = _redistributed(whole, "every third leaf")
    cuts = out[0].cuts
    leaf = np.flatnonzero(whole.is_leaf)
    lo, hi = _world_boxes(whole)
    lo, hi = lo[leaf], hi[leaf]
    index = {(int(whole._tree[n]), int(whole._level[n]), int(whole._key[n])): i
             for i, n in enumerate(leaf)}
    d = whole.dimension
    for rank, forest in enumerate(out):
        marks = forest.marks.numpy()
        held = forest.is_leaf & ((marks & _REMOTE) == 0)
        here = np.zeros(len(leaf), bool)
        for row in _rows(forest._tree[held], forest._level[held], forest._key[held]):
            here[index[row]] = True
        # What lies in the rank's regions: the leaves whose boxes overlap them.
        inside = np.zeros(len(leaf), bool)
        for k in regions_of(cuts, forest.world)[rank]:
            box = np.asarray(cuts.regions[k])
            inside |= np.all((lo[:, :d] < box[1::2][:d]) & (hi[:, :d] > box[::2][:d]), axis=1)
        assert not (inside & ~here).any()
        touching = np.zeros(len(leaf), bool)
        for x, y in zip(lo[inside][:, :d], hi[inside][:, :d]):
            touching |= np.all((lo[:, :d] <= y) & (hi[:, :d] >= x), axis=1)
        assert not (touching & ~here).any()


def _foreign_cuts(octree):
    """Cuts an octree did not make: planes at 37% of x and 61% of y across its roots'
    box, off any lattice, three regions."""
    from tack.dataset.algorithms.redistribute import Cuts

    dims, axes, origin = _lattice(octree)
    lo = [axes[a][0] + origin[a] for a in range(3)]
    hi = [axes[a][-1] + origin[a] for a in range(3)]
    x = lo[0] + 0.37 * (hi[0] - lo[0])
    y = lo[1] + 0.61 * (hi[1] - lo[1])
    return Cuts([(0, x, -1, 1), (1, y, -2, -3)],
                [(lo[0], x, lo[1], hi[1], lo[2], hi[2]),
                 (x, hi[0], lo[1], y, lo[2], hi[2]),
                 (x, hi[0], y, hi[1], lo[2], hi[2])])


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_cuts_it_did_not_make(name, make):
    """Any ``Cuts`` redistributes an octree (a mesh's, another octree's): planes off
    the lattice cross leaves of every level, each copied where it reaches and owned
    where its centre lies, every leaf once."""
    whole = _with_field(make())
    cuts = _foreign_cuts(whole)

    def run(world):
        part = local(whole, parts(whole, "along the curve")[world.rank], world)
        return td.redistribute(part, cuts)

    out = _run(3, run)
    assert all(forest.cuts == cuts for forest in out)
    leaf = np.flatnonzero(whole.is_leaf)
    lo, hi = _world_boxes(whole)
    owner = cuts.region_of((lo[leaf] + hi[leaf]) / 2)
    copies = 0
    seen = set()
    for rank, forest in enumerate(out):
        marks = forest.marks.numpy()
        own = forest.is_leaf & ((marks & (_REMOTE | _DUPLICATE)) == 0)
        rows = _rows(forest._tree[own], forest._level[own], forest._key[own])
        expected = {(int(whole._tree[n]), int(whole._level[n]), int(whole._key[n]))
                    for n in leaf[owner == rank]}
        assert rows == expected
        seen |= rows
        box = np.asarray(cuts.regions[rank])
        d = whole.dimension
        reaching = leaf[np.all((lo[leaf, :d] < box[1::2][:d]) & (hi[leaf, :d] > box[::2][:d]),
                               axis=1) & (owner != rank)]
        held = forest.is_leaf & ((marks & _DUPLICATE) != 0)
        assert _rows(whole._tree[reaching], whole._level[reaching], whole._key[reaching]) <= \
            _rows(forest._tree[held], forest._level[held], forest._key[held])
        copies += len(reaching)
    assert len(seen) == len(leaf) and copies > 0


@pytest.mark.parametrize("cut", CUTS)
def test_more_regions_than_ranks(cut):
    """Six regions on three ranks: two each, in order, every leaf still once."""
    whole = _with_field(CASES[1][1]())
    out = _redistributed(whole, cut, cuts_parts=6)
    assert regions_of(out[0].cuts, out[0].world) == [[0, 1], [2, 3], [4, 5]]
    assert all(forest.cuts == out[0].cuts for forest in out)
    own = set()
    for forest in out:
        marks = forest.marks.numpy()
        mine = forest.is_leaf & ((marks & (_REMOTE | _DUPLICATE)) == 0)
        rows = _rows(forest._tree[mine], forest._level[mine], forest._key[mine])
        assert not own & rows
        own |= rows
    leaf = whole.is_leaf
    assert own == _rows(whole._tree[leaf], whole._level[leaf], whole._key[leaf])


def test_what_redistribute_refuses():
    """A forest with its ring already, a split boundary, fewer regions than ranks and
    a negative lattice level are refused on every rank."""
    whole = _with_field(CASES[1][1]())

    def run(world):
        part = local(whole, parts(whole, "along the curve")[world.rank], world)
        with pytest.raises(ValueError, match="ghost ring"):
            td.redistribute(td.ghost_cells(part))
        with pytest.raises(ValueError, match="never split"):
            td.redistribute(part, boundary="split")
        with pytest.raises(ValueError, match="every rank needs one"):
            td.redistribute(part, td.kd_cuts(part, parts=2))
        with pytest.raises(ValueError, match="lattice"):
            td.kd_cuts(part, level=-1)
        return True

    assert all(_run(3, run))


def test_octree_redistribution_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_octree_redistribute_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr
