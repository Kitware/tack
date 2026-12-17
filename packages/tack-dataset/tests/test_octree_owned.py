# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Seams by ownership (plan ``octrees.md``, D10): over ranks, each rank's local
forest with its ghost ring emits only what its own leaves own, so the ranks'
outputs together are the whole forest's, cell for cell and bit for bit, however
the ranks are cut; reductions within a tree are the whole's bit for bit, across
trees to rounding. Ranks are simulated by threads, and run under ``mpiexec``
(``_octree_owned_mpi.py``)."""

import os

import numpy as np
import pytest
from test_octree_ghosts import _balanced, _run
from test_octree_local import local, parts
from test_octree_topology import CASES

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick

CUTS = ["along the curve", "every third leaf", "by trees"]
OCTREES = [("balanced 2D", lambda: _balanced(2)), ("balanced 3D", lambda: _balanced(3))] + \
    [c for c in CASES if "ramses" in c[0] or "random" in c[0]]
OCTREE_IDS = [c[0] for c in OCTREES]


def _field(octree):
    if "s" in octree.fields:
        return octree
    c = octree.centers()
    s = np.sin(2 * c[:, 0]) + np.cos(3 * c[:, 1]) + 0.5 * c[:, 2]
    s[~octree.is_leaf] = np.nan
    octree.fields = {"s": tack.array(s.astype(np.float32))}
    return octree


def _named(octree, nodes):
    return [(int(octree._tree[n]), int(octree._level[n]), int(octree._key[n])) for n in nodes]


def _over_ranks(whole, cut, body, size=3):
    """``body(grown)`` on each rank's local forest with its ring; the results by rank."""
    def run(world):
        grown = td.ghost_cells(local(whole, parts(whole, cut, size)[world.rank], world))
        return body(grown)
    return _run(size, run)


def _held(octree):
    """The nodes a rank holds: its own leaves, and the refined nodes with one of them
    below (an ancestor made for ghosts alone is the other ranks')."""
    from test_octree_topology import _boxes

    marks = octree.marks.numpy()
    own = octree.is_leaf & ((marks & (Ghosts.REMOTECELL | Ghosts.DUPLICATECELL)) == 0)
    lo, hi = _boxes(octree)
    held = own.copy()
    for n in np.flatnonzero(~octree.is_leaf):
        held[n] = (own & (octree._tree == octree._tree[n]) & (lo >= lo[n]).all(axis=1)
                   & (hi <= hi[n]).all(axis=1)).any()
    return held


def _dual_cells(octree):
    corners = 1 << octree.dimension
    leaf = np.flatnonzero(octree.is_leaf)
    rows = leaf[np.asarray(td.dual_grid(octree).topology.connectivity.numpy()).reshape(-1, corners)]
    return [tuple(_named(octree, row)) for row in rows]


def _cells_by_points(data, per_cell):
    """A dataset's cells as the tuples of their points' positions, exactly."""
    x = np.asarray(data.geometry.values.numpy()).reshape(-1, 3)
    if per_cell is None:
        offsets = np.asarray(data.topology.loop_offsets.numpy())
        loop = np.asarray(data.topology.loop_points.numpy())
        rows = [loop[offsets[c]:offsets[c + 1]] for c in range(data.num_cells)]
    else:
        rows = np.asarray(data.topology.connectivity.numpy()).reshape(-1, per_cell)
    return [tuple(sorted(map(tuple, x[row].tolist()))) for row in rows]


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name,make", OCTREES, ids=OCTREE_IDS)
def test_the_ranks_dual_cells_and_contours_are_the_wholes(name, make, cut, backend):
    whole = _field(make())
    d = whole.dimension
    value = float(np.nanpercentile(whole.fields["s"].numpy()[whole.is_leaf], 45))

    def body(grown):
        surface = td.contour(grown, "s", value)
        return _dual_cells(grown), _cells_by_points(surface, d)

    out = _over_ranks(whole, cut, body)
    cells = [c for o in out for c in o[0]]
    assert sorted(cells) == sorted(_dual_cells(whole))           # each once, none lost
    pieces = [c for o in out for c in o[1]]
    assert sorted(pieces) == sorted(_cells_by_points(td.contour(whole, "s", value), d))
    assert pieces


@pytest.mark.parametrize("cut", CUTS[:2])
@pytest.mark.parametrize("name,make", [c for c in OCTREES if "3D" in c[0]],
                         ids=[c[0] for c in OCTREES if "3D" in c[0]])
def test_the_ranks_slices_and_gradients_are_the_wholes(name, make, cut, backend):
    whole = _field(make())
    origin = np.asarray(whole.origin) + np.array([1.3, 0.9, 0.7])
    normal = (0.3, -0.5, 0.81)
    gradient = td.gradients(whole, "s").fields["gradient"].numpy().reshape(-1, 3)
    expected = dict(zip(_named(whole, range(whole.num_nodes)), map(tuple, gradient)))

    def body(grown):
        cut_ = td.slice_plane(grown, origin, normal, merge_points=False)
        g = td.gradients(grown, "s").fields["gradient"].numpy().reshape(-1, 3)
        own = grown.is_leaf & ((grown.marks.numpy() & (Ghosts.DUPLICATECELL | Ghosts.REMOTECELL
                                                       | Ghosts.HIDDENCELL)) == 0)
        ghost = (grown.marks.numpy() & Ghosts.DUPLICATECELL) != 0
        return (_cells_by_points(cut_, None),
                dict(zip(_named(grown, np.flatnonzero(own)), map(tuple, g[own]))),
                np.isnan(g[ghost]).all())

    out = _over_ranks(whole, cut, body)
    polygons = [p for o in out for p in o[0]]
    assert sorted(polygons) == sorted(_cells_by_points(
        td.slice_plane(whole, origin, normal, merge_points=False), None))
    for _, mine, ghosts_nan in out:
        assert ghosts_nan
        for k, g in mine.items():
            np.testing.assert_array_equal(np.array(g), np.array(expected[k]))


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name,make", OCTREES, ids=OCTREE_IDS)
def test_averages_over_split_trees_are_the_wholes_bit_for_bit(name, make, cut, backend):
    whole = _field(make())
    up = td.average_up(whole).fields["s"].numpy()
    expected = dict(zip(_named(whole, range(whole.num_nodes)), up))

    def body(grown):
        mine = td.average_up(grown)
        return dict(zip(_named(mine, np.flatnonzero(_held(mine))),
                        mine.fields["s"].numpy()[_held(mine)]))

    for got in _over_ranks(whole, cut, body):
        for k, v in got.items():
            assert v == expected[k] or (np.isnan(v) and np.isnan(expected[k])), k


@pytest.mark.parametrize("cut", CUTS[:2])
@pytest.mark.parametrize("name,make", OCTREES, ids=OCTREE_IDS)
def test_a_depth_limit_over_ranks_is_the_wholes_each_node_once(name, make, cut, backend):
    whole = _field(make())
    for depth in range(1, whole.finest):
        limited = td.limit_depth(whole, depth)
        values = dict(zip(_named(limited, range(limited.num_nodes)), limited.fields["s"].numpy()))
        hidden = dict(zip(_named(limited, range(limited.num_nodes)),
                          (limited.marks.numpy() & Ghosts.HIDDENCELL) != 0))

        def body(grown, depth=depth):
            mine = td.limit_depth(grown, depth)
            marks = mine.marks.numpy()
            own = mine.is_leaf & ((marks & (Ghosts.REMOTECELL | Ghosts.DUPLICATECELL)) == 0)
            return (_named(mine, np.flatnonzero(own)), mine.fields["s"].numpy()[own],
                    (marks[own] & Ghosts.HIDDENCELL) != 0)

        out = _over_ranks(whole, cut, body)
        owned = [k for o in out for k in o[0]]
        assert sorted(owned) == sorted(k for k in values if limited.is_leaf[list(values).index(k)])
        for keys, got, h in out:
            for k, v, hh in zip(keys, got, h):
                assert v == values[k] or (np.isnan(v) and np.isnan(values[k])), (depth, k)
                assert hh == hidden[k]


@pytest.mark.parametrize("name,make", [c for c in OCTREES if "3D" in c[0]],
                         ids=[c[0] for c in OCTREES if "3D" in c[0]])
def test_sums_across_trees_are_the_wholes_to_rounding(name, make, backend):
    """Counts exactly; sums to rounding, f32's on a device without f64 (Metal)."""
    whole = _field(make())
    s = whole.fields["s"].numpy()
    edges = np.linspace(np.nanmin(s), np.nanmax(s), 7)
    h = td.histogram(whole, "s", edges, means=["s"])
    p = td.project_along(whole, "s", 2)
    columns = dict(zip(_named(p, range(p.num_nodes)), p.fields["s"].numpy()))

    def body(grown):
        return td.histogram(grown, "s", edges, means=["s"]), td.project_along(grown, "s", 2)

    for got, projected in _over_ranks(whole, "along the curve", body):
        np.testing.assert_array_equal(got.count, h.count)
        np.testing.assert_allclose(got.weight, h.weight, rtol=1e-4)
        np.testing.assert_allclose(got.means["s"], h.means["s"], rtol=1e-4)
        mine = dict(zip(_named(projected, range(projected.num_nodes)),
                        projected.fields["s"].numpy()))
        assert mine.keys() == columns.keys()
        np.testing.assert_allclose([mine[k] for k in columns], list(columns.values()),
                                   rtol=1e-4, atol=1e-6)


def _hidden_above(octree):
    """``octree`` with a field ``s``, a product of waves, and its leaves where it is
    below 0.25 hidden: islands of visible leaves, many regions."""
    c = octree.centers()
    s = np.sin(5 * c[:, 0] + 0.3) * np.sin(4 * c[:, 1] + 0.7)
    if octree.dimension == 3:
        s = s * np.sin(4 * c[:, 2] + 0.5)
    leaf = octree.is_leaf
    hidden = leaf & (s < 0.25)
    return td.OctreeDataSet(octree.roots, octree._tree, octree._level, octree._key,
                            fields={"s": s}, mask=hidden)


@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("name,make", OCTREES, ids=OCTREE_IDS)
def test_the_ranks_regions_are_the_wholes(name, make, cut, backend):
    """Connected components over ranks: each rank's own leaves and ghosts carry the
    region one process gives them, numbered alike, however the ranks are cut."""
    whole = _hidden_above(make())
    regions = td.connected_components(whole).fields["region"].numpy()
    expected = dict(zip(_named(whole, range(whole.num_nodes)), regions))
    assert len(np.unique(regions[regions >= 0])) > 1

    def body(grown):
        out = td.connected_components(grown)
        marks = out.marks.numpy()
        shown = out.is_leaf & ((marks & (Ghosts.HIDDENCELL | Ghosts.REMOTECELL)) == 0)
        return dict(zip(_named(out, np.flatnonzero(shown)),
                        out.fields["region"].numpy()[shown]))

    for got in _over_ranks(whole, cut, body):
        assert got and all(v == expected[k] for k, v in got.items())


@pytest.mark.parametrize("reduce", ["count", "sum", "mean", "min", "max"])
@pytest.mark.parametrize("name,make", [c for c in OCTREES if "3D" in c[0]],
                         ids=[c[0] for c in OCTREES if "3D" in c[0]])
def test_deposits_over_ranks_are_the_wholes(name, make, reduce, backend):
    """Points dealt to the ranks without regard to their leaves: each goes to the rank
    whose own leaf holds it, and the deposits on each rank's leaves and the nodes it
    holds are one process's: counts, least and greatest exactly, sums to rounding."""
    whole = _field(make())
    lo, side = (np.asarray(a.numpy()) for a in whole.geometry())
    box_lo, box_hi = lo.min(axis=0), (lo + side).max(axis=0)
    rng = np.random.default_rng(4)
    x = box_lo + rng.random((3000, 3)) * (box_hi - box_lo) + np.asarray(whole.origin)
    w = rng.random(3000).astype(np.float32)

    def deposited(octree, points):
        cloud = td.point_cloud(points[0])
        cloud.fields["w"] = td.Field(td.H1(cloud.topology), tack.array(points[1]))
        field = None if reduce == "count" else "w"
        return td.deposit(cloud, octree, field, reduce=reduce)

    one = deposited(whole, (x, w))
    expected = dict(zip(_named(one, range(one.num_nodes)), one.fields["deposit"].numpy()))

    def body(grown):
        r, size = grown.world.rank, grown.world.size
        out = deposited(grown, (x[r::size], w[r::size]))
        held = _held(out)
        return dict(zip(_named(out, np.flatnonzero(held)), out.fields["deposit"].numpy()[held]))

    for got in _over_ranks(whole, "along the curve", body):
        assert got
        keys = list(got)
        a = np.array([got[k] for k in keys], np.float64)
        b = np.array([expected[k] for k in keys], np.float64)
        if reduce in ("count", "min", "max"):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-5, equal_nan=True)


def test_seams_by_ownership_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_octree_owned_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr
