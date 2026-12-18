# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``connected_components`` of an AMR hierarchy (#580, steps 1 and 2): two visible cells
are connected where they touch, at a face, an edge or a corner, within a level or
across levels, at any refinement ratio; regions numbered by their lowest cell in the
hierarchy's order; ``min_size`` in finest-level cells; ``within`` a cell field's range.
Held to a reference made on the host from the cells as boxes on the finest lattice,
and over 2 and 3 MPI ranks to one process (``_amr_components_mpi.py``)."""

import os

import numpy as np
import pytest
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick


def _hierarchy(case, seed=0, hide=0.0, d=3):
    """The case's hierarchy with a random cell field ``u`` in [0, 1), and with ``hide``
    that fraction of cells hidden, each box drawn alone."""
    return amr_of(*_boxes(case, seed, hide, d))


def _boxes(case, seed=0, hide=0.0, d=3):
    """``_hierarchy``'s boxes, level by level, and its ratios."""
    if d == 2:
        spec = [[((0, 0), (8, 6)), ((8, 0), (4, 6))], [((4, 2), (12, 6)), ((16, 4), (4, 4))]]
        spacing, ratios = [1.0, 0.5], [2]
    elif case == "jump of two":
        spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
                [((6, 6, 6), (4, 2, 2))]]
        spacing, ratios = [1.0, 0.5, 0.25], [2, 2]
    else:                                                   # ratio 4
        spec = [[((0, 0, 0), (6, 6, 6))], [((4, 4, 4), (12, 8, 8)), ((4, 12, 4), (8, 4, 4))]]
        spacing, ratios = [1.0, 0.25], [4]
    rng = np.random.default_rng(seed)
    levels = []
    for lv, (level, h) in enumerate(zip(spec, spacing)):
        boxes = []
        for k, (lo, cells) in enumerate(level):
            box = image(lo, cells, h)
            box.fields["u"] = td.Field(td.Constant(box),
                                       tack.array(rng.random(box.num_cells).astype(np.float32)))
            if hide:
                mark = np.random.default_rng(100 * lv + k).random(box.num_cells) < hide
                box.ghosts = Ghosts(cells=tack.array(np.where(mark, Ghosts.HIDDENCELL, 0)
                                                     .astype(np.uint8)))
            boxes.append(box)
        levels.append(boxes)
    return levels, ratios


def _reference(amr, within=None, min_size=None):
    """Each cell's region in the box set's order, made on the host: the cells as closed
    boxes on the finest lattice, two taken cells connected where their boxes meet."""
    d = amr.dimension
    nlevels = amr.num_levels
    scale = np.ones((nlevels, 3), np.int64)
    for level in range(nlevels - 2, -1, -1):
        scale[level] = scale[level + 1] * np.asarray(amr.ratios[level], np.int64)
    lows, highs, taken = [], [], []
    for level, box in amr:
        dims = np.ones(3, np.int64)
        dims[:d] = np.array(box.topology.point_dims[:d]) - 1
        lo = np.zeros(3, np.int64)
        lo[:d] = box.topology.offset[:d]
        k, j, i = np.meshgrid(*(np.arange(n) for n in dims[::-1]), indexing="ij")
        q = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1) + lo
        lows.append(q * scale[level])
        highs.append((q + 1) * scale[level])
        marks = box.ghosts.cells.numpy() if box.ghosts is not None else np.zeros(len(q))
        ok = (marks.astype(np.int64) & 40) == 0
        if within is not None:
            v = box.fields[within[0]].values.numpy()
            ok &= (v >= within[1]) & (v <= within[2])
        taken.append(ok)
    lo, hi, taken = np.concatenate(lows), np.concatenate(highs), np.concatenate(taken)
    n = len(lo)
    parent = np.arange(n)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    live = np.flatnonzero(taken)
    meets = np.all((lo[live, None, :] <= hi[None, live, :])
                   & (lo[None, live, :] <= hi[live, None, :]), axis=2)
    for a, b in zip(*np.nonzero(np.triu(meets, 1))):
        ra, rb = root(live[a]), root(live[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([root(x) for x in range(n)])
    region = np.full(n, -1)
    order = {r: k for k, r in enumerate(sorted(set(roots[live].tolist())))}
    region[live] = [order[r] for r in roots[live]]
    if min_size is not None:
        weight = np.prod((hi - lo)[:, :d], axis=1)
        sizes = np.bincount(region[live], weights=weight[live], minlength=len(order))
        keep = sizes >= min_size
        renumber = np.cumsum(keep) - 1
        region = np.where((region >= 0) & keep[np.maximum(region, 0)],
                          renumber[np.maximum(region, 0)], -1)
    return region


@pytest.mark.parametrize("case", ["jump of two", "ratio 4"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_regions_are_the_cells_that_touch_across_boxes_and_levels(case, seed):
    """A random field's cells in range: many small regions, joined through faces,
    edges and corners of siblings and of other levels (at ratio 4 too, where a fine
    cell against a coarse face shares no point with it), numbered by their lowest
    cell: the host's regions, number for number."""
    amr = _hierarchy(case, seed)
    # Below the 26-neighbour percolation threshold (about 10% in 3D): many regions.
    within = ("u", 0.0, 0.06)
    out = td.connected_components(amr, within=within)
    expected = _reference(amr, within)
    np.testing.assert_array_equal(out.fields["region"].values.numpy(), expected)
    assert expected.max() >= 2                      # several regions, so a real test


def test_holes_and_the_whole_hierarchy():
    """Without ``within`` every leaf is in one region, hidden and refined cells in
    none; with holes too, the host's regions."""
    amr = _hierarchy("jump of two")
    region = td.connected_components(amr).fields["region"].values.numpy()
    np.testing.assert_array_equal(region, _reference(amr))
    assert set(region.tolist()) == {-1, 0}
    holed = _hierarchy("ratio 4", hide=0.3)
    within = ("u", 0.0, 0.6)
    np.testing.assert_array_equal(
        td.connected_components(holed, within=within).fields["region"].values.numpy(),
        _reference(holed, within))


def test_a_2d_hierarchy():
    amr = _hierarchy(None, seed=3, d=2)
    within = ("u", 0.0, 0.5)
    np.testing.assert_array_equal(
        td.connected_components(amr, within=within).fields["region"].values.numpy(),
        _reference(amr, within))


@pytest.mark.parametrize("least", [1, 9, 40])
def test_min_size_counts_finest_cells(least):
    """A region's size is the finest-level cells it covers (a level-0 cell at ratio 4
    counts 64): regions under ``min_size`` dropped, the rest numbered again."""
    amr = _hierarchy("ratio 4", seed=5)
    within = ("u", 0.0, 0.08)
    out = td.connected_components(amr, within=within, min_size=least)
    np.testing.assert_array_equal(out.fields["region"].values.numpy(),
                                  _reference(amr, within, least))


def test_points_take_their_cells_region_and_the_regions_go_back_on_the_boxes():
    """A box's point takes the region of a taken cell of its box around it, -1 with
    none; ``with_field`` puts ``region`` back on the boxes."""
    amr = _hierarchy("jump of two", seed=1)
    out = td.connected_components(amr, within=("u", 0.0, 0.5))
    cells = out.fields["region"].values.numpy()
    points = out.fields["point_region"].values.numpy()
    assert len(points) == out.num_points and set(points.tolist()) <= set(cells.tolist())
    back = amr.with_field("region", out.fields["region"])
    joined = np.concatenate([box.fields["region"].values.numpy() for _, box in back])
    np.testing.assert_array_equal(joined, cells)


def test_refusals():
    amr = _hierarchy("jump of two")
    with pytest.raises(ValueError, match="point clouds"):
        td.connected_components(amr, radius=0.1)
    with pytest.raises(ValueError, match="surface"):
        td.connected_components(amr, feature_angle=30)
    with pytest.raises(ValueError, match="within is"):
        td.connected_components(amr, within=("u", 0.0))
    with pytest.raises(ValueError, match="within is for an AMRDataSet"):
        td.connected_components(image((0, 0, 0), (2, 2, 2), 1.0), within=("c", 0, 1))


def test_on_every_device(backend):
    amr = _hierarchy("ratio 4", seed=2)
    within = ("u", 0.0, 0.06)
    np.testing.assert_array_equal(
        td.connected_components(amr, within=within).fields["region"].values.numpy(),
        _reference(amr, within))


# -- over MPI ranks (step 2) -------------------------------------------------------------

#: ``(case, seed, hide, d, within, min_size)``: each run over ranks, the boxes of each
#: level dealt to the ranks in turn. At 3 ranks "ratio 4" leaves a rank without boxes.
MPI_CASES = [("jump of two", 0, 0.0, 3, ("u", 0.0, 0.06), None),
             ("ratio 4", 1, 0.0, 3, ("u", 0.0, 0.06), None),
             ("ratio 4", 2, 0.3, 3, ("u", 0.0, 0.6), None),
             ("jump of two", 3, 0.0, 3, None, None),
             (None, 3, 0.0, 2, ("u", 0.0, 0.5), None),
             ("ratio 4", 5, 0.0, 3, ("u", 0.0, 0.08), 9),
             ("jump of two", 4, 0.0, 3, ("u", 0.0, 0.3), 40)]


def dealt(levels, ranks, rank):
    """Rank ``rank``'s share of each level's boxes, as ``_amr_mpi``'s ``across``."""
    return [level[rank::ranks] for level in levels]


def regions_across(world, by_rows=False):
    """Each case's regions over this rank's boxes, ``{(case, level, box): regions}``,
    the box by its place in its level of the whole; with ``by_rows``, the contacts and
    pairs made unique by rows, as a hierarchy too large for one key makes them."""
    from tack.dataset.algorithms import _amr_components

    if by_rows:
        limit, _amr_components._KEY_LIMIT = _amr_components._KEY_LIMIT, 0
        try:
            return regions_across(world)
        finally:
            _amr_components._KEY_LIMIT = limit
    out = {}
    for n, (case, seed, hide, d, within, least) in enumerate(MPI_CASES):
        levels, ratios = _boxes(case, seed, hide, d)
        chosen = dealt([list(range(len(level))) for level in levels], world.size, world.rank)
        amr = amr_of([[levels[lv][k] for k in ks] for lv, ks in enumerate(chosen)], ratios,
                     world=world)
        result = td.connected_components(amr, within=within, min_size=least)
        back = amr.with_field("region", result.fields["region"])
        for (lv, box), k in zip(back, [k for ks in chosen for k in ks]):
            out[(n, lv, k)] = box.fields["region"].values.numpy().tolist()
    return out


def regions_whole(ranks):
    """``regions_across``' answer in one process: each level's boxes in the order the
    ranks give them (a rank's after the lower ranks'), so the hierarchy's order, which
    numbers the regions, is the same."""
    out = {}
    for n, (case, seed, hide, d, within, least) in enumerate(MPI_CASES):
        levels, ratios = _boxes(case, seed, hide, d)
        order = [[k for r in range(ranks) for k in dealt([list(range(len(level)))],
                                                         ranks, r)[0]] for level in levels]
        amr = amr_of([[levels[lv][k] for k in ks] for lv, ks in enumerate(order)], ratios)
        region = td.connected_components(amr, within=within, min_size=least)
        np.testing.assert_array_equal(region.fields["region"].values.numpy(),
                                      _reference(amr, within, least))
        back = amr.with_field("region", region.fields["region"])
        for (lv, box), k in zip(back, [k for ks in order for k in ks]):
            out[(n, lv, k)] = box.fields["region"].values.numpy().tolist()
    return out


def test_regions_over_mpi_ranks_are_one_process_regions(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_amr_components_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr


def test_regions_across_one_rank_are_the_whole():
    """``regions_across`` on one rank, through the same path as over ranks' checks."""
    from tack import communication as tc

    assert regions_across(tc.World()) == regions_whole(1)
