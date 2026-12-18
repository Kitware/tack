# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Finite volumes of an AMR hierarchy across box faces and levels (#580, step 4;
``docs/design/plans/amr-neighbour-filters.md``, D6 to D8): ``upwind_flux`` reading a
face's cells across box faces, and the reflux of ``net_flux``, ``divergence`` and
``perot``, held to references made on the host from the boxes' geometry."""

import os

import numpy as np
import pytest
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack.arrays import materialize

pytestmark = pytest.mark.quick


def _nested(case, ranks=1, rank=0, world=None):
    """Properly nested hierarchies, fine boxes on their coarse cells' lattice, each a
    coarse cell inside the next coarser level's boxes, across their siblings' seams;
    a random cell field ``u``. Over ``ranks``, rank ``rank`` holds every ``ranks``-th
    box of each level (``world`` its world); one process, the boxes in that order."""
    if case == "2d":
        spec = [[((0, 0), (4, 6)), ((4, 0), (4, 6))],
                [((2, 2), (6, 6)), ((8, 2), (4, 6))]]
        spacing, ratios = [1.0, 0.5], [2]
    elif case == "seam":
        # The fine region ends at the coarse boxes' seam (x = 4): its coarse-fine
        # faces there are each coarse box's surface faces.
        spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                [((4, 2, 2), (4, 4, 4))]]
        spacing, ratios = [1.0, 0.5], [2]
    elif case == "ratio 4":
        spec = [[((0, 0, 0), (6, 6, 6))],
                [((4, 4, 4), (8, 8, 8)), ((12, 4, 4), (8, 8, 8))]]
        spacing, ratios = [1.0, 0.25], [4]
    else:                                               # three levels, ratio 2
        # The third root box is far from the finer levels: the reflux skips it.
        spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4)), ((8, 0, 0), (4, 4, 4))],
                [((2, 2, 2), (4, 4, 4)), ((6, 2, 2), (6, 4, 4))],
                [((6, 6, 6), (8, 4, 4))]]
        spacing, ratios = [1.0, 0.5, 0.25], [2, 2]
    rng = np.random.default_rng(len(case))
    levels = []
    for level, h in zip(spec, spacing):
        boxes = []
        for lo, cells in level:
            box = image(lo, cells, h)
            box.fields["u"] = td.Field(td.Constant(box), tack.array(
                rng.random(box.num_cells).astype(np.float32)))
            boxes.append(box)
        levels.append(boxes)
    if world is not None:
        return amr_of([level[rank::ranks] for level in levels], ratios, world=world)
    order = [[box for r in range(ranks) for box in level[r::ranks]] for level in levels]
    return amr_of(order, ratios)


CASES = ["three levels", "seam", "ratio 4", "2d"]


def _faces(amr):
    centers = materialize(td.face_centers(amr).values).numpy().reshape(-1, 3)
    normals, areas = td.face_geometry(amr)
    return (centers, np.argmax(materialize(normals.values).numpy().reshape(-1, 3), axis=1),
            materialize(areas.values).numpy())


def _swirl(x):
    """Nonlinear and not separable: a separable field's midpoint fluxes are its exact
    ones times one factor a face size, so a coarse face's and its fine faces' agree
    around a closed region and leave nothing for the reflux to correct."""
    return np.stack([np.exp(0.3 * x[:, 0]) * x[:, 1] ** 2, np.sin(x[:, 0] * x[:, 2] + x[:, 1]),
                     x[:, 0] * x[:, 1] * x[:, 2]], axis=1)


def _flux(amr, u=_swirl, integrated=True):
    """``u`` at each face's centre along its normal, times its area if ``integrated``,
    on the hierarchy's box set's faces."""
    data = amr.box_set(fields=[])
    centers, axis, areas = _faces(amr)
    values = u(centers)[np.arange(len(axis)), axis]
    if integrated:
        values = values * areas
    return td.Field(td.Values(data, "faces"), tack.array(values.astype(np.float32)))


def _cells(amr):
    """Every box's cells: level, centre, half spacing, as the box set orders them."""
    d = amr.dimension
    levels, centers, halves = [], [], []
    for level, box in amr:
        dims = np.ones(3, np.int64)
        dims[:d] = np.array(box.topology.point_dims[:d]) - 1
        spacing = np.zeros(3)
        spacing[:d] = box.geometry.values._spacing[:d]
        origin = np.asarray(box.geometry.values._origin, np.float64)
        k, j, i = np.meshgrid(*(np.arange(n) for n in dims[::-1]), indexing="ij")
        ijk = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1)
        centers.append(origin + (ijk + 0.5) * spacing)
        halves.append(np.broadcast_to(spacing / 2, (len(ijk), 3)))
        levels.append(np.full(len(ijk), level))
    return np.concatenate(levels), np.concatenate(centers), np.concatenate(halves)


def _cell_at(amr, point, level):
    """The box set's cell of ``level`` holding ``point`` (a cell's centre), or -1."""
    lv, centers, halves = _cells(amr)
    inside = (lv == level) & np.all(np.abs(centers - point) < halves + 1e-9, axis=1)
    hits = np.flatnonzero(inside)
    return int(hits[0]) if len(hits) else -1


def _visible(amr):
    data = amr.box_set(fields=[])
    return (data.ghosts.cells.numpy() & 40) == 0


@pytest.mark.parametrize("case", CASES)
def test_the_reflux_conserves_what_crosses_levels(case):
    """With the reflux, the net outflow of every visible cell, summed, is what leaves
    through the domain's boundary: what leaves a fine cell across a coarse-fine face
    enters the coarse cell. Without it, a nonlinear field's coarse and fine fluxes
    differ there, and so does the sum."""
    amr = _nested(case)
    flux = _flux(amr)
    data = amr.box_set(fields=[])
    centers, axis, _ = _faces(amr)
    values = flux.values.numpy()
    # The boundary's outflow: each face on the domain's boundary of a visible cell.
    lo, hi = np.zeros(3), np.zeros(3)
    d = amr.dimension
    bounds = np.array([[b.geometry.values._origin[a] for _, b in amr] for a in range(3)])
    lo[:d] = bounds[:d].min(axis=1)
    hi[:d] = np.array([[b.geometry.values._origin[a] + b.geometry.values._spacing[a]
                        * (b.topology.point_dims[a] - 1) for _, b in amr]
                       for a in range(d)]).max(axis=1)
    on_low = np.isclose(centers[np.arange(len(axis)), axis], lo[axis])
    on_high = np.isclose(centers[np.arange(len(axis)), axis], hi[axis])
    lv, cell_centers, halves = _cells(amr)
    visible = _visible(amr)
    boundary = 0.0
    for f in np.flatnonzero(on_low | on_high):
        inward = cell_centers - centers[f]
        near = np.all(np.abs(inward) <= halves + 1e-9, axis=1) & visible
        if near.any():
            boundary += values[f] if on_high[f] else -values[f]
    ours = td.net_flux(amr, flux).values.numpy()[visible].sum()
    theirs = td.net_flux(amr, flux, reflux=False).values.numpy()[visible].sum()
    scale = np.abs(values).sum()
    assert abs(ours - boundary) < 1e-6 * scale
    # Without it, a hundred times as far off, and past f32 rounding of the sum.
    assert abs(theirs - boundary) > max(100 * abs(ours - boundary), 1e-6 * scale)
    assert data.num_cells == len(visible)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mean", [False, True])
def test_a_coarse_face_against_the_fine_level_is_its_fine_faces(case, mean):
    """Each coarse face with a visible cell on one side and a refined one on the other
    takes the sum (``mean``: the mean) of the next level's faces on its plane within it;
    every other face keeps its value. The fine faces are found by position here."""
    from tack.dataset.algorithms._amr_fluxes import refluxed

    amr = _nested(case)
    data = amr.box_set(fields=[])
    centers, axis, areas = _faces(amr)
    rng = np.random.default_rng(7)
    values = rng.random(len(axis)).astype(np.float32)
    out = refluxed(amr, data, tack.array(values), mean).numpy()
    faces = data.topology.faces()
    box = np.searchsorted(faces.face_start.numpy(), np.arange(len(axis)), side="right") - 1
    level = np.asarray(data.topology.box_levels)[box]
    lv, cell_centers, halves = _cells(amr)
    visible = _visible(amr)
    expected = values.copy()
    for f in range(len(axis)):
        a, L = axis[f], level[f]
        if L + 1 >= amr.num_levels:
            continue
        h = np.zeros(3)
        h[a] = 2 * halves[lv == L][0][a]
        sides = [_cell_at(amr, centers[f] - h / 2, L), _cell_at(amr, centers[f] + h / 2, L)]
        if min(sides) < 0:
            continue
        refined = [not visible[c] for c in sides]
        if refined[0] == refined[1]:
            continue
        # The fine faces on the plane within this face, of level L + 1: each a fine
        # cell's on the refined side, so one box's.
        span = halves[lv == L][0].copy() + 1e-9
        span[a] = 1e-9
        fine = np.flatnonzero((level == L + 1) & (axis == a)
                              & np.all(np.abs(centers - centers[f]) < span, axis=1))
        r = round(halves[lv == L][0][a] / halves[lv == L + 1][0][a])
        assert len(fine) == r ** (amr.dimension - 1)
        total = values[fine].astype(np.float64).sum()
        expected[f] = total / len(fine) if mean else total
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)
    assert (out != values).any()


def _value_at(amr, point, level):
    """``u`` of the cell holding ``point``: of ``level``, else of the finest coarser
    level that has one (a ghost's injected value), else None (outside the domain)."""
    values = np.concatenate([box.fields["u"].values.numpy() for _, box in amr])
    for lv in range(level, -1, -1):
        c = _cell_at(amr, point, lv)
        if c >= 0:
            return values[c]
    return None


@pytest.mark.parametrize("case", CASES)
def test_upwind_reads_each_face_across_box_faces(case):
    """Each face's flux is ``(v . n) * area * u`` of its upwind cell, the cell below
    for a flow along +axis, found across box faces: in a sibling, else the coarser
    level's cell there; a face on the domain's boundary takes its one cell. So the two
    copies of a face siblings share agree."""
    amr = _nested(case)
    v = np.array([0.7, -1.3, 0.4 if amr.dimension == 3 else 0.0])
    out = td.upwind_flux(amr, "u", v).values.numpy()
    centers, axis, areas = _faces(amr)
    data = amr.box_set(fields=[])
    box = np.searchsorted(data.topology.faces().face_start.numpy(), np.arange(len(axis)),
                          side="right") - 1
    level = np.asarray(data.topology.box_levels)[box]
    lv, _, halves = _cells(amr)
    expected = np.empty(len(axis))
    for f in range(len(axis)):
        a, L = axis[f], level[f]
        h = np.zeros(3)
        h[a] = halves[lv == L][0][a]
        below = _value_at(amr, centers[f] - h, L)
        above = _value_at(amr, centers[f] + h, L)
        u = below if (v[a] >= 0 and below is not None) or above is None else above
        expected[f] = v[a] * areas[f] * u
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_divergence_and_perot_of_a_hierarchy(case):
    """``divergence`` is ``net_flux`` over the cells' measure, refluxed; a constant
    field's upwind fluxes leave every cell's divergence zero, coarse cells against fine
    ones included; ``perot`` of a uniform field's components is the field, and of a
    nonlinear field's the reflux changes only coarser levels' cells."""
    amr = _nested(case)
    data = amr.box_set(fields=[])
    visible = _visible(amr)
    flux = _flux(amr)
    measure = td.cell_geometry(amr).measure.values.numpy()
    np.testing.assert_allclose(td.divergence(amr, flux).values.numpy() * measure,
                               td.net_flux(amr, flux).values.numpy(), rtol=1e-5, atol=1e-5)
    for _, box in amr:
        box.fields["one"] = td.Field(td.Constant(box), tack.full((box.num_cells,), 2.0,
                                                                  dtype=tack.f32))
    v = (0.7, -1.3, 0.4)
    div = td.divergence(amr, td.upwind_flux(amr, "one", v)).values.numpy()
    np.testing.assert_allclose(div[visible], 0, atol=1e-5)
    d = amr.dimension
    u0 = np.array([0.7, -1.2, 0.4 if d == 3 else 0.0])
    uniform = _flux(amr, lambda x: np.broadcast_to(u0, x.shape), integrated=False)
    np.testing.assert_allclose(td.perot(amr, uniform).values.numpy().reshape(-1, 3)[visible],
                               np.broadcast_to(u0, (visible.sum(), 3)), atol=1e-5)
    part = _flux(amr, integrated=False)
    ours = td.perot(amr, part).values.numpy().reshape(-1, 3)
    plain = td.perot(amr, part, reflux=False).values.numpy().reshape(-1, 3)
    changed = np.flatnonzero(np.any(np.abs(ours - plain) > 1e-6, axis=1))
    lv, _, _ = _cells(amr)
    # Coarse cells against the finer level, visible ones among them (refined ones'
    # faces change too, unseen); never a cell of the finest level.
    assert visible[changed].any()
    assert (lv[changed] < amr.num_levels - 1).all()
    assert data.num_cells == len(ours)


def test_refusals():
    from test_amr import hierarchy

    amr = _nested("three levels")
    box = image((0, 0, 0), (2, 2, 2), 1.0)
    faces = td.Field(td.Values(box, "faces"), tack.zeros((box.topology.faces().num_faces,),
                                                         tack.f32))
    with pytest.raises(ValueError, match="reflux is for an AMRDataSet"):
        td.net_flux(box, faces, reflux=True)
    with pytest.raises(ValueError, match="reflux is for an AMRDataSet"):
        td.perot(box, faces, reflux=False)
    with pytest.raises(ValueError, match="another topology"):
        td.net_flux(amr, faces)
    with pytest.raises(TypeError, match="name of a cell field"):
        td.upwind_flux(amr, amr.box_set().fields["u"], (1, 0, 0))
    # A level-2 box touching level-0 cells: not properly nested.
    loose = hierarchy(d=3)
    with pytest.raises(NotImplementedError, match="properly nested"):
        td.net_flux(loose, _flux(loose))
    td.net_flux(loose, _flux(loose), reflux=False)


def test_unaligned_fine_boxes_are_refused():
    """A fine box off its coarse cells' lattice covers a coarse face with part of a
    fine face: refused, naming reflux=False."""
    coarse = image((0, 0, 0), (6, 6, 6), 1.0)
    fine = image((3, 4, 4), (6, 4, 4), 0.5)              # x from 1.5: half a coarse cell
    for box in (coarse, fine):
        box.fields["u"] = td.Field(td.Constant(box), tack.zeros((box.num_cells,), tack.f32))
    amr = amr_of([[coarse], [fine]], [2])
    with pytest.raises(NotImplementedError, match="lattice"):
        td.net_flux(amr, _flux(amr))


def test_on_every_device(backend):
    amr = _nested("three levels")
    visible = _visible(amr)
    flux = _flux(amr)
    ours = td.net_flux(amr, flux).values.numpy()[visible].sum()
    plain = td.net_flux(amr, flux, reflux=False).values.numpy()[visible].sum()
    assert abs(ours - plain) > 1e-3
    v = (0.7, -1.3, 0.4)
    assert np.isfinite(td.upwind_flux(amr, "u", v).values.numpy()).all()


def upwind_across(world):
    """Each case's upwind fluxes over this rank's boxes, ``{(case, level, k): faces}``,
    ``k`` the box's place among its level's boxes in the ranks' order; and whether the
    reflux was refused."""
    out = {}
    for case in CASES:
        amr = _nested(case, world.size, world.rank, world)
        flux = td.upwind_flux(amr, "u", (0.7, -1.3, 0.4)).values.numpy()
        data = amr.box_set(fields=[])
        starts = data.topology.faces().face_start.numpy()
        first = {level: amr._first[level] for level in range(amr.num_levels)}
        seen = dict.fromkeys(range(amr.num_levels), 0)
        for b, level in enumerate(np.asarray(data.topology.box_levels).tolist()):
            out[(case, level, first[level] + seen[level])] = \
                flux[starts[b]:starts[b + 1]].tolist()
            seen[level] += 1
    try:
        amr = _nested("three levels", world.size, world.rank, world)
        td.net_flux(amr, td.upwind_flux(amr, "u", (1, 0, 0)))
        refused = False
    except NotImplementedError as error:
        refused = "MPI ranks" in str(error)
    return out, refused


def upwind_whole(ranks):
    """``upwind_across``' fluxes in one process, the boxes in the ranks' order."""
    out = {}
    for case in CASES:
        amr = _nested(case, ranks)
        flux = td.upwind_flux(amr, "u", (0.7, -1.3, 0.4)).values.numpy()
        data = amr.box_set(fields=[])
        starts = data.topology.faces().face_start.numpy()
        seen = dict.fromkeys(range(amr.num_levels), 0)
        for b, level in enumerate(np.asarray(data.topology.box_levels).tolist()):
            out[(case, level, seen[level])] = flux[starts[b]:starts[b + 1]].tolist()
            seen[level] += 1
    return out


def test_upwind_over_mpi_ranks_is_one_process(mpiexec):
    """Over 2 and 3 ranks, each box's faces' upwind fluxes are one process's, their
    cells read across ranks through the ghost layer; the reflux is refused there."""
    script = os.path.join(os.path.dirname(__file__), "_amr_fluxes_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr


def test_upwind_across_one_rank_is_the_whole():
    from tack import communication as tc

    out, refused = upwind_across(tc.World())
    assert out == upwind_whole(1) and not refused


def test_a_face_between_hidden_cells_carries_nothing():
    """With cells hidden, a face can have no visible cell on either side: its upwind
    flux is 0, read from no cell. In debug mode a read of ``values[-1]`` there was an
    out-of-bounds read (Jeff Lee's review of #676)."""
    rng = np.random.default_rng(3)
    spec = [[((0, 0), (4, 6)), ((4, 0), (4, 6))], [((2, 2), (6, 6)), ((8, 2), (4, 6))]]
    levels = []
    for level, h in zip(spec, (1.0, 0.5)):
        boxes = []
        for lo, cells in level:
            box = image(lo, cells, h)
            box.fields["u"] = td.Field(td.Constant(box), tack.array(
                rng.random(box.num_cells).astype(np.float32)))
            hidden = (rng.random(box.num_cells) < 0.3).astype(np.uint8) * td.Ghosts.HIDDENCELL
            box.ghosts = td.Ghosts(cells=tack.array(hidden.astype(np.uint8), tack.u8))
            boxes.append(box)
        levels.append(boxes)
    amr = amr_of(levels, [2])
    was = tack.runtime.dispatch.debug_enabled()
    tack.set_debug(True)
    try:
        out = td.upwind_flux(amr, "u", np.array([0.7, -1.3, 0.0])).values.numpy()
    finally:
        tack.set_debug(was)
    assert np.isfinite(out).all()
