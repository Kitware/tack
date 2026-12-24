# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``dual_grid`` and ``contour`` of a hierarchy's cell field (#557, step 1): the dual
mesh's contour is closed across boxes and levels and a manifold, and inside a box
it is the cell-centred image's contour."""

import importlib

import numpy as np
import pytest
from test_amr import amr_of, image
from test_structured_incidence import _real

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick

dual_module = importlib.import_module("tack.dataset.algorithms._amr_dual")


def _edges(surface):
    """``(triangles, open edges, non-manifold edges, repeated triangles, edges walked
    the same way twice, area)``: the checks of the plan's validation."""
    t = surface.topology.connectivity.numpy().reshape(-1, 3).astype(np.int64)
    x = surface.positions().astype(np.float64)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    sides = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, uses = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    _, walks = np.unique(sides, axis=0, return_counts=True)
    repeated = len(t) - len(np.unique(np.sort(t, axis=1), axis=0))
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    return (len(t), int((uses == 1).sum()), int((uses > 2).sum()), repeated,
            int((walks > 1).sum()), area)


def _levels3(ratio=2, hide=0.0, as_levels=False):
    """Three levels with a jump of two (ratio 2), two with ratio 4, or two levels of
    four boxes each (``"many"``, more boxes than ranks); with ``hide``, that fraction
    of cells hidden, drawn box by box (so any share of the boxes hides the same
    cells). ``as_levels`` gives the boxes level by level instead of the hierarchy."""
    if ratio == 2:
        spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
                [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
                [((6, 6, 6), (4, 2, 2))]]
        spacing, ratios = [1.0, 0.5, 0.25], [2, 2]
    elif ratio == 4:
        spec = [[((0, 0, 0), (6, 6, 6))], [((4, 4, 4), (12, 8, 8))]]
        spacing, ratios = [1.0, 0.25], [4]
    else:
        spec = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4)), ((0, 4, 0), (4, 4, 4)),
                 ((4, 4, 0), (4, 4, 4))],
                [((2, 2, 2), (4, 4, 4)), ((6, 2, 2), (4, 4, 4)), ((2, 6, 2), (4, 4, 4)),
                 ((6, 6, 2), (4, 4, 4))]]
        spacing, ratios = [1.0, 0.5], [2]
    boxes = [[image(lo, cells, h) for lo, cells in level] for level, h in zip(spec, spacing)]
    if hide:
        for lv, level in enumerate(boxes):
            for k, box in enumerate(level):
                rng = np.random.default_rng(1000 * lv + k)
                hidden = np.where(rng.random(box.num_cells) < hide, Ghosts.HIDDENCELL, 0)
                box.ghosts = Ghosts(cells=tack.array(hidden.astype(np.uint8)))
    return boxes if as_levels else amr_of(boxes, ratios)


def _radial(amr, centre, name="r"):
    for _, box in amr:
        c = td.cell_centers(box).values.numpy().reshape(-1, 3)
        box.fields[name] = td.Field(td.Constant(box),
                                    tack.array(np.linalg.norm(c - centre, axis=1)
                                               .astype(np.float32)))
    return amr


@pytest.mark.parametrize("case", ["jump of two", "ratio 4", "pulse"])
def test_a_cell_fields_contour_does_not_crack_between_levels(case):
    """The dual mesh's contour is closed (no open edge inside the domain), a manifold
    (every edge in two triangles, walked once each way) and has no triangle twice:
    across a level jump of two, a ratio of 4, and VTK's Gaussian pulse (moved inside
    the domain), where box by box leaves 30 to 113 open edges. The prototype's counts
    and VTK's pulse area within 6% (VTK contours averaged point values)."""
    if case == "pulse":
        amr = td.amr_gaussian_pulse(pulse_origin=(-0.5, -0.75, 1.25), dtype=_real())
        values = np.concatenate([box.fields["Gaussian-Pulse"].values.numpy() for _, box in amr])
        surface = td.contour(amr, "Gaussian-Pulse", 0.25 * float(values.max()))
        expected = 150
    else:
        amr = _radial(_levels3(2 if case == "jump of two" else 4),
                      (3.2, 2.0, 1.9) if case == "jump of two" else (2.6, 2.4, 2.3))
        surface = td.contour(amr, "r", 1.4 if case == "jump of two" else 1.6)
        expected = 162 if case == "jump of two" else 794
    count, open_edges, non_manifold, repeated, same_way, area = _edges(surface)
    assert (count, open_edges, non_manifold, repeated, same_way) == (expected, 0, 0, 0, 0)
    if case == "pulse":
        assert area == pytest.approx(4.7347, rel=1e-3)


def test_an_integer_cell_fields_contour_is_its_floating_ones():
    """An integer cell field (a mask) contours as its values in the boxes' floating
    type, as VTK's filters contour one: the mask's surface at 0.5 is the float mask's,
    triangle for triangle."""
    amr = _radial(_levels3(), (3.2, 2.0, 1.9))
    for _, box in amr:
        inside = box.fields["r"].values.numpy() < 1.4
        box.fields["mask"] = td.Field(td.Constant(box), tack.array(inside.astype(np.uint8)))
        box.fields["mask_f"] = td.Field(td.Constant(box),
                                        tack.array(inside.astype(np.float32)))
    ours = td.contour(amr, "mask", 0.5, fields=[])
    theirs = td.contour(amr, "mask_f", 0.5, fields=[])
    assert ours.num_cells == theirs.num_cells > 0
    np.testing.assert_array_equal(ours.positions(), theirs.positions())
    np.testing.assert_array_equal(ours.topology.connectivity.numpy(),
                                  theirs.topology.connectivity.numpy())


def test_holes_open_the_surface_around_them_alone():
    """Hidden cells are no leaves: the surface opens around them (48 open edges here,
    where the same hierarchy without holes has none) and nowhere else, still a
    manifold without repeats."""
    amr = _radial(_levels3(hide=0.05), (3.2, 2.0, 1.9))
    count, open_edges, non_manifold, repeated, same_way, _ = _edges(td.contour(amr, "r", 1.4))
    assert (count, open_edges, non_manifold, repeated, same_way) == (98, 48, 0, 0, 0)


def test_the_contour_is_the_dual_grids():
    """``contour`` of a hierarchy's cell field makes only the dual cells its values
    cross, and gives the contour of the whole dual mesh (``dual_grid``), crossings made
    an end only at exact values; every corner a value takes is a leaf's centre."""
    amr = _radial(_levels3(), (3.2, 2.0, 1.9))
    dual = td.dual_grid(amr)
    assert (dual.num_cells, dual.num_points) == (201, 208)
    centres = np.concatenate([td.cell_centers(box).values.numpy().reshape(-1, 3)
                              for _, box in amr])
    np.testing.assert_allclose(dual.positions(), centres)
    whole = td.contour(dual, "r", 1.4)
    crossed = td.contour(amr, "r", 1.4)
    assert crossed.num_cells == whole.num_cells
    np.testing.assert_allclose(np.sort(crossed.positions(), axis=0),
                               np.sort(whole.positions(), axis=0), atol=1e-6)


def test_inside_a_box_it_is_the_cell_centred_images_contour():
    """One box: its dual mesh is the image of its cells' centres, and the contour is
    that image's, triangle for triangle (the points equal up to order)."""
    h = 0.5
    box = image((0, 0, 0), (7, 6, 5), h)
    c = td.cell_centers(box).values.numpy().reshape(-1, 3)
    values = np.sin(c[:, 0]) + np.cos(1.3 * c[:, 1]) * c[:, 2]
    box.fields["f"] = td.Field(td.Constant(box), tack.array(values.astype(np.float32)))
    ours = td.contour(amr_of([[box]]), "f", 0.4)
    grid = td.uniform_grid((7, 6, 5), origin=(h / 2,) * 3, spacing=(h,) * 3)
    grid.fields["f"] = td.Field(td.H1(grid), tack.array(values.astype(np.float32)))
    theirs = td.contour(grid, "f", 0.4)
    assert ours.num_cells == theirs.num_cells > 0
    np.testing.assert_allclose(np.sort(ours.positions(), axis=0),
                               np.sort(theirs.positions(), axis=0), atol=1e-5)


def test_crossings_near_a_point_far_from_the_origin_stay_a_manifold():
    """#560's two hexahedra as a box's 2 x 2 x 3 cells near (969, 1122, 21), two values
    6e-6 below the level: crossings made an end only at exact values keep the surface
    a manifold (its open edges the domain's boundary). The general contour of the
    same dual mesh, which snaps within half an ulp, repeats triangles in the face the
    two cells share."""
    u = np.array([1.2874393, 0.7059888, 0.5998155, 1.1138978, 0.499994, 0.5732168,
                  0.5864910, 0.499994, 1.2617368, 0.9462369, 0.5787680, 1.0113690],
                 np.float32)
    h = 0.9155
    box = image((0, 0, 0), (2, 2, 3), h,
                origin=tuple(np.array((969.086, 1121.979, 20.599)) - h / 2))
    box.fields["u"] = td.Field(td.Constant(box), tack.array(u))
    amr = amr_of([[box]])
    count, _, non_manifold, repeated, same_way, _ = _edges(td.contour(amr, "u", 0.5))
    assert (count, non_manifold, repeated, same_way) == (8, 0, 0, 0)
    _, _, non_manifold, repeated, _, _ = _edges(td.contour(td.dual_grid(amr), "u", 0.5))
    assert non_manifold > 0 and repeated > 0          # what snapping did (#560)


def test_several_values_and_a_cell_launch(monkeypatch):
    """Several values give each one's surface, its value in ``contour_value``; a cell a
    thread (the GPUs' launch, run on the CPU) gives the CPU's surface."""
    amr = _radial(_levels3(), (3.2, 2.0, 1.9))
    both = td.contour(amr, "r", [1.2, 1.4])
    one = td.contour(amr, "r", 1.4)
    values = both.fields["contour_value"].values.numpy()
    assert set(np.round(values.astype(np.float64), 6).tolist()) == {1.2, 1.4}
    assert int((np.isclose(values, 1.4)).sum()) == one.num_cells
    monkeypatch.setattr(dual_module, "_CELL_LAUNCH", True)
    by_cell = td.contour(amr, "r", 1.4)
    np.testing.assert_array_equal(by_cell.topology.connectivity.numpy(),
                                  one.topology.connectivity.numpy())
    np.testing.assert_array_equal(by_cell.positions(), one.positions())


@pytest.mark.parametrize("most", [100, 300])
def test_indices_past_32_bits(monkeypatch, most):
    """Past the 32-bit limit (lowered here) the starts go to 64 bits (300: the
    hierarchy's 208 cells still index in 32), and then the indices and corners
    too (100): the same surface."""
    amr = _radial(_levels3(), (3.2, 2.0, 1.9))
    expected = td.contour(amr, "r", 1.4)
    monkeypatch.setattr(dual_module, "_I32_MOST", most)
    wide = td.contour(amr, "r", 1.4)
    np.testing.assert_array_equal(wide.topology.connectivity.numpy(),
                                  expected.topology.connectivity.numpy())
    np.testing.assert_array_equal(wide.positions(), expected.positions())


def test_fields_carried_and_refusals():
    """The cell fields come along as point fields; a point field, a level or a
    subdivision is refused, and so is a 2D hierarchy."""
    amr = _radial(_levels3(), (3.2, 2.0, 1.9))
    for _, box in amr:
        box.fields["two"] = td.Field(td.Constant(box),
                                     tack.full((box.num_cells,), 2.0, tack.f32))
    dual = td.dual_grid(amr, ["two"])
    assert list(dual.fields) == ["two"]
    np.testing.assert_array_equal(dual.fields["two"].values.numpy(), 2.0)
    surface = td.contour(amr, "r", 1.4, fields=["two"])
    np.testing.assert_allclose(surface.fields["two"].values.numpy(), 2.0)
    with pytest.raises(TypeError, match="not a cell field"):
        td.dual_grid(amr, ["p"])
    with pytest.raises(ValueError, match="crosses its levels"):
        td.contour(amr, "r", 1.4, level=1)
    with pytest.raises(ValueError, match="subdivision"):
        td.contour(amr, "r", 1.4, subdivision=2)
    flat = amr_of([[image((0, 0), (4, 4), 1.0)]])
    with pytest.raises(NotImplementedError, match="3D"):
        td.dual_grid(flat)


def test_on_every_device(backend):
    """The jump-of-two hierarchy on each device: the CPU's surface."""
    amr = _radial(_levels3(), (3.2, 2.0, 1.9))
    count, open_edges, non_manifold, repeated, same_way, _ = _edges(td.contour(amr, "r", 1.4))
    assert (count, open_edges, non_manifold, repeated, same_way) == (162, 0, 0, 0, 0)
