# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Reconstructions of an octree's cell data (plan ``octrees.md``, D6 and D7): the
dual grid and its contour, made from the dual cells the surface crosses alone,
held to VTK's hyper tree grid dual and contour and to the whole dual grid's
contour; and gradients by a local linear fit over face neighbours, held to linear
fields and to the fit by brute force."""

import numpy as np
import pytest
from test_octree_filters import _rtol, _visible
from test_octree_topology import _boxes

import tack
import tack.dataset as td
from tack.dataset.algorithms import _octree_contour as oc

try:
    from vtkmodules.vtkFiltersCore import (
        vtkCleanPolyData,
        vtkFeatureEdges,
        vtkMassProperties,
        vtkTriangleFilter,
    )
    from vtkmodules.vtkFiltersGeometry import vtkGeometryFilter
    from vtkmodules.vtkFiltersHyperTree import vtkHyperTreeGridContour, vtkHyperTreeGridToDualGrid
    from vtkmodules.vtkFiltersSources import vtkRandomHyperTreeGridSource

    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset
except ImportError:
    vtkRandomHyperTreeGridSource = None

pytestmark = pytest.mark.quick

needs_vtk = pytest.mark.skipif(vtkRandomHyperTreeGridSource is None, reason="needs VTK")


def _octree(dims, depth=4, seed=7, dtype=tack.f64):
    source = vtkRandomHyperTreeGridSource(dimensions=dims, max_depth=depth, seed=seed,
                                          split_fraction=0.45)
    source.Update()
    octree = vtk_to_dataset(source.GetOutput(), dtype=dtype)
    c = octree.centers() + np.asarray(octree.origin)
    phi = np.linalg.norm(c - 0.13, axis=1)
    octree.fields = {"phi": tack.array(phi.astype(dtype.numpy_dtype))}
    return octree


def _surface(polydata):
    """Polygons, area, and open and non-manifold edges of a surface, merged."""
    if polydata.GetClassName() != "vtkPolyData":
        g = vtkGeometryFilter()
        g.SetInputData(polydata)
        g.Update()
        polydata = g.GetOutput()
    clean = vtkCleanPolyData()
    clean.SetInputData(polydata)
    clean.Update()
    counts = []
    for kind in ("boundary_edges", "non_manifold_edges"):
        edges = vtkFeatureEdges(boundary_edges=False, feature_edges=False,
                                non_manifold_edges=False, manifold_edges=False)
        setattr(edges, kind, True)
        edges.SetInputData(clean.GetOutput())
        edges.Update()
        counts.append(edges.GetOutput().GetNumberOfCells())
    triangles = vtkTriangleFilter()
    triangles.SetInputData(clean.GetOutput())
    triangles.Update()
    mass = vtkMassProperties()
    mass.SetInputData(triangles.GetOutput())
    mass.Update()
    return clean.GetOutput().GetNumberOfCells(), mass.GetSurfaceArea(), *counts


# -- the dual grid -------------------------------------------------------------------


@needs_vtk
@pytest.mark.parametrize("dims", [(5, 4, 4), (5, 4, 1)])
def test_the_dual_grid_has_vtks_cells(dims):
    octree = _octree(dims)
    dual = td.dual_grid(octree)
    reference = vtkHyperTreeGridToDualGrid()
    reference.SetInputData(dataset_to_vtk(octree))
    reference.Update()
    assert dual.num_cells == reference.GetOutput().GetNumberOfCells() > 0
    assert dual.num_points == octree.is_leaf.sum()
    np.testing.assert_array_equal(dual.fields["phi"].values.numpy(),
                                  octree.fields["phi"].numpy()[octree.is_leaf])


@needs_vtk
@pytest.mark.parametrize("dims", [(5, 4, 4), (5, 4, 1)])
def test_the_dual_grid_leaves_out_hidden_leaves(dims, backend):
    octree = _octree(dims, dtype=tack.f32)
    phi = octree.fields["phi"].numpy()
    hidden = td.threshold(octree, "phi", -np.inf, float(np.percentile(phi, 80)))
    whole, part = td.dual_grid(octree), td.dual_grid(hidden)
    corners = 8 if dims[2] > 1 else 4
    leaf = np.flatnonzero(octree.is_leaf)
    visible = _visible(hidden)[leaf]                    # by point: the c-th leaf
    conn = np.asarray(whole.topology.connectivity.numpy()).reshape(-1, corners)
    expected = conn[visible[conn].all(axis=1)]
    got = np.asarray(part.topology.connectivity.numpy()).reshape(-1, corners)
    assert 0 < len(got) < len(conn)
    np.testing.assert_array_equal(got[np.lexsort(got.T[::-1])],
                                  expected[np.lexsort(expected.T[::-1])])


# -- the contour ---------------------------------------------------------------------

# The descent's forms: the children's rows tested as written (the default) or by a
# kernel a level; a thread a node (the CPU's) or a child (GPUs'); and the counts left
# on the device, launching over the level's node count, as a GPU leaves the small
# levels'.
FORMS = ["folded", "a kept kernel a level", "a thread a child", "a thread a child, a kept kernel",
         "counts on device"]


@pytest.fixture(params=FORMS)
def form(request, monkeypatch):
    if "kernel" in request.param:
        monkeypatch.setattr(oc, "_FOLD_TEST", False)
    if "child" in request.param:
        monkeypatch.setattr(oc, "_threads", lambda device: "child")
    if "on device" in request.param:
        monkeypatch.setattr(oc, "_reads_counts", lambda device, bound: False)
    return request.param


@needs_vtk
@pytest.mark.parametrize("dims", [(5, 4, 4), (5, 4, 1)])
@pytest.mark.parametrize("hide", [False, True])
def test_the_crossing_cells_are_the_dual_grids_that_cross(dims, hide, form):
    octree = _octree(dims, depth=5)
    if hide:
        s = octree.fields["phi"].numpy()
        octree = td.threshold(octree, "phi", float(np.percentile(s, 3)), np.inf)
    whole = td.dual_grid(octree)
    corners = 8 if dims[2] > 1 else 4
    conn = np.asarray(whole.topology.connectivity.numpy()).reshape(-1, corners)
    phi = whole.fields["phi"].values.numpy()
    r = oc.ranges(octree, "phi")
    for value in np.percentile(octree.fields["phi"].numpy()[_visible(octree)], [5, 30, 50, 85]):
        crossing = (phi[conn].min(axis=1) <= value) & (phi[conn].max(axis=1) >= value)
        expected = whole.geometry.values.numpy()[conn[crossing]].reshape(int(crossing.sum()), -1)
        expected = expected[np.lexsort(expected.T[::-1])]
        mine = oc.crossing_cells(octree, r, value)
        assert mine.num_cells == crossing.sum() > 0
        got = mine.geometry.values.numpy()[np.asarray(mine.topology.connectivity.numpy())]
        got = got.reshape(mine.num_cells, -1)
        np.testing.assert_array_equal(got[np.lexsort(got.T[::-1])], expected)


@needs_vtk
@pytest.mark.parametrize("depth", [4, 5])
def test_the_contour_is_vtks(depth, form):
    octree = _octree((5, 4, 4), depth)
    htg = dataset_to_vtk(octree)
    r = oc.ranges(octree, "phi")
    for value in (3.0, 6.0, 9.0):
        surface = td.contour(octree, "phi", value)
        mine = _surface(dataset_to_vtk(surface))
        reference = vtkHyperTreeGridContour()
        reference.SetInputData(htg)
        reference.SetInputArrayToProcess(0, 0, 0, 1, "phi")
        reference.SetNumberOfContours(1)
        reference.SetValue(0, value)
        reference.Update()
        theirs = _surface(reference.GetOutput())
        # The one-pass surface is the general contour of the crossing cells.
        general = td.contour(oc.crossing_cells(octree, r, value), "phi", value)
        assert _surface(dataset_to_vtk(general)) == mine
        assert surface.num_points == general.num_points
        assert mine[0] == theirs[0] > 0
        assert np.isclose(mine[1], theirs[1], rtol=1e-7)
        assert mine[2] == theirs[2]          # open only where the surface leaves the domain
        assert mine[3] == theirs[3]
        if value < 9.0:
            assert mine[2] == 0


@needs_vtk
@pytest.mark.parametrize("dims", [(5, 4, 4), (5, 4, 1)])
def test_the_contour_is_the_dual_grids_on_every_device(dims, backend):
    octree = _octree(dims, depth=4, dtype=tack.f32)
    value = float(np.percentile(octree.fields["phi"].numpy()[octree.is_leaf], 40))
    mine = td.contour(octree, "phi", value)
    whole = td.contour(td.dual_grid(octree), "phi", value)
    assert mine.num_cells == whole.num_cells > 0
    a = np.sort(np.asarray(mine.world_positions(), np.float64), axis=0)
    b = np.sort(np.asarray(whole.world_positions(), np.float64), axis=0)
    if dims[2] > 1:                         # merged by construction, as the whole's are
        np.testing.assert_allclose(a, b, atol=1e-5)


@needs_vtk
@pytest.mark.parametrize("dims", [(5, 4, 4), (5, 4, 1)])
def test_the_contour_carries_the_other_fields_and_takes_several_values(dims):
    """The octree's other fields at the surface's points, interpolated along each
    point's dual edge with the contoured field's weight: a linear field comes out as
    the same linear function of the points' positions."""
    octree = _octree(dims, 4)
    c = octree.centers() + np.asarray(octree.origin)
    slope = np.array([0.5, -2.0, 3.0])
    octree.fields["psi"] = tack.array(c @ slope + 1.0, tack.f64)
    value = float(np.percentile(octree.fields["phi"].numpy()[octree.is_leaf], 50))
    surface = td.contour(octree, "phi", value)
    assert surface.num_points > 0 and set(surface.fields) == {"phi", "psi"}
    points = surface.world_positions()
    np.testing.assert_allclose(surface.fields["psi"].values.numpy(), points @ slope + 1.0,
                               rtol=0, atol=1e-9)
    assert set(td.contour(octree, "phi", value, fields=["phi"]).fields) == {"phi"}
    values = [value * 0.8, value, value * 1.2]
    several = td.contour(octree, "phi", values)
    each = [td.contour(octree, "phi", v).num_cells for v in values]
    assert several.num_cells == sum(each)
    np.testing.assert_array_equal(several.fields["contour_value"].values.numpy(),
                                  np.repeat(values, each))
    with pytest.raises(ValueError, match="octree's contour"):
        td.contour(octree, "phi", value, subdivision=2)


# -- gradients -------------------------------------------------------------------------


def _octrees():
    from test_octree_topology import CASES
    return CASES


def _across(octree, n, lo, hi, visible):
    """The visible leaves sharing a face of positive measure with node ``n``."""
    d = octree.dimension
    touching = np.zeros(octree.num_nodes, bool)
    for axis in range(d):
        others = [a for a in range(d) if a != axis]
        face = (hi[:, axis] == lo[n, axis]) | (lo[:, axis] == hi[n, axis])
        for a in others:
            face &= np.minimum(hi[:, a], hi[n, a]) > np.maximum(lo[:, a], lo[n, a])
        touching |= face
    return np.intersect1d(np.flatnonzero(touching), visible)


def _spanning(octree, c, n, across):
    """Whether the leaves ``across`` node ``n`` span its space, so a fit has a
    gradient."""
    dx = (c[across] - c[n])[:, :octree.dimension]
    return len(across) >= octree.dimension and np.linalg.matrix_rank(dx) == octree.dimension


@pytest.mark.parametrize("name,make", _octrees(), ids=[c[0] for c in _octrees()])
def test_gradients_are_exact_for_linear_fields(name, make, backend):
    octree = make()
    d = octree.dimension
    a = np.array([[0.3, -1.2, 0.7], [2.0, 0.1, -0.4], [-0.9, 0.5, 1.5]])
    slope = np.array([0.7, -1.3, 2.1])
    if d == 2:
        a[:, 2] = 0
        slope[2] = 0
    c = octree.centers()
    dtype = tack.f64 if _rtol() < 1e-9 else tack.f32
    octree.fields = {"lin": tack.array((c @ slope + 0.25).astype(dtype.numpy_dtype)),
                     "v": tack.array((c @ a.T + 1.0).astype(dtype.numpy_dtype), tack.vec3(dtype))}
    octree.units = {"lin": "K"}
    hidden = td.threshold(octree, "lin", float(np.percentile(c @ slope, 10)), np.inf)
    visible = _visible(hidden)
    atol = 1e-9 if _rtol() < 1e-9 else 2e-3
    out = td.gradients(hidden, "lin")
    g = out.fields["gradient"].numpy().reshape(-1, 3)
    # NaN exactly at the hidden and refined nodes and the visible leaves whose
    # visible face neighbours do not span the space (beside hidden ones).
    lo, hi = _boxes(hidden)
    leaves = np.flatnonzero(visible)
    unfit = np.isnan(g[:, 0])
    for n in leaves[unfit[leaves]]:
        assert not _spanning(hidden, c, n, _across(hidden, n, lo, hi, leaves)), n
    visible = visible & ~unfit
    np.testing.assert_allclose(g[visible], np.broadcast_to(slope, g[visible].shape), atol=atol)
    assert unfit[~_visible(hidden)].all() and (~_visible(hidden)).any()
    assert out.units["gradient"] == "K"          # the roots have no spatial unit
    gv = td.gradients(hidden, "v").fields["gradient"].numpy().reshape(-1, 9)
    np.testing.assert_allclose(gv[visible], np.broadcast_to(a.reshape(-1), gv[visible].shape),
                               atol=atol)
    flow = td.flow_quantities(td.gradients(hidden, "v"), "gradient")
    np.testing.assert_allclose(flow.fields["divergence"].numpy()[visible], np.trace(a),
                               atol=atol * 3)
    curl = [a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]]
    vorticity = flow.fields["vorticity"].numpy().reshape(-1, 3)
    np.testing.assert_allclose(vorticity[visible], np.broadcast_to(curl, vorticity[visible].shape),
                               atol=atol * 3)
    with pytest.raises(ValueError, match="at its cells"):
        td.gradients(octree, "lin", at="points")


@pytest.mark.parametrize("name,make", _octrees(), ids=[c[0] for c in _octrees()])
def test_a_gradient_is_the_fit_over_the_leaves_across_the_faces(name, make):
    # A field no fit reproduces: each visible leaf's gradient is the weighted least
    # squares over the visible leaves sharing a face of positive measure with it.
    octree = make()
    d = octree.dimension
    c = octree.centers()
    s = np.sin(2 * c[:, 0]) * np.cos(3 * c[:, 1]) + c[:, 2] ** 2
    octree.fields = {"s": tack.array(s, tack.f64)}
    octree = td.threshold(octree, "s", float(np.percentile(s, 15)), np.inf)
    g = td.gradients(octree, "s").fields["gradient"].numpy().reshape(-1, 3)
    lo, hi = _boxes(octree)
    visible = np.flatnonzero(_visible(octree))
    rng = np.random.default_rng(2)
    for n in rng.choice(visible, size=min(150, len(visible)), replace=False):
        across = _across(octree, n, lo, hi, visible)
        if not _spanning(octree, c, n, across):
            assert np.isnan(g[n]).all(), n
            continue
        dx = c[across] - c[n]
        w = 1.0 / np.einsum("ij,ij->i", dx, dx)
        m = (dx * w[:, None]).T @ dx
        b = (dx * (w * (s[across] - s[n]))[:, None]).sum(axis=0)
        if d == 2:
            m[2, 2] += 1.0
        np.testing.assert_allclose(g[n], np.linalg.solve(m, b), rtol=1e-9, atol=1e-12)
