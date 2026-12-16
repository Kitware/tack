# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Octree in, exact cell data out (plan ``octrees.md``, D5): a plane's polygons of
the leaves (``slice_plane``), components through faces (``connected_components``),
points deposited (``deposit``), column integrals (``project_along``) and binned
leaves (``histogram``), each held to brute force over the leaves' boxes and, where
VTK has one, to VTK's hyper tree grid filter."""

import numpy as np
import pytest
from test_octree_filters import _float, _rtol, _visible, _with_fields
from test_octree_topology import CASES, IDS

import tack
import tack.dataset as td
from tack.dataset import _octree_topology as ot
from tack.dataset.octree import _root_axes

try:
    from vtkmodules.vtkFiltersHyperTree import vtkHyperTreeGridPlaneCutter
    from vtkmodules.vtkFiltersSources import vtkRandomHyperTreeGridSource

    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset
except ImportError:
    vtkRandomHyperTreeGridSource = None

pytestmark = pytest.mark.quick

needs_vtk = pytest.mark.skipif(vtkRandomHyperTreeGridSource is None, reason="needs VTK")
CASES_3D = [c for c in CASES if "3D" in c[0]]
IDS_3D = [c[0] for c in CASES_3D]


def _random(dims=(5, 4, 4), depth=5, seed=7, dtype=tack.f32):
    source = vtkRandomHyperTreeGridSource(dimensions=dims, max_depth=depth, seed=seed,
                                          split_fraction=0.45)
    source.Update()
    octree = vtk_to_dataset(source.GetOutput(), dtype=dtype)
    c = octree.centers() + np.asarray(octree.origin)
    phi = np.linalg.norm(c - 0.13, axis=1)
    octree.fields = {"phi": tack.array(phi.astype(octree.roots.dtype.numpy_dtype))}
    return octree


# -- slice ---------------------------------------------------------------------------

# The first two miss every lattice corner; the third, x = 2.5 exactly, lies on a
# lattice plane, so faces, edges and corners of leaves lie on it (its distances are
# exact in floating point, so the ties are decided alike by the kernel and the test).
PLANES = [((2.3, 1.7, 1.1), (1.0, 0.0, 0.0)), ((2.5, 2.0, 2.0), (0.3, -0.5, 0.81)),
          ((2.5, 3.0, 0.5), (1.0, 0.0, 0.0))]


def _polygons(cut):
    offsets = np.asarray(cut.topology.loop_offsets.numpy())
    loop = np.asarray(cut.topology.loop_points.numpy())
    x = np.asarray(cut.geometry.values.numpy(), np.float64).reshape(-1, 3)
    return [x[loop[offsets[c]:offsets[c + 1]]] for c in range(cut.num_cells)]


def _area(polygon):
    c = polygon.mean(axis=0)
    return sum(0.5 * np.linalg.norm(np.cross(polygon[k] - c, polygon[(k + 1) % len(polygon)] - c))
               for k in range(len(polygon)))


@needs_vtk
@pytest.mark.parametrize("point,normal", PLANES)
@pytest.mark.parametrize("hide", [False, True])
def test_each_polygon_is_its_leafs_section(point, normal, hide, backend):
    octree = _random()
    phi = octree.fields["phi"].numpy()
    if hide:
        octree = td.threshold(octree, "phi", float(np.percentile(phi, 10)), np.inf)
    cut = td.slice_plane(octree, point, normal, merge_points=False)
    n = np.asarray(normal, np.float64)
    n /= np.linalg.norm(n)
    w = n @ (np.asarray(point) - np.asarray(octree.origin))
    # The leaves the plane crosses with a section of some area: a corner below, and
    # one above or three on the plane (a corner on it counts as above, so a face on
    # the plane is cut once, from below).
    lo, size = (np.asarray(a.numpy(), np.float64).reshape(-1, 3) for a in octree.geometry())
    corners = np.array([[(j >> a) & 1 for a in range(3)] for j in range(8)], np.float64)
    f = (lo[:, None, :] + corners[None, :, :] * size[:, None, :]) @ n - w
    crossing = _visible(octree) & (f.min(axis=1) < 0) & (
        (f.max(axis=1) > 0) | ((f.max(axis=1) == 0) & ((f == 0).sum(axis=1) >= 3)))
    assert cut.num_cells == crossing.sum() > 0
    leaves = np.flatnonzero(crossing)
    got = cut.fields["phi"].values.numpy()
    tolerance = 1e-12 if octree.roots.dtype == tack.f64 else 1e-5
    for c, polygon in enumerate(_polygons(cut)):
        assert 3 <= len(polygon) <= 6
        np.testing.assert_allclose(polygon @ n, w, atol=tolerance * 10)
        inside = [k for k in leaves if (polygon >= lo[k] - tolerance).all() and
                  (polygon <= lo[k] + size[k] + tolerance).all()]
        assert inside, c
        assert got[c] in phi[inside]
        for k in range(len(polygon)):
            a, b, d = polygon[k], polygon[(k + 1) % len(polygon)], polygon[(k + 2) % len(polygon)]
            assert np.cross(b - a, d - b) @ n > 0            # convex, counterclockwise from +n


@needs_vtk
@pytest.mark.parametrize("point,normal", PLANES)
def test_the_cut_has_vtks_area(point, normal):
    from vtkmodules.vtkFiltersCore import vtkMassProperties, vtkTriangleFilter
    from vtkmodules.vtkFiltersGeometry import vtkGeometryFilter

    octree = _random(dtype=tack.f64)
    ours = sum(map(_area, _polygons(td.slice_plane(octree, point, normal))))
    n = np.asarray(normal, np.float64)
    n /= np.linalg.norm(n)
    cutter = vtkHyperTreeGridPlaneCutter()
    cutter.SetInputData(dataset_to_vtk(octree))
    cutter.SetPlane(*n, -(n @ np.asarray(point)))
    cutter.SetDual(False)
    surface = vtkGeometryFilter()
    surface.SetInputConnection(cutter.GetOutputPort())
    triangles = vtkTriangleFilter()
    triangles.SetInputConnection(surface.GetOutputPort())
    mass = vtkMassProperties()
    mass.SetInputConnection(triangles.GetOutputPort())
    mass.Update()
    assert ours > 0
    assert np.isclose(ours, mass.GetSurfaceArea(), rtol=1e-9)


@needs_vtk
def test_slice_merges_the_corners_leaves_share_and_takes_a_plane():
    octree = _random()
    point, normal = PLANES[0]
    apart = td.slice_plane(octree, point, normal, merge_points=False)
    merged = td.slice_plane(octree, point, normal)
    assert merged.num_cells == apart.num_cells and merged.num_points < apart.num_points
    by_function = td.slice(octree, td.Plane(point, normal))
    assert by_function.num_cells == merged.num_cells
    np.testing.assert_array_equal(by_function.fields["phi"].values.numpy(),
                                  merged.fields["phi"].values.numpy())
    # A distance moves the plane along its normal.
    moved = td.slice_plane(octree, point, normal, value=0.2, merge_points=False)
    np.testing.assert_allclose(_polygons(moved)[0] @ np.asarray(normal), point[0] + 0.2)
    with pytest.raises(NotImplementedError, match="Plane"):
        td.slice(octree, td.Sphere((1.0, 1.0, 1.0), 0.5))
    with pytest.raises(ValueError, match="octree's slice"):
        td.slice_plane(octree, point, normal, subdivision=2)
    with pytest.raises(ValueError, match="3D"):
        td.slice_plane(_random((5, 4, 1)), point, normal)


# -- connected_components ------------------------------------------------------------


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_components_are_the_visible_leaves_through_faces(name, make, backend):
    octree = _with_fields(make())
    s = octree.fields["s"].numpy()
    lower, upper = np.nanpercentile(s[octree.is_leaf], [40, 80])
    clumps = td.threshold(octree, "s", lower, upper)
    got = td.connected_components(clumps).fields["region"].numpy()
    inside = _visible(clumps)
    # Brute force: union-find over the faces between visible leaves.
    found = ot.faces(clumps)
    parent = np.arange(octree.num_nodes)

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for a, b in zip(found.small.numpy(), found.large.numpy()):
        if b >= 0 and inside[a] and inside[b]:
            ra, rb = root(a), root(b)
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([root(n) if inside[n] else -1 for n in range(octree.num_nodes)])
    expected = np.full(octree.num_nodes, -1)
    distinct = np.unique(roots[roots >= 0])
    expected[roots >= 0] = np.searchsorted(distinct, roots[roots >= 0])
    np.testing.assert_array_equal(got, expected)
    assert expected.max() >= 1
    with pytest.raises(ValueError, match="octree's components"):
        td.connected_components(octree, min_size=3)


# -- deposit ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_points_land_in_the_leaves_holding_them(name, make, backend):
    octree = make()
    d = octree.dimension
    lo, size = (np.asarray(x.numpy(), np.float64).reshape(-1, 3) for x in octree.geometry())
    origin = np.asarray(octree.origin)
    rng = np.random.default_rng(5)
    low, high = lo.min(axis=0), (lo + size).max(axis=0)
    low[:d] -= 0.1 * (high - low)[:d]                          # some outside
    x = low + rng.random((3000, 3)) * (high - low)
    if d == 2:
        x[:, 2] = lo[0, 2] + 0.5 * size[0, 2]
    mass = rng.random(3000)
    points = td.point_cloud(x + origin, fields={"m": mass}, dtype=_float())
    mass = points.fields["m"].values.numpy().astype(np.float64)
    # Where probe puts each point, -1 outside or in a hidden leaf.
    found = np.asarray(octree._found(x).numpy())
    held = found >= 0
    assert 0 < held.sum() < 3000 and octree.is_leaf[found[held]].all()
    # Each node's points: its subtree's leaves'.
    end = ot.subtree_ends(octree).numpy()
    under = [np.flatnonzero(held & (found >= n) & (found < end[n])) for n in range(octree.num_nodes)]
    counts = td.deposit(points, octree).fields["deposit"].numpy()
    np.testing.assert_array_equal(counts, [len(p) for p in under])
    rtol = _rtol() * 100
    for reduce, op, empty in (("sum", np.sum, 0.0), ("mean", np.mean, np.nan),
                              ("min", np.min, np.nan), ("max", np.max, np.nan)):
        got = td.deposit(points, octree, "m", reduce=reduce).fields["deposit"].numpy()
        expected = np.array([op(mass[p]) if len(p) else empty for p in under])
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=1e-12)
    density = td.deposit(points, octree, "m", per_volume=True).fields["deposit"].numpy()
    sums = np.array([mass[p].sum() for p in under])
    np.testing.assert_allclose(density, sums / octree.measures(), rtol=rtol, atol=1e-12)
    with pytest.raises(NotImplementedError, match="nearest"):
        td.deposit(points, octree, method="cic")


# -- project_along ---------------------------------------------------------------------


def _columns(octree, axis, p, weight=None):
    """Each point's column integral (or weighted mean), by brute force: every visible
    leaf whose box holds the point on the plane."""
    lo, size = (np.asarray(a.numpy(), np.float64).reshape(-1, 3) for a in octree.geometry())
    u, v = [a for a in range(3) if a != axis]
    leaf = _visible(octree)
    s = octree.fields["s"].numpy().astype(np.float64)
    w = np.ones(len(s)) if weight is None else octree.fields[weight].numpy().astype(np.float64)
    out = []
    for q in p - np.asarray(octree.origin):
        hit = leaf & (lo[:, u] <= q[u]) & (q[u] < lo[:, u] + size[:, u]) & \
            (lo[:, v] <= q[v]) & (q[v] < lo[:, v] + size[:, v])
        total = np.sum(s[hit] * w[hit] * size[hit, axis])
        with np.errstate(invalid="ignore"):                  # a column wholly hidden: NaN
            out.append(total if weight is None else total / np.sum(w[hit] * size[hit, axis]))
    return np.array(out)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("name,make", CASES_3D, ids=IDS_3D)
def test_each_column_is_its_leaves_integral(name, make, axis, backend):
    octree = _with_fields(make())
    s = octree.fields["s"].numpy()
    octree = td.threshold(octree, "s", *np.nanpercentile(s, [10, 90]))   # hidden add nothing
    octree.fields["w"] = tack.array((1.0 + octree.centers()[:, 0] ** 2).astype(s.dtype))
    rng = np.random.default_rng(axis)
    axes = _root_axes(octree.roots)
    lo = np.array([a[0] for a in axes]) + np.asarray(octree.origin)
    hi = np.array([a[-1] for a in axes]) + np.asarray(octree.origin)
    p = lo + (hi - lo) * rng.random((300, 3))
    u, v = [a for a in range(3) if a != axis]
    q = np.stack([p[:, u], p[:, v], np.full(len(p), lo[axis])], axis=1)
    for weight in (None, "w"):
        projected = td.project_along(octree, "s", axis, weight=weight)
        got = td.probe(projected, q).fields["s"].values.numpy()
        np.testing.assert_allclose(got, _columns(octree, axis, p, weight), rtol=_rtol() * 100,
                                   atol=1e-5 if _rtol() > 1e-9 else 1e-12)
    # The column integrals over the plane are the volume integral, in the field's unit
    # times length.
    projected = td.project_along(octree, "s", axis)
    area = projected.measures()[projected.is_leaf]
    total = np.sum(projected.fields["s"].numpy()[projected.is_leaf] * area)
    assert np.isclose(total, td.statistics(octree, "s", weights="volume").sum, rtol=_rtol() * 100)
    assert projected.units["s"] == "K"            # the roots have no spatial unit


# -- histogram -----------------------------------------------------------------------------


def _radius(octree):
    c = octree.centers() + np.asarray(octree.origin)
    return np.linalg.norm(c - c.mean(axis=0), axis=1)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_profile_is_numpys_weighted_histogram(name, make, backend):
    octree = _with_fields(make())
    s = np.asarray(octree.fields["s"].numpy(), np.float64)
    dtype = octree.fields["s"].dtype
    octree.fields["r"] = tack.array(_radius(octree).astype(dtype.numpy_dtype))
    octree.fields["w"] = tack.array((np.abs(np.nan_to_num(s)) + 0.5).astype(dtype.numpy_dtype))
    octree = td.threshold(octree, "s", float(np.nanpercentile(s[octree.is_leaf], 5)), np.inf)
    visible = _visible(octree)
    r, w, m = (np.asarray(a, np.float64)[visible] for a in
               (octree.fields["r"].numpy(), octree.fields["w"].numpy(), octree.measures()))
    sv = s[visible]
    edges = np.linspace(r.min(), r.max(), 9)
    edges[-1] = r.max() * 0.98                      # some leaves fall outside the last edge
    got = td.histogram(octree, "r", edges, weight="w", means=["s"])
    inside = (r >= edges[0]) & (r <= edges[-1])
    count, _ = np.histogram(r, edges)
    weight, _ = np.histogram(r, edges, weights=m * w)
    sums, _ = np.histogram(r, edges, weights=m * w * sv)
    rtol = _rtol() * 1000
    np.testing.assert_array_equal(got.count, count)
    assert count.sum() == inside.sum() < visible.sum()
    np.testing.assert_allclose(got.weight, weight, rtol=rtol)
    np.testing.assert_allclose(got.means["s"], np.divide(sums, weight, out=np.full(8, np.nan),
                                                         where=weight > 0), rtol=rtol)
    # Unweighted: by measure; a 2D phase plot against NumPy's.
    edges2 = np.linspace(np.nanmin(sv), np.nanmax(sv), 6)
    got = td.histogram(octree, ("r", "s"), (edges, edges2), means="w")
    count2, _, _ = np.histogram2d(r, sv, (edges, edges2))
    np.testing.assert_array_equal(got.count, count2)
    weight2, _, _ = np.histogram2d(r, sv, (edges, edges2), weights=m)
    np.testing.assert_allclose(got.weight, weight2, rtol=rtol)
    assert got.means["w"].shape == (8, 5)
    with pytest.raises(ValueError, match="ascending"):
        td.histogram(octree, "r", [1.0, 0.5])
