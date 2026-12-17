# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Octree in, octree out (plan ``octrees.md``, D3 and D4): ``average_up``,
``limit_depth``, ``threshold``, ``axis_slice`` and ``extract_box``, held to brute
force over the nodes' boxes, to probes of the octree they came from, and to VTK's
hyper tree grid filters."""

import numpy as np
import pytest
from test_octree_topology import CASES, IDS, _boxes

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _check_ancestors, _root_axes

pytestmark = pytest.mark.quick

CASES_3D = [c for c in CASES if "3D" in c[0]]
IDS_3D = [c[0] for c in CASES_3D]


def _has_f64():
    from tack.runtime.dispatch import get_backend
    return get_backend().supports_f64


def _float():
    return tack.f64 if _has_f64() else tack.f32


def _rtol():
    return 1e-12 if _has_f64() else 2e-5


def _with_fields(octree, seed=0):
    """``octree`` with a field ``s`` on every node, NaN on refined ones (as a reader
    gives parents), a smooth function of the centres plus noise; a vector ``v`` of
    it; and an integer ``id``."""
    rng = np.random.default_rng(seed)
    c = octree.centers()
    s = np.sin(2 * c[:, 0]) + np.cos(3 * c[:, 1]) + 0.5 * c[:, 2] + 0.1 * rng.random(len(c))
    s[~octree.is_leaf] = np.nan
    dtype = _float()
    octree.fields = {"s": tack.array(s.astype(dtype.numpy_dtype), dtype)}
    v = np.stack([s, 2 * s, -s], axis=1).astype(dtype.numpy_dtype)
    octree.fields["v"] = tack.array(v, tack.vec3(dtype))
    octree.fields["id"] = tack.array(np.arange(octree.num_nodes, dtype=np.int32), tack.i32)
    octree.units = {"s": "K"}
    return octree


def _visible(octree):
    return octree.is_leaf & ((octree.marks.numpy() & Ghosts.HIDDENCELL) == 0)


def _descendant_leaves(octree):
    lo, hi = _boxes(octree)
    visible = _visible(octree)
    for n in range(octree.num_nodes):
        inside = (octree._tree == octree._tree[n]) & (lo >= lo[n]).all(axis=1) & \
            (hi <= hi[n]).all(axis=1) & visible
        yield n, np.flatnonzero(inside)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_average_up_is_the_leaves_mean_by_measure(name, make, backend):
    octree = _with_fields(make())
    up = td.average_up(octree)
    assert list(up.fields) == ["s", "v", "id"] and up.units == {"s": "K"}
    s, m = octree.fields["s"].numpy().astype(np.float64), octree.measures()
    got = up.fields["s"].numpy()
    leaf = octree.is_leaf
    np.testing.assert_array_equal(got[leaf], s[leaf])            # leaves keep their own
    for n, leaves in _descendant_leaves(octree):
        if leaf[n]:
            continue
        if len(leaves) == 0:
            assert np.isnan(got[n]), n
        else:
            expected = np.sum(s[leaves] * m[leaves]) / np.sum(m[leaves])
            assert np.isclose(got[n], expected, rtol=_rtol(), atol=0), n
    # A vector field, component by component; an integer field as it was.
    v = up.fields["v"].numpy()
    np.testing.assert_array_equal(v[:, 0], got)
    np.testing.assert_allclose(v[:, 1], 2 * got, rtol=_rtol())
    np.testing.assert_array_equal(up.fields["id"].numpy(), np.arange(octree.num_nodes))
    # The nodes and what is derived from them are the octree's.
    assert up.tree is octree.tree and up._topology is octree._topology


def test_average_up_carries_the_fields_asked_for():
    octree = _with_fields(CASES[1][1]())
    up = td.average_up(octree, "s")
    assert list(up.fields) == ["s"] and up.units == {"s": "K"}
    with pytest.raises(KeyError, match="'p'"):
        td.average_up(octree, ["s", "p"])
    with pytest.raises(TypeError, match="OctreeDataSet"):
        td.average_up(td.uniform_grid((3, 3, 3)))


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_depth_limit_keeps_the_integral(name, make, backend):
    octree = _with_fields(make())
    whole = td.statistics(octree, "s", weights="volume")
    for depth in range(octree.finest + 1):
        limited = td.limit_depth(octree, depth)
        _check_ancestors(limited._tree, limited._level, limited._key, limited.dimension)
        assert limited.finest <= depth
        assert limited.num_nodes == int((octree._level <= depth).sum())
        got = td.statistics(limited, "s", weights="volume")
        if not ((octree.marks.numpy() & Ghosts.HIDDENCELL) != 0).any():
            assert np.isclose(got.sum, whole.sum, rtol=_rtol() * 10), depth
            assert np.isclose(got.weight, whole.weight, rtol=_rtol() * 10), depth
        # A new leaf is hidden when nothing under it was visible.
        up = td.average_up(octree, "s").fields["s"].numpy()[octree._level <= depth]
        hidden = (limited.marks.numpy() & Ghosts.HIDDENCELL) != 0
        np.testing.assert_array_equal(np.isnan(up) & limited.is_leaf, hidden & np.isnan(up))
    with pytest.raises(ValueError, match="0 or more"):
        td.limit_depth(octree, -1)


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_threshold_hides_the_leaves_outside(name, make, backend):
    octree = _with_fields(make())
    s = octree.fields["s"].numpy()
    lower, upper = np.nanpercentile(s, [30, 70])
    out = td.threshold(octree, "s", lower, upper)
    assert isinstance(out, td.OctreeDataSet) and out.tree is octree.tree
    hidden = (out.marks.numpy() & Ghosts.HIDDENCELL) != 0
    was = (octree.marks.numpy() & Ghosts.HIDDENCELL) != 0
    outside = octree.is_leaf & ~((s >= lower) & (s <= upper))
    np.testing.assert_array_equal(hidden, was | outside)
    stats = td.statistics(out, "s")
    kept = octree.is_leaf & ~(was | outside)
    assert stats.n == kept.sum()
    assert np.isclose(stats.mean, s[kept].astype(np.float64).mean(), rtol=_rtol() * 10)


def test_a_threshold_hides_nan_and_takes_quantities():
    octree = _with_fields(CASES[1][1]())
    s = octree.fields["s"].numpy()
    leaf = np.flatnonzero(octree.is_leaf)[0]
    s[leaf] = np.nan
    octree.fields["s"] = tack.array(s)
    out = td.threshold(octree, "s", -np.inf, np.inf, fields=["id"])
    hidden = (out.marks.numpy() & Ghosts.HIDDENCELL) != 0
    assert hidden[leaf] and hidden.sum() == 1
    assert list(out.fields) == ["id"]
    # Bounds in another unit: s is in kelvin.
    a = td.threshold(octree, "s", "-273.15 degC", "-272.15 degC")
    b = td.threshold(octree, "s", 0.0, 1.0)
    np.testing.assert_array_equal(a.marks.numpy(), b.marks.numpy())
    with pytest.raises(TypeError, match="scalar"):
        td.threshold(octree, "v", 0.0, 1.0)
    with pytest.raises(ValueError, match="octree's threshold"):
        td.threshold(octree, "s", 0.0, 1.0, all_points=False)


def _plane_points(octree, axis, position, n=400, seed=1):
    rng = np.random.default_rng(seed)
    axes = [np.asarray(a) for a in _root_axes(octree.roots)]
    lo = np.array([a[0] for a in axes])
    hi = np.array([a[-1] for a in axes])
    p = lo + (hi - lo) * rng.random((n, 3))
    p[:, axis] = position
    return p + np.asarray(octree.origin)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("name,make", CASES_3D, ids=IDS_3D)
def test_an_axis_slice_is_the_octree_on_the_plane(name, make, axis, backend):
    octree = _with_fields(make())
    axes = _root_axes(octree.roots)
    for position in (axes[axis][0] + 0.37 * (axes[axis][-1] - axes[axis][0]),
                     float(axes[axis][1])):                   # on a root face
        world = position + octree.origin[axis]
        cut = td.axis_slice(octree, axis, world)
        assert cut.dimension == 2 and cut.units == {"s": "K"}
        u, v = [a for a in range(3) if a != axis]
        p = _plane_points(octree, axis, position)
        q = np.stack([p[:, u], p[:, v], np.full(len(p), world)], axis=1)
        here = td.probe(octree, p)
        there = td.probe(cut, q)
        np.testing.assert_array_equal(here.fields["valid"].values.numpy(),
                                      there.fields["valid"].values.numpy())
        np.testing.assert_array_equal(here.fields["s"].values.numpy(),
                                      there.fields["s"].values.numpy())
        np.testing.assert_array_equal(here.fields["v"].values.numpy(),
                                      there.fields["v"].values.numpy())
        # The 2D leaves tile the plane where the 3D leaves meet it: those whose box
        # on the finest lattice holds the plane's lattice cell (on a face, the
        # upper side's), picked in integers so f32 geometry does not blur a face.
        lines = np.asarray(axes[axis], np.float64)
        root = int(np.clip(np.searchsorted(lines, position, side="right") - 1, 0,
                           len(lines) - 2))
        side = 1 << octree.finest
        g = root * side + int(np.clip(np.floor((position - lines[root]) /
                                               (lines[root + 1] - lines[root]) * side),
                                      0, side - 1))
        lo_l, hi_l = _boxes(octree)
        crossed = octree.is_leaf & (lo_l[:, axis] <= g) & (g < hi_l[:, axis])
        size = np.asarray(octree.geometry()[1].numpy(), np.float64).reshape(-1, 3)
        area = np.sum(size[crossed, u] * size[crossed, v])
        assert np.isclose(cut.measures()[cut.is_leaf].sum(), area, rtol=_rtol() * 10)
    with pytest.raises(ValueError, match="misses"):
        td.axis_slice(octree, 0, axes[0][-1] + 1 + octree.origin[0])


def test_an_axis_slice_takes_a_3d_octree():
    with pytest.raises(ValueError, match="3D"):
        td.axis_slice(CASES[0][1](), 0, 0.5)


def _keys(octree, which):
    return {(int(t), int(lv), int(k)) for t, lv, k in
            zip(octree._tree[which], octree._level[which], octree._key[which])}


@pytest.mark.parametrize("name,make", CASES, ids=IDS)
def test_a_box_keeps_the_leaves_meeting_it(name, make, backend):
    octree = _with_fields(make())
    d = octree.dimension
    lo, size = (np.asarray(a.numpy(), np.float64).reshape(-1, 3) for a in octree.geometry())
    origin = np.asarray(octree.origin)
    whole = (lo.min(axis=0), (lo + size).max(axis=0))
    lower = whole[0] + 0.3 * (whole[1] - whole[0])
    upper = whole[0] + 0.7 * (whole[1] - whole[0])
    region = td.extract_box(octree, (lower + origin)[:d], (upper + origin)[:d])
    _check_ancestors(region._tree, region._level, region._key, d)
    meets = (lo[:, :d] < upper[:d]).all(axis=1) & ((lo + size)[:, :d] > lower[:d]).all(axis=1)
    assert _keys(region, _visible(region)) == _keys(octree, _visible(octree) & meets)
    assert region.num_nodes < octree.num_nodes
    # The values are the nodes' own.
    before = dict(zip(zip(octree._tree, octree._level, octree._key), octree.fields["s"].numpy()))
    after = region.fields["s"].numpy()
    for k, (t, lv, key) in enumerate(zip(region._tree, region._level, region._key)):
        assert np.array_equal(after[k], before[(t, lv, key)], equal_nan=True)
    assert region.units == {"s": "K"}
    assert list(td.extract_box(octree, (lower + origin)[:d], (upper + origin)[:d],
                               fields="id").fields) == ["id"]


# -- against VTK -------------------------------------------------------------------

try:
    from vtkmodules.vtkFiltersHyperTree import (
        vtkHyperTreeGridDepthLimiter,
        vtkHyperTreeGridEvaluateCoarse,
    )

    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset
except ImportError:
    vtkHyperTreeGridEvaluateCoarse = None

needs_vtk = pytest.mark.skipif(vtkHyperTreeGridEvaluateCoarse is None, reason="needs VTK")


def _by_node(octree, name):
    """``{(tree, level, key): value}`` of a field, so octrees built in any node order
    compare."""
    values = np.asarray(octree.fields[name].numpy())
    return {(int(t), int(lv), int(k)): v
            for t, lv, k, v in zip(octree._tree, octree._level, octree._key, values)}


def _scalar(octree):
    octree = _with_fields(octree)
    return octree.with_fields(["s"])


def _unmasked():
    # VTK's coarse average averages every child, masked or not: compare unmasked.
    return [c for c in CASES if "missing" not in c[0]]


@needs_vtk
@pytest.mark.parametrize("name,make", _unmasked(), ids=[c[0] for c in _unmasked()])
def test_average_up_is_vtks_coarse_average(name, make):
    # Without masks VTK's AVERAGE (each coarse cell the mean of its children,
    # recursively) is the leaves' mean by measure, since siblings have one measure.
    octree = _scalar(make())
    ours = _by_node(td.average_up(octree), "s")
    coarse = vtkHyperTreeGridEvaluateCoarse()
    coarse.SetInputData(dataset_to_vtk(octree))
    coarse.SetOperator(vtkHyperTreeGridEvaluateCoarse.OPERATOR_AVERAGE)
    coarse.Update()
    theirs = _by_node(vtk_to_dataset(coarse.GetOutput(), dtype=tack.f64), "s")
    assert ours.keys() == theirs.keys()
    np.testing.assert_allclose([ours[k] for k in ours], [theirs[k] for k in ours], rtol=1e-12)


@needs_vtk
@pytest.mark.parametrize("name,make", _unmasked(), ids=[c[0] for c in _unmasked()])
def test_limit_depth_is_vtks_depth_limiter_of_the_coarse_average(name, make):
    octree = _scalar(make())
    depth = max(octree.finest - 2, 1)
    ours = _by_node(td.limit_depth(octree, depth), "s")
    coarse = vtkHyperTreeGridEvaluateCoarse()
    coarse.SetInputData(dataset_to_vtk(octree))
    coarse.SetOperator(vtkHyperTreeGridEvaluateCoarse.OPERATOR_AVERAGE)
    limiter = vtkHyperTreeGridDepthLimiter()
    limiter.SetInputConnection(coarse.GetOutputPort())
    limiter.SetDepth(depth)
    limiter.SetJustCreateNewMask(False)                   # truncate, not mask
    limiter.Update()
    theirs = _by_node(vtk_to_dataset(limiter.GetOutput(), dtype=tack.f64), "s")
    assert ours.keys() == theirs.keys()
    assert max(k[1] for k in ours) == depth
    np.testing.assert_allclose([ours[k] for k in ours], [theirs[k] for k in ours], rtol=1e-12)
