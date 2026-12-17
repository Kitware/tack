# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack.rendering``'s octree volume (plan ``octrees.md``, D11): the sampler against
the tents evaluated from the leaves in NumPy, the corner values against the tents at
the corners, the empty-space ranges against every sample, and pictures against what a
constant field must give and against each other."""

import numpy as np
import pytest

import tack
import tack.dataset as td
import tack.rendering as tr
from tack.dataset.ghosts import Ghosts
from tack.rendering._octree import _balanced, _local

pytestmark = pytest.mark.quick

SIDE = 0.5                                       # the roots' side; the domain is [0, 1]^3


def _blobs(p):
    return (np.exp(-np.sum((p - (0.55, 0.5, 0.5)) ** 2, axis=-1) / 0.02)
            + 0.6 * np.exp(-np.sum((p - (0.25, 0.7, 0.3)) ** 2, axis=-1) / 0.01))


def _constant(p):
    return np.full(p.shape[:-1], 0.5)


def octree(field=_blobs, balanced=True, levels=3, seed=None, shift=(0.0, 0.0, 0.0),
           hide=None, chain=False, toward=0.3):
    """Two roots a side over [0, 1]^3 (plus ``shift``), refined toward a point
    (``seed``: at random instead; ``chain``: only the leaf holding ``toward`` along
    each axis) and made 2:1
    balanced across faces, edges and corners when ``balanced``; values ``field`` at
    the leaves' centres; the leaves whose centres ``hide`` gives true hidden."""
    rng = np.random.default_rng(seed)
    leaves = {(0, *index) for index in np.ndindex(2, 2, 2)}

    def box(leaf):
        lo = np.array(leaf[1:], float) * SIDE / (1 << leaf[0])
        return lo, lo + SIDE / (1 << leaf[0])

    def split(leaf):
        lv, *index = leaf
        return {(lv + 1, *(2 * np.array(index) + np.array(c))) for c in np.ndindex(2, 2, 2)}

    for lv in range(levels):
        if chain:
            near = {leaf for leaf in leaves if leaf[0] == lv and
                    (box(leaf)[0] <= toward).all() and (box(leaf)[1] > toward).all()}
        elif seed is None:
            near = {leaf for leaf in leaves if leaf[0] == lv and np.linalg.norm(
                np.mean(box(leaf), axis=0) - (0.6, 0.45, 0.55)) < 0.6 / (lv + 1)}
        else:
            near = {leaf for leaf in sorted(leaves) if leaf[0] == lv and rng.random() < 0.3}
        for leaf in near:
            leaves |= split(leaf)
        leaves -= near
    while balanced:
        listed = sorted(leaves)
        lo = np.array([box(leaf)[0] for leaf in listed])
        hi = np.array([box(leaf)[1] for leaf in listed])
        level = np.array([leaf[0] for leaf in listed])
        coarse = {listed[a] for a in range(len(listed))
                  if (level[(lo <= hi[a]).all(axis=1) & (hi >= lo[a]).all(axis=1)]
                      >= level[a] + 2).any()}
        if not coarse:
            break
        for leaf in coarse:
            leaves |= split(leaf)
        leaves -= coarse
    listed = sorted(leaves)
    level = np.array([leaf[0] for leaf in listed])
    centres = np.array([np.mean(box(leaf), axis=0) for leaf in listed])
    grid = td.uniform_grid((3, 3, 3), spacing=(SIDE,) * 3, origin=shift)
    made = td.OctreeDataSet.from_cells(grid, level, centres + shift,
                                       fields={"f": field(centres).astype(np.float32)})
    if hide is None:
        return made
    mask = np.zeros(made.num_nodes, bool)
    leaf = made.is_leaf
    mask[leaf] = hide(made.centers()[leaf] - np.asarray(shift))
    return td.OctreeDataSet(made.roots, made._tree, made._level, made._key,
                            fields={"f": made.fields["f"]}, mask=mask)


OCTREES = {
    "balanced": lambda: octree(),
    "unbalanced": lambda: octree(balanced=False, levels=4, seed=3),
    "hidden": lambda: octree(hide=lambda c: c[:, 0] > 0.7),
}


def _reference(made, points):
    """The tents at ``points``, evaluated from the visible leaves in NumPy: each a tent
    about its centre twice its size wide; their weighted mean, and their weights'
    sum."""
    visible = made.is_leaf & ((made.marks.numpy() & Ghosts.HIDDENCELL) == 0)
    centres = made.centers()[visible] + np.asarray(made.origin)
    sides = (SIDE / (1 << made._level[visible]))[:, None]
    values = made.fields["f"].numpy()[visible].astype(np.float64)
    out, den = np.zeros(len(points)), np.zeros(len(points))
    for a in range(0, len(points), 256):
        p = points[a:a + 256, None, :]
        w = np.prod(np.clip(1 - np.abs(p - centres) / sides, 0, None), axis=-1)
        den[a:a + 256] = w.sum(axis=1)
        out[a:a + 256] = (w * values).sum(axis=1) / np.where(den[a:a + 256] > 0,
                                                             den[a:a + 256], 1)
    return out, den


@tack.kernel
def _sampled(tents, ps, first, stop, values, sizes, valid):
    for n in range(ps.shape[0]):
        v, s, ok, _ = tents.sample(ps[n], first[n], stop[n], -1)
        values[n] = v
        sizes[n] = s
        valid[n] = ok


def _sample(tents, points, first=None, stop=None):
    count = len(points)
    first = np.zeros(count, np.int32) if first is None else first
    stop = np.full(count, 20, np.int32) if stop is None else stop
    values, sizes, valid = tack.empty((count,)), tack.empty((count,)), \
        tack.empty((count,), tack.i32)
    _sampled(tents, tack.array(points.astype(np.float32), tack.vec3()),
             tack.array(first.astype(np.int32)), tack.array(stop.astype(np.int32)), values,
             sizes, valid)
    return values.numpy(), sizes.numpy(), valid.numpy()


def _points(count=4000, seed=1):
    return np.random.default_rng(seed).random((count, 3))


@pytest.mark.parametrize("name", OCTREES)
def test_the_samplers_tents_are_the_tents_of_the_leaves(name, backend):
    """``OctreeTents`` with tents gives the weighted mean of every visible leaf's tent,
    evaluated in NumPy, and data exactly where a tent reaches; the march's levels
    for each macrocell (``firsts``, ``lasts``) give the same as every level."""
    made = OCTREES[name]()
    points = _points()
    want, den = _reference(made, points)
    renderer = tr.OctreeRenderer(made, "f", "tents", macrocells=8)
    got, sizes, valid = _sample(renderer.sampler, points)
    np.testing.assert_array_equal(valid, den > 0)
    np.testing.assert_allclose(got[den > 0], want[den > 0], atol=2e-6)
    if name == "hidden":
        assert (den == 0).any() and (den > 0).any()
    # Through the macrocells' levels (the march's frame, from the roots' corner).
    cell = np.floor(points / renderer.grid["size"]).astype(int)
    dims = renderer.grid["dims"]
    cell = np.minimum(cell, np.array(dims) - 1)
    index = cell[:, 0] + dims[0] * (cell[:, 1] + dims[1] * cell[:, 2])
    first, last = renderer.firsts.numpy()[index], renderer.lasts.numpy()[index]
    through = _sample(renderer.sampler, points, first, last + 1)
    np.testing.assert_array_equal(through[0][valid == 1], got[valid == 1])
    # The step is the leaf's side.
    assert set(np.round(SIDE / sizes).astype(int)) <= {1 << lv for lv in range(made.finest + 1)}


@pytest.mark.parametrize("name", ["balanced", "unbalanced"])
def test_corner_values_are_the_tents_at_the_corners(name, backend):
    """Each leaf's corner values are the tents there: by the leaves touching each
    corner in a 2:1 balanced octree, by every level's tents in another."""
    made = OCTREES[name]()
    assert _balanced(made, _local(tr.OctreeTents(made, "f", "tents"))) == (name == "balanced")
    corners = tr.corner_values(made, "f").numpy().reshape(-1, 8)
    leaf = np.flatnonzero(made.is_leaf)
    lo, side = (np.asarray(a.numpy())[leaf] for a in made.geometry())
    offsets = np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(8)], float)
    points = (lo[:, None, :] + offsets[None] * side[:, None, :]).reshape(-1, 3)
    want, _ = _reference(made, points)
    np.testing.assert_allclose(corners[leaf].reshape(-1), want, atol=2e-6)


def test_two_fields_in_one_pass_and_chunks_are_each_alone(backend):
    """Two fields' corners in one pass are each one's alone, and so are corners made in
    launches of a few nodes."""
    made = octree()
    made.fields["g"] = tack.array((made.centers()[:, 1] * 3).astype(np.float32))
    a, b = tr.corner_values(made, "f", "g")
    np.testing.assert_array_equal(a.numpy(), tr.corner_values(made, "f").numpy())
    np.testing.assert_array_equal(b.numpy(), tr.corner_values(made, "g").numpy())
    np.testing.assert_array_equal(tr.corner_values(made, "f", chunk=37).numpy(), a.numpy())


@pytest.mark.parametrize("name", OCTREES)
def test_corners_and_leaf_values_sample_their_leaf(name, backend):
    """With corners a sample is trilinear in its leaf's corner values, and with leaf
    values it is the leaf's; a hidden leaf shows nothing in either."""
    made = OCTREES[name]()
    points = _points(2000)
    corners = tr.corner_values(made, "f").numpy().reshape(-1, 8)
    lo, side = (np.asarray(a.numpy()) for a in made.geometry())
    leaf = np.flatnonzero(made.is_leaf)
    holder = np.array([leaf[np.flatnonzero(((lo[leaf] <= p) & (p < lo[leaf] + side[leaf]))
                                           .all(axis=1))[0]] for p in points])
    shown = (made.marks.numpy()[holder] & Ghosts.HIDDENCELL) == 0
    t = (points - lo[holder]) / side[holder]
    weights = np.prod(np.where(np.array([[c & 1, (c >> 1) & 1, (c >> 2) & 1]
                                         for c in range(8)])[None], t[:, None], 1 - t[:, None]),
                      axis=-1)
    for mode, want in (("corners", (weights * corners[holder]).sum(axis=1)),
                       ("leaf", made.fields["f"].numpy()[holder])):
        got, sizes, valid = _sample(tr.OctreeTents(made, "f", mode), points)
        np.testing.assert_array_equal(valid, shown)
        np.testing.assert_allclose(got[shown], want[shown], atol=2e-6)
        np.testing.assert_allclose(sizes, side[holder].min(axis=1), rtol=1e-6)


@pytest.mark.parametrize("mode", ["corners", "tents", "leaf"])
@pytest.mark.parametrize("name", OCTREES)
def test_every_sample_is_within_its_cells_range(name, mode, backend):
    """What skipping trusts: every sample (with data) is within its macrocell's range
    and, in a divided macrocell, within its divided cell's."""
    made = OCTREES[name]()
    renderer = tr.OctreeRenderer(made, "f", mode, macrocells=2)
    points = _points(6000, seed=5)
    values, _, valid = _sample(renderer.sampler, points)
    size = np.array(renderer.grid["size"])
    dims = np.array(renderer.grid["dims"])
    cell = np.minimum(np.floor(points / size).astype(int), dims - 1)
    index = cell[:, 0] + dims[0] * (cell[:, 1] + dims[1] * cell[:, 2])
    lows, highs = renderer.lows.numpy()[index], renderer.highs.numpy()[index]
    ok = valid == 1
    assert ok.any()
    assert ((lows[ok] <= values[ok] + 1e-6) & (values[ok] <= highs[ok] + 1e-6)).all()
    for shift in (1, 2):
        sub = renderer.divided(shift)
        assert sub["count"] > 0
        place = sub["index"][index]
        inner = np.minimum(np.floor((points / size - cell) * (1 << shift)).astype(int),
                           (1 << shift) - 1)
        e = (place.astype(np.int64) << (3 * shift)) + inner[:, 0] + \
            (inner[:, 1] << shift) + (inner[:, 2] << (2 * shift))
        at = ok & (place >= 0)
        a, b = sub["lows"].numpy()[e[at]], sub["highs"].numpy()[e[at]]
        assert at.any()
        assert ((a <= values[at] + 1e-6) & (values[at] <= b + 1e-6)).all()


VIEW = tr.perspective((1.7, 1.3, 2.4), (0.5, 0.5, 0.5), (0, 1, 0), 35, 4 / 3, 0.2, 10.0)
SIZE = (64, 48)


def _rays(view, size, bounds):
    """Each pixel's ray entry and exit distances through ``bounds``, in NumPy."""
    w, h = size
    inverse = np.linalg.inv(view)
    j, i = np.mgrid[0:h, 0:w]
    x = ((i + 0.5) / w * 2 - 1).reshape(-1)
    y = (1 - (j + 0.5) / h * 2).reshape(-1)

    def unproject(z):
        p = np.stack([x, y, np.full_like(x, z), np.ones_like(x)], axis=1) @ inverse.T
        return p[:, :3] / p[:, 3:]

    near = unproject(0.0)
    d = unproject(1.0) - near
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lo, hi = np.array(bounds[::2]), np.array(bounds[1::2])
    with np.errstate(divide="ignore"):
        a, b = (lo - near) / d, (hi - near) / d
    return np.maximum(np.minimum(a, b).max(axis=1), 0), np.maximum(a, b).min(axis=1)


def _flat_table(alpha, colour=(1.0, 0.5, 0.25)):
    return np.tile(np.array([*colour, alpha], np.float32), (8, 1))


def _ramp_table(start=0.5):
    """Clear below ``start`` of the range, then rising opacity."""
    x = np.linspace(0, 1, 64)
    alpha = np.clip((x - start) * 0.6, 0, None)
    return np.stack([x, 1 - x, 0.5 + 0 * x, alpha], axis=1).astype(np.float32)


@pytest.mark.parametrize("mode", ["corners", "tents", "leaf"])
def test_a_constant_field_gives_the_opacity_of_its_length(mode, backend):
    """A constant value through a table of one colour and opacity ``a`` per unit: each
    pixel's opacity is ``1 - (1 - a)^(L / unit)`` for the length its ray runs in the
    volume, however the steps fall, with every reconstruction."""
    renderer = tr.OctreeRenderer(octree(_constant), "f", mode)
    unit = 1.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              jitter=0.5)
    t0, t1 = _rays(VIEW, SIZE, renderer.bounds)
    length = np.maximum(t1 - t0, 0).reshape(SIZE[1], SIZE[0])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    assert expected.max() > 0.5 and (length == 0).any()
    np.testing.assert_allclose(picture[..., 3], expected, atol=2e-4)
    np.testing.assert_allclose(picture[..., :3], expected[..., None] * [1.0, 0.5, 0.25],
                               atol=2e-4)


@pytest.mark.parametrize("mode", ["corners", "tents", "leaf"])
@pytest.mark.parametrize("name", OCTREES)
def test_skipping_empty_space_keeps_the_picture(name, mode, backend):
    """Skipping by macrocells alone and by divided ones too draw what the table shows
    alike, and so does one macrocell a root at a fine step (a macrocell restarts the
    steps, so where they fall differs); a table showing nothing draws nothing."""
    made = OCTREES[name]()
    table = _ramp_table(0.25)
    renderer = tr.OctreeRenderer(made, "f", mode)
    lo, hi = renderer.range
    pictures = [renderer.render(VIEW, SIZE, table, lo, hi, divide=divide)
                for divide in (-1, 1, 3)]
    assert pictures[0][..., 3].max() > 0.05
    for other in pictures[1:]:
        assert np.abs(other - pictures[0]).max() < 1e-5
    step = 0.02 if mode == "leaf" else 0.05          # leaf values jump: steps matter more
    fine = renderer.render(VIEW, SIZE, table, lo, hi, sample_distance=step)
    coarse = tr.OctreeRenderer(made, "f", mode, macrocells=1).render(
        VIEW, SIZE, table, lo, hi, sample_distance=step)
    assert np.abs(fine - coarse).max() < 0.02
    assert not renderer.render(VIEW, SIZE, _flat_table(0.0), lo, hi).any()


def test_hidden_leaves_show_nothing():
    """A field hidden past x = 0.5 draws nothing there: a view along x through the
    hidden half alone is empty, one through the visible half is not."""
    made = octree(_constant, hide=lambda c: c[:, 0] > 0.5)
    renderer = tr.OctreeRenderer(made, "f")
    table = _flat_table(0.2)
    picture = renderer.render(VIEW, SIZE, table, 0.0, 1.0, region=(0.5, 1, 0, 1, 0, 1))
    assert not picture.any()
    assert renderer.render(VIEW, SIZE, table, 0.0, 1.0, region=(0, 0.5, 0, 1, 0, 1)).any()


def test_two_regions_composite_to_the_whole():
    """The volume rendered as its near and far halves, the near over the far, is the
    whole (of a constant field: a fragment restarts the steps at its face)."""
    renderer = tr.OctreeRenderer(octree(_constant), "f")
    table = _flat_table(0.05)
    lo, hi = 0.0, 1.0
    whole = renderer.render(VIEW, SIZE, table, lo, hi)
    near = renderer.render(VIEW, SIZE, table, lo, hi, region=(0, 1, 0, 1, 0.5, 1))
    far = renderer.render(VIEW, SIZE, table, lo, hi, region=(0, 1, 0, 1, 0, 0.5))
    assert whole[..., 3].max() > 0.3
    np.testing.assert_allclose(near + (1 - near[..., 3:]) * far, whole, atol=3e-4)


def test_a_volume_far_from_the_origin_renders_as_near_it():
    """An octree moved 10^6 along each axis, seen by a camera moved with it, draws the
    picture it drew at the origin: the march measures from the roots' corner."""
    shift = (1.0e6, 1.0e6, 1.0e6)
    near = tr.OctreeRenderer(octree(), "f")
    far = tr.OctreeRenderer(octree(shift=shift), "f")
    view = tr.perspective(np.add((1.7, 1.3, 2.4), shift), np.add((0.5, 0.5, 0.5), shift),
                          (0, 1, 0), 35, 4 / 3, 0.2, 10.0)
    table = _ramp_table()
    lo, hi = near.range
    a = near.render(VIEW, SIZE, table, lo, hi)
    b = far.render(view, SIZE, table, lo, hi)
    assert a[..., 3].max() > 0.1
    assert np.abs(a - b).max() < 0.02


def test_what_the_octree_renderer_refuses():
    made = octree()
    with pytest.raises(ValueError, match="reconstruction"):
        tr.OctreeRenderer(made, "f", "nearest")
    flat = td.OctreeDataSet.from_cells(td.uniform_grid((3, 3), spacing=(0.5, 0.5)),
                                       [0] * 4, [[0.2, 0.2, 0], [0.7, 0.2, 0], [0.2, 0.7, 0],
                                                 [0.7, 0.7, 0]], fields={"f": np.ones(4)})
    with pytest.raises(ValueError, match="3D"):
        tr.OctreeRenderer(flat, "f")
    uneven = td.rectilinear_grid([0, 0.5, 1.5], [0, 1], [0, 1])
    with pytest.raises(ValueError, match="one size"):
        tr.OctreeRenderer(td.OctreeDataSet.from_cells(
            uneven, [0, 0], [[0.2, 0.5, 0.5], [1.0, 0.5, 0.5]], fields={"f": np.ones(2)}), "f")
    deep = octree(levels=15, balanced=False, field=_constant, chain=True)
    with pytest.raises(ValueError, match="15 levels"):
        tr.OctreeRenderer(deep, "f", "tents")
    tr.OctreeRenderer(deep, "f", "leaf")
    with pytest.raises(KeyError):
        tr.OctreeRenderer(made, "g")
    with pytest.raises(TypeError, match="needs a field"):
        tr.corner_values(made)
