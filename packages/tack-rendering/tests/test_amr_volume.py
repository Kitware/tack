# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack.rendering``'s AMR volume: the march's sampler against the tents evaluated
from the boxes, pictures against what a constant field must give, and the parts of a
render (skipping, depth, regions, blending) against each other."""

import itertools
import time
import warnings

import numpy as np
import pytest

import tack
import tack.dataset as td
import tack.rendering as tr
from tack.rendering._amr import _hierarchy_at, _tents_at
from tack.rendering._march import _step_opacity

pytestmark = pytest.mark.quick

#: Three levels over [0, 1]^3: level 0 in two boxes, level 1 and level 2 boxes inside,
#: their boundaries crossing the field's features.
BOXES = [
    [((0, 0, 0), (8, 16, 16)), ((8, 0, 0), (16, 16, 16))],
    [((8, 8, 8), (24, 24, 24)), ((2, 20, 2), (8, 28, 8))],
    [((24, 24, 24), (40, 40, 40))],
]


def _blobs(p):
    return (np.exp(-np.sum((p - (0.55, 0.5, 0.5)) ** 2, axis=-1) / 0.02)
            + 0.6 * np.exp(-np.sum((p - (0.25, 0.7, 0.3)) ** 2, axis=-1) / 0.01))


def _box(lo, hi, h, field, shift=(0.0, 0.0, 0.0), index_shift=(0, 0, 0)):
    """A box of cells ``lo`` to ``hi`` of size ``h``, its values ``field`` at the cell
    centres; placed ``shift`` away, its values those of the unshifted box; its logical
    indices ``index_shift`` on, where it is unchanged."""
    cells = tuple(int(b - a) for a, b in zip(lo, hi))
    corner = tuple(a * h for a in lo)
    grid = td.uniform_grid(tuple(n + 1 for n in cells),
                           origin=tuple(c + s for c, s in zip(corner, shift)),
                           spacing=(h,) * 3)
    box = td.DataSet(td.StructuredTopology(tuple(n + 1 for n in cells),
                                           offset=tuple(a + b for a, b in zip(lo, index_shift))),
                     grid.geometry.values)
    k, j, i = np.meshgrid(*(np.arange(n) for n in cells[::-1]), indexing="ij")
    centres = np.stack([i, j, k], axis=-1).reshape(-1, 3) + 0.5
    values = field(np.asarray(corner) + centres * h).astype(np.float32)
    box.fields["f"] = td.Field(td.Constant(box), tack.array(values))
    return box


def hierarchy(field=_blobs, levels=3):
    made = [[_box(lo, hi, 1.0 / (16 * 2 ** level), field) for lo, hi in boxes]
            for level, boxes in enumerate(BOXES[:levels])]
    return td.AMRDataSet(made, ratios=[2] * (len(made) - 1))


def _constant(p):
    return np.full(p.shape[:-1], 0.5)


VIEW = tr.perspective((1.7, 1.3, 2.4), (0.5, 0.5, 0.5), (0, 1, 0), 35, 4 / 3, 0.2, 10.0)
SIZE = (64, 48)


def _rays(view, size, bounds):
    """Each pixel's ray start, direction and entry and exit distances, in NumPy."""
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
    return near, d, np.maximum(np.minimum(a, b).max(axis=1), 0), np.maximum(a, b).min(axis=1)


def _flat_table(alpha, colour=(1.0, 0.5, 0.25)):
    return np.tile(np.array([*colour, alpha], np.float32), (8, 1))


def _ramp_table():
    """Clear below the middle of [0, 1], then rising opacity."""
    x = np.linspace(0, 1, 64)
    alpha = np.clip((x - 0.5) * 0.6, 0, None)
    return np.stack([x, 1 - x, 0.5 + 0 * x, alpha], axis=1).astype(np.float32)


def test_the_hierarchy_is_let_go_and_made_again_on_demand():
    """The renderer lets its hierarchy (a flat copy of every cell) go once its bricks
    are filled; asked for, it is made again from the data, the levels per macrocell
    attached, and kept (D13)."""
    renderer = tr.AMRRenderer(hierarchy(), "f")
    assert renderer._hierarchy is None
    made = renderer.hierarchy
    assert made is renderer.hierarchy
    np.testing.assert_array_equal(made.macro_first.numpy(), renderer.firsts.numpy())
    assert made.values.numpy().size == sum(box.num_cells for _, box in hierarchy())


def test_the_marchs_sampler_gives_the_tents_of_the_boxes(backend):
    """``Tents`` (bricks with a border) gives what the tents evaluated from the boxes
    give, values and cell sizes, at random points: across boxes and levels."""
    amr = hierarchy()
    renderer = tr.AMRRenderer(amr, "f")
    points = np.random.default_rng(1).random((20000, 3)).astype(np.float32)
    ps = tack.array(points, tack.vec3())
    got, got_size = tack.empty((len(points),)), tack.empty((len(points),))
    want, want_size = tack.empty((len(points),)), tack.empty((len(points),))
    _tents_at(renderer.sampler, ps, 0, renderer.levels, got, got_size)
    _hierarchy_at(renderer.hierarchy, ps, want, want_size)
    np.testing.assert_allclose(got.numpy(), want.numpy(), atol=2e-6)
    np.testing.assert_array_equal(got_size.numpy(), want_size.numpy())
    # Every level's cells are somewhere the finest active cell.
    assert set(np.unique(got_size.numpy())) == {1 / 16, 1 / 32, 1 / 64}


def test_tents_are_continuous_across_a_level_boundary():
    """Samples 1e-4 apart along a line crossing level 1's face at x = 0.25 differ by
    no more than the field changes, where the finest level's values alone would jump."""
    amr = hierarchy(lambda p: p[..., 0] * 2 + p[..., 1])
    renderer = tr.AMRRenderer(amr, "f")
    x = np.arange(0.2, 0.3, 1e-4)
    points = np.stack([x, np.full_like(x, 0.5), np.full_like(x, 0.5)], axis=1)
    values, sizes = tack.empty((len(x),)), tack.empty((len(x),))
    _tents_at(renderer.sampler, tack.array(points.astype(np.float32), tack.vec3()), 0,
              renderer.levels, values, sizes)
    assert np.abs(np.diff(values.numpy())).max() < 5e-3


def test_a_constant_field_gives_the_opacity_of_its_length(backend):
    """A constant value through a table of one colour and opacity ``a`` per unit: each
    pixel's opacity is ``1 - (1 - a)^(L / unit)`` for the length ``L`` its ray runs in
    the volume, its colour that times the table's, however the steps fall."""
    renderer = tr.AMRRenderer(hierarchy(_constant), "f")
    unit = 4.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              jitter=0.5)
    _, _, t0, t1 = _rays(VIEW, SIZE, renderer.bounds)
    length = np.maximum(t1 - t0, 0).reshape(SIZE[1], SIZE[0])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    assert expected.max() > 0.5 and (length == 0).any()
    np.testing.assert_allclose(picture[..., 3], expected, atol=2e-4)
    np.testing.assert_allclose(picture[..., :3], expected[..., None] * [1.0, 0.5, 0.25],
                               atol=2e-4)


def test_a_depth_buffer_ends_the_rays():
    """Given a frame's depth, a ray ends at the surface there: half its length."""
    renderer = tr.AMRRenderer(hierarchy(_constant), "f")
    near, d, t0, t1 = _rays(VIEW, SIZE, renderer.bounds)
    stop = np.where(t1 > t0, (t0 + t1) / 2, t1)
    surface = near + d * stop[:, None]
    clip = np.concatenate([surface, np.ones((len(surface), 1))], axis=1) @ VIEW.T
    depth = (clip[:, 2] / clip[:, 3]).reshape(SIZE[1], SIZE[0])
    unit = 8.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, depth=depth,
                              unit_distance=unit)
    length = np.maximum(stop - t0, 0).reshape(SIZE[1], SIZE[0])
    np.testing.assert_allclose(picture[..., 3], 1 - 0.95 ** (length / (unit * renderer.cell)),
                               atol=2e-4)


def test_two_regions_composite_to_the_whole():
    """The volume rendered as its near and far halves (``region``), the near one over
    the far, is the whole: a fragment a box, as ranks composite them."""
    renderer = tr.AMRRenderer(hierarchy(_constant), "f")
    table = _flat_table(0.05)
    whole = renderer.render(VIEW, SIZE, table, 0.0, 1.0, unit_distance=8.0)
    # The camera is on the side of z = 1: z > 0.5 is nearer.
    near = renderer.render(VIEW, SIZE, table, 0.0, 1.0, unit_distance=8.0,
                           region=(0, 1, 0, 1, 0.5, 1))
    far = renderer.render(VIEW, SIZE, table, 0.0, 1.0, unit_distance=8.0,
                          region=(0, 1, 0, 1, 0, 0.5))
    np.testing.assert_allclose(near + (1 - near[..., 3:]) * far, whole, atol=3e-4)


def test_skipping_empty_space_keeps_the_picture():
    """Skipping by macrocells alone and by divided macrocells too (and coarser and
    finer divisions) draw what the transfer function shows alike; a table showing
    nothing draws nothing."""
    renderer = tr.AMRRenderer(hierarchy(), "f")
    table = _ramp_table()
    lo, hi = renderer.range
    pictures = [renderer.render(VIEW, SIZE, table, lo, hi, divide=divide)
                for divide in (-1, 1, 3)]
    assert pictures[0][..., 3].max() > 0.2
    for other in pictures[1:]:
        assert np.abs(other - pictures[0]).max() < 0.02
        assert np.abs(other - pictures[0]).mean() < 1e-3
    empty = renderer.render(VIEW, SIZE, _flat_table(0.0), lo, hi)
    assert not empty.any()


def test_coded_values_are_within_half_a_code():
    """``bits=16`` keeps the values as 16-bit codes over the field's range: samples
    within half a code of the 32-bit ones."""
    amr = hierarchy()
    full = tr.AMRRenderer(amr, "f")
    coded = tr.AMRRenderer(amr, "f", bits=16)
    assert isinstance(coded.sampler, tr.CodedTents)
    points = tack.array(np.random.default_rng(2).random((5000, 3)).astype(np.float32),
                        tack.vec3())
    out = []
    for renderer in (full, coded):
        values, sizes = tack.empty((5000,)), tack.empty((5000,))
        _tents_at(renderer.sampler, points, 0, renderer.levels, values, sizes)
        out.append(values.numpy())
    assert np.abs(out[0] - out[1]).max() <= coded.sampler.qstep * 0.5 + 1e-6


def test_keeping_boxes_lets_a_coarse_cell_stand_in():
    """With level 2 left out, level 1's cells it covered are active: the tents are
    level 1's there, and the hierarchy holds two levels."""
    amr = hierarchy()
    kept = tr.AMRRenderer(amr, "f", keep=[[0, 1], [0, 1], []])
    two = tr.AMRRenderer(hierarchy(levels=2), "f")
    assert kept.levels == 2
    points = tack.array(np.random.default_rng(3).random((5000, 3)).astype(np.float32),
                        tack.vec3())
    out = []
    for renderer in (kept, two):
        values, sizes = tack.empty((5000,)), tack.empty((5000,))
        _tents_at(renderer.sampler, points, 0, renderer.levels, values, sizes)
        out.append(values.numpy())
    np.testing.assert_array_equal(out[0], out[1])


def test_render_over_blends_as_blend_does():
    """Both paths composite the volume over the frame by source-over, all four
    channels: alpha too (``a_v + (1 - a_v) a_f``)."""
    renderer = tr.AMRRenderer(hierarchy(), "f")
    frame = np.random.default_rng(4).integers(0, 256, (SIZE[1], SIZE[0], 4), np.uint8)
    table = _ramp_table()
    picture = renderer.render(VIEW, SIZE, table)
    over = renderer.render_over(frame, VIEW, SIZE, table)
    host = tr.blend(frame, picture)
    assert np.abs(over.astype(int) - host).max() <= 1
    want = picture + (1 - picture[..., 3:]) * frame.astype(np.float32) / 255
    assert np.abs(host.astype(int) - np.round(want * 255)).max() <= 1
    assert set(renderer.timings) == {"rays_ms", "march_ms", "rounds", "rounds_ms", "blend_ms"}


def test_a_volume_over_a_transparent_frame_keeps_its_opacity():
    """A volume of opacity ``a`` over a transparent frame is ``a`` opaque, on the host
    and on the device (it was 0 on one and 255 on the other)."""
    renderer = tr.AMRRenderer(hierarchy(_constant), "f")
    table = _flat_table(0.05)
    picture = renderer.render(VIEW, SIZE, table, 0.0, 1.0)
    clear = np.zeros((SIZE[1], SIZE[0], 4), np.uint8)
    want = np.round(picture[..., 3] * 255)
    assert want.max() > 20
    for got in (tr.blend(clear, picture), renderer.render_over(clear, VIEW, SIZE, table,
                                                               0.0, 1.0)):
        assert np.abs(got[..., 3].astype(int) - want).max() <= 1


def test_buffers_of_another_shape_are_refused():
    """The depth buffer is ``(h, w)`` and frames ``(h, w, 4)``, checked before upload: a
    flattened or transposed buffer of the right length too."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    table = _flat_table(0.05)
    w, h = SIZE
    for depth in (np.ones(w * h, np.float32), np.ones((w, h), np.float32),
                  np.ones((h, w + 1), np.float32)):
        with pytest.raises(ValueError, match="depth must be"):
            renderer.render(VIEW, SIZE, table, 0.0, 1.0, depth=depth)
    for frame in (np.zeros((w, h, 4), np.uint8), np.zeros((h, w, 3), np.uint8),
                  np.zeros(w * h * 4, np.uint8)):
        with pytest.raises(ValueError, match="frame must be"):
            renderer.render_over(frame, VIEW, SIZE, table, 0.0, 1.0)
    picture = renderer.render(VIEW, SIZE, table, 0.0, 1.0)
    with pytest.raises(ValueError, match="must be"):
        tr.blend(np.zeros((w, h, 4), np.uint8), picture)


def test_rays_end_at_the_far_plane():
    """With no depth buffer a ray still ends at the camera's far plane: a volume
    entirely beyond it shows nothing (it showed 0.0975 at the centre)."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    near_only = tr.perspective((1.7, 1.3, 2.4), (0.5, 0.5, 0.5), (0, 1, 0), 35, 4 / 3,
                               0.2, 1.0)
    picture = renderer.render(near_only, SIZE, _flat_table(0.05), 0.0, 1.0)
    assert picture[..., 3].max() == 0.0
    # The far plane past the volume changes nothing.
    assert renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0)[..., 3].max() > 0.5


def test_a_region_missing_the_volume_shows_nothing():
    """A region whose intersection with the volume is empty on an axis (the unit cube
    clipped to z in [1.5, 2]) gives a transparent picture: its reversed bounds are
    not sorted into an interval to march."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0,
                              region=(0, 1, 0, 1, 1.5, 2))
    assert picture.max() == 0.0


def test_space_between_boxes_shows_nothing_at_any_macrocell_size():
    """A ray through the gap between two level-0 boxes samples no tent there: empty
    space, not a value of 0 for the transfer function, whatever the macrocells (with
    one, it showed 0.0975; with sixteen, nothing)."""
    boxes = [_box((0, 0, 0), (6, 16, 16), 1 / 16, _constant),
             _box((10, 0, 0), (16, 16, 16), 1 / 16, _constant)]
    amr = td.AMRDataSet([boxes])
    down = tr.perspective((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), 2, 1.0, 0.2, 10.0)
    table = _flat_table(0.05)                     # a value of 0 would show
    for macrocells in (1, 16):
        renderer = tr.AMRRenderer(amr, "f", macrocells=macrocells)
        picture = renderer.render(down, (8, 8), table, 0.0, 1.0, divide=-1)
        assert picture[..., 3].max() == 0.0, macrocells
        # Through a box, the same view shows the volume.
        side = tr.perspective((0.2, 0.5, 3.0), (0.2, 0.5, 0.5), (0, 1, 0), 2, 1.0, 0.2, 10.0)
        assert renderer.render(side, (8, 8), table, 0.0, 1.0)[..., 3].min() > 0.0


def test_hidden_cells_contribute_nothing():
    """Cells the input marks ``HIDDENCELL`` are left out of the sampling and the value
    range, as refined cells are: a hierarchy hidden whole shows nothing (its centre
    showed 0.0975), and a hidden box's values are not in the range."""
    from tack.dataset.ghosts import Ghosts

    def hidden(box):
        box.ghosts = Ghosts(cells=tack.full((box.num_cells,), int(Ghosts.HIDDENCELL),
                                            tack.u8),
                            points=tack.zeros((box.num_points,), tack.u8))
        return box

    whole = td.AMRDataSet([[hidden(_box(lo, hi, 1 / 16, _constant)) for lo, hi in BOXES[0]]])
    renderer = tr.AMRRenderer(whole, "f")
    assert renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0)[..., 3].max() == 0.0
    loud = hidden(_box(*BOXES[0][0], 1 / 16, lambda p: np.full(p.shape[:-1], 100.0)))
    half = td.AMRDataSet([[loud, _box(*BOXES[0][1], 1 / 16, _constant)]])
    assert tr.AMRRenderer(half, "f").range == (0.5, 0.5)


def test_a_fine_step_integrates_the_whole_ray():
    """A step a thousandth of a cell takes tens of thousands of steps a ray; the bound
    follows the step, so a constant field still gives its analytic opacity (a fixed
    8,192 stopped it halfway: 0.0514 for 0.0975), and nothing is reported cut short."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    size = (16, 12)
    unit = 4.0
    picture = renderer.render(VIEW, size, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              sample_distance=0.001, divide=-1)
    _, _, t0, t1 = _rays(VIEW, size, renderer.bounds)
    length = np.maximum(t1 - t0, 0).reshape(size[1], size[0])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    np.testing.assert_allclose(picture[..., 3], expected, atol=2e-3)
    assert renderer.truncated == 0


def test_a_macrocell_word_refuses_more_levels_than_it_holds():
    """A word's level fields are 4 bits: 15 levels' first and stop fit, a 16th level's
    stop (16) would spill into the divided macrocell's place."""
    from tack.rendering._march import macro_words

    seen = tack.ones((2,), tack.i32)
    firsts = tack.zeros((2,), tack.i32)
    divided = np.full(2, -1, np.int32)
    macro_words(seen, firsts, tack.array(np.array([0, 14], np.int32)), (2, 1, 1), divided)
    with pytest.raises(ValueError, match="at most 15 levels"):
        macro_words(seen, firsts, tack.array(np.array([0, 15], np.int32)), (2, 1, 1),
                    divided)


def test_perspective_is_vtks_camera():
    rendering = pytest.importorskip("vtkmodules.vtkRenderingCore")
    camera = rendering.vtkCamera()
    camera.SetPosition(1.7, 1.3, 2.4)
    camera.SetFocalPoint(0.5, 0.5, 0.5)
    camera.SetViewUp(0, 1, 0)
    camera.SetViewAngle(35)
    camera.SetClippingRange(0.2, 10.0)
    np.testing.assert_allclose(tr.vtk_view(camera, 4 / 3), VIEW, atol=1e-12)


def test_what_the_amr_renderer_refuses():
    amr = hierarchy(levels=1)
    with pytest.raises(KeyError):
        tr.AMRRenderer(amr, "missing")
    for _, box in amr:
        box.fields["p"] = td.Field(td.H1(box), tack.zeros((box.num_points,)))
        box.fields["v"] = td.Field(td.Constant(box), tack.zeros((box.num_cells,), tack.vec3()))
    with pytest.raises(TypeError, match="cell data"):
        tr.AMRRenderer(amr, "p")
    with pytest.raises(TypeError, match="scalar"):
        tr.AMRRenderer(amr, "v")
    with pytest.raises(ValueError, match="bits"):
        tr.AMRRenderer(amr, "f", bits=8)


def test_a_faint_medium_at_a_fine_step_keeps_its_opacity():
    """``1 - (1 - a)^(step/unit)`` rounds to 0 in f32 for a faint medium and a fine
    step, so each step added nothing: a ray of opacity ``1e-4`` per cell read 0 at a
    step of 0.0002 cells. The per-step opacity is computed without that cancellation,
    and the analytic opacity holds at a coarse step and a fine one."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    size = (4, 3)
    _, _, t0, t1 = _rays(VIEW, size, renderer.bounds)
    length = np.maximum(t1 - t0, 0).reshape(size[1], size[0])
    expected = 1 - (1 - 1e-4) ** (length / renderer.cell)
    assert expected.max() > 1e-3
    for step in (0.5, 0.0002):
        picture = renderer.render(VIEW, size, _flat_table(1e-4), 0.0, 1.0, unit_distance=1.0,
                                  sample_distance=step, divide=-1)
        np.testing.assert_allclose(picture[..., 3], expected, rtol=2e-3, atol=1e-7)
        assert renderer.truncated == 0


def test_cells_no_sample_reaches_are_out_of_the_range():
    """The value range (the default table span and the 16-bit codes' scale) is the
    sampled cells': a coarse value a finer box covers whole (10^6 here) does not stretch
    it, and fine values 1.25 and 1.75 decode apart (both were 1.03125)."""
    def field(p):
        x = p[..., 0]
        return np.where(x < 0.5, 1.25, 1.75)

    coarse = [_box(lo, hi, 1 / 16, lambda p: np.full(p.shape[:-1], 1.0e6)) for lo, hi in
              BOXES[0]]
    fine = [_box((0, 0, 0), (32, 32, 32), 1 / 32, field)]
    amr = td.AMRDataSet([coarse, fine], ratios=[2])
    renderer = tr.AMRRenderer(amr, "f", bits=16)
    assert renderer.range == (1.25, 1.75)
    points = np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]], np.float32)
    values, sizes = tack.empty((2,)), tack.empty((2,))
    _tents_at(renderer.sampler, tack.array(points, tack.vec3()), 0, renderer.levels, values,
              sizes)
    np.testing.assert_allclose(values.numpy(), [1.25, 1.75], atol=1e-4)


def test_coded_values_are_within_the_macrocells_bounds():
    """With 16-bit values the sampler decodes within half a step of each value; the
    macrocells' bounds hold the decoded values too. Built from the original values, a
    macrocell whose original value a narrow transfer function hides was skipped while
    its decoded value shows: a picture of 0.386 opacity went blank with 16 macrocells."""
    def wide(p):
        return np.where(p[..., 0] < 0.75, 0.0, 1000.0)

    value = 0.500001
    boxes = [_box(BOXES[0][0][0], BOXES[0][0][1], 1 / 16,
                  lambda p: np.full(p.shape[:-1], value)),
             _box(BOXES[0][1][0], BOXES[0][1][1], 1 / 16, wide)]
    amr = td.AMRDataSet([boxes])
    renderer = tr.AMRRenderer(amr, "f", bits=16, macrocells=16)
    coded = renderer.sampler
    decoded = coded.qlo + np.round((value - coded.qlo) / coded.qstep) * coded.qstep
    lows, highs = renderer.lows.numpy(), renderer.highs.numpy()
    holding = (lows <= value) & (value <= highs)
    assert holding.any()
    assert ((lows[holding] <= decoded) & (decoded <= highs[holding])).all()
    # A table only the decoded value shows through: no pixel the single macrocell
    # shows goes blank with sixteen.
    table = np.zeros((2001, 4), np.float32)
    table[:, :3] = 1.0
    at = round(decoded * 2000)
    table[at - 1:at + 2, 3] = 0.3
    assert abs(decoded - value) * 2000 > 3       # the original value's entries are clear
    one, sixteen = (tr.AMRRenderer(amr, "f", bits=16, macrocells=m).render(
        VIEW, SIZE, table, 0.0, 1.0, divide=-1)[..., 3] for m in (1, 16))
    assert one.max() > 0.1
    assert (sixteen[one > 0.05] > 0.0).all()


def test_a_far_plane_far_away_keeps_the_rays():
    """The rays are found in f64: with the near plane at 0.2 and the far at 10^7 the
    f32 inverse put the far point at a homogeneous w of 0 and the picture went blank.
    The far plane, past the volume either way, changes nothing."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    table = _flat_table(0.05)
    near_far = [tr.perspective((1.7, 1.3, 2.4), (0.5, 0.5, 0.5), (0, 1, 0), 35, 4 / 3, 0.2,
                               far) for far in (12.0, 1.0e7)]
    pictures = [renderer.render(view, SIZE, table, 0.0, 1.0) for view in near_far]
    assert pictures[0][SIZE[1] // 2, SIZE[0] // 2, 3] > 0.5
    np.testing.assert_allclose(pictures[1], pictures[0], atol=1e-4)


def test_a_constant_fields_default_range_is_the_tables_middle():
    """A constant field's range is one value: by default its table span is widened about
    it, so the value takes the table's middle entry in the march and in what can show
    alike (both divided by ``hi - lo``, 0)."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    assert renderer.range == (0.5, 0.5)
    table = np.zeros((3, 4), np.float32)
    table[1] = (1.0, 0.5, 0.25, 0.05)           # only the middle shows
    picture = renderer.render(VIEW, SIZE, table)
    assert np.isfinite(picture).all() and picture[..., 3].max() > 0.5
    # The widened span puts 0.5 at the middle entry only to f32 rounding (0.4995 and
    # 0.5005 are not exact), and GPUs contract the march's arithmetic differently:
    # CUDA and HIP differ from the [0, 1] picture by up to 2.3e-5.
    np.testing.assert_allclose(picture, renderer.render(VIEW, SIZE, table, 0.0, 1.0),
                               atol=1e-4)
    with pytest.raises(ValueError, match="from lo to hi"):
        renderer.render(VIEW, SIZE, table, 1.0, 0.0)


def test_a_region_missing_the_volume_reports_no_rays_cut_short():
    """``truncated`` describes the last render, the transparent one of a region that
    misses the volume too (it was not set, or kept an earlier render's)."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    assert renderer.truncated == 0
    renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, region=(0, 1, 0, 1, 1.5, 2))
    assert renderer.truncated == 0
    renderer.truncated = 7
    renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, region=(0, 1, 0, 1, 1.5, 2))
    assert renderer.truncated == 0


def _orthographic(position, focal_point, view_up, left, right, bottom, top, near, far):
    """An orthographic world-to-clip matrix, depth 0 at ``near`` and 1 at ``far``."""
    eye = np.asarray(position, np.float64)
    forward = np.asarray(focal_point, np.float64) - eye
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, np.asarray(view_up, np.float64))
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    view = np.identity(4)
    view[0, :3], view[1, :3], view[2, :3] = side, up, -forward
    view[:3, 3] = -view[:3, :3] @ eye
    projection = np.identity(4)
    projection[0, 0], projection[0, 3] = 2 / (right - left), -(right + left) / (right - left)
    projection[1, 1], projection[1, 3] = 2 / (top - bottom), -(top + bottom) / (top - bottom)
    projection[2, 2], projection[2, 3] = -1 / (far - near), -near / (far - near)
    return projection @ view


def test_a_distant_camera_sees_what_a_near_one_does():
    """The rays are measured from the volume, not the near plane: a camera 2000 or 10^8
    away on the same axis sees the unit cube's centre as one 3 away does (at 2000 a
    step of 0.0002 cells did not advance an f32 distance from the near plane, and at
    10^8 the entry and exit rounded to one value), however fine the step."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    table = _flat_table(0.05)
    unit = 4.0
    want = 1 - (1 - 0.05) ** (1.0 / (unit * renderer.cell))     # through z in [0, 1]
    # 2.1e7 and the sweep: the inverse refined twice put the far end of the ray before
    # the cube on macOS at 21 million (19 of 100 distances drew nothing).
    for distance in (3.0, 2000.0, 2.1e7, 1.0e8, *np.geomspace(1e6, 1e8, 13)):
        # The near plane where a camera keeps it, the volume far beyond.
        view = tr.perspective((0.5, 0.5, 0.5 + distance), (0.5, 0.5, 0.5), (0, 1, 0), 1.0,
                              1.0, 0.2, 2.0 * distance)
        for step in (0.5, 0.0002):
            picture = renderer.render(view, (1, 1), table, 0.0, 1.0, unit_distance=unit,
                                      sample_distance=step, divide=-1)
            assert picture[0, 0, 3] == pytest.approx(want, rel=2e-3), (distance, step)
            assert renderer.truncated == 0


def test_orthographic_rays_hit_and_miss_the_volume():
    """An orthographic view's rays are parallel: through the cube each runs its depth,
    and those that miss it see nothing, without an infinite distance overflowing on
    its way to f32 (it warned twice)."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    table = _flat_table(0.05)
    unit = 4.0
    through = _orthographic((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), -0.25, 0.25,
                            -0.25, 0.25, 1.0, 5.0)
    past = _orthographic((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), 5.0, 6.0, 5.0, 6.0,
                         1.0, 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hit = renderer.render(through, (6, 6), table, 0.0, 1.0, unit_distance=unit)
        missed = renderer.render(past, (6, 6), table, 0.0, 1.0, unit_distance=unit)
    want = 1 - (1 - 0.05) ** (1.0 / (unit * renderer.cell))
    np.testing.assert_allclose(hit[..., 3], want, rtol=2e-3)
    assert missed.max() == 0.0


def test_a_one_row_table_is_a_constant_transfer_function():
    """A table of one row (``vtk_table(..., size=1)``) is that row everywhere: the march
    reads two rows to interpolate, and read row -1. Rows of another shape are refused."""
    renderer = tr.AMRRenderer(hierarchy(), "f")
    row = np.array([[1.0, 0.5, 0.25, 0.05]], np.float32)
    one = renderer.render(VIEW, SIZE, row, 0.0, 1.0)
    np.testing.assert_allclose(one, renderer.render(VIEW, SIZE, np.repeat(row, 2, axis=0),
                                                    0.0, 1.0), atol=1e-7)
    assert one[..., 3].max() > 0.5
    for bad in (np.zeros((0, 4), np.float32), np.zeros((4, 3), np.float32)):
        with pytest.raises(ValueError, match="transfer table"):
            renderer.render(VIEW, SIZE, bad, 0.0, 1.0)


@tack.kernel
def _opacities(a, lengths, out):
    for i in range(lengths.shape[0]):
        out[i] = _step_opacity(a[i], lengths[i])


def test_a_step_opacity_stays_within_zero_and_one():
    """An optically thick step is fully opaque, never more: at a depth of 103.8 the CPU
    gave 1.005, from the log of a subnormal exp. Thin steps keep their accuracy."""
    a = np.array([0.9, 0.9, 0.9, 0.5, 1e-4, 1.0, 0.3], np.float32)
    lengths = np.array([45.0, 1000.0, 17.4, 1.0, 1e-3, 1e-6, 0.0], np.float32)
    out = tack.empty((len(a),))
    _opacities(tack.array(a), tack.array(lengths), out)
    got = out.numpy()
    want = 1 - (1 - a.astype(np.float64)) ** lengths.astype(np.float64)
    assert ((got >= 0.0) & (got <= 1.0)).all()
    assert got[0] == got[1] == 1.0
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-12)


def test_a_depth_buffer_is_unprojected_where_it_is_exact():
    """The surface a depth buffer draws is where its stored f32 depth unprojects in
    f64: with the camera 1000 away, unprojected from the near plane in f32 it read
    0.337 opacity for 0.263 on the CPU and 0.394 on Metal."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    unit = 4.0
    view = tr.perspective((0.5, 0.5, 1000.5), (0.5, 0.5, 0.5), (0, 1, 0), 1.0, 1.0, 0.2,
                          2000.0)
    clip = view @ np.array([0.5, 0.5, 0.5, 1.0])
    stored = np.float32(clip[2] / clip[3])           # the surface half through the cube
    point = np.linalg.inv(view) @ np.array([0.0, 0.0, float(stored), 1.0])
    length = 1.0 - point[2] / point[3]                # from the face at z = 1
    want = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    picture = renderer.render(view, (1, 1), _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              depth=np.array([[stored]], np.float32))
    assert picture[0, 0, 3] == pytest.approx(want, rel=1e-4)


def test_a_volume_far_from_the_origin_renders_as_near_it():
    """Moved 10^7 along x with its camera, a ramp renders the same pictures: the march
    samples relative to the hierarchy's lattice origin (in world coordinates the
    five pixels of a ramp, 0.12 to 0.70, were five copies of 0.039)."""
    def ramp(p):
        return p[..., 0]

    def amr(shift):
        return td.AMRDataSet([[_box(lo, hi, 1 / 16, ramp, shift) for lo, hi in BOXES[0]]])

    table = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.02]], np.float32)
    pictures = []
    for x in (0.0, 1.0e7):
        # Five pixels across the cube, from x = 0.15 to 0.85 at its near face.
        view = tr.perspective((0.5 + x, 0.5, 3.0), (0.5 + x, 0.5, 0.5), (0, 1, 0), 4.0, 5.0,
                              0.2, 10.0)
        renderer = tr.AMRRenderer(amr((x, 0.0, 0.0)), "f")
        pictures.append(renderer.render(view, (5, 1), table, 0.0, 1.0))
        np.testing.assert_allclose(renderer.bounds[:2], (x, x + 1.0))
    alpha = pictures[0][0, :, 3]
    assert alpha[-1] > 4 * alpha[0] > 0.0                  # a ramp across the pixels
    np.testing.assert_allclose(pictures[1], pictures[0], atol=1e-4)


def test_an_orthographic_ray_along_a_face_runs_its_length():
    """A ray parallel to a box's face, on it, is not cut short there: at x = 0 on the
    unit cube it read 0.337, against the 0.560 just inside."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    unit = 4.0
    want = 1 - (1 - 0.05) ** (1.0 / (unit * renderer.cell))
    for x in (0.0, 1e-5, 0.5, 1.0):
        view = _orthographic((x, 0.5, 3.0), (x, 0.5, 0.5), (0, 1, 0), -0.25, 0.25, -0.25,
                             0.25, 1.0, 5.0)
        picture = renderer.render(view, (1, 1), _flat_table(0.05), 0.0, 1.0,
                                  unit_distance=unit)
        assert picture[0, 0, 3] == pytest.approx(want, rel=2e-3), x


@pytest.mark.parametrize("bits", [32, 16])
def test_logical_indices_far_from_zero_render_the_same(bits):
    """The same three levels, in the same place with the same values, their logical x
    indices 16 million on (scaled by each ratio): the same picture, exactly. Measured
    from index 0 the samples were far from the data, and a channel moved by 0.47."""
    def made(start):
        return td.AMRDataSet(
            [[_box(lo, hi, 1.0 / (16 * 2 ** level), _blobs,
                   index_shift=(start * 2 ** level, 0, 0)) for lo, hi in boxes]
             for level, boxes in enumerate(BOXES)], ratios=[2, 2])

    pictures = [tr.AMRRenderer(made(start), "f", bits=bits).render(VIEW, SIZE,
                                                                   _ramp_table(), 0.0, 1.0)
                for start in (0, 16_000_000)]
    assert pictures[0][..., 3].max() > 0.1
    np.testing.assert_array_equal(pictures[1], pictures[0])


def test_a_ray_on_a_face_two_regions_share_is_drawn_once():
    """An orthographic ray on x = 0.5, where the cube is split into two regions: the
    fragments composite to the whole cube's picture (each half drew it: at a unit
    of one cell, 0.806 for 0.560), and a region of no width there draws nothing."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    unit = 4.0
    view = _orthographic((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), -0.25, 0.25, -0.25,
                         0.25, 1.0, 5.0)

    def render(region=None):
        return renderer.render(view, (1, 1), _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                               region=region)

    whole = render()
    left = render((0.0, 0.5, 0.0, 1.0, 0.0, 1.0))
    right = render((0.5, 1.0, 0.0, 1.0, 0.0, 1.0))
    composite = left + (1 - left[..., 3:]) * right
    assert whole[0, 0, 3] > 0.1
    np.testing.assert_allclose(composite, whole, atol=1e-6)
    assert render((0.5, 0.5, 0.0, 1.0, 0.0, 1.0)).max() == 0.0



def test_an_orthographic_ray_on_the_outer_face_crosses_the_skipping():
    """A ray on the face x = 1, parallel to it, beside data it cannot see: every
    macrocell of the last column has a visible neighbour, so the ray skips each by
    leaving it on x, where it was at the face already. It left at distance 0 and
    crept on by the skip's epsilon to the step limit (0 opacity, one ray cut short,
    where x = 0.999 gave 0.327); parallel to a face, a ray has no exit on that axis."""
    nz = 16
    grid = td.uniform_grid((17, 17, nz + 1), spacing=(1 / 16, 1 / 16, 1 / 2))
    box = td.DataSet(td.StructuredTopology((17, 17, nz + 1), offset=(0, 0, 0)),
                     grid.geometry.values)
    k, _, i = np.meshgrid(np.arange(nz), np.arange(16), np.arange(16), indexing="ij")
    # Seen everywhere but the last two columns, and there along the bottom only.
    values = np.where((i < 14) | (k == 0), 1.0, 0.0).astype(np.float32).reshape(-1)
    box.fields["f"] = td.Field(td.Constant(box), tack.array(values))
    renderer = tr.AMRRenderer(td.AMRDataSet([[box]]), "f")
    table = np.array([[1, 1, 1, 0.0], [1, 1, 1, 0.05]], np.float32)
    seen = []
    for x in (1.0, 0.999):
        view = _orthographic((x, 0.5, 10.0), (x, 0.5, 1.0), (0, 1, 0), -0.25, 0.25, -0.25,
                             0.25, 1.0, 12.0)
        seen.append(renderer.render(view, (1, 1), table, 0.0, 1.0)[0, 0, 3])
        assert renderer.truncated == 0, x
    assert seen[1] > 0.1
    assert seen[0] == pytest.approx(seen[1], rel=1e-5)


def test_a_volume_renderers_default_levels_are_level_zero():
    """Built as documented, without ``firsts`` and ``lasts``, a renderer samples level
    0 everywhere: the default handed the sampler no level (``stop`` 0) and drew
    nothing."""
    amr_renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    plain = tr.VolumeRenderer(amr_renderer._marched, amr_renderer.bounds, amr_renderer.cell,
                              amr_renderer.grid, amr_renderer.lows, amr_renderer.highs,
                              value_range=amr_renderer.range,
                              sample_origin=amr_renderer.sample_origin)
    table = _flat_table(0.05)
    want = amr_renderer.render(VIEW, SIZE, table, 0.0, 1.0, divide=-1)
    assert want[..., 3].max() > 0.5
    np.testing.assert_allclose(plain.render(VIEW, SIZE, table, 0.0, 1.0, divide=-1), want,
                               atol=1e-6)


def test_boxes_off_the_lattice_or_not_images_are_refused():
    """Every box held is checked: a fine box moved a quarter off its level's lattice
    sampled its data where it is not (refused), a rectilinear box beside an image one
    was rendered as an image when it came second (refused, in either order), and an
    empty last level ends the hierarchy rather than raising StopIteration."""
    level0 = [_box(lo, hi, 1 / 16, _constant) for lo, hi in BOXES[0]]
    moved = [_box(*BOXES[1][0], 1 / 32, _constant, shift=(0.25, 0.0, 0.0))]
    with pytest.raises(ValueError, match="off the hierarchy's lattice"):
        tr.AMRRenderer(td.AMRDataSet([level0, moved], ratios=[2]), "f")
    lo, hi = BOXES[0][1]
    axes = [np.arange(a, b + 1) / 16 for a, b in zip(lo, hi)]
    rectilinear = td.DataSet(td.StructuredTopology(tuple(len(x) for x in axes), offset=lo),
                             td.rectilinear_grid(*axes).geometry.values)
    rectilinear.fields["f"] = td.Field(td.Constant(rectilinear),
                                       tack.full((rectilinear.num_cells,), 0.5, tack.f32))
    for boxes in ([level0[0], rectilinear], [rectilinear, level0[0]]):
        with pytest.raises(TypeError, match="image boxes"):
            tr.AMRRenderer(td.AMRDataSet([boxes]), "f")
    trailing = td.AMRDataSet([level0, []], ratios=[2])
    assert tr.AMRRenderer(trailing, "f").levels == 1


def test_a_padded_domain_keeps_the_lookup_bricks_large():
    """Two aligned 32^3 boxes need two lookup entries, also in a domain padded by a cell:
    the bricks' size is the corners' divisor from the table's first corner (from the
    domain's it fell to 1, and 65,536 entries)."""
    def made(domain):
        boxes = [_box((0, 0, 0), (32, 32, 32), 1 / 64, _constant),
                 _box((32, 0, 0), (64, 32, 32), 1 / 64, _constant)]
        return tr.AMRRenderer(td.AMRDataSet([boxes], domain=domain), "f")

    for domain in (None, ((-1, 0, 0), (64, 32, 32))):
        assert len(made(domain).hierarchy.brick_box) == 2, domain


@pytest.mark.parametrize("split", [0.9, 0.3, 0.005, 0.5])
def test_two_regions_split_anywhere_composite_to_the_whole(split):
    """Each region's rays are found about the volume's centre, not its own, so two
    regions agree on which owns a ray on their shared face wherever the split is. A
    pixel off the view's centre runs on the split, its coordinate rounded: about each
    region's own centre the halves lost it at 0.9 (0 where the whole gave 0.560) and
    took it twice or partly elsewhere."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    view = _orthographic((split - 0.1, 0.5, 3.0), (split - 0.1, 0.5, 0.5), (0, 1, 0), -0.25,
                         0.25, -0.25, 0.25, 1.0, 5.0)

    def render(region=None):
        # Five pixels a side, 0.1 apart: the fourth column's rays run on the split.
        return renderer.render(view, (5, 5), _flat_table(0.05), 0.0, 1.0, region=region)

    whole = render()
    left = render((0.0, split, 0.0, 1.0, 0.0, 1.0))
    right = render((split, 1.0, 0.0, 1.0, 0.0, 1.0))
    assert whole[2, 3, 3] > 0.5
    np.testing.assert_allclose(left + (1 - left[..., 3:]) * right, whole, atol=1e-6)


def test_levels_far_along_their_indices_are_on_their_lattice():
    """Cells of 1/8 refined by 3 (1/24 in f32), the logical x indices 16,000 coarse and
    48,000 fine cells on, the boxes and field unchanged: the same picture. The lattices
    are compared where the domain starts: extrapolated to index 0, the fine spacing's
    rounding times 48,000 put the fine box off level 0's lattice."""
    fine = float(np.float32(1 / 24))

    def made(start):
        coarse = [_box((0, 0, 0), (8, 8, 8), 1 / 8, _blobs, index_shift=(start, 0, 0))]
        finer = [_box((6, 6, 6), (18, 18, 18), fine, _blobs, index_shift=(3 * start, 0, 0))]
        return td.AMRDataSet([coarse, finer], ratios=[3])

    pictures = [tr.AMRRenderer(made(start), "f").render(VIEW, SIZE, _ramp_table(), 0.0, 1.0)
                for start in (0, 16_000)]
    assert pictures[0][..., 3].max() > 0.05
    np.testing.assert_array_equal(pictures[1], pictures[0])


def test_a_region_keeps_its_depth_in_a_volume_reaching_far():
    """A region 0.05 deep (z from 0.30 to 0.35) of a constant field, opacity 0.5 a cell:
    1 - 0.5^0.8, also where the volume's empty extent reaches z = 2^20. The rays are
    measured from the region's centre, not the volume's (0.293 for 0.426)."""
    want = 1 - 0.5 ** 0.8
    view = _orthographic((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), -0.25, 0.25, -0.25,
                         0.25, 1.0, 5.0)
    for top in (16, 16 * 2 ** 20):
        boxes = [_box(lo, hi, 1 / 16, _constant) for lo, hi in BOXES[0]]
        renderer = tr.AMRRenderer(td.AMRDataSet([boxes], domain=((0, 0, 0), (16, 16, top))),
                                  "f")
        picture = renderer.render(view, (1, 1), _flat_table(0.5), 0.0, 1.0, unit_distance=1.0,
                                  region=(0.0, 1.0, 0.0, 1.0, 0.30, 0.35))
        assert picture[0, 0, 3] == pytest.approx(want, rel=1e-4), top


@pytest.mark.parametrize("split", [0.3, 0.45, 0.5])
@pytest.mark.parametrize("tilt", [0.0, 0.2])
@pytest.mark.parametrize("parts", [2, 3])
def test_regions_of_a_perspective_view_composite_to_the_whole(split, tilt, parts):
    """A perspective camera over the split, looking down (or tilted): the regions' fragments
    composite to the whole picture, the centre ray on the split included. Its face holds
    the camera, so no ray of the view crosses it; the regions decide it by the face's
    plane at the near plane, the same for each (by planes at their own depths, the two
    halves gave 0.708 at 0.3 and 0.337 at 0.45, for 0.560)."""
    renderer = tr.AMRRenderer(hierarchy(_constant, levels=1), "f")
    view = tr.perspective((split + tilt, 0.5, 3.0), (split, 0.5, 0.5), (0, 1, 0), 35.0, 1.0,
                          0.1, 10.0)
    cuts = [0.0, split, 1.0] if parts == 2 else [0.0, split, (split + 1.0) / 2, 1.0]

    def render(region=None):
        return renderer.render(view, (5, 5), _flat_table(0.05), 0.0, 1.0, region=region)

    whole = render()
    composite = np.zeros_like(whole)
    # A constant field of one colour composites alike in either order.
    for lo, hi in itertools.pairwise(cuts):
        part = render((lo, hi, 0.0, 1.0, 0.0, 1.0))
        composite = composite + (1 - composite[..., 3:]) * part
    assert whole[2, 2, 3] > 0.5
    np.testing.assert_allclose(composite, whole, atol=2e-6)


def test_divided_macrocells_of_a_far_reaching_volume_read_only_its_data():
    """A volume whose empty extent reaches z = 2^20 has macrocells 16,384 wide, divided
    into cells 2,048 wide: their ranges read only the cells the levels' bricks hold
    (every finest cell they covered was read, 10^13 of them, and never finished). The
    picture is the one without divided macrocells."""
    view = _orthographic((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), -0.25, 0.25, -0.25,
                         0.25, 1.0, 5.0)
    boxes = [_box(lo, hi, 1 / 16, _blobs) for lo, hi in BOXES[0]]
    renderer = tr.AMRRenderer(td.AMRDataSet([boxes], domain=((0, 0, 0), (16, 16, 16 * 2 ** 20))),
                              "f")
    start = time.perf_counter()
    divided = renderer.render(view, (4, 4), _ramp_table(), 0.0, 1.0)
    assert time.perf_counter() - start < 60.0
    whole = renderer.render(view, (4, 4), _ramp_table(), 0.0, 1.0, divide=-1)
    assert whole[..., 3].max() > 0.05
    np.testing.assert_allclose(divided, whole, atol=1e-5)


def _translated(dx):
    """``hierarchy(_constant, levels=1)`` moved ``dx`` along x: the unit cube at dx."""
    return td.AMRDataSet([[_box(lo, hi, 1 / 16, _constant, shift=(dx, 0.0, 0.0))
                           for lo, hi in BOXES[0]]])


def _down_at(x):
    """A perspective camera over x (y 0.5), looking down -z: its centre ray runs on x."""
    return tr.perspective((x, 0.5, 3.0), (x, 0.5, 0.5), (0, 1, 0), 35.0, 1.0, 0.1, 10.0)


def test_a_ray_on_a_translated_face_is_on_it():
    """The cube and camera moved 10 along x: the centre ray on the lower x face runs its
    16 cells (``1 - 0.95^16``). Its plane's constant kept a residue of -1.4e-14 and the
    ray was outside the face (0 opacity). A ray 1e-4 inside is the same; one 1e-4
    outside sees nothing."""
    renderer = tr.AMRRenderer(_translated(10.0), "f")
    want = 1 - 0.95 ** 16

    def centre(x):
        return renderer.render(_down_at(x), (5, 5), _flat_table(0.05), 0.0, 1.0)[2, 2, 3]

    assert centre(10.0) == pytest.approx(want, rel=1e-4)
    assert centre(10.0 + 1e-4) == pytest.approx(want, rel=1e-4)
    assert centre(10.0 - 1e-4) == 0.0


def test_a_ray_on_a_translated_shared_face_is_drawn_once():
    """Moved 100 along x and split at x = 100.3: the region beyond the face draws the
    centre ray on it, the region before does not, and they composite to the whole (a
    depth coefficient's residue had both draw it: 0.708 for 0.560)."""
    renderer = tr.AMRRenderer(_translated(100.0), "f")
    view = _down_at(100.3)

    def render(region=None):
        return renderer.render(view, (5, 5), _flat_table(0.05), 0.0, 1.0, region=region)

    whole = render()
    left = render((100.0, 100.3, 0.0, 1.0, 0.0, 1.0))
    right = render((100.3, 101.0, 0.0, 1.0, 0.0, 1.0))
    assert whole[2, 2, 3] == pytest.approx(1 - 0.95 ** 16, rel=1e-4)
    assert left[2, 2, 3] == 0.0
    assert right[2, 2, 3] == pytest.approx(whole[2, 2, 3], rel=1e-6)
    np.testing.assert_allclose(left + (1 - left[..., 3:]) * right, whole, atol=2e-6)


@pytest.mark.parametrize("axis", [0, 1])
def test_a_ray_on_a_face_through_a_moved_tilted_camera_is_drawn_once(axis):
    """The cube and a camera moved 1000 along z, the camera tilted up and its eye on the
    plane the cube is split at (x or y 0.5): every ray runs on one side of that plane
    or on it, and the halves composite to the whole. Pixel (4, 7)'s ray runs straight
    down that plane through the cube's 16 cells; a depth coefficient's residue sent
    it through the slab division, and the halves of one beside it composited to 0.699
    for 0.563."""
    renderer = tr.AMRRenderer(td.AMRDataSet([[_box(lo, hi, 1 / 16, _constant,
                                                   shift=(0.0, 0.0, 1000.0))
                                              for lo, hi in BOXES[0]]]), "f")
    # Tilted so that straight down is row 7's centre, -6/9 in normalized y.
    rise = 6 / 9 * np.tan(np.radians(17.5))
    view = tr.perspective((0.5, 0.5, 1003.0), (0.5, 0.5 + 2.5 * rise, 1000.5), (0, 1, 0), 35.0,
                          1.0, 0.1, 10.0)
    table = _flat_table(0.05)
    whole = renderer.render(view, (9, 9), table, 0.0, 1.0)
    region = [0.0, 1.0, 0.0, 1.0, 1000.0, 1001.0]
    below, above = list(region), list(region)
    below[2 * axis + 1] = above[2 * axis] = 0.5
    first = renderer.render(view, (9, 9), table, 0.0, 1.0, region=tuple(below))
    second = renderer.render(view, (9, 9), table, 0.0, 1.0, region=tuple(above))
    assert whole[7, 4, 3] == pytest.approx(1 - 0.95 ** 16, rel=1e-4)
    # Each pixel's ray is the one region's or the other's; neither draws it twice.
    assert (np.minimum(first[..., 3], second[..., 3]) == 0.0).all()
    np.testing.assert_allclose(first + (1 - first[..., 3:]) * second, whole, atol=2e-6)
    np.testing.assert_allclose(second + (1 - second[..., 3:]) * first, whole, atol=2e-6)


def _stripes(p):
    """1 in every other cell along x (cells 1/16 wide), else 0."""
    return (np.floor(p[..., 0] * 16 + 1e-6) % 2 == 0).astype(np.float64)


def test_data_far_into_its_domain_samples_as_near_its_corner():
    """A block 16 cells wide, its stripes one cell, 2^23 empty cells into its domain:
    the sampling is measured from the data, not the domain's corner, where f32 lost
    the half-cell positions (all eight bright pixels drew nothing, with a tight
    region too), and the march covers the data, not the domain; ``bounds`` is still
    the domain's."""
    far = 2 ** 23
    table = np.array([[0, 0, 0, 0], [1, 1, 1, 0.05]], np.float32)

    def render(start):
        box = _box((start, 0, 0), (start + 16, 16, 16), 1 / 16, _stripes)
        renderer = tr.AMRRenderer(td.AMRDataSet([[box]], domain=((0, 0, 0),
                                                                  (start + 16, 16, 16))), "f")
        x = (start + 8) / 16
        view = _orthographic((x, 0.5, 3.0), (x, 0.5, 0.5), (0, 1, 0), -0.5, 0.5, -1 / 32,
                             1 / 32, 1.0, 5.0)
        region = (start / 16, start / 16 + 1, 0.0, 1.0, 0.0, 1.0)
        return (renderer, renderer.render(view, (16, 1), table, 0.0, 1.0),
                renderer.render(view, (16, 1), table, 0.0, 1.0, region=region))

    _, near, near_region = render(0)
    renderer, whole, tight = render(far)
    assert renderer.bounds[0] == 0.0 and renderer.bounds[1] == (far + 16) / 16
    bright = near[0, :, 3] > 0.5
    assert bright.sum() == 8
    assert near[0, bright, 3] == pytest.approx(1 - 0.95 ** 16, rel=1e-3)
    np.testing.assert_allclose(whole, near, atol=1e-5)
    np.testing.assert_allclose(tight, near_region, atol=1e-5)


def test_a_ray_goes_on_after_a_long_clear_stretch():
    """A visible block and a clear one at the two ends of 2^20 cells, seen through the
    clear one, looking down x: the ray crosses the empty stretch and the visible block.
    Far along it the skip past a face rounded away in f32, the cell at the face was the
    one it had left, and the ray ran out its 2 million steps drawing nothing."""
    span = 2 ** 20

    def visible(p):
        return (p[..., 0] < 1.0).astype(np.float64)

    table = np.array([[0, 0, 0, 0], [1, 1, 1, 0.05]], np.float32)

    def render(length):
        boxes = [_box((0, 0, 0), (16, 16, 16), 1 / 16, visible),
                 _box((length - 16, 0, 0), (length, 16, 16), 1 / 16, visible)]
        renderer = tr.AMRRenderer(td.AMRDataSet([boxes], domain=((0, 0, 0), (length, 16, 16))),
                                  "f")
        end = length / 16
        view = _orthographic((end + 1.0, 0.5, 0.5), (end, 0.5, 0.5), (0, 0, 1), -0.25, 0.25,
                             -0.25, 0.25, 0.5, end + 2.0)
        return renderer, renderer.render(view, (1, 1), table, 0.0, 1.0)[0, 0, 3]

    renderer, far = render(span)
    assert renderer.truncated == 0
    # The same blocks 32 cells apart.
    _, want = render(64)
    assert want > 0.5
    assert far == pytest.approx(want, rel=1e-3)


@pytest.mark.parametrize("side", [-0.5, 0.5])
def test_an_eye_beside_a_face_far_along_another_axis_is_beside_it(side):
    """A cube 16 cells of 1e-6 wide, the eye half a cell outside or inside its lower x
    face, the ray crossing that face halfway down: 8 cells of it, near the origin and
    moved 10^6 along y. One rounding bound for every coordinate of the eye took both
    eyes for on the face there (0.560 and 0)."""
    h = 1e-6
    table = _flat_table(0.05)

    def render(dy):
        renderer = tr.AMRRenderer(td.AMRDataSet([[_box((0, 0, 0), (16, 16, 16), h, _constant,
                                                       shift=(0.0, dy, 0.0))]]), "f")
        x, height = side * h, 64 * h
        # Aimed at the bottom where the line from the eye crosses x = 0 at z = 8h.
        target = -x * 8 * h / (height - 8 * h)
        view = tr.perspective((x, dy + 8 * h, height), (target, dy + 8 * h, 0.0), (0, 1, 0),
                              35.0, 1.0, 1e-7, 1e-3)
        return renderer.render(view, (1, 1), table, 0.0, 1.0)[0, 0, 3]

    near = render(0.0)
    assert near == pytest.approx(1 - 0.95 ** 8, rel=2e-2)
    assert render(1e6) == pytest.approx(near, rel=1e-4)


def test_levels_are_compared_where_the_data_starts():
    """Coarse cells of 1/8, a ratio of 3 and fine cells of f32 1/24: 16,000 empty coarse
    cells before the data took the level comparison to the domain's corner, where the
    fine spacing's rounding put the fine level 6e-8 off (-2000.0000596 for -2000), and
    construction refused it. Padded, it renders as padded by one cell (the march's
    margin past the data, which moves its samples by rounding), and as unpadded to
    1e-6."""
    fine = float(np.float32(1 / 24))
    boxes = [[_box((0, 0, 0), (8, 8, 8), 1 / 8, _blobs)],
             [_box((6, 6, 6), (18, 18, 18), fine, _blobs)]]

    def render(pad):
        amr = td.AMRDataSet(boxes, ratios=[3], domain=((-pad, 0, 0), (8, 8, 8)))
        return tr.AMRRenderer(amr, "f").render(VIEW, (24, 18), _ramp_table(), 0.0, 1.0)

    plain = render(0)
    assert plain[..., 3].max() > 0.05
    padded = render(16000)
    np.testing.assert_array_equal(padded, render(1))
    np.testing.assert_allclose(padded, plain, atol=1e-6)


def test_ranks_composite_to_one_processs_picture(mpiexec, backend):
    """Over 2 and 3 MPI ranks, each rendering its kd region and compositing by the
    ordered compositor, the picture is one process's within 0.01, from four sides,
    one inside the volume (``_amr_volume_mpi.py``): balanced, with cells hidden (their
    marks sent with the boxes, their values out of the range), 2^23 cells into the
    domain, and with the finer levels in a corner some regions do not reach; a region
    no box comes near is refused on every rank. Rank 0's stop stops every rank, a
    deadline gives a frame up, and progressive pictures end in the whole one. Each
    rank's own geometry, composited first, hides the volume as one scene's does. The
    regions are the hierarchy's kd cuts (``renderer.cuts``), and a hierarchy
    redistributed into them renders the same picture. With ``mode="fragments"``
    the boxes stay where they are, within a step at each crossing."""
    import os

    script = os.path.join(os.path.dirname(__file__), "_amr_volume_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script, backend)
        assert run.returncode == 0 and run.stdout.count("ok:") == 32, run.stdout + run.stderr


def test_kd_regions_cut_the_domain_by_weight():
    """``kd_regions`` cuts the domain into disjoint boxes that fill it, each with about
    its share of the boxes' cells, and ``front_to_back`` lists each once."""
    from tack.rendering._ranks import front_to_back, kd_regions

    boxes = np.array([[(0, 0, 0), (16, 16, 16)], [(8, 8, 8), (12, 12, 12)]], np.float64)
    weights = np.array([16.0 ** 3, 8 * 4.0 ** 3 * 8])      # the fine box's cells weigh more
    for parts in (2, 3, 5):
        regions, tree = kd_regions((0, 0, 0), (16, 16, 16), boxes, weights, parts)
        assert len(regions) == parts
        volume = sum(np.prod(hi - lo) for lo, hi in regions)
        assert volume == 16 ** 3
        for a in range(parts):
            for b in range(a + 1, parts):
                (alo, ahi), (blo, bhi) = regions[a], regions[b]
                assert not np.all((alo < bhi) & (blo < ahi))
        order = front_to_back(tree, VIEW, np.zeros(3), np.full(3, 1 / 16))
        assert sorted(order) == list(range(parts))


@pytest.mark.parametrize(("shape", "ranks"), [((4, 1, 1), 4), ((3, 3, 1), 8),
                                           ((3, 3, 3), 26)])
def test_kd_cuts_leave_room_for_each_rank(shape, ranks):
    """A domain of nearly as many cells as ranks is cut into nonempty regions that
    fill it once, with or without weight to cut by."""
    from tack.rendering._ranks import kd_regions

    boxes = np.array([[(0, 0, 0), shape], [np.subtract(shape, 1), shape]])
    for weights in ([1, 1000], [0, 0]):
        regions, _ = kd_regions((0, 0, 0), shape, boxes, weights, ranks)
        coverage = np.zeros(shape, int)
        assert len(regions) == ranks
        for lo, hi in regions:
            assert (hi > lo).all()
            coverage[tuple(slice(a, b) for a, b in zip(lo, hi))] += 1
        assert (coverage == 1).all()


def test_kd_cuts_are_the_nearest_to_each_share():
    """``_nearest_cut`` walks the boxes' faces, not the region's cells, and finds the
    cut a walk over every cell finds: the lowest whose weight below is nearest the
    share. A region 2^23 cells long is cut at once."""
    import time

    from tack.rendering._ranks import _nearest_cut, kd_regions

    rng = np.random.default_rng(7)
    for _ in range(500):
        n, length = int(rng.integers(1, 30)), int(rng.integers(4, 60))
        a = rng.uniform(0, length - 1, n)
        b = np.minimum(a + rng.uniform(0.25, 15, n), length)
        w = rng.random(n) * (rng.random(n) < 0.7)
        if w.sum() == 0:
            continue
        share = w.sum() * rng.random()
        cells = np.arange(1, length)
        below = (np.clip((cells[:, None] - a) / (b - a), 0, 1) * w).sum(axis=1)
        distance = np.abs(below - share)
        c = _nearest_cut(a, b, w, 1, length - 1, share)
        assert distance[c - 1] <= distance.min() + 1e-9 * w.sum()
    far = 2 ** 23
    boxes = np.array([[(far + i % 16, 0, 0), (far + i % 16 + 1, 16, 16)] for i in range(128)],
                     np.float64)
    start = time.perf_counter()
    regions, _ = kd_regions((0, 0, 0), (far + 16, 16, 16), boxes, np.ones(128), 3)
    assert time.perf_counter() - start < 1.0
    assert sum(np.prod(hi - lo) for lo, hi in regions) == (far + 16) * 16 * 16


def test_measured_weights_follow_what_each_region_took():
    """``measured_weights`` scales each box's weight in each region it meets by that
    region's time over its weight: a box split evenly between a region that took twice
    its weight and one that took its weight comes to one and a half of its weight."""
    from tack.rendering._ranks import measured_weights

    extents = np.array([[(0, 0, 0), (4, 4, 4)], [(4, 0, 0), (8, 4, 4)],
                        [(2, 0, 0), (6, 4, 4)]], np.float64)
    weights = np.array([1.0, 1.0, 2.0])
    regions = [(np.array([0, 0, 0]), np.array([4, 4, 4])),
               (np.array([4, 0, 0]), np.array([8, 4, 4]))]
    # Each region holds weight 2 (a whole box and half of the third): times 4 and 2.
    out = measured_weights(extents, weights, regions, [4.0, 2.0])
    np.testing.assert_allclose(out, [2.0, 1.0, 2.0 * (0.5 * 2.0 + 0.5 * 1.0)])


def test_balance_weights_need_no_f64():
    """``visible_weights`` runs on a device without f64, as Metal is (a CPU posing as
    one): the counts are integers and the weights are made on the host."""
    from tack.rendering._ranks import visible_weights
    from tack.runtime import dispatch
    from tack.runtime.cpu import CPUBackend

    class NoF64(CPUBackend):
        display_name = "device without f64"

        def __init__(self):
            super().__init__()
            self.supported_dtypes = frozenset(d for d in self.supported_dtypes
                                              if d is not tack.f64)

        @property
        def memory_domain(self):
            return ("cpu", 3)

    device = dispatch.as_device(NoF64())
    try:
        tack.set_default_device(device)
        amr = hierarchy()
        table = _ramp_table()
        weights = visible_weights(amr, "f", table, 0.0, 1.0)
        # The table shows the blobs alone: some boxes weigh more than their floor.
        cells = np.array([box.num_cells for _, box in amr], np.float64)
        assert weights.shape == cells.shape and (weights > 0).all()
        hidden = visible_weights(amr, "f", _flat_table(0.0), 0.0, 1.0)
        assert (weights > hidden).any()
    finally:
        tack.set_default_device("cpu")


def test_fragments_mode_in_one_process_and_what_it_refuses():
    """In one process either mode is the one picture; a mode not known, and balance
    with fragments over ranks, are refused (#707)."""
    amr = hierarchy()
    a = tr.AMRRenderer(amr, "f").render(VIEW, SIZE, _ramp_table(), 0.0, 1.0)
    b = tr.AMRRenderer(amr, "f", mode="fragments").render(VIEW, SIZE, _ramp_table(), 0.0, 1.0)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="mode is"):
        tr.AMRRenderer(amr, "f", mode="pieces")
