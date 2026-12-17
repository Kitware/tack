# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Rendering's memory (plan #700, D13): a frame marched in tiles of rays gives the
whole frame's picture, and adds a tile's state, not every ray's."""

import numpy as np
import pytest
import test_march as case

import tack
import tack.rendering as tr

pytestmark = pytest.mark.quick

W, H = case._SIZE


def _frame(renderer, at_once, **options):
    renderer.rays_at_once = at_once
    try:
        return renderer.render(case._VIEW, case._SIZE, case._table(), 0.0, 1.0, **options)
    finally:
        renderer.rays_at_once = None


@pytest.mark.parametrize("kind", ["amr", "mesh"])
@pytest.mark.parametrize("at_once", [1, 97, W * H - 1, W * H, 10 * W * H])
def test_tiles_draw_the_whole_frames_picture(kind, at_once):
    """Tiles of any size, one ray to more than the frame, draw the whole frame's
    picture bit for bit: with jitter, a depth buffer, in one launch a tile and in
    rounds."""
    renderer = case._renderers()[kind]
    depth = np.random.default_rng(2).uniform(0.9, 1.0, (H, W)).astype(np.float32)
    for options in ({"jitter": 1.0, "depth": depth},
                    {"budget": 3, "round_ms": None, "jitter": 1.0}):
        whole = _frame(renderer, None, **options)
        np.testing.assert_array_equal(_frame(renderer, at_once, **options), whole)


def test_progress_shows_the_tiles_and_a_deadline_stops_between_them():
    """A progressive frame in tiles shows the picture so far, ending in the whole
    picture; a deadline already past draws nothing."""
    renderer = case._renderers()["amr"]
    whole = _frame(renderer, None)
    shown = []
    got = _frame(renderer, 500, budget=4, round_ms=None, progress=shown.append,
                 progress_ms=0.0)
    np.testing.assert_array_equal(got, whole)
    assert len(shown) > 2 and all(p.shape == (H, W, 4) for p in shown)
    late = _frame(renderer, 500, deadline_ms=0.0)
    assert renderer.interrupted and not late.any()


def test_a_tiled_frame_adds_a_tiles_state():
    """What a frame adds at its peak, beyond what the renderer keeps: the picture and a
    tile's ray state in tiles, every ray's state whole."""
    renderer = case._renderers()["mesh"]
    peaks = {}
    for at_once in (None, 64):
        _frame(renderer, at_once)
        tack.reset_peak_memory()
        before = tack.memory_info().live
        _frame(renderer, at_once)
        peaks[at_once] = tack.memory_info().peak - before
    pixels = W * H
    assert peaks[None] >= 72 * pixels
    assert peaks[64] < 16 * pixels + 72 * 64 + 24 * pixels // 2
