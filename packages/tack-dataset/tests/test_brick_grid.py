# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``brick_grid``: bricks of one lattice, whose surface is the whole image's."""

import itertools

import numpy as np
import pytest

import tack
import tack.dataset as td
import tack.expr as fx

pytestmark = pytest.mark.quick

ORIGIN, SPACING, SHAPE, BRICKS = (-1.3, -1.1, -1.2), (0.11, 0.1, 0.12), (8, 6, 4), (3, 4, 5)


def _values(data, text="mag(coords) - 0.9"):
    data.fields["d"] = fx.evaluate(text, data, at="points")
    return data


def _centers(surface):
    points = tack.arrays.materialize(surface.geometry.values).numpy().reshape(-1, 3)
    return points[surface.topology.connectivity.numpy().reshape(-1, 3)].mean(axis=1)


def test_points_are_the_lattices(backend):
    bricks = np.array([[0, 0, 0], [2, 1, 3]])
    data = td.brick_grid(bricks, SHAPE, ORIGIN, SPACING)
    points = tack.arrays.materialize(data.geometry.values).numpy().reshape(2, -1, 3)
    index = np.array([(i, j, k) for k in range(5) for j in range(7) for i in range(9)])
    for brick, found in zip(bricks, points):
        np.testing.assert_allclose(found, ORIGIN + (brick * SHAPE + index) * SPACING, atol=1e-6)


def test_a_surface_in_bricks_is_the_images(backend):
    every = np.array(list(itertools.product(*map(range, BRICKS))))
    whole = _values(td.uniform_grid([b * s + 1 for b, s in zip(BRICKS, SHAPE)], ORIGIN, SPACING))
    used = td.contour(whole, "d", 0.0, fields=[])
    lowest = ORIGIN + every * SHAPE * np.array(SPACING)
    far = np.linalg.norm(np.maximum(np.abs(lowest), np.abs(lowest + np.array(SHAPE) * SPACING)), axis=1)
    data = _values(td.brick_grid(every[far > 0.9], SHAPE, ORIGIN, SPACING))
    surface = td.merge_points(td.contour(data, "d", 0.0, fields=[]))
    assert surface.num_cells == used.num_cells and surface.num_points == used.num_points
    apart = np.linalg.norm(_centers(surface)[:, None] - _centers(used)[None], axis=2)
    assert apart.min(axis=0).max() < 1e-5 and apart.min(axis=1).max() < 1e-5


def test_points_bricks_share_have_the_same_bits(backend):
    data = td.brick_grid([[0, 0, 0], [1, 0, 0]], SHAPE, ORIGIN, SPACING)
    points = tack.arrays.materialize(data.geometry.values).numpy().reshape(2, 5, 7, 9, 3)
    assert np.array_equal(points[0, :, :, -1], points[1, :, :, 0])


@pytest.mark.parametrize("bricks, shape", [([], (4, 4, 4)), ([[0, 0]], (4, 4, 4)), ([[0.5, 0, 0]], (4, 4, 4)),
                                           ([[0, 0, 0]], (4, 0, 4)), ([[0, 0, 0]], (4, 4))])
def test_what_is_not_bricks_is_refused(bricks, shape):
    with pytest.raises(ValueError):
        td.brick_grid(bricks, shape)


@pytest.mark.parametrize("kind", [np.int8, np.int16, np.int32, np.int64, np.uint8])
def test_places_are_widened_before_they_are_multiplied(kind):
    data = td.brick_grid(np.array([[100, 0, 0]], kind), np.array([2, 1, 1], kind), dtype=tack.f64)
    assert data.geometry.values.numpy().reshape(-1, 3)[0].tolist() == [200.0, 0.0, 0.0]


def test_points_past_32_bits_are_refused():
    with pytest.raises(ValueError, match="32-bit"):
        td.brick_grid([[2**30, 0, 0]], (2, 1, 1))
    data = td.brick_grid([[2**31 - 2, 0, 0]], (1, 1, 1), dtype=tack.f64)   # the last point is 2**31 - 1
    assert data.geometry.values.numpy().reshape(-1, 3)[:, 0].max() == 2**31 - 1


@pytest.mark.parametrize("bricks, shape", [([[2**62, 0, 0]], (4, 1, 1)),
                                           (np.array([[2**64 - 1, 0, 0]], np.uint64), (2, 1, 1)),
                                           ([[0, 0, 0]], (2**31, 1, 1))])
def test_places_that_wrap_in_64_bits_are_refused(bricks, shape):
    with pytest.raises(ValueError, match="32-bit"):
        td.brick_grid(bricks, shape)
