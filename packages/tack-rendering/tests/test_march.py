# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The march's protocol with its sampler, apart from any one volume."""

import numpy as np
import pytest

import tack
import tack.rendering as tr

pytestmark = pytest.mark.quick


@tack.device_class
class _Counting:
    """A sampler showing only its ray's sample number ``at`` (0 the first), counted
    through the hint: each sample returns one more than it was given."""

    def __init__(self, at, size):
        self.at = at
        self.size = size

    @tack.func
    def sample(self, p, first, stop, hint):
        n = hint + 1
        valid = 1 if n == self.at else 0
        return 0.5, self.size, valid, n


def _renderer(at, step):
    grid = {"origin": (0.0, 0.0, 0.0), "size": (1.0, 1.0, 1.0), "dims": (1, 1, 1)}
    lows = tack.array(np.zeros(1, np.float32))
    highs = tack.array(np.ones(1, np.float32))
    return tr.VolumeRenderer(_Counting(at, step), (0.0, 1.0, 0.0, 1.0, 0.0, 1.0), step,
                             grid, lows, highs)


@pytest.mark.parametrize("at", [0, 3, 12])
def test_a_rays_samples_hand_their_hint_on(at):
    """The hint a sample returns is the next sample's: a sampler showing only the ray's
    sample ``at`` shows one step's opacity there (the table's, per a step's length),
    where a hint started again each sample would show sample 0 alone."""
    step = 0.05
    renderer = _renderer(at, step)
    view = tr.perspective((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), 10, 1.0, 0.5, 10.0)
    table = np.array([[1.0, 0.5, 0.25, 0.3]] * 2, np.float32)
    picture = renderer.render(view, (1, 1), table, 0.0, 1.0, sample_distance=1.0, divide=-1)
    assert picture[0, 0, 3] == pytest.approx(0.3, rel=1e-5)
    np.testing.assert_allclose(picture[0, 0, :3], 0.3 * table[0, :3], rtol=1e-5)


def test_a_sample_past_the_rays_end_shows_nothing():
    """A ray through the unit box at steps of 0.05 takes about 20 samples: the sampler
    showing only its 40th shows nothing."""
    renderer = _renderer(40, 0.05)
    view = tr.perspective((0.5, 0.5, 3.0), (0.5, 0.5, 0.5), (0, 1, 0), 10, 1.0, 0.5, 10.0)
    table = np.array([[1.0, 0.5, 0.25, 0.3]] * 2, np.float32)
    picture = renderer.render(view, (1, 1), table, 0.0, 1.0, sample_distance=1.0, divide=-1)
    assert picture[0, 0, 3] == 0.0
