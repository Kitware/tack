# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The march's protocol with its sampler, apart from any one volume."""

import itertools

import numpy as np
import pytest

import tack
import tack.dataset as td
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


def _renderers():
    """An AMR hierarchy's renderer and a tetrahedral mesh's, of fields that show."""
    from test_amr_volume import hierarchy

    n = 9
    mesh = td.tetrahedralize(td.uniform_grid((n, n, n), spacing=(1.0 / (n - 1),) * 3))
    x = np.asarray(mesh.positions(), np.float64).reshape(-1, 3)
    values = np.exp(-np.sum((x - 0.5) ** 2, axis=1) / 0.05).astype(np.float32)
    mesh.fields["f"] = td.Field(td.H1(mesh, 1), tack.array(values))
    return {"amr": tr.AMRRenderer(hierarchy(), "f"), "mesh": tr.MeshRenderer(mesh, "f")}


_VIEW = tr.perspective((1.7, 1.3, 2.4), (0.5, 0.5, 0.5), (0, 1, 0), 35, 4 / 3, 0.2, 10.0)
_SIZE = (48, 36)


def _table():
    x = np.linspace(0, 1, 64)
    return np.stack([x, 1 - x, 0.5 + 0 * x, 0.02 + 0.3 * x], axis=1).astype(np.float32)


@pytest.mark.parametrize("kind", ["amr", "mesh"])
def test_rounds_draw_the_one_launchs_picture(kind):
    """A march in rounds of a few steps a ray, or following a time a launch, takes
    each ray on from where the last launch left it: the picture is the one launch's,
    bit for bit, with jitter and skipping too."""
    renderer = _renderers()[kind]
    options = {"jitter": 0.7, "divide": 2}
    whole = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, round_ms=None, **options)
    assert whole[..., 3].max() > 0.3 and renderer.timings["rounds"] == 1
    for rounds in ({}, {"budget": 1}, {"budget": 5, "round_ms": None}, {"round_ms": 1.0}):
        got = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, **options, **rounds)
        np.testing.assert_array_equal(got, whole)
        assert not renderer.interrupted
    renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, budget=2, round_ms=None)
    assert renderer.timings["rounds"] > 5


@pytest.mark.parametrize("kind", ["amr", "mesh"])
def test_stop_gives_the_rest_up(kind):
    """``stop`` is asked before each round (before the one launch, without rounds):
    true before the first, the picture is empty; after two rounds, each ray keeps
    what it gathered, no more than the whole march gives; never, the whole
    picture."""
    renderer = _renderers()[kind]
    whole = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0)
    for rounds in (50.0, None):
        empty = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, stop=lambda: True,
                                round_ms=rounds)
        assert renderer.interrupted and not empty.any()
    asked = []

    def after_two():
        asked.append(1)
        return len(asked) > 2

    part = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, budget=2, stop=after_two)
    assert renderer.interrupted and renderer.timings["rounds"] == 2
    assert 0 < part[..., 3].sum() < whole[..., 3].sum()
    assert (part[..., 3] <= whole[..., 3] + 1e-6).all()
    full = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, stop=lambda: False)
    assert not renderer.interrupted
    np.testing.assert_array_equal(full, whole)


@pytest.mark.parametrize("kind", ["amr", "mesh"])
def test_a_deadline_and_progressive_pictures(kind):
    """A deadline already passed gives every round up; one far off changes nothing.
    ``progress`` sees pictures that refine toward the whole one, which the render
    still gives bit for bit; ``render_over``'s are blended over the frame."""
    renderer = _renderers()[kind]
    whole = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, budget=2, round_ms=None)
    empty = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, deadline_ms=0.0)
    assert renderer.interrupted and not empty.any()
    far = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, deadline_ms=1e6)
    assert not renderer.interrupted
    np.testing.assert_array_equal(far, whole)
    shown = []
    got = renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, budget=2, round_ms=None,
                          progress=shown.append, progress_ms=0.0)
    np.testing.assert_array_equal(got, whole)
    assert len(shown) == renderer.timings["rounds"]
    assert shown[0][..., 3].sum() < whole[..., 3].sum()
    assert all((p[..., 3] <= q[..., 3] + 1e-6).all() for p, q in itertools.pairwise(shown))
    frame = np.full((_SIZE[1], _SIZE[0], 4), 40, np.uint8)
    over = []
    renderer.render_over(frame, _VIEW, _SIZE, _table(), 0.0, 1.0, budget=2, round_ms=None,
                         progress=over.append, progress_ms=0.0)
    assert over and over[0].dtype == np.uint8 and over[0].shape == frame.shape
    with pytest.raises(ValueError, match="one process"):
        renderer.render_over(frame, _VIEW, _SIZE, _table(), geometry_first=True)


def test_a_budget_is_a_positive_number_of_steps():
    renderer = _renderers()["mesh"]
    with pytest.raises(ValueError, match="budget"):
        renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, budget=0)
    with pytest.raises(ValueError, match="round_ms"):
        renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0, round_ms=0.0)


def test_the_first_round_follows_the_last_renders_rate():
    """Without a budget, a render's first round takes the steps the last render's
    first round managed in the time asked (``_rate``, ray-steps a millisecond): a
    rate that covers every ray's steps is one round; a slow one, many; and a render
    measures it again."""
    renderer = _renderers()["mesh"]
    renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0)
    assert renderer._rate is not None and renderer._rate > 0
    renderer._rate = 1e15
    renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0)
    assert renderer.timings["rounds"] == 1
    renderer._rate = 1e-9
    renderer.render(_VIEW, _SIZE, _table(), 0.0, 1.0)
    assert renderer.timings["rounds"] > 3
    assert renderer._rate > 1e-9
