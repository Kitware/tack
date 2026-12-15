# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack.dataset._kd``: the kd-tree regions of a hierarchy's domain, and the deal of its
boxes to ranks by them, whole, which the readers deal by and the volume renderer cuts
its regions by."""

import numpy as np
import pytest

from tack.dataset._kd import deal, kd_regions, level0_extents, owners

pytestmark = pytest.mark.quick


def _boxes(seed=0, n=300):
    rng = np.random.default_rng(seed)
    lo = rng.integers(0, 60, size=(n, 3)).astype(float)
    size = rng.integers(1, 5, size=(n, 3)).astype(float)
    return np.stack([lo, np.minimum(lo + size, 64)], axis=1)


@pytest.mark.parametrize("parts", [1, 2, 3, 7, 16])
def test_whole_boxes_tile_the_domain_and_balance(parts):
    """Whole-box regions fill the domain without overlap, each box goes to the region
    its centre is in, and the parts' weights are balanced within the largest box."""
    boxes = _boxes()
    weights = np.prod(boxes[:, 1] - boxes[:, 0], axis=1)
    regions, tree = kd_regions((0, 0, 0), (64, 64, 64), boxes, weights, parts, whole=True)
    assert len(regions) == parts and len(tree) == parts - 1
    assert sum(np.prod(hi - lo) for lo, hi in regions) == 64 ** 3
    owner = deal((0, 0, 0), (64, 64, 64), boxes, weights, parts)
    np.testing.assert_array_equal(owner, owners(boxes, regions))
    centres = boxes.mean(axis=1)
    for r, (lo, hi) in enumerate(regions):
        assert np.all((centres[owner == r] >= lo) & (centres[owner == r] < hi))
    share = np.bincount(owner, weights=weights, minlength=parts)
    assert share.max() - share.mean() <= 2 * weights.max() + 1e-9


def test_spread_weights_are_unchanged():
    """Without ``whole``, a box's weight is spread over its volume, as the renderer has
    always cut for a transfer function: a cut may split a box."""
    boxes = np.array([[[0, 0, 0], [10, 1, 1]]], float)
    regions, _ = kd_regions((0, 0, 0), (10, 1, 1), boxes, [1.0], 2)
    assert [int(hi[0]) for _, hi in regions] == [5, 10]
    whole, _ = kd_regions((0, 0, 0), (10, 1, 1), boxes, [1.0], 2, whole=True)
    assert int(whole[0][1][0]) in (1, 9) or int(whole[0][1][0]) == 6


def test_level0_extents_divide_level_by_level():
    """A box of a finer level in level 0's cells: its indices over each level's ratio,
    divided level by level (the renderer's floats)."""
    boxes = [np.array([[[0, 0, 0], [4, 4, 4]]]), np.array([[[2, 2, 2], [6, 6, 6]]]),
             np.array([[[9, 9, 9], [12, 12, 12]]])]
    extents = level0_extents(boxes, [(2, 2, 2), (3, 3, 3)])
    np.testing.assert_allclose(extents[1], [[1, 1, 1], [3, 3, 3]])
    np.testing.assert_allclose(extents[2], [[1.5, 1.5, 1.5], [2, 2, 2]])


def test_too_small_a_domain_deals_along_its_longest_axis():
    """Fewer cells than parts: the boxes in order of their centres, balanced."""
    boxes = np.array([[[0, 0, 0], [1, 1, 1]], [[1, 0, 0], [2, 1, 1]]], float)
    owner = deal((0, 0, 0), (2, 1, 1), boxes, [1.0, 1.0], 4).tolist()
    assert owner == sorted(owner) and len(set(owner)) == 2
