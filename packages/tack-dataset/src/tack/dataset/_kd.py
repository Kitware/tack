# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Regions of an AMR hierarchy's domain by a kd-tree, and boxes dealt to ranks by them.

``kd_regions`` cuts the domain (integers, level 0's cells) into one box a part: each
cut across the region's longest axis (with ``whole``, the axis whose cut comes nearest
the balance), where the boxes' weight on either side is in
proportion to the parts each side takes. The regions do not overlap and the tree
orders them for any view, which is what volume rendering over ranks composites by
(``tack.rendering._ranks``). A box's weight is spread over its volume by default, so
a cut may split a box; with ``whole``, a box weighs on the side its centre is on, and
cuts fall between centres, which is how boxes are dealt to ranks: ``deal`` gives each
box the region its centre is in (``owners``).

The readers deal a hierarchy's boxes this way by default (``tack.io``), each box
weighing its cells, and the renderer cuts its regions the same way from the same boxes,
so each rank already holds its region's boxes and only those within reach of it move.
Dealt by space, each rank's boxes, at every level, lie together, so what a rank needs
of its neighbours (a halo of a cell, the dual contour's, the renderer's reach) is a few
boxes deep: on AMR-Wind (15,598 boxes over 5 levels) dealt in file order a rank's halo
was most of the hierarchy at 16 and 64 ranks."""

import math

import numpy as np

__all__ = ["deal", "kd_regions", "level0_extents", "owners", "scales"]


def scales(ratios, nlevels):
    """Per level the size of its cells in level 0's (``(levels, 3)``, floats), from each
    level's refinement ``ratios`` (``AMRDataSet.ratios``' form: three a level, or a
    number for all three), divided level by level as the renderer always has, so the
    readers and the renderer find the same floats."""
    scale = np.ones((nlevels, 3), np.float64)
    for level in range(1, nlevels):
        scale[level] = scale[level - 1] / np.asarray(ratios[level - 1], np.float64)
    return scale


def level0_extents(boxes, ratios):
    """Every box's ``(lo, hi)`` in level 0's cells, as floats (``(n, 2, 3)``), level by
    level: ``boxes`` is each level's ``(m, 2, 3)`` integer cell boxes ``[lo, hi)`` on its
    own lattice, ``ratios`` the levels' refinement ratios."""
    scale = scales(ratios, len(boxes))
    parts = [np.asarray(b, np.float64).reshape(-1, 2, 3) * scale[level]
             for level, b in enumerate(boxes)]
    return np.concatenate(parts) if parts else np.zeros((0, 2, 3))


def kd_regions(lo, hi, boxes, weights, parts, whole=False):
    """``(regions, tree)``: ``parts`` boxes ``(lo, hi)`` (integers, level 0's cells)
    cutting ``[lo, hi)``, and the tree that cut them: per node ``(axis, cut, left,
    right)``, a child a node's index or ``-1 - region`` for a leaf; node 0 the root, or
    no node at all for one part. ``boxes`` (``(n, 2, d)``, in level 0's cells, as
    floats) weigh ``weights`` each, spread evenly over their volume; with ``whole``,
    each box's weight is on the side of a cut its centre is on."""
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    d = lo.size
    boxes = np.asarray(boxes, np.float64).reshape(-1, 2, d)
    weights = np.asarray(weights, np.float64)
    centres = boxes.mean(axis=1)
    parts = int(parts)
    if parts < 1 or math.prod(map(int, hi - lo)) < parts or np.any(hi <= lo):
        raise ValueError(f"the domain cannot be cut into {parts} nonempty regions")
    regions, tree = [], []

    def inside(rlo, rhi):
        # Each box's weight inside the region: its share of its volume there, or all
        # of it where its centre is (whole).
        a = np.maximum(boxes[:, 0], rlo)
        b = np.minimum(boxes[:, 1], rhi)
        if whole:
            share = np.all((centres >= rlo) & (centres < rhi), axis=1)
        else:
            size = np.prod(np.maximum(boxes[:, 1] - boxes[:, 0], 1e-300), axis=1)
            share = np.prod(np.maximum(b - a, 0), axis=1) / size
        return weights * share, a, b

    def plan(rlo, rhi, n, axis):
        # The ranks to the left of a cut across ``axis`` and the cut's range: a cell
        # reserved for each descendant rank. A nearly full region may have no plane
        # supporting an equal rank split (e.g. 3x3 cells, 8 ranks).
        shape = rhi - rlo
        length = int(shape[axis])
        area = math.prod(int(shape[a]) for a in range(d) if a != axis)
        left = n // 2
        first = (left + area - 1) // area
        last = length - (n - left + area - 1) // area
        if first > last:
            slabs = length // 2
            left = min(max(left, n - (length - slabs) * area), slabs * area)
            first = last = slabs
        return left, int(rlo[axis]) + first, int(rlo[axis]) + last

    def cut(rlo, rhi, n):
        if n == 1:
            regions.append((rlo.copy(), rhi.copy()))
            return -len(regions)
        shape = rhi - rlo
        axis = int(np.argmax(shape))
        left, first, last = plan(rlo, rhi, n, axis)
        w, a, b = inside(rlo, rhi)
        total = w.sum()
        if total > 0 and whole:
            # Whole boxes weigh in steps (a layer of boxes shares a centre), which the
            # longest axis may not split near the share: the axis whose best cut comes
            # nearest, the longest first on a tie.
            best = None
            for k in sorted(range(d), key=lambda k: (-int(shape[k]), k)):
                if shape[k] < 2:
                    continue
                kl, kf, kt = plan(rlo, rhi, n, k)
                share = total * kl / n
                kc = _nearest_whole_cut(centres[:, k], w, kf, kt, share)
                miss = abs(float(w[centres[:, k] < kc].sum()) - share) / total
                if best is None or miss < best[0] - 1e-12:
                    best = (miss, k, kl, kc)
            _, axis, left, c = best
        elif total > 0:
            c = _nearest_cut(a[:, axis], b[:, axis], w, first, last, total * left / n)
        else:
            c = min(max(int(rlo[axis]) + int(shape[axis]) * left // n, first), last)
        node = len(tree)
        tree.append(None)
        mid_hi, mid_lo = rhi.copy(), rlo.copy()
        mid_hi[axis] = c
        mid_lo[axis] = c
        first = cut(rlo, mid_hi, left)
        second = cut(mid_lo, rhi, n - left)
        tree[node] = (axis, c, first, second)
        return node

    cut(lo, hi, parts)
    return regions, tree


def _nearest_cut(a, b, w, first, last, share):
    """The integer ``c`` in ``[first, last]`` whose weight below it, of boxes spanning
    ``[a, b)`` along the axis with weight ``w`` spread evenly, is nearest ``share``;
    the lowest such. That weight is piecewise linear in ``c``, bending at the boxes'
    faces, so only the integers either side of a face or of where it reaches
    ``share`` can be nearest: the boxes' faces, not the region's cells, are walked,
    so a region of millions of cells costs what its boxes do."""
    keep = w > 0
    a, b, w = a[keep], b[keep], w[keep]
    slope = w / (b - a)
    # below(x) = sum over a_i <= x of slope_i (x - a_i), less the same over b_i <= x.
    order_a, order_b = np.argsort(a), np.argsort(b)
    sa, sb = a[order_a], b[order_b]
    ka = np.concatenate([[0.0], np.cumsum(slope[order_a])])
    kb = np.concatenate([[0.0], np.cumsum(slope[order_b])])
    ma = np.concatenate([[0.0], np.cumsum((slope * a)[order_a])])
    mb = np.concatenate([[0.0], np.cumsum((slope * b)[order_b])])

    def below(x):
        i = np.searchsorted(sa, x, side="right")
        j = np.searchsorted(sb, x, side="right")
        return x * (ka[i] - kb[j]) - (ma[i] - mb[j])

    faces = np.unique(np.concatenate([a, b]))
    at = below(faces)
    # Where the weight below reaches the share, between two faces (it never falls).
    k = int(np.searchsorted(at, share))
    reach = []
    if 0 < k < len(faces) and at[k] > at[k - 1]:
        reach.append(faces[k - 1] + (share - at[k - 1]) * (faces[k] - faces[k - 1])
                     / (at[k] - at[k - 1]))
    points = np.concatenate([faces, reach])
    candidates = np.unique(np.clip(np.concatenate(
        [np.floor(points), np.ceil(points), [first, last]]), first, last)).astype(np.int64)
    distance = np.abs(below(candidates.astype(np.float64)) - share)
    # Ties (a stretch no box weighs) go to the lowest, within the sums' rounding.
    tied = distance <= distance.min() + 1e-12 * float(w.sum())
    return int(candidates[np.argmax(tied)])


def _nearest_whole_cut(centres, w, first, last, share):
    """The integer ``c`` in ``[first, last]`` whose weight of the boxes whose centres
    lie below it (``centres < c``) is nearest ``share``; the lowest such. That weight
    steps at the integer above each centre, so those are the candidates."""
    keep = w > 0
    centres, w = centres[keep], w[keep]
    order = np.argsort(centres)
    sc = centres[order]
    sums = np.concatenate([[0.0], np.cumsum(w[order])])
    candidates = np.unique(np.clip(np.concatenate(
        [np.floor(sc) + 1, [first, last]]), first, last)).astype(np.int64)
    below = sums[np.searchsorted(sc, candidates.astype(np.float64), side="left")]
    distance = np.abs(below - share)
    tied = distance <= distance.min() + 1e-12 * float(w.sum())
    return int(candidates[np.argmax(tied)])


def owners(boxes, regions):
    """Each box's region: the one its centre is in (``lo <= centre < hi``), or -1."""
    boxes = np.asarray(boxes, np.float64)
    d = boxes.shape[-1]
    centres = boxes.reshape(-1, 2, d).mean(axis=1)
    out = np.full(len(centres), -1, np.int64)
    for r, (rlo, rhi) in enumerate(regions):
        inside = np.all((centres >= rlo) & (centres < rhi), axis=1)
        out[inside & (out < 0)] = r
    return out


def deal(lo, hi, boxes, weights, parts):
    """Each box's part (``(n,)``): the kd-tree's regions with whole boxes
    (``kd_regions(..., whole=True)``), each box going to the region its centre is in.
    ``lo``/``hi`` the domain and ``boxes`` (``(n, 2, d)``) in level 0's cells, each box
    weighing ``weights``. A domain too small for ``parts`` regions is dealt in order of
    the boxes' centres along its longest axis instead."""
    boxes = np.asarray(boxes, np.float64)
    weights = np.asarray(weights, np.float64)
    try:
        regions, _ = kd_regions(lo, hi, boxes, weights, parts, whole=True)
    except ValueError:
        d = boxes.shape[-1]
        centres = boxes.reshape(-1, 2, d).mean(axis=1)
        axis = int(np.argmax(np.asarray(hi) - np.asarray(lo)))
        order = np.argsort(centres[:, axis], kind="stable")
        middle = np.cumsum(weights[order]) - weights[order] / 2
        out = np.empty(len(order), np.int64)
        out[order] = np.minimum((middle * parts / max(weights.sum(), 1.0)).astype(np.int64),
                                parts - 1)
        return out
    return owners(boxes, regions)
