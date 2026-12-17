# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Pictures of pieces and their serial composite, for the ordered compositor's tests
in one process (``test_compositor.py``) and over MPI ranks (``_compositor_mpi.py``)."""

import numpy as np


def pieces(n, w, h, seed=0):
    """``n`` pieces ``(place, picture, rect, depth)``: each a premultiplied RGBA
    rectangle of random opacity and depth, its rect a little larger than it."""
    rng = np.random.default_rng(seed)
    out = []
    for place in range(n):
        picture = np.zeros((h, w, 4), np.float32)
        r0, c0 = int(rng.integers(0, h // 2)), int(rng.integers(0, w // 2))
        r1, c1 = r0 + int(rng.integers(1, h // 2)), c0 + int(rng.integers(1, w // 2))
        alpha = rng.uniform(0.05, 0.9, (r1 - r0, c1 - c0, 1)).astype(np.float32)
        picture[r0:r1, c0:c1, :3] = rng.uniform(0, 1, (r1 - r0, c1 - c0, 3)) * alpha
        picture[r0:r1, c0:c1, 3:] = alpha
        depth = np.ones((h, w), np.float32)
        depth[r0:r1, c0:c1] = rng.uniform(0, 0.99, (r1 - r0, c1 - c0))
        out.append((place, picture, (r0 - 2, r1 + 3, c0 - 1, c1 + 1), depth))
    return out


def blended(every):
    """Every piece front to back, in f64."""
    h, w = every[0][1].shape[:2]
    out = np.zeros((h, w, 4))
    for _, picture, _, _ in sorted(every, key=lambda piece: piece[0]):
        out = out + picture * (1 - out[..., 3:])
    return out


def nearest(every):
    """Every piece's nearest pixel, the lowest place on a tie, and its depth."""
    h, w = every[0][1].shape[:2]
    out, z = np.zeros((h, w, 4)), np.ones((h, w))
    for _, picture, _, depth in sorted(every, key=lambda piece: piece[0]):
        nearer = depth < z
        out[nearer], z[nearer] = picture[nearer], depth[nearer]
    return out, z


def fragment_pieces(n, w, h, seed=0, cap=8):
    """``n`` pieces' fragment lists ``(near, far, rgba)`` a pixel, as a march records
    them (``cap`` a ray): every piece's fragments along a ray interleave with the
    others' but never overlap or touch, some pixels with none."""
    rng = np.random.default_rng(seed)
    lists = [[[] for _ in range(w * h)] for _ in range(n)]
    for p in range(w * h):
        if rng.random() < 0.3:
            continue
        stretches = int(rng.integers(1, 2 * n + 2))
        edges = np.sort(rng.uniform(0, 10, 2 * stretches))
        for s in range(stretches):
            owner = int(rng.integers(0, n))
            if len(lists[owner][p]) == cap:
                continue
            alpha = float(rng.uniform(0.05, 0.7))
            colour = rng.uniform(0, 1, 3) * alpha
            lists[owner][p].append((edges[2 * s], edges[2 * s + 1], (*colour, alpha)))
    return lists


def recorded(lists, w, h, cap=8):
    """A piece's lists as a march's ``FragmentRecord``."""
    import tack
    from tack.rendering._march import FragmentRecord

    record = FragmentRecord.made(w * h, (0.0, 0.0, 0.0))
    count = np.zeros(w * h, np.int32)
    near = np.zeros(w * h * cap, np.float32)
    far = np.zeros(w * h * cap, np.float32)
    rgba = np.zeros((w * h * cap, 4), np.float32)
    for p, fragments in enumerate(lists):
        count[p] = len(fragments)
        for m, (a, b, c) in enumerate(fragments):
            near[p * cap + m], far[p * cap + m], rgba[p * cap + m] = a, b, c
    record.count = tack.array(count)
    record.near = tack.array(near)
    record.far = tack.array(far)
    record.rgba = tack.array(rgba, tack.vec4(tack.f32))
    return record


def merged(every, w, h, opaque=0.99):
    """Every piece's fragments a pixel by depth, front to back, those behind an
    opaque front dropped."""
    out = np.zeros((h * w, 4))
    for p in range(w * h):
        fragments = sorted(f for lists in every for f in lists[p])
        acc = np.zeros(4)
        for _, _, c in fragments:
            acc = acc + np.asarray(c) * (1 - acc[3])
            if acc[3] >= opaque:
                break
        out[p] = acc
    return out.reshape(h, w, 4)
