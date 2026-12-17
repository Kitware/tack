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
