# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The march every volume renderer shares, and the empty space it skips.

A *sampler* is a device class with ``sample(p, first, stop)``: the field's value
at ``p``, the size of the data there, which sets the step, and 1 where any data
reaches ``p`` (0 in empty space, which shows nothing, whatever a value of 0 would);
``first`` and ``stop`` are the levels whose data reaches ``p``'s macrocell (from its
word), which a sampler may use to sum fewer levels or ignore. ``march`` takes any
sampler.

Empty space is skipped at two scales:

- **Macrocells.** A coarse grid over the volume, each cell knowing the least and
  greatest value that can be sampled in it (the sampler's builder makes these).
  ``visible`` says which a transfer function can show; ``macro_words`` gives each
  macrocell a word: how many macrocells away the nearest visible one is (6 bits,
  so a ray leaves a whole block of hidden ones in one step), the levels reaching it
  (4 bits each) and where its divided cells are.
- **Divided macrocells.** Macrocells fine data reaches are divided again,
  ``1 << shift`` cells along each axis, each with its own value range;
  ``sub_away`` gives each cell how many cells away, within its macrocell, the
  nearest visible one is.

The rays (``rays``) start on the near plane of a view (a 4 x 4 world-to-clip
matrix, depth 0 at the near plane and 1 at the far) and end where they leave the
volume's box or the far plane or, given a frame's depth buffer, at the surface
drawn there.
"""

import numpy as np

import tack

__all__ = ["macro_words", "march", "rays", "sub_away", "visible"]

#: A ray stops once its opacity reaches this.
OPAQUE = tack.constant(0.99)
#: The farthest a macrocell's distance to a visible one is counted (6 bits).
FAR = tack.constant(60)
#: A word's level fields are 4 bits: the first level and one past the last, so at
#: most ``LEVELS`` levels; and its divided macrocell's place fills the bits above 14.
LEVELS = 15
DIVIDED = (1 << 17) - 1


@tack.func
def _transfer(tf, t):
    """The table ``tf`` (RGBA rows over [0, 1]) at ``t``, linearly interpolated."""
    n = tf.shape[0]
    x = min(max(t, 0.0), 1.0) * tack.f32(n - 1)
    i = min(int(x), n - 2)
    f = x - tack.f32(i)
    return tf[i] * (1.0 - f) + tf[i + 1] * f


@tack.func
def _log1p(x):
    """``log(1 + x)``, accurate where ``x`` is small (Kahan: the rounding of ``1 + x``
    divided back out), for ``x`` above -1."""
    u = 1.0 + x
    out = x
    if u != 1.0:
        out = log(u) * x / (u - 1.0)
    return out


@tack.func
def _expm1(x):
    """``exp(x) - 1``, accurate where ``x`` is small (Kahan's), for ``x`` at most 0."""
    u = exp(x)
    out = x
    if u != 1.0:
        out = -1.0
        if u > 0.0:
            out = (u - 1.0) * x / log(u)
    return out


@tack.func
def _step_opacity(a, length):
    """The opacity of ``length`` units of a medium ``a`` opaque per unit,
    ``1 - (1 - a)^length``, without the cancellation that rounds a small step's to 0
    in f32 (``-expm1(length log1p(-a))``)."""
    out = 0.0
    if length > 0.0:
        out = 1.0
        if a < 1.0:
            out = -_expm1(length * _log1p(-a))
    return out


@tack.func
def _safe_inverse(x):
    y = x
    if abs(x) < 1e-20:
        y = 1e-20
        if x < 0.0:
            y = -1e-20
    return 1.0 / y


@tack.func
def _jitter(px, py):
    """A pixel's offset in [0, 1): a PCG hash of its position."""
    state = (tack.u32(px) + tack.u32(4096) * tack.u32(py)) * tack.u32(747796405) \
        + tack.u32(2891336453)
    word = ((state >> ((state >> tack.u32(28)) + tack.u32(4))) ^ state) * tack.u32(277803737)
    word = (word >> tack.u32(22)) ^ word
    return tack.f32(word >> tack.u32(8)) * (1.0 / 16777216.0)


@tack.func
def _leave(q, d, inv, lo, hi, m):
    """Where the ray ``q + t d`` leaves cells ``lo`` up to ``hi`` (``m`` wide) on one
    axis."""
    face = tack.f32(lo) * m
    if d >= 0.0:
        face = tack.f32(hi) * m
    return (face - q) * inv


@tack.kernel
def march(sampler, starts, dirs, tmins, tmaxs, tf, macro, lo, hi, factor, min_step, unit, gx,
          gy, gz, ox, oy, oz, mx, my, mz, skip, jitter, width, near, shift, most, truncated,
          out):
    """Each ray's premultiplied colour and opacity (``out``, RGBA).

    - Steps of ``factor`` times the size ``sampler.sample`` gives, at least
      ``min_step``, sampled at each step's start; the transfer function ``tf``
      over ``[lo, hi]``; opacity per ``unit`` of length.
    - ``macro`` is the macrocells' words (``macro_words``) on a grid of ``(gx, gy,
      gz)`` cells ``(mx, my, mz)`` wide from ``(ox, oy, oz)``; a ray leaves a block
      of hidden ones in one step, ``skip`` past its face.
    - Within a divided macrocell, ``near`` (``sub_away``) skips blocks of its cells;
      ``shift`` -1 does not ask.
    - ``jitter`` (0 to 1) shortens each ray's first step by its pixel's hash, the
      pixel ``k`` being ``(k % width, k // width)``.
    - At most ``most`` steps a ray, skips included (enough for the whole volume at
      the smallest step, which the renderer works out); a ray stopped by it before
      its end, still not opaque, counts one in ``truncated[0]``."""
    for k in range(starts.shape[0]):
        p0 = starts[k]
        d = dirs[k]
        ix = _safe_inverse(d[0])
        iy = _safe_inverse(d[1])
        iz = _safe_inverse(d[2])
        qx = p0[0] - ox
        qy = p0[1] - oy
        qz = p0[2] - oz
        t = tmins[k]
        t1 = tmaxs[k]
        r = 0.0
        g = 0.0
        b = 0.0
        a = 0.0
        steps = 0
        pixel = tack.i32(k)
        offset = jitter * _jitter(pixel % width, pixel // width)
        fresh = 1
        scale = 1.0 / (hi - lo)
        first = 0
        stop = 0
        while t < t1 and steps < most:
            # On to the next point that can show. A loop of its own: the threads of a
            # GPU's group run in step, and this way they sample together, where one
            # skipping while another samples would make each wait for the other.
            seeking = 1
            while seeking == 1 and t < t1 and steps < most:
                steps += 1
                mi = min(max(int(floor((qx + d[0] * t) / mx)), 0), gx - 1)
                mj = min(max(int(floor((qy + d[1] * t) / my)), 0), gy - 1)
                mk = min(max(int(floor((qz + d[2] * t) / mz)), 0), gz - 1)
                word = macro[mi + gx * (mj + gy * mk)]
                away = word & 63
                if away > 0:
                    reach = away - 1
                    ex = _leave(qx, d[0], ix, mi - reach, mi + reach + 1, mx)
                    ey = _leave(qy, d[1], iy, mj - reach, mj + reach + 1, my)
                    ez = _leave(qz, d[2], iz, mk - reach, mk + reach + 1, mz)
                    t = max(min(ex, ey, ez), t) + skip
                    fresh = 1
                else:
                    first = (word >> 6) & 15
                    stop = (word >> 10) & 15
                    seeking = 0
                    sub = (word >> 14) - 1
                    if sub >= 0 and shift >= 0:
                        across = 1 << shift
                        wx = mx / tack.f32(across)
                        wy = my / tack.f32(across)
                        wz = mz / tack.f32(across)
                        # From the macrocell's corner.
                        cx = qx - tack.f32(mi) * mx
                        cy = qy - tack.f32(mj) * my
                        cz = qz - tack.f32(mk) * mz
                        si = min(max(int(floor((cx + d[0] * t) / wx)), 0), across - 1)
                        sj = min(max(int(floor((cy + d[1] * t) / wy)), 0), across - 1)
                        sk = min(max(int(floor((cz + d[2] * t) / wz)), 0), across - 1)
                        hides = near[(sub << (3 * shift)) + si + (sj << shift)
                                     + (sk << (2 * shift))]
                        if hides > 0:
                            reach = hides - 1
                            ex = _leave(cx, d[0], ix, si - reach, si + reach + 1, wx)
                            ey = _leave(cy, d[1], iy, sj - reach, sj + reach + 1, wy)
                            ez = _leave(cz, d[2], iz, sk - reach, sk + reach + 1, wz)
                            t = max(min(ex, ey, ez), t) + skip
                            fresh = 1
                            seeking = 1
            if seeking == 0:
                value, size, data = sampler.sample(p0 + d * t, first, stop)
                h = max(factor * size, min_step)
                step = h
                if fresh == 1:
                    # Jitter shortens a ray's first step (from where it starts or
                    # comes back into what can show), rather than skipping ahead:
                    # nothing before the first sample goes uncounted, a region's
                    # wall included.
                    fresh = 0
                    step = (1.0 - offset) * h
                c = _transfer(tf, (value - lo) * scale)
                # The stretch this step covers is where the ray gets to less where it
                # was, as f32 rounds them: at t near 2 a step of 1e-5 advances up to 1%
                # more or less than its length, and the stretches then add up to the
                # path exactly. The last ends at the ray's end (the frame's depth, a
                # region's wall).
                nt = t + step
                stretch = max(min(nt, t1) - t, 0.0)
                if data == 1 and c[3] > 0.0:
                    alpha = _step_opacity(c[3], stretch / unit)
                    w = (1.0 - a) * alpha
                    r += w * c[0]
                    g += w * c[1]
                    b += w * c[2]
                    a += w
                    if a >= OPAQUE:
                        break
                t = nt
        if t < t1 and a < OPAQUE and steps >= most:
            tack.atomic_add(truncated, 0, 1)
        out[k] = tack.vec4(r, g, b, a)


# -- the rays ---------------------------------------------------------------------------


def rays(view, size, box, depth=None):
    """Each pixel's ray through ``view`` (a world-to-clip matrix) at ``size`` (w, h),
    row 0 at the top: its start on the near plane, its unit direction, and where it
    enters and leaves ``box`` (``(x0, x1, y0, y1, z0, z1)``), leaving no later than the
    far plane, nor than the frame's ``depth`` there (``(h, w)``; 0 the near plane, 1 the
    far). NumPy arrays: starts and directions ``(w h, 3)``, entries and exits ``(w h,)``.

    In f64 on the host: through an f32 inverse, a far plane far from the near one
    (10^7 against 0.2) unprojects to a homogeneous w of 0, and every ray was lost."""
    w, h = (int(v) for v in size)
    inverse = np.linalg.inv(np.asarray(view, np.float64))
    j, i = np.mgrid[0:h, 0:w]
    x = ((i + 0.5) / w * 2 - 1).reshape(-1)
    y = (1 - (j + 0.5) / h * 2).reshape(-1)

    def unproject(z):
        p = np.stack([x, y, np.broadcast_to(z, x.shape), np.ones_like(x)], axis=1) @ inverse.T
        return p[:, :3] / p[:, 3:]

    near = unproject(0.0)
    d = unproject(1.0) - near
    reach = np.linalg.norm(d, axis=1)                   # the far plane's distance
    d /= reach[:, None]
    lo, hi = np.array(box[0::2], np.float64), np.array(box[1::2], np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (lo - near) / d, (hi - near) / d
    enter = np.nan_to_num(np.minimum(a, b), nan=-np.inf).max(axis=1)
    leave = np.nan_to_num(np.maximum(a, b), nan=np.inf).min(axis=1)
    leave = np.minimum(leave, reach)
    if depth is not None:
        surface = unproject(np.asarray(depth, np.float64).reshape(-1)) - near
        leave = np.minimum(leave, np.linalg.norm(surface, axis=1))
    return near, d, np.maximum(enter, 0.0), leave


# -- empty space ------------------------------------------------------------------------


@tack.kernel
def _visible(lows, highs, table, lo, hi, out):
    for m in range(lows.shape[0]):
        a = lows[m]
        b = highs[m]
        seen = 0
        if a <= b:
            n = table.shape[0]
            x0 = min(max((a - lo) / (hi - lo), 0.0), 1.0) * tack.f32(n - 1)
            x1 = min(max((b - lo) / (hi - lo), 0.0), 1.0) * tack.f32(n - 1)
            for i in range(int(floor(x0)), min(int(ceil(x1)), n - 1) + 1):
                if table[i][3] > 0.0:
                    seen = 1
        out[m] = seen


def visible(lows, highs, table, lo, hi):
    """Per cell of a range grid (least values ``lows``, greatest ``highs``; none where
    the greatest is below the least) 1 if the transfer function ``table`` (``(n, 4)``
    RGBA over ``[lo, hi]``) gives any opacity to a value it can take, else 0 (i32)."""
    out = tack.empty((len(lows),), tack.i32)
    _visible(lows, highs, tack.array(np.asarray(table, np.float32), tack.vec4()), float(lo),
             float(hi), out)
    return out


@tack.kernel
def _nearest(src, stride, count, out):
    """Along one axis (``count`` cells, ``stride`` apart): the least of each cell and
    its two neighbours."""
    for m in range(src.shape[0]):
        c = (tack.i32(m) // stride) % count
        least = src[m]
        if c > 0:
            least = min(least, src[m - stride])
        if c < count - 1:
            least = min(least, src[m + stride])
        out[m] = least


@tack.kernel
def _further(spread, distance):
    for m in range(distance.shape[0]):
        distance[m] = min(distance[m], spread[m] + 1)


@tack.kernel
def _start(seen, far, distance):
    for m in range(seen.shape[0]):
        distance[m] = 0 if seen[m] == 1 else far


@tack.kernel
def _pack(distance, firsts, lasts, divided, out):
    """A macrocell's word: the distance (6 bits), the first level reaching it and one
    past the last (4 bits each; none: 0 and 0), and one more than its place among the
    divided macrocells (0: not divided)."""
    for m in range(out.shape[0]):
        first = min(firsts[m], 15)
        stop = max(lasts[m] + 1, 0)
        if stop == 0:
            first = 0
        out[m] = distance[m] | (first << 6) | (stop << 10) | ((divided[m] + 1) << 14)


def macro_words(seen, firsts, lasts, dims, divided):
    """Per macrocell of a grid of ``dims``, one word (``march``'s ``macro``): how many
    macrocells away (the largest of the axes' differences, at most ``FAR``) the
    nearest with ``seen`` 1 is, the levels whose data reaches it (``firsts`` to
    ``lasts``, i32; a sampler of one level gives 0 and 0), and where its divided cells
    are (``divided``, -1 where not divided)."""
    gx, gy, gz = dims
    count = len(seen)
    stop = int(lasts.max()) + 1 if len(lasts) else 0
    if stop > LEVELS:
        raise ValueError(f"the volume renderer packs at most {LEVELS} levels into a "
                         f"macrocell's word; this volume has {stop}")
    divided = np.asarray(divided, np.int32)
    if len(divided) and int(divided.max()) >= DIVIDED:
        raise ValueError(f"the volume renderer packs at most {DIVIDED} divided "
                         f"macrocells; this volume has {int(divided.max()) + 1}")
    distance = tack.empty((count,), tack.i32)
    _start(seen, int(FAR), distance)
    a = tack.empty((count,), tack.i32)
    b = tack.empty((count,), tack.i32)
    for _ in range(int(FAR)):
        _nearest(distance, 1, gx, a)
        _nearest(a, gx, gy, b)
        _nearest(b, gx * gy, gz, a)
        _further(a, distance)
    out = tack.empty((count,), tack.i32)
    _pack(distance, firsts, lasts, tack.asarray(divided, tack.i32), out)
    return out


@tack.kernel
def _nearest_sub(src, along, shift, out):
    """Along one axis (``along`` 0, 1 or 2) of each divided macrocell: the least of each
    cell and its two neighbours, a neighbour in another macrocell counting as 0."""
    for n in range(src.shape[0]):
        stride = 1 << (along * shift)
        c = (tack.i32(n) >> (along * shift)) & ((1 << shift) - 1)
        least = src[n]
        if c > 0:
            least = min(least, src[n - stride])
        else:
            least = 0
        if c < (1 << shift) - 1:
            least = min(least, src[n + stride])
        else:
            least = 0
        out[n] = least


def sub_away(sub, table, lo, hi):
    """Per cell of the divided macrocells (``sub``: ``lows``, ``highs`` and ``shift``):
    0 where the transfer function ``table`` over ``[lo, hi]`` can show it, else how many
    cells away, within its macrocell, the nearest it can show is, the macrocell's faces
    counting as one."""
    seen = visible(sub["lows"], sub["highs"], table, lo, hi)
    count = len(seen)
    far = 1 << max(sub["shift"] - 1, 0)
    away = tack.empty((count,), tack.i32)
    _start(seen, far, away)
    a = tack.empty((count,), tack.i32)
    b = tack.empty((count,), tack.i32)
    for _ in range(far):
        _nearest_sub(away, 0, sub["shift"], a)
        _nearest_sub(a, 1, sub["shift"], b)
        _nearest_sub(b, 2, sub["shift"], a)
        _further(a, away)
    return away
