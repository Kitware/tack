# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The march every volume renderer shares, and the empty space it skips.

A *sampler* is a device class with ``sample(p, first, stop, hint)``, which gives
``(value, size, valid, hint)``: the field's value at ``p``, the size of the data
there, which sets the step, 1 where any data reaches ``p`` (0 in empty space, which
shows nothing, whatever a value of 0 would), and the hint for the ray's next sample.
``first`` and ``stop`` are the levels whose data reaches ``p``'s macrocell (from its
word), which a sampler may use to sum fewer levels or ignore. ``hint`` is what the
sampler returned for the ray's last sample, -1 at its first: a mesh's sampler keeps
the cell it found there, where the next sample's cell mostly is; others return it
unchanged. ``march`` takes any sampler.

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

The rays (``_rays``, from ``ray_coefficients``) start on the near plane of a view (a 4 x 4 world-to-clip
matrix, depth 0 at the near plane and 1 at the far) and end where they leave the
volume's box or the far plane or, given a frame's depth buffer, at the surface
drawn there.
"""


import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan

__all__ = ["FragmentRecord", "macro_words", "march", "ray_coefficients", "sub_away", "visible"]

#: A ray stops once its opacity reaches this.
OPAQUE = tack.constant(0.99)
#: The farthest a macrocell's distance to a visible one is counted (6 bits).
FAR = tack.constant(60)
#: A word's level fields are 4 bits: the first level and one past the last, so at
#: most ``LEVELS`` levels; and its divided macrocell's place fills the bits above 14.
LEVELS = 15
DIVIDED = (1 << 17) - 1


def _table_range(lo, hi):
    """``[lo, hi]`` as the table spans it. A range of one value (a constant field's,
    by default) is widened about it, so that value takes the table's middle entry, in
    the march and in what can show alike: both divide by ``hi - lo``."""
    lo, hi = float(lo), float(hi)
    if hi < lo:
        raise ValueError(f"the table's range runs from lo to hi, not from {lo} to {hi}")
    if hi == lo:
        half = max(abs(lo), 1.0) * 1e-3
        lo, hi = lo - half, hi + half
    return lo, hi


def transfer_table(table):
    """``table`` as the march and ``visible`` read it: ``(n, 4)`` f32 RGBA, n at least
    2. One row is a constant transfer function, its row twice (interpolation reads two
    rows); none, or another shape, is refused."""
    table = np.ascontiguousarray(table, np.float32)
    if table.ndim != 2 or table.shape[1] != 4 or len(table) == 0:
        raise ValueError(f"a transfer table is (n, 4) RGBA rows, not {table.shape}")
    return np.repeat(table, 2, axis=0) if len(table) == 1 else table


@tack.func
def _transfer(tf, t):
    """The table ``tf`` (RGBA rows over [0, 1]) at ``t``, linearly interpolated."""
    n = tf.shape[0]                 # at least 2 (``transfer_table``)
    x = min(max(t, 0.0), 1.0) * tack.f32(n - 1)
    i = min(int(x), n - 2)
    f = x - tack.f32(i)
    return tf[i] * (1.0 - f) + tf[i + 1] * f


@tack.func
def _step_opacity(a, length):
    """The opacity of ``length`` units of a medium ``a`` opaque per unit,
    ``1 - (1 - a)^length``, without the cancellation that rounds a small step's to 0
    in f32: ``-expm1(length log1p(-a))``, the series where the optical depth is small
    and ``1 - exp`` beyond (one log and at most one exp a step), and 1 for an
    optically thick one."""
    out = 0.0
    if length > 0.0:
        out = 1.0
        # log(1 - a): by its series for a small a, where 1 - a rounds (to a^5,
        # within 2e-11); beyond, the log itself (no division, as log1p's would take).
        log_clear = -a * (1.0 + a * (0.5 + a * (1.0 / 3.0 + a * 0.25)))
        if a >= 0.01:
            log_clear = log(1.0 - a) if a < 1.0 else -1.0e30
        depth = max(length * log_clear, -100.0)
        if depth > -0.03:
            # -expm1 by its series where 1 - exp would cancel: to x^4, within 2e-10.
            out = -depth * (1.0 + depth * (0.5 + depth * (1.0 / 6.0 + depth * (1.0 / 24.0))))
        elif depth > -40.0:
            # Beyond an optical depth of 40 the transmittance (below 1e-17) is lost in
            # an f32 opacity.
            out = min(1.0 - exp(depth), 1.0)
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
def _cell(x, d, m):
    """The cell (``m`` wide) at ``x`` a ray of direction ``d`` is in: at a face, the one
    it enters (where a skip left it, on a face, after a rebase)."""
    u = x / m
    i = int(floor(u))
    if d < 0.0 and tack.f32(i) == u:
        i -= 1
    return i


@tack.func
def _leave(q, d, inv, lo, hi, m):
    """Where the ray ``q + t d`` leaves cells ``lo`` up to ``hi`` (``m`` wide) on one
    axis; never, for a ray parallel to the axis's faces (on one, it would leave at 0
    and creep on by the skip's epsilon to the step limit)."""
    face = tack.f32(lo) * m
    if d >= 0.0:
        face = tack.f32(hi) * m
    return 3.0e38 if d == 0.0 else (face - q) * inv


@tack.device_class
class FragmentRecord:
    """Each ray's fragments, recorded by the march (``ON``): the stretches it spends
    in the volume's data, each its ``near`` and ``far`` depth along the ray's line
    (the distance from the world's origin's projection, so every rank's renderer of a
    part of one scene gives the same depths) and its own RGBA over the stretch,
    premultiplied. A stretch ends where a sample finds no data, or where the ray
    skips space this volume's macrocells show empty, since another volume's data may
    be there.

    The fragments are slots of one pool of ``size``, which rays take as they open
    fragments (``used``, an atomic counter): ray ``k``'s ``count[k]`` slots are a
    chain from ``head[k]`` through ``link`` (-1 after the last, ``last[k]``). So the
    record holds what the rays made, not room for every ray (16 bytes a ray beside
    the slots). ``used`` goes on counting past ``size``: it is the frame's demand, and
    a march that ran out is marched again with that many (``VolumeRenderer``). A
    stretch that finds the pool spent joins the ray's last fragment, or is lost if the
    ray has none, counted in ``overflow``. ``inside`` keeps a ray's state from one
    launch to the next: 0 out of the data, 1 joined into its last fragment, 2 in its
    own, 3 in a stretch with no slot, -1 out with its last slot spare (a fragment let
    go because it showed nothing, written transparent: its next takes the slot).
    Where a launch stops a ray, ``miss_at`` keeps its last sample without data (-1
    none), and ``held_at`` and ``held_value`` its last with data (where its stretch
    began, -1 none, and its value), whose blend the ray's colours and its fragment's
    are kept without, for the next launch to blend again: a fragment's ends are found
    across launches as in one, so the rounds a frame is marched in do not change it
    (12 bytes a ray). ``ox, oy, oz`` is the renderer's sample origin, which the
    march's positions are relative to."""

    ON = 1

    def __init__(self, count, head, last, link, near, far, rgba, inside, miss_at, held_at,
                 held_value, used, overflow, size, ox, oy, oz):
        self.count, self.head, self.last, self.link = count, head, last, link
        self.near, self.far, self.rgba = near, far, rgba
        self.inside, self.miss_at, self.held_at = inside, miss_at, held_at
        self.held_value = held_value
        self.used, self.overflow = used, overflow
        self.size = int(size)
        self.ox, self.oy, self.oz = float(ox), float(oy), float(oz)

    @classmethod
    def made(cls, rays, origin, size=0):
        """A record for ``rays`` rays with a pool of ``size`` fragments, none recorded
        yet."""
        room = max(int(size), 1)
        return cls(tack.zeros((rays,), tack.i32), tack.full((rays,), -1, tack.i32),
                   tack.full((rays,), -1, tack.i32), tack.empty((room,), tack.i32),
                   tack.empty((room,), tack.f32), tack.empty((room,), tack.f32),
                   tack.empty((room,), tack.vec4(tack.f32)), tack.zeros((rays,), tack.i32),
                   tack.full((rays,), -1.0, tack.f32), tack.full((rays,), -1.0, tack.f32),
                   tack.empty((rays,), tack.f32), tack.zeros((1,), tack.i32),
                   tack.zeros((1,), tack.i32), size, *origin)

    @property
    def demand(self):
        """The slots the march asked for: its fragments, had the pool been enough."""
        return int(self.used.numpy()[0])


@tack.device_class
class _NoRecord(FragmentRecord):
    """No fragments: the march's recording compiles away."""

    ON = 0


_no_records = {}


def _no_record():
    """A ``_NoRecord`` on the default device, kept."""
    device = tack.get_default_device()
    if device not in _no_records:
        one = tack.zeros((1,), tack.i32)
        real = tack.zeros((1,), tack.f32)
        _no_records[device] = _NoRecord(one, one, one, one, real, real,
                                        tack.zeros((1,), tack.vec4(tack.f32)), one, real, real,
                                        real, one, one, 0, 0.0, 0.0, 0.0)
    return _no_records[device]


@tack.func
def _depth_along(rec, p, d):
    # How far along the ray's line ``p`` is, in world units from the origin's
    # projection: the same depth for the same point on every rank.
    w = tack.vec3(p[0] + rec.ox, p[1] + rec.oy, p[2] + rec.oz)
    return (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / sqrt(d[0] * d[0] + d[1] * d[1]
                                                           + d[2] * d[2])


#: Halvings that find where a ray enters or leaves a volume's data between two samples.
_BISECT = tack.constant(5)


@tack.func
def _boundary(sampler, p0, d, held, empty, first, stop, hint):
    # Where the data ends between ``held`` (a sample with data) and ``empty`` (one
    # without), to 1/32 of the gap: the samples between halve it.
    a = held
    b = empty
    for _ in range(_BISECT):
        m = 0.5 * (a + b)
        value, size, data, ignored = sampler.sample(p0 + d * m, first, stop, hint)
        if data == 1:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


@tack.func
def _close(rec, k, slot, inside, r, g, b, a, near, far):
    # A ray's open fragment written; let go where it is its own and shows nothing,
    # written transparent with its slot left for the ray's next (-1). The state after.
    after = 0
    if inside == 1 or inside == 2:
        rec.rgba[slot] = tack.vec4(r, g, b, a)
        rec.near[slot] = near
        rec.far[slot] = far
        if inside == 2 and a <= 0.0:
            after = -1
    return after


@tack.func
def _opened(rec, k, inside):
    # A slot for a ray's new fragment: its spare one, else the pool's next, chained
    # after its last; -1 where the pool is spent.
    slot = -1
    if inside == -1:
        slot = rec.last[k]
    else:
        asked = tack.atomic_add(rec.used, 0, 1)
        if asked < rec.size:
            slot = asked
            count = rec.count[k]
            if count == 0:
                rec.head[k] = slot
            else:
                rec.link[rec.last[k]] = slot
            rec.link[slot] = -1
            rec.last[k] = slot
            rec.count[k] = count + 1
    return slot


def march(sampler, starts, dirs, ts, tmaxs, colors, hints, steps_taken, fresh_rays, active,
          n, tf, macro, lo, hi, factor, min_step, unit, gx, gy, gz, ox, oy, oz, mx, my, mz,
          skip, jitter, width, near, shift, most, budget, truncated, record=None, base=0):
    """Marches rays on through the volume, at most ``budget`` steps each.

    Each ray steps ``factor`` times the size ``sampler.sample`` gives, at
    least ``min_step``, sampled at each step's start. A ray leaves a block of
    hidden macrocells in one step, ``skip`` past its face. A ray's state is
    read at the start and written at the end, so a march that stops a ray
    after ``budget`` steps goes on from there in the next: a render's
    launches are bounded, and it can be given up between them.

    Parameters
    ----------
    sampler : device class
        The sampler, with ``sample(p, first, stop, hint)``.
    starts : tack.Array
        Each ray's entry point (3-vectors); moved on, with ``ts`` and
        ``tmaxs``, where a long ray is measured again from a point along it.
    dirs : tack.Array
        Each ray's direction (3-vectors).
    ts : tack.Array
        Where each ray is along it (0 at its start); written.
    tmaxs : tack.Array
        Where each ray's march ends along it.
    colors : tack.Array
        Each ray's RGBA so far (4-vectors, zero at its start), premultiplied;
        written.
    hints : tack.Array
        Each ray's hint for its next sample (i32, -1 at its start); written.
    steps_taken : tack.Array
        Each ray's steps so far, skips included (i32); written.
    fresh_rays : tack.Array
        1 where a ray's next step is its first, or its first back in what can
        show, which jitter shortens (i32, 1 at its start); written.
    active : tack.Array
        The rays to march (i32 indices of the arrays above), the first ``n``.
    n : int
        How many of ``active`` to march.
    tf : tack.Array
        The transfer function's RGBA table (4-vectors) over ``[lo, hi]``.
    macro : tack.Array
        The macrocells' words (``macro_words``).
    lo : float
        The value the table's first entry is at.
    hi : float
        The value the table's last entry is at.
    factor : float
        The step as a multiple of the size the sampler gives.
    min_step : float
        The shortest step.
    unit : float
        The length opacity is given per.
    gx, gy, gz : int
        The macrocell grid's cells along each axis.
    ox, oy, oz : float
        The macrocell grid's origin.
    mx, my, mz : float
        A macrocell's width along each axis.
    skip : float
        How far past a hidden block's face a ray lands.
    jitter : float
        From 0 to 1: how much each ray's first step is shortened by its
        pixel's hash.
    width : int
        The picture's width, so pixel ``k`` is ``(k % width, k // width)``.
    near : tack.Array
        The blocks of a divided macrocell's cells that can be skipped
        (``sub_away``).
    shift : int
        The division level asked of ``near``, or -1 not to ask.
    most : int
        The most steps a ray takes, skips included.
    budget : int
        The most steps a ray takes in this march (``most`` for the whole ray).
    truncated : tack.Array
        A one-element ``i32`` counter of the rays stopped by ``most`` before
        their end, still not opaque.
    record : FragmentRecord, optional
        Where each ray's fragments are recorded (``FragmentRecord.made``), for
        a compositor that interleaves several volumes' stretches along a ray; by
        default none.
    base : int, optional
        The picture's pixel of the rays' first (by default 0): the rays are a tile
        of it, ray ``k`` pixel ``base + k``, for the jitter and the record.

    Notes
    -----
    The renderer makes ``most`` enough for the whole volume at the smallest
    step.
    """
    _marching(sampler, starts, dirs, ts, tmaxs, colors, hints, steps_taken, fresh_rays,
              active, n, tf, macro, lo, hi, factor, min_step, unit, gx, gy, gz, ox, oy, oz,
              mx, my, mz, skip, jitter, width, near, shift, most, budget, truncated,
              _no_record() if record is None else record, int(base))


@tack.kernel
def _marching(sampler, starts, dirs, ts, tmaxs, colors, hints, steps_taken, fresh_rays,
              active, n, tf, macro, lo, hi, factor, min_step, unit, gx, gy, gz, ox, oy, oz,
              mx, my, mz, skip, jitter, width, near, shift, most, budget, truncated, rec,
              base):
    # ``march``, recording fragments in ``rec`` where its ``ON`` says so; ray ``k``
    # is the picture's pixel ``base + k`` (``kr``), which the record is indexed by.
    for i in range(n):
        k = active[i]
        kr = k + base
        p0 = starts[k]
        d = dirs[k]
        ix = _safe_inverse(d[0])
        iy = _safe_inverse(d[1])
        iz = _safe_inverse(d[2])
        qx = p0[0] - ox
        qy = p0[1] - oy
        qz = p0[2] - oz
        t = ts[k]
        t1 = tmaxs[k]
        so_far = colors[k]
        r = so_far[0]
        g = so_far[1]
        b = so_far[2]
        a = so_far[3]
        steps = steps_taken[k]
        limit = min(steps + budget, most)
        pixel = tack.i32(kr)
        offset = jitter * _jitter(pixel % width, pixel // width)
        fresh = fresh_rays[k]
        scale = 1.0 / (hi - lo)
        first = 0
        stop = 0
        hint = hints[k]
        # The open fragment, where fragments are recorded.
        inside = 0
        slot = 0
        fr = tack.f32(0.0)
        fg = tack.f32(0.0)
        fb = tack.f32(0.0)
        fa = tack.f32(0.0)
        fnear = tack.f32(0.0)
        ffar = tack.f32(0.0)
        # A fragment's ends are found between samples: the last sample without data
        # (-1 none since), and the last with, the colours before it was blended in,
        # its colour and where its stretch began, to blend it again over the stretch
        # up to where the data ended.
        miss_t = tack.f32(-1.0)
        held = 0
        start_t = tack.f32(0.0)
        held_v = tack.f32(0.0)
        held_c = tack.vec4(0.0)
        pr = tack.f32(0.0)
        pg = tack.f32(0.0)
        pb = tack.f32(0.0)
        pa = tack.f32(0.0)
        qr = tack.f32(0.0)
        qg = tack.f32(0.0)
        qb = tack.f32(0.0)
        qa = tack.f32(0.0)
        if rec.ON == 1:
            inside = rec.inside[kr]
            if inside == 1 or inside == 2:
                slot = rec.last[kr]
                kept_c = rec.rgba[slot]
                fr = kept_c[0]
                fg = kept_c[1]
                fb = kept_c[2]
                fa = kept_c[3]
                fnear = rec.near[slot]
                ffar = rec.far[slot]
            miss_t = rec.miss_at[kr]
            if rec.held_at[kr] >= 0.0:
                # The last launch stopped the ray just after a sample with data: its
                # stretch blended here, as one launch would have, its colours before
                # it kept for blending it again where the data ends.
                held = 1
                start_t = rec.held_at[kr]
                held_v = rec.held_value[kr]
                held_c = _transfer(tf, (held_v - lo) * scale)
                pr = r
                pg = g
                pb = b
                pa = a
                qr = fr
                qg = fg
                qb = fb
                qa = fa
                if held_c[3] > 0.0:
                    alpha = _step_opacity(held_c[3], max(min(t, t1) - start_t, 0.0) / unit)
                    w = (1.0 - a) * alpha
                    r += w * held_c[0]
                    g += w * held_c[1]
                    b += w * held_c[2]
                    a += w
                    fw = (1.0 - fa) * alpha
                    fr += fw * held_c[0]
                    fg += fw * held_c[1]
                    fb += fw * held_c[2]
                    fa += fw
        while t < t1 and steps < limit:
            # On to the next point that can show. A loop of its own: the threads of a
            # GPU's group run in step, and this way they sample together, where one
            # skipping while another samples would make each wait for the other.
            seeking = 1
            while seeking == 1 and t < t1 and steps < limit:
                steps += 1
                mi = min(max(_cell(qx + d[0] * t, d[0], mx), 0), gx - 1)
                mj = min(max(_cell(qy + d[1] * t, d[1], my), 0), gy - 1)
                mk = min(max(_cell(qz + d[2] * t, d[2], mz), 0), gz - 1)
                word = macro[mi + gx * (mj + gy * mk)]
                away = word & 63
                if away > 0:
                    reach = away - 1
                    ex = _leave(qx, d[0], ix, mi - reach, mi + reach + 1, mx)
                    ey = _leave(qy, d[1], iy, mj - reach, mj + reach + 1, my)
                    ez = _leave(qz, d[2], iz, mk - reach, mk + reach + 1, mz)
                    out_at = max(min(ex, ey, ez), t)
                    if out_at + skip <= out_at:
                        # Far along the ray the skip rounds away (a clear block 2^20
                        # cells long ran the step limit out): start again from the
                        # face, the distance left from there.
                        p0 = p0 + d * out_at
                        qx = p0[0] - ox
                        qy = p0[1] - oy
                        qz = p0[2] - oz
                        t1 = t1 - out_at
                        out_at = 0.0
                    t = out_at + skip
                    fresh = 1
                    miss_t = -1.0
                    held = 0
                    if rec.ON == 1 and inside > 0:
                        # Space this volume shows empty: another's data may be there.
                        inside = _close(rec, kr, slot, inside, fr, fg, fb, fa, fnear, ffar)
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
                        si = min(max(_cell(cx + d[0] * t, d[0], wx), 0), across - 1)
                        sj = min(max(_cell(cy + d[1] * t, d[1], wy), 0), across - 1)
                        sk = min(max(_cell(cz + d[2] * t, d[2], wz), 0), across - 1)
                        hides = near[(sub << (3 * shift)) + si + (sj << shift)
                                     + (sk << (2 * shift))]
                        if hides > 0:
                            reach = hides - 1
                            ex = _leave(cx, d[0], ix, si - reach, si + reach + 1, wx)
                            ey = _leave(cy, d[1], iy, sj - reach, sj + reach + 1, wy)
                            ez = _leave(cz, d[2], iz, sk - reach, sk + reach + 1, wz)
                            out_at = max(min(ex, ey, ez), t)
                            if out_at + skip <= out_at:
                                p0 = p0 + d * out_at
                                qx = p0[0] - ox
                                qy = p0[1] - oy
                                qz = p0[2] - oz
                                t1 = t1 - out_at
                                out_at = 0.0
                            t = out_at + skip
                            fresh = 1
                            seeking = 1
                            miss_t = -1.0
                            held = 0
                            if rec.ON == 1 and inside > 0:
                                inside = _close(rec, kr, slot, inside, fr, fg, fb, fa,
                                                fnear, ffar)
            if seeking == 0:
                value, size, data, hint = sampler.sample(p0 + d * t, first, stop, hint)
                h = max(factor * size, min_step)
                if t + h <= t:
                    # A step that would not advance: on from here, as after a skip.
                    p0 = p0 + d * t
                    qx = p0[0] - ox
                    qy = p0[1] - oy
                    qz = p0[2] - oz
                    t1 = t1 - t
                    t = 0.0
                    miss_t = -1.0
                    held = 0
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
                if rec.ON == 1:
                    if data == 1:
                        begin = t
                        if inside <= 0 and miss_t >= 0.0:
                            # The data began between the last sample without it and
                            # this one, which stands for the stretch from there: the
                            # rank whose data the ray left ends its fragment there too.
                            begin = _boundary(sampler, p0, d, t, miss_t, first, stop, hint)
                            stretch = max(min(nt, t1) - begin, 0.0)
                        if inside <= 0:
                            fr = 0.0
                            fg = 0.0
                            fb = 0.0
                            fa = 0.0
                            fnear = _depth_along(rec, p0 + d * begin, d)
                            slot = _opened(rec, kr, inside)
                            if slot >= 0:
                                inside = 2
                            elif rec.count[kr] > 0:
                                # The pool spent: on in the ray's last, counted.
                                tack.atomic_add(rec.overflow, 0, 1)
                                slot = rec.last[kr]
                                inside = 1
                                kept_c = rec.rgba[slot]
                                fr = kept_c[0]
                                fg = kept_c[1]
                                fb = kept_c[2]
                                fa = kept_c[3]
                                fnear = rec.near[slot]
                            else:
                                tack.atomic_add(rec.overflow, 0, 1)
                                inside = 3
                        ffar = _depth_along(rec, p0 + d * min(nt, t1), d)
                        miss_t = -1.0
                        held = 1
                        start_t = begin
                        held_v = value
                        held_c = c
                        pr = r
                        pg = g
                        pb = b
                        pa = a
                        qr = fr
                        qg = fg
                        qb = fb
                        qa = fa
                    else:
                        if inside > 0:
                            if held == 1:
                                # The last sample's stretch ran past the data's end:
                                # blended again up to it.
                                end = _boundary(sampler, p0, d, start_t, t, first, stop,
                                                hint)
                                r = pr
                                g = pg
                                b = pb
                                a = pa
                                fr = qr
                                fg = qg
                                fb = qb
                                fa = qa
                                if held_c[3] > 0.0:
                                    again = _step_opacity(held_c[3],
                                                          max(end - start_t, 0.0) / unit)
                                    w = (1.0 - a) * again
                                    r += w * held_c[0]
                                    g += w * held_c[1]
                                    b += w * held_c[2]
                                    a += w
                                    fw = (1.0 - fa) * again
                                    fr += fw * held_c[0]
                                    fg += fw * held_c[1]
                                    fb += fw * held_c[2]
                                    fa += fw
                                ffar = _depth_along(rec, p0 + d * end, d)
                            inside = _close(rec, kr, slot, inside, fr, fg, fb, fa, fnear,
                                            ffar)
                        miss_t = t
                        held = 0
                if data == 1 and c[3] > 0.0:
                    alpha = _step_opacity(c[3], stretch / unit)
                    w = (1.0 - a) * alpha
                    r += w * c[0]
                    g += w * c[1]
                    b += w * c[2]
                    a += w
                    if rec.ON == 1:
                        fw = (1.0 - fa) * alpha
                        fr += fw * c[0]
                        fg += fw * c[1]
                        fb += fw * c[2]
                        fa += fw
                    if a >= OPAQUE:
                        break
                t = nt
        if t < t1 and a < OPAQUE and steps >= most:
            tack.atomic_add(truncated, 0, 1)
        if rec.ON == 1:
            if held == 1 and t < t1 and a < OPAQUE and steps < most:
                # Stopped by the launch's budget just after a sample with data: kept
                # without its blend, which the next launch makes again.
                rec.held_at[kr] = start_t
                rec.held_value[kr] = held_v
                r = pr
                g = pg
                b = pb
                a = pa
                fr = qr
                fg = qg
                fb = qb
                fa = qa
            else:
                rec.held_at[kr] = -1.0
            rec.miss_at[kr] = miss_t
            if inside == 1 or inside == 2:
                # Open still (the ray goes on next launch), or ended: written either way.
                rec.rgba[slot] = tack.vec4(fr, fg, fb, fa)
                rec.near[slot] = fnear
                rec.far[slot] = ffar
            rec.inside[kr] = inside
        starts[k] = p0
        ts[k] = t
        tmaxs[k] = t1
        colors[k] = tack.vec4(r, g, b, a)
        hints[k] = hint
        steps_taken[k] = steps
        fresh_rays[k] = fresh


@tack.kernel
def _going(ts, tmaxs, colors, steps_taken, active, n, most, flags):
    """1 for each of the first ``n`` rays of ``active`` a march left short of its end,
    neither opaque nor out of steps."""
    for i in range(n):
        k = active[i]
        flags[i] = 0
        if ts[k] < tmaxs[k] and colors[k][3] < OPAQUE and steps_taken[k] < most:
            flags[i] = 1


@tack.kernel
def _kept(active, flags, places, n, out):
    for i in range(n):
        if flags[i] == 1:
            out[places[i]] = active[i]


def going_on(ts, tmaxs, colors, steps_taken, active, n, most):
    """The rays of ``active``'s first ``n`` a march left short of their end, in
    order: ``(rays, count)``, ``rays`` a new array."""
    flags = tack.empty((max(n, 1),), tack.i32)
    places = tack.empty((max(n, 1),), tack.i32)
    _going(ts, tmaxs, colors, steps_taken, active, n, int(most), flags)
    count = int(exclusive_scan(flags, places, n))
    rays = tack.empty((max(count, 1),), tack.i32)
    if count:
        _kept(active, flags, places, n, rays)
    return rays, count


# -- the rays ---------------------------------------------------------------------------


def ray_coefficients(view, box, sample_origin=(0.0, 0.0, 0.0), cut_to=None):
    """What ``_rays`` needs of ``view`` (a world-to-clip matrix) to find each pixel's
    ray in f32 without losing it, worked out once a view in f64: 81 f32 values, and
    the box the rays are cut to (``cut_to``, ``box`` by default) less O.

    O is the centre of the box the rays are cut to: the lengths are differences of
    points near it, so a region keeps its length however far the volume's empty
    extent reaches (centred on a volume reaching z = 2^20, a slice 0.05 deep read
    0.293 for 0.426). A face no ray of the view crosses (one an orthographic view
    runs along, or one through a perspective camera) is not decided about O, which
    differs between two regions sharing it, nor by a slab division a ray found
    parallel picks a tiny slope for, but by the sign of the face's own plane at the
    near plane or the ray's direction (57-80): worked out here in f64 from the view
    alone, the same for every region, so two regions agree on which draws a ray on
    their face.

    The rays are measured from O. A pixel's ray meets the plane
    of O's depth at Q, and Q - O, the ray's direction, and its points on the near and
    far planes and at a depth are each a ratio of two functions linear in the pixel's
    normalized coordinates (x, y), whose coefficients come from the inverse view here,
    combined in f64: the cancellations that lost a ray in f32 (a far plane at 10^7, a
    camera 10^8 away) happen here instead. Layout (each vector's constant, x and y
    coefficients, 3 values each; each scalar's constant, x and y):

    - 0-8: Q - O times its denominator; 9-11 the denominator;
    - 12-20: the direction (along increasing depth), to be normalized;
    - 21-29: the near-plane point less O, times its denominator; 30-32 the denominator;
    - 33-35, 36: the far-plane point's constants (its x and y terms are the near's);
    - 37-39, 40: what a depth z adds to the near-plane point's numerator and
      denominator, per unit z;
    - 41-43: O less ``sample_origin``, the frame the march samples in (a renderer's
      lattice origin: the starts are then small however far the volume is
      translated);
    - 44-52, 53-55: the near-plane terms again for a reference depth ``zr``, rounded
      to f32 first, numerator (less O) and denominator; 56: ``zr``. A depth from the
      frame is unprojected relative to it: the depth buffer's f32 values differ from
      it by little, where from 0 the cancellation lost the surface (with the camera
      at 1000, 0.337 opacity for 0.263);
    - 57-80: per axis and face (lower, then upper; x, then y, then z), for a face no
      ray of the view crosses, what decides the side of it each whole ray is on, and a
      flag (``_faces``): the ray direction's component across a face through a
      perspective eye (2), or an orthographic view's face plane at the near plane
      (1; over 30-32's denominator, positive in front of the camera); 0 where rays
      cross the face."""
    m = np.linalg.inv(np.asarray(view, np.float64))
    n, w = m[:3], m[3]
    cut = np.asarray(box if cut_to is None else cut_to, np.float64)
    o = (cut[0::2] + cut[1::2]) / 2
    clip = np.asarray(view, np.float64) @ np.append(o, 1.0)
    z = clip[2] / clip[3] if clip[3] > 0.0 else 0.5
    z = float(np.clip(z, 0.0, 1.0)) if np.isfinite(z) else 0.5
    num0 = n[:, 2] * z + n[:, 3]                 # the numerator's constant at depth z
    den0 = w[2] * z + w[3]
    out = np.zeros(81, np.float64)
    out[0:3] = num0 - o * den0
    out[3:6] = n[:, 0] - o * w[0]
    out[6:9] = n[:, 1] - o * w[1]
    out[9:12] = (den0, w[0], w[1])
    # d/dz of the point, times the denominator squared (positive): along the ray.
    out[12:15] = n[:, 2] * den0 - num0 * w[2]
    out[15:18] = n[:, 2] * w[0] - n[:, 0] * w[2]
    out[18:21] = n[:, 2] * w[1] - n[:, 1] * w[2]
    out[21:24] = n[:, 3] - o * w[3]
    out[24:27] = n[:, 0] - o * w[0]
    out[27:30] = n[:, 1] - o * w[1]
    out[30:33] = (w[3], w[0], w[1])
    out[33:36] = n[:, 2] + n[:, 3] - o * (w[2] + w[3])
    out[36] = w[2] + w[3]
    out[37:40] = n[:, 2] - o * w[2]
    out[40] = w[2]
    out[41:44] = o - np.asarray(sample_origin, np.float64)
    zr = float(np.float32(z))
    wr = w[3] + zr * w[2]
    out[44:47] = n[:, 3] + zr * n[:, 2] - o * wr
    out[47:53] = out[3:9]
    out[53:56] = (wr, w[0], w[1])
    out[56] = zr
    out[57:81] = _faces(view, cut, n, w, out[12:15])
    return out.astype(np.float32), tuple(float(v) for v in
                                         np.ravel(np.subtract(cut.reshape(3, 2),
                                                              o[:, None])))


def _cross_exact(u, v):
    """``u x v`` with each component within its rounding (``|u_j v_k| + |u_k v_j|``)
    of 0 made 0."""
    out = np.cross(u, v)
    au, av = np.abs(u), np.abs(v)
    bound = au[[1, 2, 0]] * av[[2, 0, 1]] + au[[2, 0, 1]] * av[[1, 2, 0]]
    out[np.abs(out) <= 8 * np.finfo(np.float64).eps * bound] = 0.0
    return out


def _faces(view, cut, n, w, centre):
    """``ray_coefficients``' 57-80: per face of ``cut`` three coefficients over the
    pixel's (1, x, y) and a flag.

    - 2: a perspective view's eye is on the face (``eye`` from the view's x, y and w
      rows, without the inverse, within that coordinate's rounding): every ray runs
      on one side of it or along it, and
      the coefficients are the ray direction's component across it, from those rows
      too: a pixel's ray is where ``(A_x - x A_w) . p`` and ``(A_y - y A_w) . p`` are 0,
      along ``(A_x - x A_w) x (A_y - y A_w)``, linear in x and y and free of the
      view's translation (a camera moved 1000 and tilted lost it to the inverse's
      rounding, and two regions both drew a ray on their face).
    - 1: an orthographic view runs along the face (its direction's component across
      it is 0): the coefficients are the face's plane ``N_a - F W`` at the near plane,
      each within its operands' rounding of 0 made 0 (a ray on a face moved 10 from
      the origin kept a constant of -1.4e-14).
    - 0: rays cross the face; the slab division decides."""
    a = np.asarray(view, np.float64)
    rx, ry, rw = a[0, :3], a[1, :3], a[3, :3]
    eps = np.finfo(np.float64).eps
    out = np.zeros(24, np.float64)
    perspective = bool(np.any(rw != 0.0))
    if perspective:
        rows, shift = a[[0, 1, 3], :3], -a[[0, 1, 3], 3]
        eye = np.linalg.solve(rows, shift)
        # Each coordinate's own rounding, propagated through the solve: one bound for
        # every axis let a translation of 10^6 along y take eyes half a 1e-6 cell
        # either side of an x face for on it.
        error = 16 * eps * (np.abs(np.linalg.inv(rows)) @ (np.abs(rows) @ np.abs(eye)
                                                          + np.abs(shift)))
        across = np.array([_cross_exact(rx, ry), _cross_exact(ry, rw), _cross_exact(rw, rx)])
        if float(across[0] @ centre) < 0.0:      # along increasing depth
            across = -across
    else:
        along = _cross_exact(rx, ry)
    for axis in range(3):
        for side in range(2):
            face = cut[2 * axis + side]
            at = 8 * axis + 4 * side
            if perspective:
                if abs(eye[axis] - face) <= error[axis] + 4 * eps * abs(face):
                    out[at:at + 3] = across[:, axis]
                    out[at + 3] = 2.0
            elif along[axis] == 0.0:
                plane = n[axis] - face * w           # over (x, y, z, 1), in f64
                bound = 64 * eps * (np.abs(n[axis]) + abs(face) * np.abs(w))
                plane[np.abs(plane) <= bound] = 0.0
                out[at:at + 3] = (plane[3], plane[0], plane[1])
                out[at + 3] = 1.0
    return out


@tack.func
def _linear3(c, at, x, y):
    """``c[at:at+3] + x c[at+3:at+6] + y c[at+6:at+9]``."""
    return tack.vec3(c[at] + x * c[at + 3] + y * c[at + 6],
                     c[at + 1] + x * c[at + 4] + y * c[at + 7],
                     c[at + 2] + x * c[at + 5] + y * c[at + 8])


@tack.func
def _slab(p, d, lo, hi, open_upper, lo_whole, past_lo, hi_whole, past_hi):
    """Where the ray ``p + t d`` crosses the planes ``lo`` and ``hi`` of one axis: the
    nearer and the farther ``t``. A ray parallel to them is not limited on this axis
    where it runs between them or on one (an orthographic ray along a face), and
    misses where it runs outside, or on ``hi`` where ``open_upper`` is not 0: a
    region's upper face inside the volume belongs to the region beyond it, so a ray on
    a face two regions share is drawn once. A face no ray of the view crosses
    (``lo_whole``, ``hi_whole``) is decided by the sign of its plane at the ray
    (``past_lo``, ``past_hi``, from ``ray_coefficients``, the same in every region
    sharing it) for the whole ray, rather than by a division a ray found parallel
    picks a tiny slope for."""
    enter = -3.0e38
    leave = 3.0e38
    miss = 0
    if lo_whole != 0:
        if past_lo < 0.0:
            miss = 1
    elif d > 0.0:
        enter = (lo - p) / d
    elif d < 0.0:
        leave = (lo - p) / d
    elif p < lo:
        miss = 1
    if hi_whole != 0:
        if past_hi > 0.0 or (open_upper != 0 and past_hi == 0.0):
            miss = 1
    elif d > 0.0:
        leave = min(leave, (hi - p) / d)
    elif d < 0.0:
        enter = max(enter, (hi - p) / d)
    elif p > hi or (open_upper != 0 and p == hi):
        miss = 1
    if miss == 1:
        enter = 3.0e38
        leave = -3.0e38
    return enter, leave


@tack.func
def _face(c, at, x, y, side):
    """Which side of a face no ray crosses the pixel ``(x, y)``'s ray is on (positive
    past it): ``c[at] + x c[at+1] + y c[at+2]``, a plane's value times ``side``, the sign
    of its denominator (``_faces``' flag 1), or a direction's component as it is (2)."""
    v = c[at] + x * c[at + 1] + y * c[at + 2]
    return v * side if c[at + 3] == 1.0 else v


@tack.kernel
def _rays(c, depth, ends, w, h, x0, x1, y0, y1, z0, z1, open_upper, starts, dirs, lengths,
          base):
    """Each pixel's ray (row 0 at the top) from ``ray_coefficients``' ``c``: where it
    enters what it sees of the box (``x0`` to ``z1``, less O), past the near plane, its
    unit direction, and how far it runs from there: to where it leaves the box, the far
    plane or (``ends`` 1) the frame's ``depth`` there (0 the near plane, 1 the far),
    whichever comes first; 0 for a ray that sees none of it. Everything is measured
    from O, so the subtractions are of points near the box, wherever the camera is.
    ``open_upper`` has bit ``a`` set where the box's upper face on axis ``a`` is a
    region's, inside the volume, not the volume's own (``_slab``). Ray ``k`` is pixel
    ``base + k``: a tile of the picture's rays."""
    for k in range(starts.shape[0]):
        p = k + base
        x = (tack.f32(p % w) + 0.5) / tack.f32(w) * 2.0 - 1.0
        y = 1.0 - (tack.f32(p // w) + 0.5) / tack.f32(h) * 2.0
        q = _linear3(c, 0, x, y) / (c[9] + x * c[10] + y * c[11])
        d = _linear3(c, 12, x, y)
        d = d / sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        nw = c[30] + x * c[31] + y * c[32]
        near_point = _linear3(c, 21, x, y) / nw
        t_in = (near_point - q).dot(d)
        fw = c[36] + x * c[31] + y * c[32]
        t_out = 3.0e38
        if fw > 0.0:
            far_point = tack.vec3(c[33] + x * c[24] + y * c[27], c[34] + x * c[25] + y * c[28],
                                  c[35] + x * c[26] + y * c[29]) / fw
            t_out = (far_point - q).dot(d)
        if ends == 1:
            z = depth[p]
            if z < 1.0:                 # at 1 the far plane is the limit already
                dz = z - c[56]
                surface = (_linear3(c, 44, x, y) + tack.vec3(c[37], c[38], c[39]) * dz) / (
                    c[53] + x * c[54] + y * c[55] + c[40] * dz)
                t_out = min(t_out, (surface - q).dot(d))
        # The side of each face no ray crosses this pixel's ray is on: the same numbers
        # in every region sharing a face.
        side = 1.0 if nw > 0.0 else -1.0
        ax, bx = _slab(q[0], d[0], x0, x1, open_upper & 1, c[60], _face(c, 57, x, y, side),
                       c[64], _face(c, 61, x, y, side))
        ay, by = _slab(q[1], d[1], y0, y1, open_upper & 2, c[68], _face(c, 65, x, y, side),
                       c[72], _face(c, 69, x, y, side))
        az, bz = _slab(q[2], d[2], z0, z1, open_upper & 4, c[76], _face(c, 73, x, y, side),
                       c[80], _face(c, 77, x, y, side))
        t_in = max(t_in, ax, ay, az)
        t_out = min(t_out, bx, by, bz)
        run = 0.0
        entry = q
        if t_out - t_in > 0.0:
            run = t_out - t_in
            entry = q + d * t_in
        starts[k] = tack.vec3(c[41], c[42], c[43]) + entry
        dirs[k] = d
        lengths[k] = run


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


@tack.kernel
def _placed(tile, picture, base):
    # A tile of rays' colours into the picture, from pixel ``base``.
    for k in range(tile.shape[0]):
        picture[base + k] = tile[k]
