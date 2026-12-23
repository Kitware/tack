# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Volume renderers: a sampler, its macrocells, and the march that draws them.

``VolumeRenderer`` holds what every volume renders from (a sampler with
``sample(p, first, stop, hint)``, its bounds, its finest cell, its macrocells and their
value and level ranges) and ``render`` draws a picture of it. ``AMRRenderer`` makes
those from an ``AMRDataSet``'s cell field.

A view is a 4 x 4 world-to-clip matrix (NumPy, row major), with depth 0 at the near
plane and 1 at the far, as WebGPU's and Direct3D's: ``perspective`` makes one from a
camera's position, and ``vtk_view`` from a ``vtkCamera``. A picture is
premultiplied RGBA, row 0 at the top, to blend over a frame drawn with the same view
(``blend``; ``render_over`` blends on the device).
"""

import copy
import time
import warnings

import numpy as np

import tack
from tack.rendering._amr import _macro_grid, _sub_grids, amr_tents
from tack.rendering._march import (
    _placed,
    _rays,
    _table_range,
    going_on,
    macro_words,
    march,
    ray_coefficients,
    sub_away,
    transfer_table,
    visible,
)

#: The first round's budget, in steps a ray, where ``render`` is given none and the
#: renderer has not yet measured a round.
_FIRST_BUDGET = 8
#: The milliseconds a round's launch aims at by default.
ROUND_MS = 50.0
#: How often, in milliseconds, ``render`` calls ``progress`` by default.
PROGRESS_MS = 250.0
#: The most cells a proxy for moving frames holds by default (about 128 cubed).
PROXY_CELLS = 2 ** 21

__all__ = ["AMRRenderer", "VolumeRenderer", "blend", "perspective", "vtk_table", "vtk_view"]


def perspective(position, focal_point, view_up, view_angle, aspect, near, far):
    """Computes the world-to-clip matrix of a perspective camera.

    VTK's camera of the same settings gives the same matrix (``vtk_view``).

    Parameters
    ----------
    position : array_like
        The camera's position, three coordinates.
    focal_point : array_like
        The point the camera looks at.
    view_up : array_like
        The direction that is up in the picture.
    view_angle : float
        The vertical field of view, in degrees.
    aspect : float
        The viewport's width over its height.
    near : float
        Distance from the camera to the near clipping plane.
    far : float
        Distance from the camera to the far clipping plane.

    Returns
    -------
    numpy.ndarray
        The ``(4, 4)`` f64 matrix, depth 0 at ``near`` and 1 at ``far``.
    """
    eye = np.asarray(position, np.float64)
    forward = np.asarray(focal_point, np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(view_up, np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    view = np.identity(4)
    view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
    view[:3, 3] = -view[:3, :3] @ eye
    f = 1.0 / np.tan(np.radians(view_angle) / 2)
    projection = np.zeros((4, 4))
    projection[0, 0] = f / aspect
    projection[1, 1] = f
    projection[2, 2] = -far / (far - near)
    projection[2, 3] = -far * near / (far - near)
    projection[3, 2] = -1.0
    return projection @ view


def vtk_view(camera, aspect):
    """Computes a ``vtkCamera``'s world-to-clip matrix, without importing VTK.

    Parameters
    ----------
    camera : vtkCamera
        The camera.
    aspect : float
        The viewport's width over its height.

    Returns
    -------
    numpy.ndarray
        The ``(4, 4)`` f64 matrix, depth 0 at the near clipping plane and 1 at
        the far.
    """
    m = camera.GetCompositeProjectionTransformMatrix(aspect, 0, 1)
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


def vtk_table(color, opacity, lo, hi, size=256):
    """Samples VTK's transfer functions into the table ``render`` takes.

    Parameters
    ----------
    color : vtkColorTransferFunction
        The colour transfer function.
    opacity : vtkPiecewiseFunction
        The opacity transfer function.
    lo : float
        Value at the table's first entry.
    hi : float
        Value at the table's last entry.
    size : int, optional
        Number of entries (default 256).

    Returns
    -------
    numpy.ndarray
        The ``(size, 4)`` f32 RGBA table.
    """
    x = np.linspace(lo, hi, size)
    rgb = np.array([color.GetColor(v) for v in x])
    a = np.array([opacity.GetValue(v) for v in x])
    return np.concatenate([rgb, a[:, None]], axis=1).astype(np.float32)


def _frame_shape(name, array, size, channels=None):
    """Refuse ``array`` unless it is ``(h, w)`` (or ``(h, w, channels)``) for ``size``
    ``(w, h)``: the kernels take ``w * h`` pixels, and a transposed buffer of the right
    length would be read as another picture."""
    w, h = (int(v) for v in size)
    want = (h, w) if channels is None else (h, w, channels)
    if np.shape(array) != want:
        raise ValueError(f"{name} must be {want} for a picture {w} wide and {h} high, "
                         f"not {np.shape(array)}")


def blend(frame, picture):
    """Blends a picture over a frame on the host, source over in all four channels.

    Parameters
    ----------
    frame : numpy.ndarray
        The ``(h, w, 4)`` u8 RGBA frame, row 0 at the top.
    picture : numpy.ndarray
        The ``(h, w, 4)`` premultiplied f32 RGBA picture, as ``render`` gives
        it.

    Returns
    -------
    numpy.ndarray
        The ``(h, w, 4)`` u8 RGBA blend.

    Raises
    ------
    ValueError
        If the frame and the picture differ in shape or are not RGBA.
    """
    _frame_shape("the picture", picture, np.shape(frame)[1::-1], 4)
    _frame_shape("the frame", frame, np.shape(picture)[1::-1], 4)
    under = frame.astype(np.float32) / 255
    rgba = picture + (1.0 - picture[..., 3:]) * under
    return np.round(np.clip(rgba, 0, 1) * 255).astype(np.uint8)


@tack.kernel
def _blend(volume, frame, out):
    """The volume (premultiplied RGBA) over the frame's 8-bit RGBA, source over in
    all four channels: 8-bit RGBA, as ``blend`` gives it."""
    for k in range(volume.shape[0]):
        v = volume[k]
        for c in range(4):
            x = v[c] + (1.0 - v[3]) * tack.f32(frame[4 * k + c]) * (1.0 / 255.0)
            out[4 * k + c] = tack.u8(min(max(x, 0.0), 1.0) * 255.0 + 0.5)


@tack.kernel
def _sampled_at(sampler, points, stop, values, valid):
    # The sampler at each point (the march's coordinates), every level that can reach
    # it, from no hint: what a ray's sample there would read.
    for n in range(points.shape[0]):
        value, size, data, hint = sampler.sample(points[n], 0, stop, -1)
        values[n] = value
        valid[n] = data


class VolumeRenderer:
    """Holds a volume as the march draws it: a sampler and its macrocells.

    A subclass may divide macrocells again (``divided``), for finer skipping.

    Parameters
    ----------
    sampler : object
        A device class with ``sample(p, first, stop, hint)``, which returns
        the value at ``p``, the size of the data there (the march's step is
        ``sample_distance`` of it), 1 where any data reaches ``p`` (0 in
        empty space, which shows nothing), and the hint the ray's next sample
        is given (-1 at its first; ``march``).
    bounds : tuple of float
        The volume's box, ``(x0, x1, y0, y1, z0, z1)``.
    cell : float
        The finest cell's size, the unit opacity is given per
        (``unit_distance`` of them).
    grid : dict
        The macrocells, ``{"origin", "size", "dims"}``.
    lows : tack.Array
        Per macrocell the least value a sample there can take (f32; above
        ``highs`` where none).
    highs : tack.Array
        Per macrocell the greatest value a sample there can take (f32).
    firsts : tack.Array, optional
        Per macrocell the first level reaching it (i32), handed to ``sample``
        as ``first``; by default level 0 alone.
    lasts : tack.Array, optional
        Per macrocell the last level reaching it (i32), handed to ``sample``
        as ``stop = last + 1``; by default level 0 alone.
    value_range : tuple of (float, float), optional
        The field's range, the default ``[lo, hi]`` of a table.
    device : str or tack.Device, optional
        The device of the sampler's arrays; by default ``lows``' device.
    sample_origin : tuple of float, optional
        The point the sampler and ``grid`` measure from (their coordinates are
        the world's less it), so that a volume far from the world's origin is
        marched in small numbers; ``bounds`` and a render's region stay the
        world's. By default the origin.
    extent : tuple of float, optional
        The box the march covers, within ``bounds``, where the data is when
        ``bounds`` reaches far into empty space; by default ``bounds``.
    """

    def __init__(self, sampler, bounds, cell, grid, lows, highs, firsts=None, lasts=None,
                 value_range=None, device=None, sample_origin=(0.0, 0.0, 0.0), extent=None):
        self.sampler = sampler
        #: What the march samples, in coordinates less ``sample_origin`` as ``grid`` is.
        self._marched = sampler
        self.sample_origin = tuple(float(v) for v in sample_origin)
        self.bounds = tuple(float(v) for v in bounds)
        self._open_upper = 0
        self.extent = self.bounds if extent is None else tuple(float(v) for v in extent)
        self.cell = float(cell)
        #: The smallest cell, which bounds a ray's steps (``_most_steps``): ``cell``,
        #: unless a subclass's cells are smaller than its unit (a mesh's median).
        self.finest = self.cell
        self.grid = grid
        self.lows, self.highs = lows, highs
        self.device = tack.device(device) if isinstance(device, str) else (
            device or lows.device)
        with self.device:
            count = len(lows)
            self.firsts = firsts if firsts is not None else tack.zeros((count,), tack.i32)
            self.lasts = lasts if lasts is not None else tack.zeros((count,), tack.i32)
        self.range = tuple(value_range) if value_range is not None else None
        self._words = (None, None)
        #: Rays the last render stopped short of their end (``_most_steps``).
        self.truncated = 0
        #: Whether ``stop`` gave the last render up before every ray reached its end.
        self.interrupted = False
        #: Ray-steps a millisecond the last first round took, for the next one's budget.
        self._rate = None
        #: The last render's parts in ms: the rays and the tables (``rays_ms``), the
        #: march (``march_ms``), the read or the blend.
        self.timings = {}

    def divided(self, shift):
        """Divides the macrocells again, ``1 << shift`` cells along each axis.

        Parameters
        ----------
        shift : int
            The division's power of two.

        Returns
        -------
        dict or None
            ``index`` (per macrocell its place among the divided, or -1; host
            i32), ``lows``, ``highs`` (per cell of those) and ``shift``; or
            ``None`` where there are none. The base renderer divides none.
        """
        return

    def _march(self, *args):
        """``_marching``, and where the march recorded fragments into a pool that ran
        out (``FragmentRecord``), once more with a pool of its demand, unless the
        frame was interrupted: so a frame keeps every fragment, the first from an
        empty pool (a march that counts, then one that records). The next frame's
        pool is the last demand and a quarter."""
        out = self._marching(*args)
        record = getattr(self, "_recording", None)
        if record is None:
            return out
        demand = record.demand
        if demand > record.size and not self.interrupted:
            # Let the first pass go before the second allocates: its picture and its
            # record (here, on the renderer and as ``_fragments``), once the device
            # has finished with them.
            out = record = None
            self._recording = self._fragments = None
            self.device.synchronize()
            self._room = demand
            out = self._marching(*args)
            demand = self._recording.demand
        self._room = demand + demand // 4
        # The record stays only as ``_fragments``, for the compositor, which lets it go.
        self._recording = None
        return out

    def _marching(self, view, size, table, lo, hi, depth, sample_distance, unit_distance,
                  min_step, jitter, divide, region, budget=None, round_ms=ROUND_MS,
                  stop=None, deadline=None, between=None):
        """The picture as a device array of ``w * h`` RGBA, marched in rounds of
        bounded launches (``_rounds``), or in one launch where ``budget`` and
        ``round_ms`` are both ``None``; ``deadline`` (a ``time.perf_counter()``) and
        ``between`` (called with the picture after each round) as ``_rounds``. A rank
        with nothing to march over ranks (``_empty``) draws nothing, and composites."""
        t0 = time.perf_counter()
        w, h = (int(v) for v in size)
        self._recording = None
        if getattr(self, "_empty", False):
            with self.device:
                out = tack.zeros((w * h,), tack.vec4(tack.f32))
            self.timings = {"rays_ms": 0.0, "march_ms": 0.0, "rounds": 0, "rounds_ms": []}
            self.truncated, self.interrupted = 0, False
            return out
        count = w * h
        f32 = np.float32
        table = transfer_table(table)
        if lo is None or hi is None:
            if self.range is None:
                raise ValueError("give lo and hi: the renderer knows no value range")
            lo = self.range[0] if lo is None else lo
            hi = self.range[1] if hi is None else hi
        lo, hi = _table_range(lo, hi)
        if depth is not None:
            _frame_shape("depth", depth, (w, h))
        box = self.extent
        if region is not None:
            box = tuple(max(a, b) if i % 2 == 0 else min(a, b)
                        for i, (a, b) in enumerate(zip(self.extent, region)))
        if any(box[2 * a] >= box[2 * a + 1] for a in range(3)):
            # The region misses the volume on some axis: nothing to march.
            with self.device:
                out = tack.zeros((count,), tack.vec4(tack.f32))
            self.timings = {"rays_ms": 1000 * (time.perf_counter() - t0), "march_ms": 0.0,
                            "rounds": 0}
            self.truncated = 0
            self.interrupted = False
            return out
        coefficients, relative = ray_coefficients(view, self.extent, self.sample_origin,
                                                  box)
        with self.device:
            if depth is None:
                depths, ends = tack.empty((1,), tack.f32), 0
            else:
                depths, ends = tack.array(np.ascontiguousarray(depth, f32).reshape(-1)), 1
            open_upper = self._open_upper | sum(
                1 << axis for axis in range(3) if box[2 * axis + 1] < self.extent[2 * axis + 1])
            coefficients = tack.array(coefficients)
            sub = self.divided(divide) if divide >= 0 else None
            key = (table.tobytes(), float(lo), float(hi), divide)
            if self._words[0] != key:
                seen = visible(self.lows, self.highs, table, lo, hi)
                if sub is None:
                    index = np.full(len(seen), -1, np.int32)
                    near = tack.zeros((1,), tack.i32)
                else:
                    index = sub["index"]
                    near = sub_away(sub, table, lo, hi)
                words = macro_words(seen, self.firsts, self.lasts, self.grid["dims"], index)
                self._words = (key, (words, near))
            words, near = self._words[1]
            # Steps longer than the divided macrocells' cells gain nothing from asking.
            asked = divide if sub is not None else -1
            if sub is not None and min_step >= min(self.grid["size"]) / (1 << divide):
                asked = -1
            out = tack.zeros((count,), tack.vec4(tack.f32))
            tf = tack.array(table, tack.vec4())
            truncated = tack.zeros((1,), tack.i32)
            most = self._most_steps(box, sample_distance, min_step, asked)
            arguments = (tf, words, float(lo), float(hi), float(sample_distance),
                         float(min_step), float(unit_distance * self.cell),
                         *self.grid["dims"], *self.grid["origin"], *self.grid["size"],
                         float(0.01 * self.cell), float(jitter), w, near, int(asked), most)
            #: Where the march records fragments (``_record``), or None.
            self._recording = self._record(count)
            t1 = time.perf_counter()
            # The rays in tiles of at most ``rays_at_once``, each tile's state made,
            # marched and let go before the next's: a frame's memory, in situ.
            at_once = count if self.rays_at_once is None else max(int(self.rays_at_once), 1)
            rounds, interrupted = [], False
            for base in range(0, count, at_once):
                m = min(at_once, count - base)
                # Each ray's state, from its start: the march goes on from it. Each ray
                # starts at its entry and runs its length from there.
                starts = tack.empty((m,), tack.vec3(tack.f32))
                dirs = tack.empty((m,), tack.vec3(tack.f32))
                tmaxs = tack.empty((m,), tack.f32)
                _rays(coefficients, depths, ends, w, h, *relative, open_upper, starts, dirs,
                      tmaxs, base)
                colours = out if m == count else tack.zeros((m,), tack.vec4(tack.f32))
                rays = (starts, dirs, tack.zeros((m,), tack.f32), tmaxs, colours,
                        tack.full((m,), -1, tack.i32), tack.zeros((m,), tack.i32),
                        tack.full((m,), 1, tack.i32))
                active = tack.arange(m, dtype=tack.i32)
                shown = between
                if m != count and between is not None:
                    def shown(tile, base=base):
                        _placed(tile, out, base)
                        between(out)
                if budget is None and round_ms is None:
                    interrupted = ((stop is not None and bool(stop()))
                                   or (deadline is not None
                                       and time.perf_counter() >= deadline))
                    if not interrupted:
                        t = time.perf_counter()
                        march(self._marched, *rays, active, m, *arguments, most, truncated,
                              self._recording, base)
                        # The march timed by waiting for its picture alone.
                        colours._buffer.synchronize()
                        rounds.append(1000 * (time.perf_counter() - t))
                else:
                    more, interrupted = self._rounds(rays, active, m, arguments, most,
                                                     truncated, budget, round_ms, stop,
                                                     deadline, shown, base)
                    rounds += more
                if m != count:
                    _placed(colours, out, base)
                starts = dirs = tmaxs = colours = rays = active = None
                if interrupted:
                    break
            t2 = time.perf_counter()
            stopped = int(truncated[0])
        self.timings = {"rays_ms": 1000 * (t1 - t0), "march_ms": 1000 * (t2 - t1),
                        "rounds": len(rounds), "rounds_ms": rounds}
        self.truncated = stopped
        #: Whether ``stop`` gave the last render up before every ray reached its end.
        self.interrupted = interrupted
        if stopped:
            warnings.warn(f"{stopped} rays stopped after {most} steps, short of the "
                          "volume's far side: their pictures are partial integrals",
                          RuntimeWarning, stacklevel=3)
        return out

    def _record(self, count):
        """Where a march of ``count`` rays records its fragments: nowhere (None), but
        for a renderer whose pictures composite as fragments (``_fragmenting``)."""
        if not getattr(self, "_fragmenting", False) or getattr(self, "_empty", False):
            return None
        from tack.rendering._march import FragmentRecord

        # The last frame's record let go before this one's is made.
        self._fragments = None
        with self.device:
            self._fragments = FragmentRecord.made(count, self.sample_origin,
                                                  getattr(self, "_room", 0))
        return self._fragments

    def _rounds(self, rays, active, count, arguments, most, truncated, budget, round_ms,
                stop, deadline=None, between=None, base=0):
        """Marches ``rays`` in rounds: each launch takes the rays still going at most
        ``budget`` steps each, following ``round_ms`` toward that many ms a launch;
        ``stop`` is asked before each. Without a ``budget`` the first round's comes
        from the rate the last render's first round took (ray-steps a millisecond),
        else 8 steps. A ``deadline`` (a ``time.perf_counter()``) gives the rest up
        once passed, and sizes each round to end by it at the last round's rate;
        ``between(picture)`` is called after each round. Gives each round's ms and
        whether ``stop`` or the deadline gave the rest up."""
        if budget is not None:
            steps = int(budget)
        elif self._rate is not None:
            steps = int(min(max(round_ms * self._rate / count, 1), most))
        else:
            steps = _FIRST_BUDGET
        if steps < 1:
            raise ValueError(f"a march's budget is at least one step, not {budget}")
        if round_ms is not None and not round_ms > 0:
            raise ValueError(f"round_ms is a positive time, not {round_ms}")
        rounds = []
        n = count
        rate = self._rate                      # ray-steps a millisecond
        while n:
            if stop is not None and stop():
                return rounds, True
            t = time.perf_counter()
            taken = min(steps, most)
            if deadline is not None:
                left = 1000 * (deadline - t)
                if left <= 0:
                    return rounds, True
                if rate is not None:
                    # The last round to end by the deadline, at the last round's rate.
                    taken = min(taken, max(int(left * rate / n), 1))
            march(self._marched, *rays, active, n, *arguments, taken, truncated,
                  self._recording, base)
            before = n
            # Waits for the launch: the count of the rays still going is read.
            active, n = going_on(rays[2], rays[3], rays[4], rays[6], active, n, most)
            took = 1000 * (time.perf_counter() - t)
            rate = before * taken / max(took, 0.01)
            if between is not None:
                between(rays[4])
            if not rounds and round_ms is not None and budget is None:
                self._rate = count * min(steps, most) / max(took, 0.01)
            rounds.append(took)
            if round_ms is not None:
                # Toward round_ms a launch, at most doubling or halving a round: the
                # last rays (through holes, along a long clear stretch) took as long a
                # round as the first thousands, at a capped budget.
                steps = int(min(max(steps * min(max(round_ms / max(took, 0.01), 0.5), 2.0),
                                    1), most))
        return rounds, False

    def _most_steps(self, box, sample_distance, min_step, shift):
        """A bound on a ray's steps, skips included: the samples the box's diagonal
        takes at the smallest step (``sample_distance`` finest cells, at least
        ``min_step``), and for every macrocell a ray can cross (along the grid's
        axes) a skip into it and out of it, and within it out of each divided cell
        (``1 << shift`` along each axis), each re-entry possibly a short first step."""
        diagonal = float(np.linalg.norm(np.subtract(box[1::2], box[0::2])))
        smallest = max(float(sample_distance) * self.finest, float(min_step))
        if smallest <= 0.0:
            raise ValueError("sample_distance (or min_step) must be positive")
        samples = int(np.ceil(diagonal / smallest)) + 2
        across = 1 << shift if shift >= 0 else 1
        skips = (sum(self.grid["dims"]) + 3) * (2 + 3 * across)
        return samples + 2 * skips

    def render(self, view, size, table, lo=None, hi=None, depth=None, sample_distance=None,
               unit_distance=1.0, min_step=0.0, jitter=0.0, divide=3, region=None,
               budget=None, round_ms=ROUND_MS, stop=None, deadline_ms=None, progress=None,
               progress_ms=PROGRESS_MS, moving=False):
        """Renders the volume seen through a view.

        Parameters
        ----------
        view : numpy.ndarray
            The ``(4, 4)`` world-to-clip matrix (``perspective``, ``vtk_view``).
        size : tuple of (int, int)
            The picture's ``(w, h)``.
        table : numpy.ndarray
            The transfer function, ``(n, 4)`` RGBA over ``[lo, hi]``, opacity per
            ``unit_distance`` finest cells (``vtk_table`` makes one).
        lo : float, optional
            Value at the table's first entry; by default the field's least.
        hi : float, optional
            Value at the table's last entry; by default the field's greatest.
        depth : numpy.ndarray, optional
            The frame's ``(h, w)`` depth buffer, row 0 at the top, 0 at the near
            plane; each ray ends at the surface drawn there.
        sample_distance : float, optional
            Step length in local cells (default 0.5); in a moving frame, in the
            proxy's cells (default 1.0).
        unit_distance : float, optional
            Number of finest cells the table's opacity is per (default 1.0).
        min_step : float, optional
            The shortest step (default 0.0).
        jitter : float, optional
            From 0 (default) to 1: how much a hash of each ray's pixel shortens
            its first step.
        divide : int, optional
            How finely macrocells are divided to skip what cannot show
            (``1 << divide`` cells along each axis; default 3), -1 not at all.
        region : tuple of float, optional
            ``(x0, x1, y0, y1, z0, z1)``: only the part of the volume in that box,
            the rays clipped to it (a fragment, to composite pieces in order).
        budget : int, optional
            The most steps a ray takes a launch: the first round's with
            ``round_ms``, every round's without. By default the first round's
            comes from the rate the renderer's last render took.
        round_ms : float or None, optional
            The milliseconds a launch aims at (default 50): the rays are marched
            in rounds of bounded launches, the budget following the rounds'
            times, so no launch holds a GPU that drives a display long enough
            for its driver to give it up. ``None``, with no ``budget``, marches
            every ray to its end in one launch.
        stop : callable, optional
            Asked before each round: ``True`` gives the rest up, the rays
            keeping what they gathered (``interrupted``), as for a press while
            a still frame renders. Over ranks, rank 0's stops every rank.
        deadline_ms : float, optional
            Give the rest up this many milliseconds after the render starts
            (``interrupted``), the last round sized to end by then; over ranks,
            less the last frame's compositing, so the picture is composited by
            then. A region that took too long comes out unfinished rather than
            holding the frame.
        progress : callable, optional
            Called with the picture so far, as ``render`` returns it, every
            ``progress_ms`` while the rays march: a picture that refines. Over
            ranks, the ranks composite what they have at agreed times and rank 0
            calls it. Each costs a read of the picture (and a composite).
        progress_ms : float, optional
            How often ``progress`` is called (default 250).
        moving : bool, optional
            A moving frame: the picture of the renderer's proxy, a coarse image of
            the field made on first use (``proxy``), in one short launch, for a
            camera that is moving (default false). ``region``, ``jitter``,
            ``divide``, ``budget``, ``round_ms``, ``stop``, ``deadline_ms`` and
            ``progress`` do not apply.

        Returns
        -------
        numpy.ndarray or None
            The ``(h, w, 4)`` f32 RGBA picture, premultiplied, row 0 at the top.
            Over MPI ranks (an ``AMRRenderer`` of a hierarchy on more than one),
            every rank calls it together and the pictures are composited on rank
            0, which gets the picture; the others get ``None``.

        Raises
        ------
        ValueError
            If ``lo`` and ``hi`` are needed and not given, the range is reversed,
            ``depth`` is not ``(h, w)``, no step is positive, or (over ranks) the
            ranks render different picture sizes.

        Notes
        -----
        Over ranks, an error on any rank is raised on every rank, before any
        enters the compositor. Rank 0's ``stop`` reaches every rank through a
        flag (``tack.communication.Blocks.flag``) tested before each round, so
        every rank stops within a round; a rank done first keeps asking while
        it waits for the others. Another rank's own ``stop`` stops that rank
        alone. ``interrupted`` is then the same on every rank: any rank's.
        Compositing is never given up part way.

        In rounds the picture is one launch's, bit for bit, at the cost of a
        wait and a compaction of the rays still going each round (about 1 ms
        on Metal).
        """
        if moving:
            return self._moving(view, size, table, lo, hi, depth,
                                1.0 if sample_distance is None else sample_distance,
                                unit_distance, min_step)
        sample_distance = 0.5 if sample_distance is None else sample_distance
        w, h = (int(v) for v in size)
        started = time.perf_counter()
        march_args = (view, size, table, lo, hi, depth, sample_distance, unit_distance,
                      min_step, jitter, divide, region, budget, round_ms)
        if not self._over_ranks_path():
            deadline = None if deadline_ms is None else started + deadline_ms / 1000
            between = None
            if progress is not None:
                due = [started + progress_ms / 1000]

                def between(out):
                    if time.perf_counter() >= due[0]:
                        with self.device:
                            progress(out.numpy().reshape(h, w, 4))
                        due[0] = time.perf_counter() + progress_ms / 1000
            out = self._march(*march_args, stop, deadline, between)
            t = time.perf_counter()
            with self.device:
                picture = out.numpy().reshape(h, w, 4)
            self.timings["read_ms"] = 1000 * (time.perf_counter() - t)
            return picture
        return self._render_over_ranks(march_args, stop, started, deadline_ms, progress,
                                       progress_ms)

    #: The most cells a proxy holds (``prepare_proxy``), by default.
    proxy_cells = PROXY_CELLS

    #: The most rays marched at once: a frame's rays go in tiles of this many, each
    #: tile's state (72 bytes a ray) made and let go in turn, so the memory a frame
    #: adds is a tile's and the picture's (16 bytes a pixel), not 72 bytes a pixel;
    #: for in situ, where memory is tight. A progressive frame then shows the tiles
    #: in turn. ``None`` (the default) marches the whole frame at once.
    rays_at_once = None

    def _proxy_source(self):
        """The data and field a proxy resamples (``probe``), ``(data, field)``: each
        renderer's own."""
        raise NotImplementedError(f"{type(self).__name__} has no proxy for moving frames")

    def prepare_proxy(self):
        """Makes the proxy for moving frames, if it is not made: the field resampled
        once (``probe``) on an image of at most ``proxy_cells`` cubic cells over the
        renderer's bounds, cells no data holds hidden, rendered as a hierarchy of one
        box with this renderer's unit of opacity and value range.

        Returns
        -------
        AMRRenderer
            The proxy's renderer, also ``proxy``.
        """
        if getattr(self, "_proxy", None) is None:
            self._proxy = self._made_proxy()
        return self._proxy or None

    @property
    def proxy(self):
        """The renderer of the proxy for moving frames (``prepare_proxy``), made on
        first use; over ranks, rank 0's (``None`` on the others)."""
        return self.prepare_proxy()

    def drop_proxy(self):
        """Lets the proxy go; the next moving frame makes it again."""
        self._proxy = None

    def _proxy_lattice(self):
        """The proxy's cells: ``(dims, origin, side)``, at most ``proxy_cells`` cubic
        cells of side ``side`` over the renderer's bounds from ``origin``; over ranks,
        over every rank's (collective)."""
        lo = np.asarray(self.bounds[0::2], np.float64)
        hi = np.asarray(self.bounds[1::2], np.float64)
        if self._over_ranks_path():
            empty = getattr(self, "_empty", False) or not (hi > lo).all()
            every = [b for b in self.world._allgather(None if empty else (lo, hi))
                     if b is not None]
            lo = np.min([b[0] for b in every], axis=0)
            hi = np.max([b[1] for b in every], axis=0)
        span = np.maximum(hi - lo, 1e-30)
        side = float(np.cbrt(np.prod(span) / int(self.proxy_cells)))
        dims = np.maximum(np.ceil(span / side - 1e-9).astype(np.int64), 1)
        while int(np.prod(dims)) > int(self.proxy_cells):
            side *= 1.01
            dims = np.maximum(np.ceil(span / side - 1e-9).astype(np.int64), 1)
        return tuple(int(d) for d in dims), lo, side

    def _sampled(self, centres):
        """The field at ``centres`` (world, ``(n, 3)``) as the march samples it, by the
        renderer's own sampler (tents, corners, a mesh's basis; a vector's magnitude):
        ``(values, valid)``."""
        n = len(centres)
        if not n:
            return np.zeros(0, np.float32), np.zeros(0, bool)
        with self.device:
            points = tack.array((centres - np.asarray(self.sample_origin)).astype(np.float32),
                                tack.vec3(tack.f32))
            out = tack.empty((n,), tack.f32)
            ok = tack.empty((n,), tack.i32)
            _sampled_at(self._marched, points, int(getattr(self._marched, "nlevels", 1)), out,
                        ok)
            return out.numpy(), ok.numpy() != 0

    def _proxy_values(self, centres, root):
        """The proxy's values and which hold data, on the root (``None`` elsewhere):
        sampled by the renderer's own sampler, so the proxy reconstructs the field as a
        still frame does; over ranks, each rank samples the centres in its own part
        (its region, or around its own data) and the root takes the first rank's valid
        value of each. A renderer with no sampler of its own (pieces by regions) is
        probed instead (``_proxy_source``)."""
        if getattr(self, "_marched", None) is None and not getattr(self, "_empty", False):
            from tack.dataset import probe

            data, field = self._proxy_source()
            probed = probe(data, centres if root else np.zeros((0, 3)), fields=[field])
            if not root:
                return None
            values = probed.fields[field].values.numpy()
            if values.ndim > 1:
                values = np.linalg.norm(values, axis=-1)
            return values, probed.fields["valid"].values.numpy().reshape(-1) != 0
        if not self._over_ranks_path():
            return self._sampled(centres)
        from tack import communication as tc

        blocks = tc.Blocks([self.device], self.world)
        me = blocks.local.start
        lo = np.asarray(self.bounds[0::2], np.float64)
        hi = np.asarray(self.bounds[1::2], np.float64)
        message = {}
        if not getattr(self, "_empty", False):
            near = np.flatnonzero(np.all((centres >= lo) & (centres <= hi), axis=1))
            values, valid = self._sampled(centres[near])
            with self.device:
                message = {"at": tack.array(near[valid].astype(np.int64), tack.i64),
                           "values": tack.array(values[valid].astype(np.float32))}
        received = blocks.exchange({me: {0: message}})[me]
        if me != 0:
            return None
        values = np.zeros(len(centres), np.float32)
        valid = np.zeros(len(centres), bool)
        for source in sorted(received):
            got = received[source]
            if not got:
                continue
            at, held = got["at"].numpy(), got["values"].numpy()
            fresh = ~valid[at]
            values[at[fresh]] = held[fresh]
            valid[at[fresh]] = True
        return values, valid

    def _made_proxy(self):
        """The proxy (``prepare_proxy``)."""
        from tack.dataset import (
            AMRDataSet,
            Constant,
            DataSet,
            Field,
            StructuredTopology,
            uniform_grid,
        )
        from tack.dataset.ghosts import Ghosts

        dims, origin, side = self._proxy_lattice()
        # Over ranks the proxy is rank 0's, made from every rank's data at once
        # (collective): one process's proxy, and no seam where ranks meet.
        root = not self._over_ranks_path() or self.world.rank == 0
        axes = [origin[a] + (np.arange(dims[a]) + 0.5) * side for a in range(3)]
        z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
        centres = np.stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)], axis=1)
        found = self._proxy_values(centres, root)
        if not root:
            return False
        values, valid = found
        values = np.where(valid, values, 0.0).astype(np.float32)
        with self.device:
            points = tuple(d + 1 for d in dims)
            grid = uniform_grid(points, origin=tuple(origin), spacing=(side,) * 3)
            box = DataSet(StructuredTopology(points), grid.geometry.values)
            box.fields["proxy"] = Field(Constant(box), tack.array(values))
            if not valid.all():
                hidden = np.where(valid, 0, int(Ghosts.HIDDENCELL)).astype(np.uint8)
                box.ghosts = Ghosts(cells=tack.array(hidden, tack.u8),
                                    points=tack.zeros((box.num_points,), tack.u8))
            proxy = AMRRenderer(AMRDataSet([[box]]), "proxy")
        # A stretch of the proxy is as opaque as the same stretch of the data, and the
        # table maps the same values.
        proxy.cell = self.cell
        proxy.range = self.range
        return proxy

    def _moving(self, view, size, table, lo, hi, depth, sample_distance, unit_distance,
                min_step):
        """A moving frame: the proxy's picture, in one launch; over ranks rank 0's
        alone, the others given ``None`` without a message (once the proxy is made,
        which is collective)."""
        proxy = self.prepare_proxy()
        if proxy is None:
            self.interrupted = False
            return None
        lo = self.range[0] if lo is None else lo
        hi = self.range[1] if hi is None else hi
        picture = proxy.render(view, size, table, lo, hi, depth,
                               sample_distance=sample_distance, unit_distance=unit_distance,
                               min_step=min_step, round_ms=None)
        self.timings = dict(proxy.timings, moving=True)
        self.truncated, self.interrupted = proxy.truncated, False
        return picture

    def _render_over_ranks(self, march_args, stop, started, deadline_ms, progress,
                           progress_ms):
        """``render`` over ranks: each rank marches its region, rank 0's ``stop``
        reaching every rank through a flag, and the pictures are composited."""
        from tack import communication as tc
        from tack.dataset.partitioned import _agreed, _attempt

        view, size = march_args[0], march_args[1]
        w, h = (int(v) for v in size)
        world = self.world
        blocks = tc.Blocks([self.device], world)
        flag = blocks.flag(root=0)
        root = world.rank == 0

        def asked():
            if root:
                if stop is not None and stop():
                    flag.raise_()
                return flag.raised()
            return flag.raised() or (stop is not None and bool(stop()))

        deadline = None
        if deadline_ms is not None:
            last = getattr(self, "_composite_ms", 0.0)
            deadline = started + max(deadline_ms - last, 0.0) / 1000
        # Progress: at agreed times every rank composites what its rays have
        # gathered. Each point starts with a gather of who is done, so the ranks
        # still marching and the ones waiting pass the same points.
        due = [started + (progress_ms or 0) / 1000]

        def point(done, out):
            every = world._allgather(done)
            if all(every):
                return True
            picture = self._composited(view, size, out, final=False)
            if root:
                progress(picture)
            due[0] = max(due[0] + progress_ms / 1000, time.perf_counter())
            return False

        between = None
        if progress is not None:
            def between(out):
                if time.perf_counter() >= due[0]:
                    point(False, out)

        previous = self.timings, self.truncated
        out, error, said = _attempt(self._march, *march_args, asked, deadline, between)
        marched = out
        if marched is None:
            with self.device:
                marched = tack.zeros((w * h,), tack.vec4(tack.f32))
        if progress is not None:
            # Done: pass the points until every rank is, asking for a press.
            while True:
                while time.perf_counter() < due[0]:
                    asked()
                    time.sleep(0.001)
                if point(True, marched):
                    break
        # A rank done first still hears a press while the others march.
        blocks.until_all(asked)
        interrupted = flag.close() or (error is None and self.interrupted)
        # A rank with a bad depth buffer or a failed march must report it
        # before its peers enter the compositor. Keep the pixels on this rank.
        outcomes = world._allgather(((w, h), said, interrupted))
        if any(failure is not None for _, failure, _ in outcomes):
            self.timings, self.truncated = previous
            _agreed([failure for _, failure, _ in outcomes], error)
        if any(other != (w, h) for other, _, _ in outcomes):
            self.timings, self.truncated = previous
            raise ValueError("all ranks must render the same picture size")
        self.interrupted = any(gone for _, _, gone in outcomes)
        picture = self._composited(view, size, out)
        self._composite_ms = self.timings["composite_ms"]
        return picture

    def _over_ranks_path(self):
        """Whether ``render`` composites over ranks."""
        return getattr(self, "region", None) is not None or getattr(self, "_fragmenting", False)

    def _composited(self, view, size, picture, final=True):
        """Over ranks, every rank's picture composited front to back on rank 0
        (``final``: the frame's, not a progressive one); or, for a renderer of
        fragments (``_fragmenting``), every rank's fragments merged by depth."""
        if getattr(self, "_fragmenting", False):
            return self._fragments_composited(view, size, final)
        from tack.rendering._ranks import composite, front_to_back, screen_rect

        t = time.perf_counter()
        rect = screen_rect(view, size, self.bounds)
        order = front_to_back(self.tree, view, *self._lattice)
        stats = {}
        out = composite(self.world, picture, rect, order, size, self.device, stats)
        self.timings["composite_ms"] = 1000 * (time.perf_counter() - t)
        self.timings["composite"] = stats
        return out

    def _fragments_composited(self, view, size, final):
        """Every rank's last march's fragments, merged by depth, on rank 0
        (``composite_reentrant``); the records left untidied while the march goes on
        (``final`` false). A rank with nothing to march takes part without any."""
        from tack.rendering._compositor import composite_reentrant
        from tack.rendering._ranks import screen_rect

        t = time.perf_counter()
        record = getattr(self, "_fragments", None)
        pieces = []
        if not getattr(self, "_empty", False) and record is not None:
            pieces = [(record, screen_rect(view, size, self.bounds))]
        stats = {}
        out = composite_reentrant(self.world, pieces, size, self.device, stats=stats,
                                  tidy=final)
        if final and record is not None:
            #: Fragments over ranks: how many stretches found the pool of fragments
            #: spent (an interrupted frame's), joined to their ray's last or lost.
            self.overflow = int(record.overflow.numpy()[0])
            # The record let go: in situ, memory is the simulation's.
            self._fragments = None
            if self.overflow:
                warnings.warn(f"{self.overflow} stretches of rays found the pool of "
                              f"{record.size} fragments spent (the frame was interrupted "
                              "before it could be marched again): the picture is "
                              "approximate", RuntimeWarning, stacklevel=4)
        self.timings["composite_ms"] = 1000 * (time.perf_counter() - t)
        self.timings["composite"] = stats
        return out

    def render_over(self, frame, view, size, table, lo=None, hi=None, depth=None,
                    geometry_first=False, **options):
        """Renders the volume blended over a frame, on the device.

        Parameters
        ----------
        frame : numpy.ndarray
            The ``(h, w, 4)`` u8 RGBA frame, row 0 at the top, drawn with
            ``view``.
        view : numpy.ndarray
            The ``(4, 4)`` world-to-clip matrix (``perspective``, ``vtk_view``).
        size : tuple of (int, int)
            The picture's ``(w, h)``.
        table : numpy.ndarray
            The transfer function, ``(n, 4)`` RGBA over ``[lo, hi]``, opacity per
            ``unit_distance`` finest cells (``vtk_table`` makes one).
        lo : float, optional
            Value at the table's first entry; by default the field's least.
        hi : float, optional
            Value at the table's last entry; by default the field's greatest.
        depth : numpy.ndarray, optional
            The frame's ``(h, w)`` depth buffer, row 0 at the top, 0 at the near
            plane; each ray ends at the surface drawn there.
        geometry_first : bool, optional
            Over ranks: each rank's ``frame`` and ``depth`` are its own geometry's
            (1 where it drew nothing), not the whole scene's. They are composited
            first, the nearest surface a pixel over every rank to every rank; each
            rank's rays end at it, and the volume is blended over the composited
            frame (rank 0's where no rank drew). Default ``False``: every rank's
            ``frame`` and ``depth`` are the scene's, or its geometry is cut by
            the renderer's regions (``cuts``), so its own depth is the scene's in
            its region.
        **options
            ``render``'s other options.

        Returns
        -------
        numpy.ndarray or None
            The ``(h, w, 4)`` u8 RGBA blend, source over in all four channels.
            Over MPI ranks, on rank 0, and ``None`` on the others, as ``render``.

        Raises
        ------
        TypeError
            If an option is not ``render``'s.
        ValueError
            As ``render``, or if the frame is not ``(h, w, 4)`` (over ranks, on
            any rank), or ``geometry_first`` is given without a depth or in one
            process.
        """
        if self._over_ranks_path():
            from tack.dataset.partitioned import agree

            agree(self.world, _frame_shape, "the frame", frame, size, 4)
            if geometry_first:
                frame, depth = self._geometry_first(frame, depth, size)
            if options.get("progress") is not None:
                shown = options["progress"]
                options["progress"] = lambda picture: shown(blend(frame, picture))
            picture = self.render(view, size, table, lo, hi, depth, **options)
            return None if picture is None else blend(frame, picture)
        if geometry_first:
            raise ValueError("geometry_first composites the ranks' geometry; this is one "
                             "process")
        _frame_shape("the frame", frame, size, 4)
        if options.pop("moving", False):
            return blend(frame, self.render(view, size, table, lo, hi, depth, moving=True,
                                            **options))
        out = self._march(view, size, table, lo, hi, depth,
                          options.pop("sample_distance", 0.5), options.pop("unit_distance", 1.0),
                          options.pop("min_step", 0.0), options.pop("jitter", 0.0),
                          options.pop("divide", 3), options.pop("region", None),
                          options.pop("budget", None), options.pop("round_ms", ROUND_MS),
                          options.pop("stop", None), *self._timing_options(options, frame,
                                                                          size))
        if options:
            raise TypeError(f"render_over got unexpected options {sorted(options)}")
        t = time.perf_counter()
        with self.device:
            colour = tack.array(np.ascontiguousarray(frame, np.uint8).reshape(-1), tack.u8)
            blended = tack.empty((len(colour),), tack.u8)
            _blend(out, colour, blended)
            picture = blended.numpy().reshape(int(size[1]), int(size[0]), 4)
        self.timings["blend_ms"] = 1000 * (time.perf_counter() - t)
        return picture


    def _geometry_first(self, frame, depth, size):
        """Every rank's geometry, ``frame`` and ``depth``, composited by depth to every
        rank (``mode="zbuffer"``): the frame and depth of the nearest surface a pixel,
        rank 0's frame where none drew."""
        from tack.dataset.partitioned import agree
        from tack.rendering._compositor import composite_ordered

        def check(depth):
            if depth is None:
                raise ValueError("geometry_first needs each rank's depth")
            _frame_shape("depth", depth, size)
        agree(self.world, check, depth)
        w, h = (int(v) for v in size)
        z = np.ascontiguousarray(depth, np.float32).reshape(h, w)
        colour = frame.astype(np.float32) / 255
        colour[..., 3] = 1.0
        colour[z >= 1.0] = 0.0
        with self.device:
            rgba, nearest = composite_ordered(self.world, [(self.world.rank, colour, None, z)],
                                              size, self.device, mode="zbuffer", to="all")
        drawn = nearest < 1.0
        out = frame.copy()
        out[drawn] = np.round(np.clip(rgba[drawn], 0, 1) * 255).astype(np.uint8)
        return out, nearest

    def _timing_options(self, options, frame, size):
        """``render_over``'s ``deadline_ms`` and ``progress`` (given each picture so far
        blended over ``frame``) as ``_march``'s deadline and ``between``."""
        deadline_ms = options.pop("deadline_ms", None)
        progress = options.pop("progress", None)
        progress_ms = options.pop("progress_ms", PROGRESS_MS)
        started = time.perf_counter()
        deadline = None if deadline_ms is None else started + deadline_ms / 1000
        if progress is None:
            return deadline, None
        w, h = (int(v) for v in size)
        due = [started + progress_ms / 1000]

        def between(out):
            if time.perf_counter() >= due[0]:
                with self.device:
                    progress(blend(frame, out.numpy().reshape(h, w, 4)))
                due[0] = time.perf_counter() + progress_ms / 1000
        return deadline, between


class AMRRenderer(VolumeRenderer):
    """Renders an ``AMRDataSet``'s cell field as a volume.

    The field is sampled by tents across levels (``tack.rendering.Tents``),
    continuous where levels meet.

    Parameters
    ----------
    amr : tack.dataset.AMRDataSet
        The hierarchy: image boxes in 3D, without ghost layers, in one
        process or over MPI ranks.
    field : str
        Name of a scalar cell field.
    macrocells : int, optional
        Number of macrocells along the longest axis (default 64).
    bits : int, optional
        32 (default) to keep the values as 32-bit floats, 16 to keep them as
        16-bit codes: half the memory, within half a code's step of each value;
        the choice where memory is tight, in situ.
    keep : sequence of sequence of int, optional
        Per level, the indices of the boxes to keep; a coarse cell stands in
        for a finer box left out. By default every box. In one process only.
    balance : tuple of (numpy.ndarray, float, float), optional
        Over MPI ranks, a transfer function ``(table, lo, hi)`` to balance the
        regions by (see Notes); by default they balance the boxes' cells.
    mode : str, optional
        Over MPI ranks: ``"redistribute"`` (default), each rank rendering a kd
        region and the pictures composited in order; or ``"fragments"``, each
        rank rendering its own boxes where they are and the rays' stretches
        composited by depth (see Notes). In one process, either is the same.

    Raises
    ------
    ValueError
        If the hierarchy is not 3D, has ghost layers or boxes off its
        lattice, ``bits`` is neither 16 nor 32, ``balance`` is given in
        one process or with ``mode="fragments"``, or ``mode`` is neither.
    TypeError
        If a box is not an image, or the field is not a scalar cell field.
    NotImplementedError
        If ``keep`` is given over MPI ranks.

    Notes
    -----
    Over MPI ranks (a hierarchy whose ``world`` has more than one), every rank
    makes it and calls ``render`` together: each rank renders its region of a
    kd-tree of the domain from the boxes that reach it, received once here,
    and the pictures are composited by direct send (``tack.rendering._ranks``);
    ``render`` gives the picture on rank 0 and ``None`` on the others. The
    value range and the unit of opacity (the finest cell) are the whole
    hierarchy's.

    The regions balance the boxes' cells, unless ``balance`` is a transfer
    function: then what a march of it spends, the active cells the table
    shows, each by its size squared (``_ranks.visible_weights``), so a rank
    whose region the table mostly hides takes more of the domain.
    ``rebalance`` cuts the regions again for another table, moving boxes
    between ranks once.

    With ``mode="fragments"`` no region is cut: each rank renders its own boxes
    where they are, from them and a ring of other ranks' boxes within a tent's
    reach (``_ranks.own_ring``), its rays over its own boxes' box. A sample is
    data only where the finest active cell holding it is in one of the rank's
    own boxes, so the ranks' samples partition the hierarchy; the march records
    each stretch as a fragment, and every rank's are merged by depth
    (``composite_reentrant``), as ``MeshRenderer(mode="fragments")`` does. For
    a hierarchy a simulation spread by its own balancing, not by kd regions.
    """

    def __init__(self, amr, field, macrocells=64, bits=32, keep=None, balance=None,
                 mode="redistribute"):
        if mode not in ("redistribute", "fragments"):
            raise ValueError(f"mode is 'redistribute' or 'fragments', not {mode!r}")
        self.world = amr.world
        self._source = (amr, field)
        self._keep = keep
        #: How the ranks' pictures composite (``"redistribute"``, ``"fragments"``).
        self.mode = mode
        if amr.world.size > 1:
            self._made = (amr, field, macrocells, bits)
            if mode == "fragments":
                if balance is not None or keep is not None:
                    raise ValueError("balance and keep are for mode='redistribute'")
                self._fragments_over_ranks(amr, field, macrocells, bits)
                return
            self._over_ranks(amr, field, macrocells, bits, keep, balance)
            return
        if balance is not None:
            raise ValueError("balance is for a hierarchy over MPI ranks")
        first = next(iter(amr))[1]
        with first.device:
            tents, hierarchy, host = amr_tents(amr, field, keep, bits)
        self._made_from(tents, hierarchy, host, host["range"], first.device, macrocells, bits)
        self.region = None

    def _made_from(self, tents, hierarchy, host, value_range, device, macrocells, bits,
                   cell=None):
        """The renderer of ``tents``, made from ``hierarchy`` (``_hierarchy``'s, with its
        ``host`` facts), over ``value_range``, on ``device``, opacity given per ``cell``
        (by default the finest cell ``hierarchy`` holds)."""
        with device:
            spacings = host["spacings"]
            # The march samples relative to level 0's lattice origin: a hierarchy far
            # from the world's origin (10^7) lost its differences in f32 world
            # positions. Its copies of the samplers and its macrocells are in that
            # frame; ``sampler`` and ``hierarchy`` stay in the world's.
            origin = (hierarchy.ox, hierarchy.oy, hierarchy.oz)
            local = copy.copy(hierarchy)
            marched = copy.copy(tents)
            for sampler in (local, marched):
                sampler.ox, sampler.oy, sampler.oz = 0.0, 0.0, 0.0
            extent = np.asarray(host["extent"], np.float64) - np.repeat(origin, 2)
            grid, lows, highs, firsts, lasts = _macro_grid(
                local, host["cells"], extent, spacings[0], macrocells)
            hierarchy.attach_levels(
                {**grid, "origin": tuple(g + o for g, o in zip(grid["origin"], origin))},
                firsts, lasts)
            if bits == 16:
                # The sampler decodes within half a step of each value: the bounds the
                # skipping trusts must hold the decoded values too.
                lows, highs = _widened(lows, highs, tents.qstep)
        VolumeRenderer.__init__(self, marched, host["bounds"],
                                spacings[-1].min() if cell is None else cell, grid, lows,
                                highs, firsts, lasts, value_range, device, origin,
                                host["extent"])
        #: The sampler (``Tents``), in world coordinates, for queries; the march uses a
        #: copy in its own frame. The reference it was made from (``hierarchy``) is
        #: let go: its flat copy of every cell is needed only to fill the bricks.
        self.sampler = tents
        self._attached = ({**grid, "origin": tuple(g + o for g, o in zip(grid["origin"],
                                                                          origin))},
                          firsts, lasts)
        self._hierarchy = None
        self.levels = host["levels"]
        self._divided = {}

    @property
    def hierarchy(self):
        """The reference the sampler was made from (``_Hierarchy``: every cell's value
        flat, and the boxes' tables), in world coordinates, for queries. The renderer
        lets it go once its bricks are filled, since in situ the memory is the
        simulation's: it is made again from the hierarchy on first use, and kept.

        Raises
        ------
        ValueError
            Over MPI ranks, where it was made from boxes the ranks exchanged.
        """
        if self._hierarchy is None:
            if self.world.size > 1:
                raise ValueError("over MPI ranks the renderer's hierarchy is let go once "
                                 "its bricks are filled; query the sampler")
            from tack.rendering._amr import _hierarchy

            amr, field = self._source
            with self.device:
                hierarchy, _ = _hierarchy(amr, field, self._keep)
                hierarchy.attach_levels(*self._attached)
            self._hierarchy = hierarchy
        return self._hierarchy

    def rebalance(self, table=None, lo=None, hi=None, measured=False):
        """Cuts the MPI ranks' regions again and receives each rank's boxes anew.

        It is collective: every rank calls it. The regions are cut for a
        transfer function, as ``balance`` cuts them, or by the weights they were
        last cut by corrected by each rank's last march, so that a view whose
        cost the table alone does not tell is balanced too.

        Parameters
        ----------
        table : numpy.ndarray, optional
            The transfer function, ``(n, 4)`` RGBA over ``[lo, hi]``; may be
            ``None`` with ``measured``.
        lo : float, optional
            Value at the table's first entry; by default the field's least.
        hi : float, optional
            Value at the table's last entry; by default the field's greatest.
        measured : bool, optional
            Whether to correct the weights by each rank's last march
            (``timings["march_ms"]``; default false).

        Raises
        ------
        ValueError
            If the hierarchy is in one process, ``measured`` is asked for before
            a frame was rendered, or neither ``table`` nor ``measured`` is given.
        """
        if getattr(self, "region", None) is None:
            raise ValueError("rebalance is for a hierarchy over MPI ranks, in "
                             "mode='redistribute'")
        from tack.rendering._ranks import box_extents, measured_weights

        amr, field, macrocells, bits = self._made
        weights = None
        if measured:
            times = amr.world._allgather(self.timings.get("march_ms"))
            if any(t is None for t in times):
                raise ValueError("rebalance(measured=True) needs a frame rendered first")
            base = self._weights
            if table is not None:
                from tack.rendering._ranks import visible_weights

                base = visible_weights(amr, field, table,
                                       self.range[0] if lo is None else lo,
                                       self.range[1] if hi is None else hi)
            if base is None:
                base = np.array([float(np.prod(np.maximum(b[1] - b[0], 1)))
                                 for level in range(amr.num_levels)
                                 for b in amr.boxes(level)])
            weights = measured_weights(box_extents(amr), base, self.regions, times)
        elif table is None:
            raise ValueError("rebalance takes a table, or measured=True")
        else:
            from tack.rendering._ranks import visible_weights

            weights = visible_weights(amr, field, table, self.range[0] if lo is None else lo,
                                      self.range[1] if hi is None else hi)
        self._over_ranks(amr, field, macrocells, bits, None, weights=weights)

    def _proxy_source(self):
        # The hierarchy as given, over ranks too.
        return self._source

    def _fragments_over_ranks(self, amr, field, macrocells, bits):
        """This rank's own boxes where they are, with the ring their tents read, and
        the renderer of them; the unit and range every rank's."""
        from tack.rendering._amr import OwnedCodedTents, OwnedTents, _hierarchy_of
        from tack.rendering._ranks import lattices, own_ring

        if amr.dimension != 3:
            raise ValueError("the AMR volume renderer takes a 3D hierarchy")
        if amr.layers:
            raise ValueError("the AMR volume renderer takes boxes without ghost layers")
        if bits not in (16, 32):
            raise ValueError(f"bits is 16 or 32, not {bits}")
        spacings, origin = lattices(amr)
        mine = next(iter(amr), None)
        device = mine[1].device if mine is not None else tack.get_default_device()
        levels, value_range, owned = own_ring(amr, field, device)
        self.region = None
        self._fragmenting = True
        self._fragments = None
        self.overflow = 0
        self._empty = not levels or not any(flags.any() for flags in owned)
        if self._empty:
            self.device, self.range = device, value_range
            self.cell = float(spacings[-1].min())
            self.timings, self.truncated, self.interrupted, self._rate = {}, 0, False, None
            self.bounds = self.extent = (0.0,) * 6
            return
        from tack.dataset._kd import scales

        scale = scales(amr.ratios, amr.num_levels)
        own = np.concatenate([np.stack([lo[flags], hi[flags]], axis=1) * scale[level]
                              for level, ((lo, hi, _, _), flags) in enumerate(zip(levels, owned))
                              if flags.any()])
        bounds = (own[:, 0].min(axis=0), own[:, 1].max(axis=0))
        with device:
            hierarchy, host = _hierarchy_of(levels, amr.ratios, spacings, origin, bounds)
            hierarchy.box_owned = tack.array(np.concatenate(owned).astype(np.int32))
            tents = OwnedTents(hierarchy) if bits == 32 else OwnedCodedTents(hierarchy,
                                                                            value_range)
        # The unit of opacity is the whole hierarchy's finest cell, as over regions.
        self._made_from(tents, hierarchy, host, value_range, device, macrocells, bits,
                        cell=float(spacings[-1].min()))

    def _over_ranks(self, amr, field, macrocells, bits, keep, balance=None, weights=None):
        from tack.dataset.algorithms.redistribute import kd_cuts
        from tack.rendering._amr import CodedTents, Tents, _hierarchy_of
        from tack.rendering._ranks import (
            lattices,
            level0_regions,
            region_boxes,
            visible_weights,
        )

        if keep is not None:
            raise NotImplementedError("keep is for a hierarchy in one process")
        if amr.dimension != 3:
            raise ValueError("the AMR volume renderer takes a 3D hierarchy")
        if amr.layers:
            raise ValueError("the AMR volume renderer takes boxes without ghost layers")
        if bits not in (16, 32):
            raise ValueError(f"bits is 16 or 32, not {bits}")
        spacings, origin = lattices(amr)
        if balance is not None:
            table, lo, hi = balance
            weights = visible_weights(amr, field, table, lo, hi)
        mine = next(iter(amr), None)
        device = mine[1].device if mine is not None else tack.get_default_device()
        # The regions the hierarchy carries (read or redistributed into them), else its
        # kd cuts by cells: the readers' regions, so each rank holds its own boxes and
        # the ring brings only those near it. Balanced for a table, cut by weights.
        cuts = amr.cuts
        if weights is not None or cuts is None or len(cuts.regions) != amr.world.size:
            cuts = kd_cuts(amr, weights=weights)
        regions = level0_regions(cuts, origin, spacings[0])
        region, levels, value_range = region_boxes(amr, field, device, regions)
        with device:
            hierarchy, host = _hierarchy_of(levels, amr.ratios, spacings, origin, region)
            tents = Tents(hierarchy) if bits == 32 else CodedTents(hierarchy, value_range)
        # The unit of opacity is the whole hierarchy's finest cell, not the finest this
        # rank holds: a region no finest box reaches would draw lighter.
        self._made_from(tents, hierarchy, host, value_range, device, macrocells, bits,
                        cell=float(spacings[-1].min()))
        self._weights = weights
        #: This rank's region (level 0's cells), every rank's, and the tree that cut them.
        self.region, self.regions, self.tree = region, regions, cuts.tree
        #: The regions, one a rank, and the planes between them, in world coordinates
        #: (``tack.dataset.Cuts``): geometry redistributed by them is drawn by the
        #: rank whose picture composites at its place (``clipping_planes``).
        self.cuts = cuts
        # A ray lying in a split plane belongs only to the upper child. Keep
        # exterior faces closed, including when the data end before the split.
        self._open_upper = sum(1 << a for a in range(3) if region[1][a] < amr.domain[1][a]
                               and self.extent[2 * a + 1] == self.bounds[2 * a + 1])
        self._lattice = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    def divided(self, shift):
        if shift not in self._divided:
            with self.device:
                self._divided[shift] = _sub_grids(self._marched, self.grid, self.firsts,
                                                  self.lasts, shift)
        return self._divided[shift]


@tack.kernel
def _widen(lows, highs, by):
    for m in range(lows.shape[0]):
        if lows[m] <= highs[m]:
            lows[m] = lows[m] - by
            highs[m] = highs[m] + by


def _widened(lows, highs, step):
    """Each macrocell's ``[low, high]`` (none where high is below low) a ``step``
    wider on each side, in place."""
    _widen(lows, highs, float(step))
    return lows, highs
