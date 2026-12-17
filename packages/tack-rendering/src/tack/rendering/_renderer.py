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

    def _march(self, view, size, table, lo, hi, depth, sample_distance, unit_distance,
               min_step, jitter, divide, region, budget=None, round_ms=ROUND_MS, stop=None):
        """The picture as a device array of ``w * h`` RGBA, marched in rounds of
        bounded launches (``_rounds``), or in one launch where ``budget`` and
        ``round_ms`` are both ``None``."""
        t0 = time.perf_counter()
        w, h = (int(v) for v in size)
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
            starts = tack.empty((count,), tack.vec3(tack.f32))
            dirs = tack.empty((count,), tack.vec3(tack.f32))
            tmaxs = tack.empty((count,), tack.f32)
            open_upper = self._open_upper | sum(
                1 << axis for axis in range(3) if box[2 * axis + 1] < self.extent[2 * axis + 1])
            _rays(tack.array(coefficients), depths, ends, w, h, *relative, open_upper,
                  starts, dirs, tmaxs)
            # Each ray starts at its entry and runs its length from there.
            tmins = tack.zeros((count,), tack.f32)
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
            # Each ray's state, from its start: the march goes on from it.
            out = tack.zeros((count,), tack.vec4(tack.f32))
            hints = tack.full((count,), -1, tack.i32)
            steps_taken = tack.zeros((count,), tack.i32)
            fresh = tack.full((count,), 1, tack.i32)
            active = tack.arange(count, dtype=tack.i32)
            tf = tack.array(table, tack.vec4())
            truncated = tack.zeros((1,), tack.i32)
            most = self._most_steps(box, sample_distance, min_step, asked)
            arguments = (tf, words, float(lo), float(hi), float(sample_distance),
                         float(min_step), float(unit_distance * self.cell),
                         *self.grid["dims"], *self.grid["origin"], *self.grid["size"],
                         float(0.01 * self.cell), float(jitter), w, near, int(asked), most)
            rays = (starts, dirs, tmins, tmaxs, out, hints, steps_taken, fresh)
            t1 = time.perf_counter()
            if budget is None and round_ms is None:
                rounds, interrupted = [], stop is not None and bool(stop())
                if not interrupted:
                    march(self._marched, *rays, active, count, *arguments, most, truncated)
                    # The march timed by waiting for its picture alone.
                    out._buffer.synchronize()
                    rounds = [1000 * (time.perf_counter() - t1)]
            else:
                rounds, interrupted = self._rounds(rays, active, count, arguments, most,
                                                   truncated, budget, round_ms, stop)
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

    def _rounds(self, rays, active, count, arguments, most, truncated, budget, round_ms,
                stop):
        """Marches ``rays`` in rounds: each launch takes the rays still going at most
        ``budget`` steps each, following ``round_ms`` toward that many ms a launch;
        ``stop`` is asked before each. Without a ``budget`` the first round's comes
        from the rate the last render's first round took (ray-steps a millisecond),
        else 8 steps. Gives each round's ms and whether ``stop`` gave the rest up."""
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
        while n:
            if stop is not None and stop():
                return rounds, True
            t = time.perf_counter()
            march(self._marched, *rays, active, n, *arguments, min(steps, most), truncated)
            # Waits for the launch: the count of the rays still going is read.
            active, n = going_on(rays[2], rays[3], rays[4], rays[6], active, n, most)
            took = 1000 * (time.perf_counter() - t)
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

    def render(self, view, size, table, lo=None, hi=None, depth=None, sample_distance=0.5,
               unit_distance=1.0, min_step=0.0, jitter=0.0, divide=3, region=None,
               budget=None, round_ms=ROUND_MS, stop=None):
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
            Step length in local cells (default 0.5).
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
            a still frame renders.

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
        enters the compositor. Each rank asks its own ``stop``; one that agrees
        across ranks (rank 0's answer, broadcast) keeps their pictures alike.

        In rounds the picture is one launch's, bit for bit, at the cost of a
        wait and a compaction of the rays still going each round (about 1 ms
        on Metal).
        """
        def read_local():
            out = self._march(view, size, table, lo, hi, depth, sample_distance, unit_distance,
                              min_step, jitter, divide, region, budget, round_ms, stop)
            t = time.perf_counter()
            with self.device:
                picture = out.numpy().reshape(int(size[1]), int(size[0]), 4)
            self.timings["read_ms"] = 1000 * (time.perf_counter() - t)
            return picture

        if getattr(self, "region", None) is None:
            return read_local()
        from tack.dataset.partitioned import _agreed, _attempt

        # A rank with a bad depth buffer or a failed march must report it
        # before its peers enter the compositor. Keep the pixels on this rank.
        previous = self.timings, self.truncated
        picture, error, said = _attempt(read_local)
        shape = None if error is not None else picture.shape
        outcomes = self.world._allgather((shape, said))
        if any(failure is not None for _, failure in outcomes):
            self.timings, self.truncated = previous
            _agreed([failure for _, failure in outcomes], error)
        if any(other != shape for other, _ in outcomes):
            self.timings, self.truncated = previous
            raise ValueError("all ranks must render the same picture size")
        return self._composited(view, size, picture)

    def _composited(self, view, size, picture):
        """Over ranks, every rank's picture composited front to back on rank 0."""
        from tack.rendering._ranks import composite, front_to_back, screen_rect

        t = time.perf_counter()
        rect = screen_rect(view, size, self.bounds)
        order = front_to_back(self.tree, view, *self._lattice)
        out = composite(self.world, picture, rect, order, size, self.device)
        self.timings["composite_ms"] = 1000 * (time.perf_counter() - t)
        return out

    def render_over(self, frame, view, size, table, lo=None, hi=None, depth=None, **options):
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
            any rank).
        """
        if getattr(self, "region", None) is not None:
            from tack.dataset.partitioned import agree

            agree(self.world, _frame_shape, "the frame", frame, size, 4)
            picture = self.render(view, size, table, lo, hi, depth, **options)
            return None if picture is None else blend(frame, picture)
        _frame_shape("the frame", frame, size, 4)
        out = self._march(view, size, table, lo, hi, depth,
                          options.pop("sample_distance", 0.5), options.pop("unit_distance", 1.0),
                          options.pop("min_step", 0.0), options.pop("jitter", 0.0),
                          options.pop("divide", 3), options.pop("region", None),
                          options.pop("budget", None), options.pop("round_ms", ROUND_MS),
                          options.pop("stop", None))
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
        16-bit codes.
    keep : sequence of sequence of int, optional
        Per level, the indices of the boxes to keep; a coarse cell stands in
        for a finer box left out. By default every box. In one process only.
    balance : tuple of (numpy.ndarray, float, float), optional
        Over MPI ranks, a transfer function ``(table, lo, hi)`` to balance the
        regions by (see Notes); by default they balance the boxes' cells.

    Raises
    ------
    ValueError
        If the hierarchy is not 3D, has ghost layers or boxes off its
        lattice, ``bits`` is neither 16 nor 32, or ``balance`` is given in
        one process.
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
    """

    def __init__(self, amr, field, macrocells=64, bits=32, keep=None, balance=None):
        self.world = amr.world
        if amr.world.size > 1:
            self._made = (amr, field, macrocells, bits)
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
        #: The sampler (``Tents``) and the reference it was made from (``_Hierarchy``),
        #: in world coordinates, for queries; the march uses copies in its own frame.
        self.sampler = tents
        self.hierarchy = hierarchy
        self.levels = host["levels"]
        self._divided = {}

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
            raise ValueError("rebalance is for a hierarchy over MPI ranks")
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

    def _over_ranks(self, amr, field, macrocells, bits, keep, balance=None, weights=None):
        from tack.rendering._amr import CodedTents, Tents, _hierarchy_of
        from tack.rendering._ranks import lattices, region_boxes, visible_weights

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
        region, regions, tree, levels, value_range = region_boxes(amr, field, device, weights)
        with device:
            hierarchy, host = _hierarchy_of(levels, amr.ratios, spacings, origin, region)
            tents = Tents(hierarchy) if bits == 32 else CodedTents(hierarchy, value_range)
        # The unit of opacity is the whole hierarchy's finest cell, not the finest this
        # rank holds: a region no finest box reaches would draw lighter.
        self._made_from(tents, hierarchy, host, value_range, device, macrocells, bits,
                        cell=float(spacings[-1].min()))
        self._weights = weights
        #: This rank's region (level 0's cells), every rank's, and the tree that cut them.
        self.region, self.regions, self.tree = region, regions, tree
        # A ray lying in a split plane belongs only to the upper child. Keep
        # exterior faces closed, including when the data end before the split.
        self._open_upper = sum(1 << a for a in range(3) if region[1][a] < amr.domain[1][a]
                               and self.extent[2 * a + 1] == self.bounds[2 * a + 1])
        self._lattice = (origin, spacings[0])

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
