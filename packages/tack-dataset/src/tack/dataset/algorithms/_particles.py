# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Particles that cross the pieces of a partitioned dataset: ``advect`` and
``streamlines`` over a ``PartitionedDataSet``, written on ``tack.communication``.

Rounds until no particle is in flight:

1. **Route.** Each particle in flight goes to the pieces whose boxes hold it;
   each asks its locator whether one of its own cells (not a ghost) holds the
   particle, and the lowest piece that says yes takes it. A particle no piece
   takes has left the domain (``SPATIAL_BOUNDS``; a seed outside also loses
   ``SUCCESS``, as on one dataset).
2. **Advance.** Each piece advects what it took, going on from each particle's
   time, steps and status. On a piece with ghost cells a particle stops after a
   whole step that ends in a ghost cell (``HANDOFF``), and the cell's owner goes
   on from there with whole steps: the path is the whole mesh's wherever a step
   fits in the ghost layer (``step_size`` times the speed under its width).
   Without ghost cells it stops where it leaves the piece, by the short step to
   the boundary and the push out, as on one dataset, and goes on in the piece
   it was pushed into; pushed into a sliver no piece holds (shared faces that
   are not one surface), from where the push would have ended going the way
   to the boundary again (``_route``).
3. Particles still in flight go back to 1.

Every round each particle in flight takes a step or stops, so the rounds end.
The particles' states are on the host between rounds, and messages carry
coordinates and times as f64 bits in u64 arrays, which every device stores.
"""

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.dataset._stop import Stopped, _unchecked, stopping
from tack.dataset.algorithms._advection import (
    HANDOFF,
    SPATIAL_BOUNDS,
    SUCCESS,
    TERMINATE,
    ZERO_VELOCITY,
    _parameters,
    _run,
    check_arguments,
    check_piece,
)
from tack.dataset.algorithms._common import _stand_in, _time_unit
from tack.dataset.algorithms._extract import _vertices
from tack.dataset.dataset import DataSet, Field
from tack.dataset.ghosts import Ghosts, masked_marks
from tack.dataset.locator import cached_locator
from tack.dataset.partitioned import PartitionedDataSet, agree, common_origin, fields_of
from tack.dataset.spaces import Values

__all__ = ["advect_pieces", "streamlines_pieces"]

_FIELDS = ("time", "steps", "status", "seed", "segments", "step", "travelled",
           "beyond_x", "beyond_y", "beyond_z", "beyond_time", "beyond_length")
_DTYPES = {"time": np.float64, "steps": np.int32, "status": np.int32, "seed": np.int64,
           "segments": np.int32, "step": np.float64, "travelled": np.float64,
           "beyond_x": np.float64, "beyond_y": np.float64, "beyond_z": np.float64,
           "beyond_time": np.float64, "beyond_length": np.float64}


class _Particles:
    """Particles on the host: positions (f64), and per particle ``time``,
    ``steps``, ``status``, ``seed`` (its global number), ``segments`` (the
    pieces' runs it has had, for ``streamlines``), ``step`` (its current step,
    which RK45 adapts; 0 before its first) and ``travelled`` (its path's length
    so far, for ``max_length``). A particle pushed out of the piece it was on
    also has ``beyond_*``, where the push would have ended had it gone the way
    to the boundary again, the move there and its time and length (``_route``
    tries it when no piece holds the particle); they stay on the host and are
    zero on arrival."""

    def __init__(self, x=None, **values):
        self.x = np.zeros((0, 3)) if x is None else np.asarray(x, np.float64).reshape(-1, 3)
        for name in _FIELDS:
            setattr(self, name, np.asarray(values.get(name, np.zeros(len(self.x))),
                                           _DTYPES[name]))

    def __len__(self):
        return len(self.x)

    def take(self, rows):
        return _Particles(self.x[rows], **{n: getattr(self, n)[rows] for n in _FIELDS})

    @staticmethod
    def joined(parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return _Particles()
        return _Particles(np.concatenate([p.x for p in parts]),
                          **{n: np.concatenate([getattr(p, n) for p in parts])
                             for n in _FIELDS})

    def message(self, device, rows=None):
        """These particles (or ``rows`` of them) as arrays to send."""
        part = self if rows is None else self.take(rows)
        out = _bits(part.x, device)
        for name in ("time", "step", "travelled"):
            out[name] = tack.array(np.ascontiguousarray(getattr(part, name)).view(np.uint64),
                                   tack.u64, device=device)
        for name in ("steps", "status", "segments"):
            out[name] = tack.array(getattr(part, name), tack.i32, device=device)
        out["seed"] = tack.array(part.seed, tack.i64, device=device)
        return out

    @staticmethod
    def received(message):
        return _Particles(_unbits(message),
                          **{n: message[n].numpy().view(np.float64)
                             for n in ("time", "step", "travelled")},
                          **{n: message[n].numpy() for n in ("steps", "status", "seed",
                                                             "segments")})


@tack.kernel
def _copy_stretches(src, src_times, src_at, count, dst_at, dst, dst_times):
    # Stretch i's ``count[i]`` points from ``src_at[i]`` to ``dst_at[i]``.
    for i in range(src_at.shape[0]):
        for k in range(count[i]):
            dst[dst_at[i] + k] = src[src_at[i] + k]
            dst_times[dst_at[i] + k] = src_times[src_at[i] + k]


@tack.kernel
def _put_points(points, times, at, xs, ts):
    for i in range(at.shape[0]):
        points[at[i]] = xs[i]
        times[at[i]] = ts[i]


@tack.kernel
def _mark_points(marks, at, mark):
    for i in range(at.shape[0]):
        marks[at[i]] = mark


@tack.kernel
def _line_points(starts, counts, line_offsets, line_points):
    # A polyline per stretch of two points or more, through its points in order.
    for i in range(starts.shape[0]):
        for k in range(counts[i]):
            line_points[line_offsets[i] + k] = starts[i] + k


class _Stretches:
    """The stretches a piece traced in one round, packed on its device: each particle's
    points end to end (``points``, ``times``), from ``at[q]``, ``count[q]`` of them; and
    on the host its ``seed``, ``segment`` and first point (``first``, where it started,
    for the piece set's split). ``extra`` adds a point to a stretch (``{q: (x, t)}``):
    where a particle pushed out went on from (``_route``). A tuple a particle, sliced
    on the host and joined in Python, was 0.7 s of 20,000 streamlines over pieces."""

    def __init__(self, trace, trace_times, lengths, capacity, particles, dtype):
        from tack.algorithms import exclusive_scan
        from tack.dataset.algorithms.streamlines import _paths

        m = int(lengths.shape[0])
        starts = tack.empty((m,), tack.i64)
        total = exclusive_scan(lengths, starts, m) if m else 0
        self.points = tack.empty((total,), tack.vec(3, dtype))
        self.times = tack.empty((total,), dtype)
        if m:
            _paths(trace, trace_times, lengths, starts, capacity, self.points, self.times)
        self.at = starts.numpy().astype(np.int64)
        self.count = lengths.numpy().astype(np.int64)
        self.seed = np.asarray(particles.seed, np.int64)
        self.segment = np.asarray(particles.segments, np.int64)
        self.first = np.asarray(particles.x, np.float64).astype(dtype.numpy_dtype).astype(
            np.float64)
        self.extra = {}


def _assembled(batches, rows_of, piece, device, time_unit):
    """The polyline dataset of the stretches ``rows_of(k)`` of each batch ``k`` of
    ``batches`` (``_Stretches``), in order of seed and segment: their points end to end
    (a stretch after its path's first starting at the point the one before ended at,
    that copy marked ``DUPLICATEPOINT``), a polyline per stretch of two points or more
    with ``seed`` and ``segment``, and ``time`` on the points."""
    from tack.dataset.polyhedra import PolylineTopology

    picked = [(k, np.asarray(rows_of(k), np.int64)) for k in range(len(batches))]
    picked = [(k, rows) for k, rows in picked if len(rows)]
    batch = np.concatenate([np.full(len(r), k, np.int64) for k, r in picked]) if picked \
        else np.zeros(0, np.int64)
    row = np.concatenate([r for _, r in picked]) if picked else np.zeros(0, np.int64)
    seed = (np.concatenate([batches[k].seed[r] for k, r in picked]) if picked
            else np.zeros(0, np.int64))
    segment = (np.concatenate([batches[k].segment[r] for k, r in picked]) if picked
               else np.zeros(0, np.int64))
    count = (np.concatenate([batches[k].count[r] for k, r in picked]) if picked
             else np.zeros(0, np.int64))
    extra = np.array([int(q) in batches[k].extra for k, q in zip(batch, row)], bool)
    order = np.lexsort((segment, seed))
    batch, row, seed, segment, count, extra = (a[order] for a in
                                               (batch, row, seed, segment, count, extra))
    size = count + extra
    starts = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64)
    total = int(size.sum())
    dtype = piece.dtype
    with device:
        points = tack.empty((total,), tack.vec(3, dtype))
        times = tack.empty((total,), dtype)
        for k, _ in picked:
            mine = np.flatnonzero(batch == k)
            b = batches[k]
            _copy_stretches(b.points, b.times, tack.array(b.at[row[mine]], tack.i64),
                            tack.array(count[mine], tack.i64),
                            tack.array(starts[mine], tack.i64), points, times)
        if extra.any():
            ends = np.flatnonzero(extra)
            xs = np.array([batches[batch[i]].extra[int(row[i])][0] for i in ends])
            ts = np.array([batches[batch[i]].extra[int(row[i])][1] for i in ends])
            _put_points(points, times, tack.array((starts + count)[ends], tack.i64),
                        tack.array(xs.astype(dtype.numpy_dtype), tack.vec(3, dtype)),
                        tack.array(ts.astype(dtype.numpy_dtype), dtype))
        marks = tack.zeros((total,), tack.u8)
        later = np.flatnonzero(segment > 0)
        if len(later):
            _mark_points(marks, tack.array(starts[later], tack.i64), int(Ghosts.DUPLICATEPOINT))
        lines = np.flatnonzero(size >= 2)
        offsets = np.concatenate([[0], np.cumsum(size[lines])]).astype(np.int64)
        members = tack.empty((max(int(offsets[-1]), 1),), tack.i64)
        if len(lines):
            _line_points(tack.array(starts[lines], tack.i64), tack.array(size[lines], tack.i64),
                         tack.array(offsets, tack.i64), members)
        if not len(lines):
            members = tack.empty((0,), tack.i64)
        topology = PolylineTopology(tack.array(offsets, tack.i64), members, num_points=total)
        out = DataSet(topology, points, dtype=dtype, ghosts=Ghosts(points=marks),
                      **piece._frame())
        out.fields["seed"] = Field(Values(out, "cells"), tack.array(seed[lines], tack.i64))
        out.fields["segment"] = Field(Values(out, "cells"),
                                      tack.array(segment[lines].astype(np.int32), tack.i32))
        out.fields["time"] = Field(Values(out, "points"), times, time_unit)
    return out


def _bits(x, device):
    bits = np.ascontiguousarray(np.asarray(x, np.float64).reshape(-1, 3)).view(np.uint64)
    return {f"x{axis}": tack.array(bits[:, axis].copy(), tack.u64, device=device)
            for axis in range(3)}


def _unbits(message):
    return np.stack([message[f"x{axis}"].numpy().view(np.float64) for axis in range(3)],
                    axis=1)


def advect_pieces(data, field, seeds, step_size, steps, integrator="rk4", unit="time",
                  neighbors=False, through=None, **adaptive):
    """``advect`` over the pieces of ``data``: the particles where they stopped, a
    ``PartitionedDataSet`` of one vertex dataset per piece -- each particle on
    the piece it stopped in, or left from -- with ``steps``, ``time``,
    ``status`` and ``seed`` (its number among every rank's seeds, in order).

    ``seeds`` are this rank's, an ``(n, 3)`` array; across MPI ranks each rank
    passes its own, numbered after the ranks before it."""
    blocks, pieces, finished, _, nothing, time_unit, members = _rounds(
        data, field, seeds, step_size, steps, integrator, record=False, who="advect",
        unit=unit, neighbors=neighbors, adaptive=adaptive, through=through)
    shares = [(g, piece, finished[g]) for g, piece in zip(blocks.local, pieces)]
    if members is not None:
        from tack.dataset.algorithms._piece_set import members_of

        (made, originals), (g, _, done) = members, shares[0]
        which = members_of(made, done.x)
        shares = [(g, piece, done.take(np.flatnonzero(which == k)))
                  for k, piece in enumerate(originals)]
    out = []
    for g, piece, done in shares:
        if piece is nothing and not len(done):
            continue                # a rank without pieces keeps its seeds no piece held
        order = np.argsort(done.seed, kind="stable")
        done = done.take(order)
        with blocks.device(g):
            vertices = _vertices(np.asarray(done.x, piece.dtype.numpy_dtype).reshape(-1, 3),
                                 piece)
            points = Values(vertices, "points")
            vertices.fields["steps"] = Field(points, tack.array(done.steps, tack.i32))
            vertices.fields["time"] = Field(points, tack.array(
                done.time.astype(piece.dtype.numpy_dtype), piece.dtype), time_unit)
            vertices.fields["status"] = Field(points, tack.array(done.status, tack.i32))
            vertices.fields["seed"] = Field(points, tack.array(done.seed, tack.i64))
        out.append(vertices)
    return PartitionedDataSet(out, world=blocks.world)


def streamlines_pieces(data, field, seeds, step_size, steps, integrator="rk4", unit="time",
                       neighbors=False, through=None, **adaptive):
    """``streamlines`` over the pieces of ``data``: each piece's share of the
    paths, a ``PartitionedDataSet`` of polyline datasets. A particle's path is
    cut where it crosses from piece to piece: each piece holds the stretches it
    traced, as polylines with ``seed`` (whose path) and ``segment`` (which
    stretch, from 0) on the cells and ``time`` on the points. A stretch after
    the first starts at the point the one before ended at, which that point's
    copy marks ``DUPLICATEPOINT``, so each path's points are owned once."""

    blocks, pieces, _, traced, nothing, time_unit, members = _rounds(
        data, field, seeds, step_size, steps, integrator, record=True, who="streamlines",
        unit=unit, neighbors=neighbors, adaptive=adaptive, through=through)
    out = []
    if members is not None:
        # A stretch through the rank's pieces is one stretch, on the piece holding
        # its first point.
        from tack.dataset.algorithms._piece_set import members_of

        (made, originals), g = members, blocks.local.start
        batches = traced[g]
        which = [members_of(made, b.first) for b in batches]
        for m, piece in enumerate(originals):
            out.append(_assembled(batches, lambda k, m=m: np.flatnonzero(which[k] == m),
                                  piece, blocks.device(g), time_unit))
        return PartitionedDataSet(out, world=blocks.world)
    for g, piece in zip(blocks.local, pieces):
        if piece is nothing:
            continue                # its seeds were traced on the pieces that held them
        batches = traced[g]
        out.append(_assembled(batches, lambda k, b=batches: np.arange(len(b[k].seed)),
                              piece, blocks.device(g), time_unit))
    return PartitionedDataSet(out, world=blocks.world)


def _rounds(data, field, seeds, step_size, steps, integrator, record, who, unit="time",
            neighbors=False, adaptive=None, through=None):
    """The rounds: ``(blocks, pieces, finished, traced, nothing, time_unit, members)``,
    the particles each piece finished with (the velocity resolved once a piece,
    ``fields_of``), with ``record`` each piece's stretches
    ``(seed, segment, positions, times)``, the piece of nothing standing in for a
    rank without pieces (``_stand_in``, else ``None``), the particles' unit of
    time, and where the rank's pieces were advected as one piece set
    (``_piece_set``), ``(made, the pieces)`` to give each piece its share back
    (else ``None``; ``pieces`` is then the set alone). ``step_size`` and ``adaptive`` are as ``who`` (``advect`` or
    ``streamlines``) was given them: their quantities are read in the units of the
    velocity the rounds resolve.

    ``through`` advects the rank through one mesh of its own instead of its pieces
    (an AMR hierarchy's over ranks, ``_amr_advection.across_ranks``): called with the
    pieces' origin, the piece of nothing, the longest step and its unit, it gives the
    block's piece, field, box,
    ``Routing``'s ``holds`` and ``_run``'s mesh options."""
    resolved = []

    def check():                             # what only a rank with pieces can see
        resolved.extend(fields_of(data, field, "advection"))
        for piece, own in zip(data, resolved):
            with piece.device:
                check_piece(piece, own)

    origin = common_origin(data, "advection over pieces", check=check)
    step_size, tolerance, min_step, max_step, max_length, terminal_speed = _parameters(
        data, field, unit, who, step_size, fields=resolved, **(adaptive or {}))
    adaptive = {"tolerance": tolerance, "min_step": min_step, "max_step": max_step,
                "max_length": max_length, "terminal_speed": terminal_speed}
    check_arguments(steps, integrator, step_size, unit=unit, **adaptive)
    # Each piece as it is: its hidden and refined cells are left out by the
    # search (masked_marks), so it keeps its topology and its locator.
    pieces, fields = list(data), list(resolved)
    # A rank with no pieces takes part through a piece of nothing: its block holds
    # no point, and sends its seeds to the pieces that do.
    nothing = _stand_in(data, origin)
    members = None
    route = None
    if through is not None:
        # The longest step a particle may take, for the reach of a halo: RK45's
        # max_step, by default twice step_size (_adaptive's), either way along a path.
        longest = abs(float(step_size))
        if integrator == "rk45":
            # Cash-Karp's fourth intermediate position uses signed stage
            # velocities whose coefficient magnitudes sum to 178/27.
            longest = (178 / 27) * (abs(float(max_step)) if max_step else 2 * longest)
        route = through(origin, nothing, longest, unit)
        pieces, fields = route.pieces, route.fields
    elif nothing is not None:
        pieces, fields = [nothing], [None]   # no particle ever stays on it
    else:
        # The rank's pieces as one mesh where they can be (_piece_set): particles
        # cross them inside one launch, and rounds are left for other ranks.
        from tack.dataset.algorithms._piece_set import piece_set

        made = piece_set(data, pieces, fields)
        if made is not None:
            members = (made, pieces)
            pieces, fields = [made[0]], [made[1]]
    blocks = tc.Blocks([piece.device for piece in pieces], data.world)
    locators = {}
    if route is None:
        for g, piece in zip(blocks.local, pieces):
            if piece.num_points:
                with piece.device:
                    locators[g] = cached_locator(piece)
        boxes = _boxes(blocks, pieces, locators)
    else:
        boxes = dict.fromkeys(blocks.local, route.box)
    pending, finished = _seeded(blocks, seeds, pieces[0], steps, resume=not record)
    time_unit = _time_unit(data, field, resolved)
    traced = {g: [] for g in blocks.local}
    # Over ranks a rank stops only with the others (stop_when): the rounds decide
    # together, and a piece's launches do not look alone.
    alone = blocks.world.size == 1
    for _ in range(int(steps) + 2):
        # Particles in flight, and whether any rank's caller wants to stop, in one
        # collective: every rank stops together. The caller is asked once a round.
        stop = int(stopping())
        flight, stops = blocks.all_reduce(
            {g: np.array([len(pending[g]), stop if g == blocks.local.start else 0])
             for g in blocks.local})
        if stops:
            raise Stopped("stopped by its caller")
        if not flight:
            break
        arrived, outside, extended = _route(blocks, pieces, locators, boxes, pending,
                                            None if route is None else route.holds)
        for g in blocks.local:
            for seed, x, t in extended[g]:          # the stretch goes on to there
                for batch in reversed(traced[g]):
                    rows = np.flatnonzero(batch.seed == seed)
                    if len(rows):
                        batch.extra[int(rows[-1])] = (x, t)
                        break
        for g in blocks.local:
            finished[g].append(outside[g])
            with _unchecked(not alone):
                pending[g], done = _advance(pieces[g - blocks.local.start],
                                            fields[g - blocks.local.start],
                                            arrived[g], step_size, steps, integrator,
                                            record, traced[g], unit, neighbors, adaptive,
                                            None if route is None else route.run)
            finished[g].append(done)
    else:
        raise RuntimeError("particles were still in flight after a round per step")
    done = {g: _Particles.joined(finished[g]) for g in blocks.local}
    if route is not None and not record:
        # The last accepted step can end in the halo before the next step gets
        # to request a handoff. Return the endpoint to the rank owning its leaf.
        g = blocks.local.start                # one block per AMR rank
        particles = done[g]
        ranks, _ = route.owners(particles.x)
        send = (ranks >= 0) & (ranks != g) & ((particles.status & int(SPATIAL_BOUNDS)) == 0)
        outgoing = {int(r): particles.message(blocks.device(g), np.flatnonzero(send & (ranks == r)))
                    for r in np.unique(ranks[send])}
        incoming = blocks.exchange({g: outgoing})[g]
        if outgoing or incoming:
            done[g] = _Particles.joined([particles.take(np.flatnonzero(~send)),
                                         *(_Particles.received(m) for m in incoming.values())])
    return blocks, pieces, done, traced, nothing, time_unit, members


def _boxes(blocks, pieces, locators):
    """This rank's pieces' boxes as their locators see them (``probe._held_box``),
    ``None`` for a piece with no points."""
    from tack.dataset.algorithms.probe import _held_box

    return {g: _held_box(piece, locators[g]) if piece.num_points else None
            for g, piece in zip(blocks.local, pieces)}


def _holder(blocks, pieces, locators):
    """``Routing``'s ``holds`` over this rank's pieces: how well one of a piece's own
    cells (not a ghost, nor hidden or refined: ``masked_marks``) holds each point, 0
    for none."""
    def holds(g, x):
        piece = pieces[g - blocks.local.start]
        with piece.device:
            cells, held = locators[g]._find_holding(x.astype(piece.dtype.numpy_dtype),
                                                    hidden=masked_marks(piece))
        cells = arrays.to_host(cells).astype(np.int64)
        owned = cells >= 0
        marks = None if piece.ghosts is None else piece.ghosts.cells
        if marks is not None:
            owned &= (marks.numpy()[np.maximum(cells, 0)] & Ghosts.SKIPPED_CELLS) == 0
        # Holding the point ranks ahead of coming within the tolerance, as one
        # dataset's locator ranks its cells.
        return np.where(owned, 1 + held.numpy(), 0)

    return holds


def _seeded(blocks, seeds, frame, steps, resume):
    """Number fresh seeds across ranks. Restore saved particles in the current
    coordinate frame and keep already stopped particles out of the routing rounds."""
    from tack.dataset.algorithms.advect import _resumed

    parts, numbered = [], []

    def read():
        offset = 0
        for part in (seeds if isinstance(seeds, PartitionedDataSet) and resume else [seeds]):
            values, state, ids = _resumed(part, frame) if resume else (part, None, None)
            if hasattr(values, "numpy"):
                host = np.asarray(values.numpy(), np.float64).reshape(-1, 3)
            else:
                host = np.asarray(values, np.float64).reshape(-1, 3) - np.asarray(frame.origin)
            n = len(host)
            fields = {"status": np.full(n, int(SUCCESS))}
            if state is not None:
                fields.update((key, array.numpy())
                              for key, array in zip(("time", "steps", "status"), state))
            if ids is None:
                fields["seed"] = offset + np.arange(n)
                numbered.append(slice(offset, offset + n))
            else:
                fields["seed"] = ids.numpy()
            parts.append(_Particles(host, **fields))
            offset += n

    agree(blocks.world, read)
    particles = parts[0] if len(parts) == 1 else _Particles.joined(parts)
    first = blocks.local.start
    offsets, _ = blocks.exclusive_scan({g: len(particles) if g == first else 0
                                        for g in blocks.local})
    for rows in numbered:
        particles.seed[rows] += offsets[first]
    pending = {g: _Particles() for g in blocks.local}
    finished = {g: [] for g in blocks.local}
    stopped = (particles.status & (int(SPATIAL_BOUNDS) | int(ZERO_VELOCITY))) != 0
    stopped |= particles.steps >= steps
    if stopped.any():
        finished[first].append(particles.take(np.flatnonzero(stopped)))
        particles = particles.take(np.flatnonzero(~stopped))
    pending[first] = particles
    return pending, finished


def _route(blocks, pieces, locators, boxes, pending, holds=None):
    """Each particle in flight to the lowest piece one of whose own cells holds it
    (``tack.communication.Routing``): ``(arrived, outside, extended)``, the
    particles each piece takes, those no piece takes, left with the piece they
    were on, and per piece ``(seed, x, time)`` for each particle that goes on
    from further along its push out (``_Particles``' ``beyond_*``)."""
    holds = holds or _holder(blocks, pieces, locators)
    routing = tc.Routing(blocks, {g: pending[g].x for g in blocks.local}, boxes, holds)
    # A particle no piece holds, pushed out of the piece it was on, may be in a
    # sliver between pieces whose shared faces are not one surface (a
    # hexahedron's bilinear face against a polyhedron's fanned one): it goes on
    # from where the push would have ended going the way to the boundary again,
    # if a piece holds that, that move counted in its time and length and
    # added to its stretch (``extended``).
    extended = {g: [] for g in blocks.local}
    candidates = {g: np.flatnonzero((routing.destination[g] < 0)
                                    & (pending[g].beyond_length > 0)) for g in blocks.local}
    if blocks.all_reduce({g: len(candidates[g]) for g in blocks.local}):
        moves = {g: np.stack([pending[g].beyond_x, pending[g].beyond_y, pending[g].beyond_z],
                             axis=1)[candidates[g]] for g in blocks.local}
        further = tc.Routing(blocks, {g: pending[g].x[candidates[g]] + moves[g]
                                      for g in blocks.local}, boxes, holds)
        for g in blocks.local:
            placed = further.destination[g] >= 0
            rows = candidates[g][placed]
            particles = pending[g]
            particles.x[rows] += moves[g][placed]
            particles.time[rows] += particles.beyond_time[rows]
            particles.travelled[rows] += particles.beyond_length[rows]
            extended[g] = [(int(particles.seed[r]), particles.x[r].copy(), float(particles.time[r]))
                           for r in rows.tolist()]
            # Where they went, as ``further`` found it: routing everyone again gave
            # the others what they had (a point's destination is its own), a third
            # Routing a round.
            routing.moved(g, rows, particles.x[rows], further.destination[g][placed])
    outside, state = {}, {}
    for g in blocks.local:
        particles = pending[g]
        if not len(particles):
            # Most blocks of many hold none in a round: nothing to send, and their
            # empty particles stand for what left (12 arrays a block a round made
            # and 9 sent were 59 s of a trace over 15,598 boxes).
            outside[g] = particles
            state[g] = {}
            continue
        left = particles.take(np.flatnonzero(routing.destination[g] < 0))
        left.status = left.status | int(SPATIAL_BOUNDS)
        never = left.steps == 0
        left.status[never] &= ~int(SUCCESS)          # a seed outside the mesh
        outside[g] = left
        message = particles.message(blocks.device(g))
        state[g] = {n: v for n, v in message.items() if not n.startswith("x")}
    arrived = {}
    for g, (x, values) in routing.send(state).items():
        if not len(x):
            arrived[g] = _Particles()
            continue
        values = {**values, **_bits(x, blocks.device(g))}
        arrived[g] = _Particles.received(values)
    return arrived, outside, extended


def _advance(piece, field, particles, step_size, steps, integrator, record, traced,
             unit="time", neighbors=False, adaptive=None, run=None):
    """Advect a piece's particles: ``(in flight, finished)``. With ``record``, their
    stretches here go into ``traced``, packed (``_Stretches``)."""
    if not len(particles):
        return particles, particles             # nothing in flight, nothing finished
    dtype = piece.dtype.numpy_dtype
    # A particle's step goes with it from piece to piece (RK45 adapts it); 0 is
    # one that has not stepped yet.
    step = np.where(particles.step > 0, particles.step, step_size).astype(dtype)
    resume = (particles.time.astype(dtype), particles.steps, particles.status, step,
              particles.travelled.astype(dtype))
    with piece.device:
        xs, times, taken, status, (trace, trace_times), lengths, capacity, carried = _run(
            piece, field, particles.x, step_size, steps, integrator, None, record,
            resume=resume, handoff=True, unit=unit, neighbors=neighbors, relative_seeds=True,
            **(adaptive or {}), **(run or {}))
    out = _Particles(xs.numpy().reshape(-1, 3), time=times.numpy(), steps=taken.numpy(),
                     status=status.numpy(), seed=particles.seed,
                     segments=particles.segments + 1, step=carried[0].numpy(),
                     travelled=carried[1].numpy(),
                     **dict(zip(("beyond_x", "beyond_y", "beyond_z"),
                                carried[2].numpy().reshape(-1, 3).astype(np.float64).T)),
                     beyond_time=carried[3].numpy(), beyond_length=carried[4].numpy())
    if record:
        with piece.device:
            traced.append(_Stretches(trace, trace_times, lengths, capacity, particles,
                                     piece.dtype))
    moving = (out.status & (int(HANDOFF) | int(SPATIAL_BOUNDS))) != 0
    stopped = (out.status & (int(TERMINATE) | int(ZERO_VELOCITY))) != 0
    flying = out.take(np.flatnonzero(moving & ~stopped))
    flying.status = flying.status & ~(int(HANDOFF) | int(SPATIAL_BOUNDS))
    return flying, out.take(np.flatnonzero(~(moving & ~stopped)))
