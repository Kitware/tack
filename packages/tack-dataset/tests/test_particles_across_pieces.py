# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Particles that cross the pieces of a partitioned dataset.

``advect`` and ``streamlines`` over a ``PartitionedDataSet`` route each
particle to the piece owning the cell that holds it, advance it there, and
hand it on when a whole step ends in a ghost cell. With a ghost layer wider
than a step, the paths are the whole mesh's up to rounding: here a helix
through a 2x2x2 split of a grid, against the same advection of the whole
grid. Without ghost cells they cross by the short step to the boundary and
differ by about a step. The same runs across MPI ranks, each rank with its
own seeds, give what one process gives (``_particles_mpi.py``).
"""

import os
from itertools import pairwise

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset import Ghosts, ParticleStatus
from tack.runtime import dispatch
from tack.runtime.cpu import CPUBackend

# The quick tier takes the fast ones; across MPI ranks and over generated ghost
# cells (20 s and 5 s) run in the whole suite and CI's mpi job.

SEEDS = np.array([[1.5, 1.0, 0.2], [0.4, 1.2, 0.5], [1.9, 1.9, 1.9], [1.0, 0.3, 0.1],
                  [5.0, 5.0, 5.0]], np.float32)       # the last outside the grid


class _SecondCPU(CPUBackend):
    """A CPU backend posing as another device's: its arrays are not the default's."""

    display_name = "second device"

    @property
    def memory_domain(self):
        return ("cpu", 1)


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


def helix(unit=None):
    """A grid with a velocity turning about (1, 1) and rising: steps of 0.02 move
    a particle at most 0.04, under the 0.1 cell of a ghost layer. With ``unit``,
    positions are in it and the velocity in it per second."""
    grid = td.uniform_grid((21, 21, 21), spacing=(0.1, 0.1, 0.1), unit=unit)
    x = grid.positions()
    v = np.stack([-(x[:, 1] - 1), x[:, 0] - 1, np.full(len(x), 0.3)], 1).astype(np.float32)
    grid.fields["v"] = td.Field(td.H1(grid), tack.array(v, tack.vec3()),
                                None if unit is None else f"{unit}/s")
    return grid


def by_seed(pieces):
    """Each particle by seed: position, steps, status, time; refuses duplicates."""
    out = {}
    for piece in pieces:
        f = {n: piece.fields[n].values.numpy() for n in ("seed", "steps", "status", "time")}
        for i, s in enumerate(f["seed"].tolist()):
            assert s not in out, f"particle {s} is on two pieces"
            out[s] = (piece.positions()[i], int(f["steps"][i]), int(f["status"][i]),
                      float(f["time"][i]))
    return out


@pytest.mark.quick
def test_a_pieces_held_box_is_its_locators():
    """Routing over pieces bounds each piece by its locator's box of its cells, found
    once with the locator, not by its positions on every call: the same box, grown
    by the locator's tolerance, at any origin."""
    from tack.dataset.algorithms.probe import _held_box
    from tack.dataset.locator import _TOLERANCE, cached_locator

    for piece in td.split(td.wavelet(4), 2, ghost_layers=1):
        far = td.DataSet(piece.topology, piece.geometry, fields=dict(piece.fields),
                         origin=(1.0e6, -2.0e6, 3.0e5))
        for data in (piece, far):
            lower, upper = _held_box(data, cached_locator(data))
            x = data.positions().astype(np.float64)
            grow = _TOLERANCE * np.linalg.norm(x.max(axis=0) - x.min(axis=0))
            np.testing.assert_allclose(lower, x.min(axis=0) - grow, rtol=0, atol=1e-6)
            np.testing.assert_allclose(upper, x.max(axis=0) + grow, rtol=0, atol=1e-6)


def test_advect_goes_on_from_its_own_output():
    grid = helix()
    once = td.advect(grid, "v", SEEDS, 0.05, 40)
    again = td.advect(grid, "v", td.advect(grid, "v", SEEDS, 0.05, 20), 0.05, 40)
    np.testing.assert_array_equal(again.positions(), once.positions())
    for name in ("steps", "time", "status"):
        np.testing.assert_array_equal(again.fields[name].values.numpy(),
                                      once.fields[name].values.numpy())
    done = td.advect(grid, "v", once, 0.05, 40)       # nothing left to do
    np.testing.assert_array_equal(done.positions(), once.positions())
    with pytest.raises(ValueError, match="steps, time and status"):
        td.advect(grid, "v", td.extract_cells(grid, [0]), 0.05, 40)


@pytest.mark.parametrize("make", [pytest.param("split", marks=pytest.mark.quick),
                                  "generated"])
def test_pieces_with_a_ghost_layer_give_the_wholes_particles(make):
    grid = helix()
    whole = td.advect(grid, "v", SEEDS, 0.02, 200)
    if make == "split":
        pieces = td.split(grid, (2, 2, 2), ghost_layers=1)
    else:
        plain = [td.extract_cells(p, np.arange(p.num_cells)) for p in td.split(grid, (2, 2, 2))]
        for p in plain:
            p.ghosts = None
        pieces = td.ghost_cells(td.PartitionedDataSet(plain))
    got = by_seed(td.advect(pieces, "v", SEEDS, 0.02, 200))
    assert sorted(got) == list(range(len(SEEDS)))
    for q in range(len(SEEDS)):
        x, n, status, t = got[q]
        assert n == whole.fields["steps"].values.numpy()[q]
        assert status == whole.fields["status"].values.numpy()[q]
        np.testing.assert_allclose(x, whole.positions()[q], atol=1e-5)
        # A particle that left the domain was pushed just past its edge, as far as
        # its dataset's locator says it is out: the tolerance follows the
        # dataset's extent, so a piece's push and the whole's differ by about it.
        left = status & ParticleStatus.SPATIAL_BOUNDS
        assert t == pytest.approx(float(whole.fields["time"].values.numpy()[q]),
                                  rel=1e-5, abs=1e-5 if left else 0.0)
    assert got[4][2] == ParticleStatus.SPATIAL_BOUNDS              # seeded outside
    assert got[2][2] & ParticleStatus.SPATIAL_BOUNDS              # left through the top
    assert got[2][1] < 200



def test_a_particle_pushed_into_a_sliver_between_pieces_goes_on():
    """Pieces whose shared faces are not one surface (a hexahedron's bilinear face
    against a polyhedron's fanned one, in a split reading) leave slivers no piece
    holds. A particle pushed just out of one piece into such a sliver goes on
    from where the push would have ended going the way to the boundary again,
    if a piece holds that, with that move in its time, its path's length and its
    stretch; one that leaves the domain stops just outside it."""
    def block(x0):
        grid = td.uniform_grid((6, 11, 11), origin=(x0, 0.0, 0.0), spacing=(0.1, 0.1, 0.1),
                               dtype=tack.f64)
        v = np.zeros((grid.num_points, 3))
        v[:, 0] = 1.0
        grid.fields["v"] = td.Field(td.H1(grid), tack.array(v, tack.vec3(tack.f64)))
        return grid

    pieces = td.PartitionedDataSet([block(0.0), block(0.501)])     # a gap of 0.001
    seed = [[0.05, 0.5, 0.5]]
    out = by_seed(td.advect(pieces, "v", seed, 0.3, 100, step_unit="length", max_length=0.8))
    x, n, status, t = out[0]
    assert status & ParticleStatus.TERMINATE and not status & ParticleStatus.SPATIAL_BOUNDS
    np.testing.assert_allclose(x, [0.85, 0.5, 0.5], atol=1e-9)       # 0.8 from the seed
    assert t == pytest.approx(0.8, abs=1e-9)
    lines = td.streamlines(pieces, "v", seed, 0.3, 100, step_unit="length", max_length=0.8)
    total = 0.0
    for part in lines:
        if part.num_cells:
            offsets, ids = (a.numpy() for a in part.topology.lines())
            p = part.positions()
            total += sum(np.linalg.norm(np.diff(p[ids[a:b]], axis=0), axis=1).sum()
                         for a, b in pairwise(offsets))
    assert total == pytest.approx(0.8, abs=1e-9)                     # the gap crossed in a stretch
    out = by_seed(td.advect(pieces, "v", [[0.7, 0.5, 0.5]], 0.3, 100, step_unit="length"))
    x, n, status, t = out[0]
    assert status & ParticleStatus.SPATIAL_BOUNDS and 1.001 < x[0] < 1.002   # just outside

@pytest.mark.quick
def test_rk45_steps_go_with_the_particles_across_pieces():
    """RK45 adapts each particle's step, and the step goes with it from piece to
    piece (as does its path's length, for max_length): the pieces' particles
    are the whole's, as with fixed steps."""
    grid = helix()
    options = {"integrator": "rk45", "tolerance": 1e-5, "max_length": 3.0}
    whole = td.advect(grid, "v", SEEDS, 0.02, 400, **options)
    got = by_seed(td.advect(td.split(grid, (2, 2, 2), ghost_layers=1), "v", SEEDS, 0.02, 400,
                            **options))
    for q in range(len(SEEDS)):
        x, n, status, t = got[q]
        assert n == whole.fields["steps"].values.numpy()[q]
        assert status == whole.fields["status"].values.numpy()[q]
        np.testing.assert_allclose(x, whole.positions()[q], atol=1e-5)
        assert t == pytest.approx(float(whole.fields["time"].values.numpy()[q]), rel=1e-5)


@pytest.mark.quick
def test_a_terminal_speed_stops_particles_on_any_piece_as_on_the_whole():
    """A helix that slows as it rises: particles stop below the terminal speed
    wherever that happens, on the piece they are on, as on the whole grid."""
    grid = helix()
    x = grid.positions()
    v = grid.fields["v"].values.numpy() * (1.2 - 0.5 * x[:, 2])[:, None]
    grid.fields["v"] = td.Field(td.H1(grid), tack.array(v.astype(np.float32), tack.vec3()))
    options = {"integrator": "rk45", "tolerance": 1e-5, "terminal_speed": 0.25}
    whole = td.advect(grid, "v", SEEDS, 0.02, 400, **options)
    got = by_seed(td.advect(td.split(grid, (2, 2, 2), ghost_layers=1), "v", SEEDS, 0.02, 400,
                            **options))
    slow = whole.fields["status"].values.numpy() & ParticleStatus.SLOW_SPEED
    assert slow.sum() >= 2 * ParticleStatus.SLOW_SPEED      # some stop, mid-path
    for q in range(len(SEEDS)):
        x, n, status, t = got[q]
        assert n == whole.fields["steps"].values.numpy()[q]
        assert status == whole.fields["status"].values.numpy()[q]
        np.testing.assert_allclose(x, whole.positions()[q], atol=1e-5)


@pytest.mark.parametrize("budget", [1, 3])
def test_launches_of_a_few_steps_hand_particles_on_alike(budget, monkeypatch):
    """Advection in launches of a few steps (a GPU's) pauses particles after whole
    steps; a hand-off needs a step taken in this call, which a pause must not
    forget. Over ghosted pieces the particles and the streamlines' stretches
    are one launch's, bit for bit."""
    from tack.dataset.algorithms import _advection

    pieces = td.split(helix(), (2, 2, 2), ghost_layers=1)
    monkeypatch.setattr(_advection, "_CHUNKED_ON_CPU", True)
    monkeypatch.setattr(_advection, "_GROWTH", 1)
    runs = []
    for first in (10**9, budget):
        monkeypatch.setattr(_advection, "_FIRST_STEPS", first)
        particles = by_seed(td.advect(pieces, "v", SEEDS, 0.02, 200))
        paths = td.streamlines(pieces, "v", SEEDS[:4], 0.02, 200)
        runs.append((particles, [(p.positions(), p.fields["time"].values.numpy(),
                                  p.fields["seed"].values.numpy(),
                                  p.fields["segment"].values.numpy()) for p in paths]))
    (one, one_paths), (few, few_paths) = runs
    assert sorted(one) == sorted(few)
    for q in one:
        for a, b in zip(one[q], few[q]):
            np.testing.assert_array_equal(a, b)
    for a, b in zip(one_paths, few_paths):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


@pytest.mark.quick
def test_pieces_without_ghost_cells_cross_by_the_short_step():
    grid = helix()
    whole = td.advect(grid, "v", SEEDS, 0.02, 200)
    got = by_seed(td.advect(td.split(grid, (2, 2, 2)), "v", SEEDS, 0.02, 200))
    assert sorted(got) == list(range(len(SEEDS)))
    worst = max(float(np.abs(got[q][0] - whole.positions()[q]).max()) for q in range(4))
    assert 1e-4 < worst < 0.1           # off by about a step, not lost


@pytest.mark.quick
def test_streamlines_over_pieces_are_the_wholes_paths():
    grid = helix()
    whole = td.streamlines(grid, "v", SEEDS[:4], 0.02, 200)
    offsets = tack.arrays.to_host(whole.topology.line_offsets)
    members = tack.arrays.to_host(whole.topology.line_points)
    expected = {int(s): whole.positions()[members[offsets[c]:offsets[c + 1]]]
                for c, s in enumerate(whole.fields["seed"].values.numpy())}
    pieces = td.streamlines(td.split(grid, (2, 2, 2), ghost_layers=1), "v", SEEDS[:4],
                            0.02, 200)
    owned, stretches = {}, {}
    for piece in pieces:
        offsets = tack.arrays.to_host(piece.topology.line_offsets)
        members = tack.arrays.to_host(piece.topology.line_points)
        marks = piece.ghosts.points.numpy()
        times = piece.fields["time"].values.numpy()
        for c, (s, k) in enumerate(zip(piece.fields["seed"].values.numpy().tolist(),
                                       piece.fields["segment"].values.numpy().tolist())):
            stretches.setdefault(s, []).append(k)
            rows = members[offsets[c]:offsets[c + 1]]
            assert bool(marks[rows[0]] & Ghosts.DUPLICATEPOINT) == (k > 0)
            for r in rows:
                if not marks[r] & Ghosts.DUPLICATEPOINT:
                    owned.setdefault(s, []).append((times[r], piece.positions()[r]))
    for s, path in expected.items():
        got = np.array([x for _, x in sorted(owned[s], key=lambda e: e[0])])
        np.testing.assert_allclose(got, path, atol=1e-5)
        assert sorted(stretches[s]) == list(range(len(stretches[s])))
    assert max(len(v) for v in stretches.values()) > 2            # they do cross


@pytest.mark.quick
def test_pieces_on_two_devices():
    grid = helix()
    second = dispatch.as_device(_SecondCPU())
    pieces = td.PartitionedDataSet([p.to_device(second) if g % 2 else p for g, p in
                                    enumerate(td.split(grid, (2, 2, 2), ghost_layers=1))])
    out = td.advect(pieces, "v", SEEDS, 0.02, 200)
    assert [p.device for p in out] == [p.device for p in pieces]
    expected = by_seed(td.advect(td.split(grid, (2, 2, 2), ghost_layers=1), "v", SEEDS,
                                 0.02, 200))
    got = by_seed([p.to_device("cpu") for p in out])
    for q in expected:
        np.testing.assert_array_equal(got[q][0], expected[q][0])


def test_particles_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_particles_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and run.stdout.count("ok:") == 2, run.stdout + run.stderr


def particles_across(world):
    """Advection and streamlines over this rank's share of eight pieces, from this
    rank's share of the seeds: each particle by seed, and each seed's stretches."""
    grid = helix()
    every = list(td.split(grid, (2, 2, 2), ghost_layers=1))
    mine = np.array_split(np.arange(len(every)), world.size)[world.rank]
    seeds = np.array_split(SEEDS, world.size)[world.rank]
    pieces = td.PartitionedDataSet([every[i] for i in mine], world)
    particles = {s: (x.tolist(), n, status, t) for s, (x, n, status, t)
                 in by_seed(td.advect(pieces, "v", seeds, 0.02, 200)).items()}
    lines = {}
    for piece in td.streamlines(pieces, "v", seeds, 0.02, 200):
        for s, k in zip(piece.fields["seed"].values.numpy().tolist(),
                        piece.fields["segment"].values.numpy().tolist()):
            lines.setdefault(s, []).append(k)
    return particles, {s: sorted(v) for s, v in lines.items()}


def unstructured_pieces(grid, ghosts):
    """``grid`` split 2 x 2 x 2 as unstructured pieces, with a generated ghost layer or
    none: what the piece set takes (``_piece_set``)."""
    plain = [td.extract_cells(p, np.arange(p.num_cells)) for p in td.split(grid, (2, 2, 2))]
    for p in plain:
        p.ghosts = None
    return td.ghost_cells(td.PartitionedDataSet(plain)) if ghosts else td.PartitionedDataSet(plain)


def particles_across_unstructured(world):
    """``particles_across`` over unstructured pieces with a ghost layer: this rank's
    pieces are one piece set, and particles cross ranks by whole steps."""
    local = helix()
    origin = (1e8, -2e8, 3e8)
    grid = td.DataSet(local.topology, local.geometry, local.fields, origin=origin)
    every = list(unstructured_pieces(grid, ghosts=True))
    mine = np.array_split(np.arange(len(every)), world.size)[world.rank]
    seeds = np.array_split(SEEDS + np.asarray(origin), world.size)[world.rank]
    pieces = td.PartitionedDataSet([every[i] for i in mine], world)
    particles = {s: (x.tolist(), n, status, t) for s, (x, n, status, t)
                 in by_seed(td.advect(pieces, "v", seeds, 0.02, 200)).items()}
    return particles, stretches(td.streamlines(pieces, "v", seeds, 0.02, 200))


def stretches(lines):
    """Each seed's stretches of path, ``(segment, points)``, from streamlines' pieces."""
    out = {}
    for piece in lines:
        offsets, ids = (tack.arrays.to_host(a) for a in piece.topology.lines())
        x = piece.positions()
        seeds = piece.fields["seed"].values.numpy().tolist()
        segments = piece.fields["segment"].values.numpy().tolist()
        for c, (s, k) in enumerate(zip(seeds, segments)):
            out.setdefault(s, []).append((k, x[ids[offsets[c]:offsets[c + 1]]].tolist()))
    return out


def path_of(parts):
    """A seed's stretches joined in order, a point two stretches share once."""
    points = []
    for _, x in sorted(parts, key=lambda part: part[0]):
        if points and np.allclose(points[-1], x[0], atol=1e-6):
            x = x[1:]
        points.extend(x)
    return np.asarray(points)


@pytest.mark.quick
@pytest.mark.parametrize("ghosts", [False, True])
def test_a_ranks_unstructured_pieces_advect_as_one(ghosts):
    """A rank's unstructured pieces are one mesh (``_piece_set``): without ghost cells
    too, the particles and paths are the whole grid's up to rounding (by rounds they
    were off by about a step), and a path through them is one stretch. Each particle
    and stretch is on the piece holding it, every input piece with its output."""
    grid = helix()
    pieces = unstructured_pieces(grid, ghosts)
    whole = td.advect(grid, "v", SEEDS, 0.02, 200)
    out = td.advect(pieces, "v", SEEDS, 0.02, 200)
    assert len(out) == len(pieces)
    got = by_seed(out)
    for q in range(len(SEEDS)):
        x, n, status, _ = got[q]
        assert n == whole.fields["steps"].values.numpy()[q]
        assert status == whole.fields["status"].values.numpy()[q]
        np.testing.assert_allclose(x, whole.positions()[q], atol=1e-5)
    for piece, particles in zip(pieces, out):
        lo, hi = piece.positions().min(axis=0), piece.positions().max(axis=0)
        inside = np.all((particles.positions() >= lo - 1e-6)
                        & (particles.positions() <= hi + 1e-6), axis=1)
        status = particles.fields["status"].values.numpy()
        assert inside[(status & ParticleStatus.SPATIAL_BOUNDS) == 0].all()
    lines = td.streamlines(pieces, "v", SEEDS[:4], 0.02, 200)
    assert len(lines) == len(pieces)
    paths = td.streamlines(grid, "v", SEEDS[:4], 0.02, 200)
    assert sum(p.num_cells for p in lines) == paths.num_cells          # one stretch each
    assert sum(p.num_points for p in lines) == paths.num_points


def test_the_piece_set_is_kept_until_a_piece_changes():
    grid = helix()
    pieces = unstructured_pieces(grid, ghosts=False)
    td.advect(pieces, "v", SEEDS, 0.02, 10)
    kept = pieces.__dict__["_piece_set"]
    td.advect(pieces, "v", SEEDS, 0.02, 10)
    assert pieces.__dict__["_piece_set"] is kept
    first = next(iter(pieces))
    v = first.fields["v"].values
    tack.copyto(v, v.numpy() * 2)
    td.advect(pieces, "v", SEEDS, 0.02, 10)
    assert pieces.__dict__["_piece_set"] is not kept


def _root(array):
    buffer = array._buffer
    return getattr(buffer, "_root", buffer)


@pytest.mark.parametrize("mixed", [False, True])
def test_pieces_moved_to_a_device_are_views_of_one_set(mixed):
    """``PartitionedDataSet.to_device`` makes a rank's unstructured pieces one set there,
    each piece made of its views: positions, fields and marks a stretch of the set's,
    connectivity the set's less where the piece's points start; types and offsets
    implicit where the cells are of one shape (so the set's stored connectivity is its
    rows, not gathered), else the set's too. The device holds the set's arrays alone; a
    piece reads as before to a filter; and advection uses the set as it is, with the
    same particles."""
    from tack.arrays import ConstantArray
    from tack.runtime import memory_stats

    grid = helix()
    pieces = unstructured_pieces(grid, ghosts=False)
    if mixed:              # hexahedra beside tetrahedra
        parts = list(pieces)
        parts[1] = td.tetrahedralize(parts[1])
        pieces = td.PartitionedDataSet(parts)
    second = dispatch.as_device(_SecondCPU())
    moved = pieces.to_device(second)
    joined = moved._piece_mesh.joined
    topology = joined.topology
    assert [p.device for p in moved] == [second] * len(pieces)
    stored = [topology.connectivity, joined.geometry.values, joined.fields["v"].values]
    if mixed:
        # The set's cells read in place by shape, their ids listed once where they are
        # not one run; the pieces' groups stretches of them.
        stored += [topology.types, topology.offsets]
        stored += [g.args[1] for g in topology.groups() if type(g.args[1]) is tack.Array]
    else:
        assert isinstance(topology.types, ConstantArray)
    assert memory_stats.live(second) <= sum(a.nbytes for a in stored) + 4096   # small arrays
    for p in moved:
        assert _root(p.geometry.values) is _root(joined.geometry.values)
        assert _root(p.fields["v"].values) is _root(joined.fields["v"].values)
        assert _root(p.topology.connectivity.base.base.values) is _root(topology.connectivity)
        if mixed:
            assert _root(p.topology.types) is _root(topology.types)
    # One shape: the set's rows are its connectivity, and a piece's the set's stretch
    # read with its offset (_OffsetCells): neither gathered, only cell ids kept. Several:
    # the set gathered its rows by shape in to_device, and a piece's groups are their
    # stretches, so a filter on a piece gathers nothing.
    for dataset in (joined, *moved):
        before = memory_stats.live(second)
        td.cell_centers(dataset)
        kept = memory_stats.live(second) - before
        ids = np.dtype(dataset.topology.id_dtype.numpy_dtype).itemsize   # 8 under --ids=i64
        assert kept <= (1024 if mixed else ids * dataset.num_cells + 1024), kept
    for before, after in zip(pieces, moved):
        for name in ("types", "offsets", "connectivity"):
            np.testing.assert_array_equal(tack.arrays.to_host(getattr(after.topology, name)),
                                          tack.arrays.to_host(getattr(before.topology, name)))
        np.testing.assert_array_equal(td.cell_centers(after).values.numpy(),
                                      td.cell_centers(before).values.numpy())
    expected = by_seed(td.advect(pieces, "v", SEEDS, 0.02, 200))
    got = by_seed([p.to_device("cpu") for p in td.advect(moved, "v", SEEDS, 0.02, 200)])
    for q in expected:
        np.testing.assert_allclose(got[q][0], expected[q][0], atol=1e-6)
        assert got[q][1:3] == expected[q][1:3]


def _same_particles(got, expected, atol=1e-6):
    got, expected = by_seed(got), by_seed(expected)
    assert got.keys() == expected.keys()
    for q in expected:
        np.testing.assert_allclose(got[q][0], expected[q][0], atol=atol)
        assert got[q][1:3] == expected[q][1:3]


@pytest.mark.quick
def test_pieces_the_set_does_not_take_go_piece_by_piece(monkeypatch):
    """Pieces whose geometry is curved (order 2), or whose velocities differ in element
    type, are no set: they advect piece by piece, to the particles of straight pieces
    of one type advected piece by piece."""
    from tack.dataset.algorithms import _piece_set

    grid = helix()
    pieces = list(unstructured_pieces(grid, ghosts=False))
    with monkeypatch.context() as patch:
        patch.setattr(_piece_set, "piece_set", lambda *args: None)
        expected = td.advect(td.PartitionedDataSet(pieces), "v", SEEDS, 0.02, 100)
    curved = [td.extract_cells(p, np.arange(p.num_cells)) for p in pieces]
    for p in curved:
        p.geometry = td.project(p, p.geometry, td.H1(p, order=2))
    _same_particles(td.advect(td.PartitionedDataSet(curved), "v", SEEDS, 0.02, 100),
                    expected, atol=1e-5)
    assert len(td.streamlines(td.PartitionedDataSet(curved), "v", SEEDS, 0.02, 100))
    mixed = [td.extract_cells(p, np.arange(p.num_cells)) for p in pieces]
    v = mixed[0].fields["v"]
    mixed[0].fields["v"] = td.Field(v.space, tack.array(v.values.numpy().astype(np.float64),
                                                        tack.vec(3, tack.f64)))
    _same_particles(td.advect(td.PartitionedDataSet(mixed), "v", SEEDS, 0.02, 100),
                    expected, atol=1e-5)


def test_pieces_moved_to_a_device_keep_every_field_and_advect_as_any_pieces():
    """``to_device`` keeps fields the set cannot cut (order 2, ``L2``), moving them piece
    by piece; the moved pieces put in another ``PartitionedDataSet`` advect as the
    moved ones do; an implicit velocity on them is read as a stored one."""
    from tack.arrays import Components, ConstantArray

    @tack.func
    def first_coordinate(x):
        return x[0]

    grid = helix()
    pieces = unstructured_pieces(grid, ghosts=False)
    for p in pieces:
        p.fields["h2"] = td.interpolate(p, first_coordinate, td.H1(p, order=2))
        p.fields["l2"] = td.interpolate(p, first_coordinate, td.L2(p, order=1))
    second = dispatch.as_device(_SecondCPU())
    moved = pieces.to_device(second)
    for before, after in zip(pieces, moved):
        for name in ("h2", "l2"):
            np.testing.assert_array_equal(after.fields[name].values.numpy(),
                                          before.fields[name].values.numpy())
    expected = [p.to_device("cpu") for p in td.advect(moved, "v", SEEDS, 0.02, 100)]
    again = td.advect(td.PartitionedDataSet(list(moved)), "v", SEEDS, 0.02, 100)
    _same_particles([p.to_device("cpu") for p in again], expected)
    for p in moved:
        with p.device:
            n = p.num_cells
            p.fields["c"] = td.Field(td.Constant(p), Components(
                ConstantArray(0.3, n, dtype=tack.f32), ConstantArray(0.2, n, dtype=tack.f32),
                ConstantArray(0.1, n, dtype=tack.f32)))
            p.fields["s"] = td.Field(td.Constant(p), tack.full((n,), (0.3, 0.2, 0.1),
                                                              tack.vec3()))
    _same_particles([p.to_device("cpu") for p in td.advect(moved, "c", SEEDS, 0.02, 50)],
                    [p.to_device("cpu") for p in td.advect(moved, "s", SEEDS, 0.02, 50)])


def test_a_moved_piece_given_new_positions_is_no_longer_the_sets():
    """A piece ``to_device`` made, its positions then replaced, no longer reads the
    set's: advection uses its new positions, as over pieces put together afresh."""
    grid = helix()
    second = dispatch.as_device(_SecondCPU())
    moved = unstructured_pieces(grid, ghosts=False).to_device(second)
    first = moved[0]
    with second:
        first.geometry = tack.array((first.positions() + np.array([10, 0, 0])).astype(np.float32),
                                    tack.vec3())
    seeds = np.array([[10.1, 0.3, 0.3]], np.float32)
    got = td.advect(moved, "v", seeds, 0.01, 5)
    fresh = td.advect(td.PartitionedDataSet(list(moved)), "v", seeds, 0.01, 5)
    _same_particles([p.to_device("cpu") for p in got], [p.to_device("cpu") for p in fresh])
    assert max(int(p.fields["steps"].values.numpy().max(initial=0)) for p in got) == 5


@pytest.mark.quick
def test_shifted_ids_sum_in_64_bits():
    """``_shifted`` adds a shift to i32 ids in 64 bits, for a set past 2^31."""
    from tack.dataset.algorithms._piece_set import _shifted

    src = tack.array(np.array([500_000_000], np.int32), tack.i32)
    out = tack.zeros((1,), tack.i64)
    _shifted(src, 1, 2_000_000_000, out, 0)
    assert int(out.numpy()[0]) == 2_500_000_000


class _Velocity:
    """A field argument read on each piece (``on``), as a field expression is."""

    def __init__(self):
        self.calls = 0

    def on(self, piece):
        self.calls += 1
        return piece.fields["v"]


def test_a_velocity_read_on_each_piece():
    pieces = td.split(helix(), (2, 2, 2), ghost_layers=1)
    velocity = _Velocity()
    got = by_seed(td.advect(pieces, velocity, SEEDS, 0.02, 200))
    want = by_seed(td.advect(pieces, "v", SEEDS, 0.02, 200))
    for seed, (x, steps, status, time) in want.items():
        np.testing.assert_array_equal(got[seed][0], x)
        assert got[seed][1:] == (steps, status, time)
    assert velocity.calls == len(pieces)
    lines = td.streamlines(pieces, _Velocity(), SEEDS[:4], 0.02, 200)
    named = td.streamlines(pieces, "v", SEEDS[:4], 0.02, 200)
    assert [p.num_points for p in lines] == [p.num_points for p in named]
    with pytest.raises(TypeError, match="partition"):
        td.advect(pieces, pieces[0].fields["v"], SEEDS, 0.02, 10)


def test_quantities_read_the_velocity_on_each_piece_once():
    pieces = td.split(helix("m"), (2, 2, 2), ghost_layers=1)
    given = {"step_size": "0.02 s", "steps": 200, "terminal_speed": "30 cm/s"}
    velocity = _Velocity()
    got = by_seed(td.advect(pieces, velocity, SEEDS, **given))
    want = by_seed(td.advect(pieces, "v", SEEDS, **given))
    for seed, (x, steps, status, time) in want.items():
        np.testing.assert_array_equal(got[seed][0], x)
        assert got[seed][1:] == (steps, status, time)
    assert velocity.calls == len(pieces)
    velocity = _Velocity()
    lines = td.streamlines(pieces, velocity, SEEDS[:4], **given)
    named = td.streamlines(pieces, "v", SEEDS[:4], **given)
    assert [p.num_points for p in lines] == [p.num_points for p in named]
    assert velocity.calls == len(pieces)


def _two_hex_pieces():
    """Two pieces of two hexahedra each, a velocity along x."""
    grid = td.uniform_grid((5, 2, 2))
    grid.fields["v"] = td.Field(td.H1(grid), tack.full((grid.num_points,), (1., 0., 0.), tack.vec3()))
    return td.PartitionedDataSet([td.extract_cells(grid, cells) for cells in ([0, 1], [2, 3])])


def test_piece_transfer_preserves_fields_with_the_same_name():
    """Two fields of one name in different spaces both move with the pieces."""
    pieces = _two_hex_pieces()
    for p in pieces:
        for space, offset in ((td.H1(p), 1), (td.Constant(p), 100)):
            p.fields["u", space] = td.Field(space, tack.array(np.arange(space.size, dtype=np.float32) + offset))
    moved = pieces.to_device(dispatch.as_device(_SecondCPU()))
    for before, after in zip(pieces, moved):
        assert len(after.fields.named("u")) == 2
        for space in (td.H1, td.Constant):
            np.testing.assert_array_equal(after.fields["u", space].values.numpy(),
                                          before.fields["u", space].values.numpy())


def test_piece_transfer_converts_discontinuous_field_layout(backend, monkeypatch):
    """An L2 field moved with the set takes the layout its device chooses, as a piece
    moved alone does."""
    from test_l2_layout import _gpu_stand_in

    tack.set_default_device("cpu")
    pieces = _two_hex_pieces()
    monkeypatch.delenv("TACK_L2_LAYOUT", raising=False)
    target = _gpu_stand_in(monkeypatch) if backend == "cpu" else tack.device(backend)
    for p in pieces:
        space = td.L2(p, order=3)
        p.fields["dg"] = td.Field(space, tack.arange(space.size, dtype=tack.f32))
    moved = pieces.to_device(target)
    for before, after in zip(pieces, moved):
        expected = before.to_device(target).fields["dg"]
        assert after.fields["dg"].space.layout == expected.space.layout == "cells"
        np.testing.assert_array_equal(after.fields["dg"].values.numpy(), expected.values.numpy())


@pytest.mark.parametrize("moved,external", [(False, True), (True, True), (True, False)])
def test_piece_search_follows_position_edits_after_the_first_call(moved, external):
    """Positions written after the first call, by Tack or through DLPack, move the
    search and the pieces' boxes: a seed in the moved mesh advects, one outside goes to
    the nearest piece."""
    pieces = _two_hex_pieces()
    if moved:
        pieces = pieces.to_device(dispatch.as_device(_SecondCPU()))
    td.advect(pieces, "v", [[0.5, 0.5, 0.5]], 0.1, 1)
    mesh = getattr(pieces, "_piece_mesh", None)
    positions = pieces[0].geometry.values
    shift = np.array([10, 0, 0], np.float32)
    if external:
        np.from_dlpack(positions)[:] += shift
    else:
        tack.copyto(positions, positions.numpy() + shift)
    # An interior seed follows the moved mesh. An outside seed goes to the nearest piece.
    out = td.advect(pieces, "v", [[10.5, 0.5, 0.5], [12.5, 0.5, 0.5]], 0.1, 1)
    if moved and not external:
        assert pieces._piece_mesh is mesh  # the edited views still share their topology
    np.testing.assert_array_equal(out[0].fields["seed"].values.numpy(), [0, 1])
    np.testing.assert_allclose(out[0].positions()[0], [10.6, 0.5, 0.5], atol=1e-5)


def test_cached_copied_velocity_sees_a_later_dlpack_export(monkeypatch):
    """A velocity the set copied is copied again once it is exported and written
    outside Tack, which changes no revision."""
    from tack.dataset.algorithms import _piece_set

    monkeypatch.setattr(_piece_set, "_MOST_IMPLICIT", 0)
    pieces = _two_hex_pieces()
    seed = [[0.5, 0.5, 0.5]]
    first = td.advect(pieces, "v", seed, 0.1, 1)
    np.testing.assert_allclose(first[0].positions()[0], [0.6, 0.5, 0.5], atol=1e-5)
    shared = np.from_dlpack(pieces[0].fields["v"].values)
    for speed in (2, 3):
        shared[:, 0] = speed
        out = td.advect(pieces, "v", seed, 0.1, 1)
        np.testing.assert_allclose(out[0].positions()[0], [0.5 + 0.1 * speed, 0.5, 0.5],
                                   atol=1e-5)


def test_moved_piece_ghosts_preserve_missing_marks_and_advect_on_the_target(backend):
    """A piece without ghost marks, or without point marks, has none after the move,
    and particles cross the moved pieces on the target."""
    tack.set_default_device("cpu")
    grid = td.uniform_grid((4, 2, 2))
    grid.fields["v"] = td.Field(td.H1(grid), tack.full((grid.num_points,), (1., 0., 0.), tack.vec3()))
    a, b = (td.extract_cells(grid, cells) for cells in ([0, 1], [1, 2]))
    a.ghosts = td.Ghosts(cells=tack.array([0, td.Ghosts.DUPLICATECELL], tack.u8))
    b.ghosts = None
    pieces = td.PartitionedDataSet([a, b])
    target = dispatch.as_device(_SecondCPU()) if backend == "cpu" else tack.device(backend)
    moved = pieces.to_device(target)
    out = td.advect(moved, "v", [[0.5, 0.5, 0.5]], 0.1, 15)
    assert moved[1].ghosts is None
    assert moved[0].ghosts.points is None
    lines = td.streamlines(moved, "v", [[0.5, 0.5, 0.5]], 0.1, 15)
    np.testing.assert_allclose(lines[0].positions()[:, 0], 0.5 + 0.1 * np.arange(16), atol=1e-5)
    assert sum(p.num_points for p in out) == 1
    np.testing.assert_allclose(np.concatenate([p.positions() for p in out]), [[2., 0.5, 0.5]],
                               atol=1e-5)


@pytest.mark.parametrize("widths", [(tack.i64, tack.i64), (tack.i32, tack.i64)])
def test_piece_transfer_preserves_id_width_and_implicit_fields(widths):
    """Each moved piece keeps its id width (pieces of two widths move one by one) and
    its implicit fields."""
    pieces = []
    for p, width in zip(_two_hex_pieces(), widths):
        topo = p.topology
        topology = td.UnstructuredTopology(topo.types, topo.offsets, topo.connectivity,
                                           num_points=p.num_points, id_dtype=width)
        copied = td.DataSet(topology, p.geometry.values)
        space = td.Constant(copied)
        copied.fields["flag"] = td.Field(space, tack.arrays.ConstantArray(7, space.size, dtype=tack.i32))
        pieces.append(copied)
    moved = td.PartitionedDataSet(pieces).to_device(dispatch.as_device(_SecondCPU()))
    for width, p in zip(widths, moved):
        assert p.id_dtype == width
        assert isinstance(p.fields["flag"].values, tack.arrays.ConstantArray)
        np.testing.assert_array_equal(p.fields["flag"].values.numpy(), 7)


@pytest.mark.parametrize("device_seeds", [False, True])
def test_partitioned_particles_at_a_nonzero_origin(backend, device_seeds):
    """Over pieces far from zero, particles stay relative to the origin across rounds:
    the whole grid's particles and paths, seeds given on the host or the device."""
    local = td.uniform_grid((5, 2, 2))
    origin = (1e10, -2e10, 3e10)
    grid = td.DataSet(local.topology, local.geometry, origin=origin)
    grid.fields["v"] = td.Field(td.H1(grid), tack.full((grid.num_points,), (1., 0., 0.), tack.vec3()))
    pieces = td.PartitionedDataSet([td.extract_cells(grid, cells) for cells in ([0, 1], [2, 3])])
    relative = np.array([[0.5, 0.5, 0.5]], np.float32)
    seeds = tack.array(relative, tack.vec3()) if device_seeds else np.asarray(origin) + relative
    for run in (td.advect, td.streamlines):
        expected = run(grid, "v", seeds, 0.125, 20)
        parts = run(pieces, "v", seeds, 0.125, 20)
        assert all(p.origin == origin for p in parts)
        np.testing.assert_allclose(np.concatenate([p.positions() for p in parts]),
                                   expected.positions(), rtol=0, atol=1e-6)
