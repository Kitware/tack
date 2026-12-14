# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``Trajectories``: particles joined by their ids over the steps, held to a NumPy
reference -- ids of any integer type (AMReX's packed ``idcpu`` among them),
particles shuffled and missing at some steps, copies in a step counted once,
jumps splitting lines, selections, pieces whose particles move between them,
origins that change -- and over MPI ranks the particles moving between ranks
(``_trajectories_mpi.py``)."""

import itertools
import os

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.algorithms import segment_reduce

pytestmark = pytest.mark.quick


def float_type():
    device = tack.get_default_device()
    return tack.f64 if tack.f64 in device._backend.supported_dtypes else tack.f32


def simulation(n=40, steps=8, seed=0, id_type=np.uint64, wrap=None):
    """``steps`` steps of ``n`` particles: ids (large, as AMReX packs a rank into
    them), positions moving steadily, an energy and a charge; each step's
    particles shuffled, and a few missing at some steps. ``wrap`` is a periodic
    box's width along x. Returns a list of ``(ids, x, energy, charge, time)``."""
    rng = np.random.default_rng(seed)
    ids = (rng.permutation(n).astype(np.uint64) * np.uint64(7919)
           + (np.uint64(1) << np.uint64(40))).astype(id_type)
    x0 = rng.uniform(0.0, 1.0, (n, 3))
    v = rng.normal(0.0, 0.02, (n, 3))
    out = []
    for s in range(steps):
        alive = rng.permutation(n)[: n - int(rng.integers(0, 4))]
        x = x0[alive] + s * v[alive]
        if wrap is not None:
            x[:, 0] = np.mod(x[:, 0], wrap)
        out.append((ids[alive], x, 0.5 * s + np.arange(n)[alive] / n,
                    alive.astype(np.int32) % 3, 0.25 * s))
    return out


def cloud(ids, x, energy, charge, time, id_name="id"):
    dtype = float_type()
    data = td.point_cloud(x, fields={id_name: ids, "energy": energy.astype(dtype.numpy_dtype),
                                    "charge": charge}, dtype=dtype, units={"energy": "eV"})
    data.time, data.time_unit = time, "s"
    return data


def reference(steps, max_jump=np.inf, chosen=None):
    """The trajectories a NumPy loop finds: per line, its id, steps, positions and
    energies, lines by id then step, a line of one point dropped."""
    points = {}
    for s, (ids, x, energy, _, _) in enumerate(steps):
        for i, p in enumerate(ids.tolist()):
            if chosen is not None and p not in chosen:
                continue
            points.setdefault(p, {})
            points[p].setdefault(s, (x[i], energy[i]))      # a copy counts once
    lines = []
    for p in sorted(points):
        line = []
        for s in sorted(points[p]):
            xs, e = points[p][s]
            if line and np.any(np.abs(xs - line[-1][1]) > max_jump):
                lines.append((p, line))
                line = []
            line.append((s, xs, e))
        lines.append((p, line))
    return [(p, line) for p, line in lines if len(line) >= 2]


def check(out, want, id_name="id"):
    offsets = out.topology.line_offsets.numpy()
    assert out.num_cells == len(want), (out.num_cells, len(want))
    assert np.array_equal(out.topology.line_points.numpy(), np.arange(out.num_points))
    ids = out.fields[id_name].values.numpy()
    steps = out.fields["step"].values.numpy()
    energy = out.fields["energy"].values.numpy()
    x = out.world_positions()
    for c, (p, line) in enumerate(want):
        a, b = offsets[c], offsets[c + 1]
        assert b - a == len(line)
        assert np.all(ids[a:b] == p) and out.fields["particle"].values.numpy()[c] == p
        assert steps[a:b].tolist() == [s for s, _, _ in line]
        np.testing.assert_allclose(x[a:b], [xs for _, xs, _ in line],
                                   atol=1e-6 if out.dtype == tack.f32 else 1e-12)
        np.testing.assert_allclose(energy[a:b], [e for _, _, e in line])


@pytest.mark.parametrize("id_type", [np.uint64, np.int64, np.int32, np.int16])
def test_trajectories_join_each_particle_through_the_steps(id_type, backend):
    steps = simulation(id_type=id_type if id_type != np.int16 else np.int64)
    if id_type in (np.int32, np.int16):         # small ids, of a narrow type
        steps = [(np.searchsorted(np.unique(np.concatenate([s[0] for s in steps])),
                                  ids).astype(id_type), *rest) for ids, *rest in steps]
    trajectories = td.Trajectories("id")
    for step in steps:
        assert trajectories.update(cloud(*step)) is None
    out = trajectories.result()
    check(out, reference(steps))
    assert out.fields["time"].unit == "s" and out.fields["energy"].unit == "eV"
    np.testing.assert_allclose(out.fields["time"].values.numpy(),
                               0.25 * out.fields["step"].values.numpy())
    assert out.time == steps[-1][4] and trajectories.steps == len(steps)
    # The fields come along of their types; the result can be asked again.
    assert out.fields["charge"].values.dtype == tack.i32
    check(trajectories.result(), reference(steps))


def test_per_trajectory_questions_reduce_over_the_lines_offsets():
    steps = simulation()
    trajectories = td.Trajectories()
    for step in steps:
        trajectories.update(cloud(*step))
    out = trajectories.result()
    most = segment_reduce(out.fields["energy"].values, out.topology.line_offsets, "max")
    want = [max(e for _, _, e in line) for _, line in reference(steps)]
    np.testing.assert_allclose(most.numpy(), want)


def test_a_copy_of_a_particle_in_a_step_counts_once():
    steps = simulation()
    doubled = []
    for ids, x, energy, charge, time in steps:   # a ghost copy of the first three
        doubled.append((np.concatenate([ids, ids[:3]]), np.concatenate([x, x[:3]]),
                        np.concatenate([energy, energy[:3]]),
                        np.concatenate([charge, charge[:3]]), time))
    trajectories = td.Trajectories()
    for step in doubled:
        trajectories.update(cloud(*step))
    check(trajectories.result(), reference(steps))


def test_a_jump_across_a_periodic_box_ends_one_line_and_starts_another():
    steps = simulation(n=30, steps=12, seed=3, wrap=1.0)
    trajectories = td.Trajectories(max_jump=(0.5, np.inf, np.inf))
    for step in steps:
        trajectories.update(cloud(*step))
    want = reference(steps, max_jump=np.array([0.5, np.inf, np.inf]))
    assert len(want) > len({p for p, _ in want})          # some particle wrapped
    check(trajectories.result(), want)
    with pytest.raises(ValueError, match="positive distance"):
        td.Trajectories(max_jump=0.0)


def test_a_selection_keeps_its_particles_alone():
    steps = simulation()
    every = np.unique(np.concatenate([s[0] for s in steps]))
    chosen = every[::5]
    trajectories = td.Trajectories(select=chosen, fields="energy")
    for step in steps:
        trajectories.update(cloud(*step))
    out = trajectories.result()
    check(out, reference(steps, chosen=set(chosen.tolist())))
    assert "charge" not in out.fields
    nobody = td.Trajectories(select=[1, 2, 3])
    for step in steps:
        nobody.update(cloud(*step))
    empty = nobody.result()
    assert empty.num_points == 0 and empty.num_cells == 0


def test_particles_moving_between_pieces_keep_one_trajectory():
    steps = simulation(n=60, steps=10, seed=5)
    rng = np.random.default_rng(1)
    trajectories = td.Trajectories()
    for ids, x, energy, charge, time in steps:
        home = rng.integers(0, 3, len(ids))         # each step deals them anew
        pieces = [cloud(ids[home == k], x[home == k], energy[home == k],
                        charge[home == k], time) for k in range(3)]
        trajectories.update(td.PartitionedDataSet(pieces))
    out = trajectories.result()
    assert isinstance(out, td.PartitionedDataSet) and len(out) == 1
    check(out[0], reference(steps))


def test_steps_at_other_origins_are_moved_to_the_first_steps():
    steps = simulation()
    trajectories = td.Trajectories()
    for s, (ids, x, energy, charge, time) in enumerate(steps):
        dtype = float_type()
        data = td.point_cloud(x, fields={"id": ids, "energy": energy.astype(dtype.numpy_dtype),
                                         "charge": charge}, origin=(s, s, s), dtype=dtype)
        trajectories.update(data)
    check(trajectories.result(), reference(steps))


def test_the_id_field_takes_any_name_and_must_hold_integers():
    steps = simulation()
    trajectories = td.Trajectories("idcpu")
    for step in steps:
        trajectories.update(cloud(*step, id_name="idcpu"))
    check(trajectories.result(), reference(steps), id_name="idcpu")
    with pytest.raises(KeyError, match="no id field 'id'"):
        td.Trajectories().update(cloud(*steps[0], id_name="idcpu"))
    with pytest.raises(TypeError, match="one integer per point"):
        td.Trajectories("energy").update(cloud(*steps[0]))
    with pytest.raises(ValueError, match="needs a step first"):
        td.Trajectories().result()


def test_duplicate_positions_do_not_move_jump_endpoints(backend):
    t = td.Trajectories(max_jump=2)
    for xs in ((0, 90), (1,), (90, 1), (91,)):
        t.update(td.point_cloud([(x, 0, 0) for x in xs], fields={"id": np.ones(len(xs), np.int32)}))
    paths = t.result()
    np.testing.assert_array_equal(paths.world_positions()[:, 0], [0, 1, 90, 91])
    np.testing.assert_array_equal(paths.topology.line_offsets.numpy(), [0, 2, 4])


@pytest.mark.parametrize("chosen", [[], [-1], [2**32], [2**65]])
def test_empty_selection_keeps_the_schema_without_wrapping_ids(chosen):
    data = td.point_cloud([(0, 0, 0), (1, 0, 0)], fields={
        "id": np.array([0, 2**32 - 1], np.uint32), "charge": np.array([1, 2], np.int16)})
    t = td.Trajectories(select=chosen)
    t.update(data)
    t.update(data)
    out = t.result()
    assert out.num_points == out.num_cells == 0
    assert out.fields["id"].values.dtype == out.fields["particle"].values.dtype == tack.u32
    assert out.fields["charge"].values.dtype == tack.i16


def test_exact_packed_id_selection_and_particle_field(backend):
    largest = 2**64 - 1
    data = td.point_cloud([(0, 0, 0), (1, 1, 1)],
                          fields={"particle": np.array([largest, largest - 1], np.uint64)})
    t = td.Trajectories(ids="particle", select=[-1, largest])
    t.update(data)
    t.update(data)
    out = t.result()
    for association, count in (("points", 2), ("cells", 1)):
        ids = out.fields["particle", td.Values(out, association)].values
        np.testing.assert_array_equal(ids.numpy(), np.full(count, largest, np.uint64))


def test_update_validates_associations_and_commits_only_on_success():
    data = td.point_cloud([(1, 2, 3)], fields={"id": np.array([1]), "p": np.array([7], np.int32)})
    t = td.Trajectories()
    data.fields["step"] = data.fields["p"]
    with pytest.raises(ValueError, match="step"):
        t.update(data)
    assert t.steps == 0
    del data.fields["step"]
    t.update(data)
    data.fields["id"] = td.Field(td.Values(data, "cells"), tack.array(np.array([1])))
    with pytest.raises(TypeError, match="one integer per point"):
        t.update(data)
    data.fields["id"] = td.Field(td.Values(data, "points"), tack.array(np.array([1])))
    point_space = data.fields["p"].space
    data.fields["p"] = td.Field(td.Values(data, "cells"), tack.array(np.array([8], np.int32)))
    with pytest.raises(ValueError, match="point fields"):
        t.update(data)
    assert t.steps == 1
    data.fields["p"] = td.Field(point_space, tack.array(np.array([9], np.int32)))
    t.update(data)
    np.testing.assert_array_equal(t.result().fields["p"].values.numpy(), [7, 9])


def test_rebasing_preserves_small_residuals_and_timestamps(backend):
    t = td.Trajectories()
    for i, origin in enumerate((0., 2**27 + .25)):
        p = td.point_cloud([(0.25, 0, 0)], origin=(origin, 0, 0), dtype=tack.f32,
                           fields={"id": np.array([1])})
        p.time = 2**30 + i * .25
        t.update(p)
    out = t.result()
    np.testing.assert_array_equal(out.world_positions()[:, 0], [.25, .25])
    if float_type() == tack.f64:
        np.testing.assert_array_equal(out.fields["time"].values.numpy(), [2**30, 2**30 + .25])


def test_ghosts_do_not_override_the_owner_and_mixed_integer_ids_promote():
    from tack.dataset.ghosts import Ghosts

    t = td.Trajectories(select=[7])
    for index, dtype in enumerate((np.int16, np.uint32)):
        p = td.point_cloud([(90, 0, 0), (index, 0, 0)], fields={"id": np.full(2, 7, dtype)})
        p.ghosts = Ghosts(points=tack.array(np.array([Ghosts.DUPLICATEPOINT, 0], np.uint8)))
        t.update(p)
    paths = t.result()
    assert paths.fields["id"].values.dtype == tack.i64
    np.testing.assert_array_equal(paths.world_positions()[:, 0], [0, 1])


def test_input_time_is_carried_when_there_is_no_generated_time():
    p = td.point_cloud([(0, 0, 0)], fields={"id": np.array([3]), "time": np.array([8.])})
    t = td.Trajectories()
    p.time = 0.
    with pytest.raises(ValueError, match="time"):
        t.update(p)
    p.time = None
    t.update(p)
    t.update(p)
    np.testing.assert_array_equal(t.result().fields["time"].values.numpy(), [8., 8.])


def test_double_precision_step_can_join_a_single_precision_device(backend):
    t = td.Trajectories()
    first = td.point_cloud([(0, 0, 0)], dtype=tack.f32, fields={"id": np.array([1])})
    t.update(first)
    with tack.device("cpu"):
        second = td.point_cloud([(1.25, 0, 0)], origin=(2**27 + .25, 0, 0), dtype=tack.f64,
                                fields={"id": np.array([1])})
    t.update(second)
    paths = t.result()
    assert paths.device == first.device and paths.dtype == tack.f32
    np.testing.assert_array_equal(paths.world_positions()[:, 0], [0, 1.25])


def trajectories_across(world, steps):
    """This rank's trajectories of ``steps`` (``simulation``'s) whose particles are
    dealt anew each step over ``world``'s ranks and two pieces a rank, a rank
    holding none at some steps: the lines as ``(id, steps, positions,
    energies)``."""
    rng = np.random.default_rng(7)
    trajectories = td.Trajectories()
    for s, (ids, x, energy, charge, time) in enumerate(steps):
        home = rng.integers(0, 2 * world.size, len(ids))
        if s % 3 == 1:                               # nothing on the last rank
            home = home % (2 * world.size - 2)
        mine = [k for k in range(2 * world.size) if k // 2 == world.rank]
        pieces = [cloud(ids[home == k], x[home == k], energy[home == k],
                        charge[home == k], time) for k in mine if np.any(home == k)]
        trajectories.update(td.PartitionedDataSet(pieces, world=world))
    out = trajectories.result()[0]
    offsets = out.topology.line_offsets.numpy()
    ids, st = out.fields["id"].values.numpy(), out.fields["step"].values.numpy()
    x, e = out.world_positions(), out.fields["energy"].values.numpy()
    return [(int(ids[a]), st[a:b].tolist(), x[a:b], e[a:b])
            for a, b in itertools.pairwise(offsets)]


def test_trajectories_across_mpi_ranks(mpiexec, backend):
    script = os.path.join(os.path.dirname(__file__), "_trajectories_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script, backend)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr
