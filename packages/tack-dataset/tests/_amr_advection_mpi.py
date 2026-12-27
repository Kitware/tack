# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_advection``'s check under MPI: ``mpiexec -n 2 python
_amr_advection_mpi.py [device]`` (``cpu`` by default; ``metal``, ``cuda``, ...: every
rank on that device, in f64 where it has it, else f32). Each rank holds a share of each level's boxes and of the
seeds; rank 0 compares the paths (the ranks' stretches joined) and where advect
leaves each particle with one process given the whole hierarchy and every seed, bit
for bit, including cell data on sibling faces."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_amr_advection as case
from mpi4py import MPI

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset.algorithms import _amr_advection as A
from tack.lang.types import set_default_float


def check_planar(comm):
    """A remote seed on a decreasing lattice, far from the dataset's coordinate origin.
    A resumed particle crosses the rank boundary; its seed id and elapsed time survive."""
    origin = np.array([1e8, -1e8, 5.0])
    boxes = []
    for i in range(4):
        if i // 2 != comm.rank:
            continue
        box = case._with_velocity(case.image((2 * i, 0), (2, 2), -1.0), "cells", case._uniform)
        box.origin = origin
        boxes.append(box)
    amr = td.AMRDataSet([boxes], world=tc.World(comm))
    seed = origin + np.array([[-6.25, -0.5, 0], [-9, -0.5, 0]]) if comm.rank == 0 else []
    first = td.advect(amr, "v", seed, 0.5, 3)
    crossed = td.advect(amr, "v", first, 0.5, 5)
    local_ids = [int(s) for part in crossed for s in part.fields["seed"].values.numpy()]
    assert comm.allgather(0 in local_ids) == [r == 0 for r in range(comm.size)]
    again = td.advect(amr, "v", crossed, 0.5, 8)
    rows = [(int(s), x.tolist(), int(n), float(t)) for part in again
            for s, x, n, t in zip(part.fields["seed"].values.numpy(), part.positions(),
                                  part.fields["steps"].values.numpy(), part.fields["time"].values.numpy())]
    every = comm.allgather(rows)
    assert sorted(row for part in every for row in part) == [
        (0, [-2.25, -0.5, 0], 8, 4.0), (1, [-9, -0.5, 0], 0, 0.0)]

    # A nonrepresentative box on one rank has a malformed field. Every rank must
    # raise before its peers start exchanging or indexing those values.
    if comm.rank == 0:
        bad = list(amr)[1][1]
        bad.fields["v"] = bad.fields["c"]
    with pytest.raises(TypeError, match="3-vectors"):
        td.advect(amr, "v", seed, 0.5, 1)


def check_rk45(comm):
    """Opposing stage velocities send the fourth Cash-Karp stage six units away
    during a unit step. The fifth-order result uses the velocity sampled out there."""
    def turning(x):
        v = case._uniform(x)
        v[(x[:, 0] >= 4.0) & (x[:, 0] < 4.1), 0] = -1
        return v

    def solve(world):
        boxes = [case._with_velocity(case.image((40 * i, 0), (40, 2), 0.1), "cells", turning)
                 for i in range(3) if world.size == 1 or i % world.size == world.rank]
        amr = td.AMRDataSet([boxes, []], [2], world=world)
        seeds = [[3.75, 0.05, 0.0]] if world.rank == 0 else []
        out = td.advect(amr, "v", seeds, 1, 1, integrator="rk45", min_step=1, max_step=1)
        parts = [out] if world.size == 1 else out
        return [x.tolist() for part in parts for x in part.positions()]

    got = [x for rank in comm.allgather(solve(tc.World(comm))) for x in rank]
    expected = solve(tc.World())
    assert got == expected, (got, expected)


def check_shifted_refinement(comm):
    """The logical child of the left coarse box physically meets the right one.
    Its field must be present for stages just across that physical boundary."""
    def solve(world):
        coarse = [case._with_velocity(case.image((i, 0), (8, 2), 1), "cells", case._uniform)
                  for i, rank in ((0, 1), (8, 0)) if world.size == 1 or world.rank == rank]
        fine = []
        if world.rank == world.size - 1:
            box = case.image((0, 0), (8, 4), 0.5, origin=(12, 0, 0))
            fine.append(case._with_velocity(box, "cells", lambda x: 2 * case._uniform(x)))
        amr = td.AMRDataSet([coarse, fine], [2], world=world)
        seeds = [[11.75, 0.5, 0]] if world.rank == 0 else []
        out = td.advect(amr, "v", seeds, 0.5, 4)
        return [x.tolist() for part in ([out] if world.size == 1 else out) for x in part.positions()]

    got = [x for rank in comm.allgather(solve(tc.World(comm))) for x in rank]
    expected = solve(tc.World())
    assert got == expected, (got, expected)


def check_kept_and_released(comm):
    """What advection keeps on the hierarchy over ranks (the boxes' search, the
    halo's layout and, for values Tack wrote, the halo's values) is counted by
    ``tack.memory_info`` and freed by ``release_search``; a second call reuses the
    halo kept, allocating nothing kept again; released on one rank alone, the next
    call makes it again on every rank, with the same paths."""
    import gc

    world = tc.World(comm)
    levels = []
    for level, h in zip(case.SPEC, case.SPACING):
        boxes = [b for lo, cells in level for b in case._cut(lo, cells)]
        chosen = np.array_split(np.arange(len(boxes)), comm.size)[comm.rank]
        levels.append([case._with_velocity(case.image(*boxes[i], h), "cells") for i in chosen])
    amr = case.amr_of(levels, [2, 2], world=world)
    seeds = np.array_split(case.SEEDS, comm.size)[comm.rank]

    def paths():
        lines = td.streamlines(amr, "v", seeds, case.STEP, 20)
        return [p.geometry.values.numpy().tolist() for p in lines]

    gc.collect()
    live = tack.memory_info().live
    first = paths()
    gc.collect()
    kept = tack.memory_info().live - live
    layout = amr._advection_layout[1]
    held = sum(a.nbytes for a in (layout.mesh.cell_start, layout.mesh.slot_start))
    # The halo's values and marks (f64 3-vectors and a byte a cell), kept.
    halo = layout.halo_cells * (1 + 3 * 8)
    del layout
    assert kept >= held + halo and held > 0, (kept, held, halo)
    assert "v" in amr._advection_values
    assert paths() == first
    gc.collect()
    assert tack.memory_info().live - live == kept
    if comm.rank == 0:
        amr.release_search()
    assert paths() == first
    amr.release_search()
    gc.collect()
    assert tack.memory_info().live == live, (tack.memory_info().live, live)
    assert paths() == first
    kept = comm.gather(kept, root=0)
    if comm.rank == 0:
        print(f"ok: kept {kept} bytes a rank, then released", flush=True)


def main():
    comm = MPI.COMM_WORLD
    device = tack.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    tack.set_default_device(device)
    # One process's paths are compared on the same device and in the same precision.
    set_default_float(tack.f64 if device._backend.supports_f64 else tack.f32)
    check_planar(comm)
    check_rk45(comm)
    check_shifted_refinement(comm)
    check_kept_and_released(comm)
    cases = [(on, deal, None) for on in ("points", "cells")
             for deal in ("blocks", "cards", "idle", "wide")]
    # Steps past a one-cell halo: RK45's default max_step, and steps backward.
    cases += [(on, case.FAR_STEPS[far][0], far) for on in ("points", "cells")
              for far in case.FAR_STEPS]
    # Each box its own arrays (read through tables), the halo sent in rounds of a
    # few bytes.
    cases += [(on, deal, "rounds") for on, deal in (("points", "wide"), ("cells", "cards"))]
    default, room = A._SEND_BYTES, A._batches.room
    for on, deal, far in cases:
        options = (case.FAR_STEPS[far][1] if far in case.FAR_STEPS
                   else {"apart": True} if far else {})
        # Rounds where the halo does not fit the room (none left, as under a spent
        # budget, without spilling a GPU's arrays), of a few bytes each.
        A._SEND_BYTES = 64 if far == "rounds" else default
        A._batches.room = (lambda device: 0) if far == "rounds" else room
        stretches, ends = case.amr_across(tc.World(comm), on, deal, **options)
        gathered = comm.gather((stretches, ends), root=0)
        if comm.rank == 0:
            alone_stretches, alone_ends = case.amr_across(tc.World(), on, deal, **options)
            every, finished = {}, {}
            for s, e in gathered:
                for seed, parts in s.items():
                    every.setdefault(seed, []).extend(parts)
                assert not set(e) & set(finished), "a particle on two ranks"
                finished.update(e)
            got, expected = case.joined(every), case.joined(alone_stretches)
            assert sorted(got) == sorted(expected), (sorted(got), sorted(expected))
            assert finished.keys() == alone_ends.keys()
            segments = sum(len(v) for v in every.values())
            assert all(got[s] == expected[s] for s in got), (on, deal)
            assert finished == alone_ends, (on, deal)
            print(f"ok: {on}, {deal}{', ' + far if far else ''}, {comm.size} ranks on "
                  f"{device}, {len(got)} paths in "
                  f"{segments} stretches, bit for bit", flush=True)


if __name__ == "__main__":
    main()
