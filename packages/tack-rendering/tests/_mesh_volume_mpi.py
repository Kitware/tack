# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_mesh_volume``'s check across MPI ranks: ``mpiexec -n 3 python
_mesh_volume_mpi.py``. Every rank holds its share of a mesh's pieces (a tetrahedral
mesh dealt cell by cell, round robin; a curvilinear grid cut by index ranges), and
renders it with ``MeshRenderer``, which redistributes the cells into a region a rank;
rank 0 compares the composited picture with one process's of the whole mesh, and
prints ``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_mesh_volume as case
from mpi4py import MPI

import tack.dataset as td
import tack.rendering as tr
from tack import communication as tc


def _interleaved(field, parts=6):
    whole = td.tetrahedralize(case._with_points(case._image(9), field))
    return whole, [td.extract_cells(whole, np.arange(k, whole.num_cells, parts))
                   for k in range(parts)]


def _curvilinear(field):
    whole = case._with_points(case._curvilinear(9), field)
    return whole, list(td.split(whole, (3, 2, 1), ghost_layers=1))


def _interlocking(field, parts=4):
    """Tetrahedra split by wavy surfaces, so a ray goes in and out of each piece."""
    whole = td.tetrahedralize(case._with_points(case._image(9), field))
    centres = np.asarray(td.cell_centers(whole).values.numpy(), np.float64).reshape(-1, 3)
    lo, hi = centres.min(axis=0), centres.max(axis=0)
    u = (centres - lo) / (hi - lo)
    wave = u[:, 0] + 0.3 * np.sin(7 * u[:, 1]) * np.cos(5 * u[:, 2])
    owner = np.clip(((wave + 0.3) / 1.6 * parts).astype(int), 0, parts - 1)
    return whole, [td.extract_cells(whole, np.flatnonzero(owner == k)) for k in range(parts)
                   if (owner == k).any()]


def check_fragments(world, checks):
    """``mode="fragments"``: the cells left where they are, each ray's stretches in
    each rank's cells merged by depth; one process's picture within a step at each
    crossing."""
    comm = MPI.COMM_WORLD
    for name, make in (("interlocking tetrahedra", _interlocking),
                       ("curvilinear pieces", _curvilinear)):
        for field, exact in ((lambda x: 0.5 + 0 * x[:, 0], True), (case._blob, False)):
            whole, pieces = make(field)
            share = [p for k, p in enumerate(pieces) if k % comm.size == comm.rank]
            renderer = tr.MeshRenderer(td.PartitionedDataSet(share, world), "f",
                                       mode="fragments")
            table = case._flat_table(0.05) if exact else case._ramp_table()
            options = {"unit_distance": 2.0} if exact else {"sample_distance": 0.25}
            got = renderer.render(case.VIEW, case.SIZE, table, 0.0, 1.0, **options)
            assert renderer.overflow == 0, (name, renderer.overflow)
            if comm.rank != 0:
                assert got is None
                continue
            want = tr.MeshRenderer(whole, "f").render(case.VIEW, case.SIZE, table, 0.0, 1.0,
                                                      **options)
            assert want[..., 3].max() > 0.2, name
            d = np.abs(got - want)
            assert d.max() < 0.05 and d.mean() < 2e-3, (name, exact, d.max(), d.mean())
            checks.append(f"fragments, {name}{' (constant)' if exact else ''}: "
                          f"max {d.max():.2g}, mean {d.mean():.2g}")
    # Progressive pictures composite the records as they stand, the open fragments
    # untouched, and end in the picture of a render without them, bit for bit.
    whole, pieces = _interlocking(case._blob)
    share = [p for k, p in enumerate(pieces) if k % comm.size == comm.rank]
    renderer = tr.MeshRenderer(td.PartitionedDataSet(share, world), "f", mode="fragments")
    options = {"sample_distance": 0.25, "budget": 3, "round_ms": None}
    plain = renderer.render(case.VIEW, case.SIZE, case._ramp_table(), 0.0, 1.0, **options)
    shown = []
    got = renderer.render(case.VIEW, case.SIZE, case._ramp_table(), 0.0, 1.0,
                          progress=shown.append, progress_ms=0.0, **options)
    if comm.rank == 0:
        assert len(shown) > 2
        np.testing.assert_array_equal(got, plain)
        checks.append(f"fragments, {len(shown)} progressive pictures")


def check_moving(world, checks):
    """Moving frames (#711): rank 0's proxy, probed over every rank's pieces, gives one
    process's picture bit for bit, redistributed or in fragments; others ``None``."""
    comm = MPI.COMM_WORLD
    whole, pieces = _interlocking(case._blob)
    share = [p for k, p in enumerate(pieces) if k % comm.size == comm.rank]
    args = (case.VIEW, case.SIZE, case._ramp_table(), 0.0, 1.0)
    want = tr.MeshRenderer(whole, "f").render(*args, moving=True) if comm.rank == 0 else None
    for mode in ("redistribute", "fragments"):
        got = tr.MeshRenderer(td.PartitionedDataSet(share, world), "f", mode=mode).render(
            *args, moving=True)
        if comm.rank == 0:
            d = np.abs(got - want)
            # The unit of opacity is every rank's pooled median, one process's its own.
            assert d.max() < 1e-3, (mode, d.max())
            checks.append(f"moving, {mode}: max {d.max():.2g}")
        else:
            assert got is None


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    checks = []
    check_moving(world, checks)
    check_fragments(world, checks)
    for name, make in (("interleaved tetrahedra", _interleaved),
                       ("curvilinear pieces", _curvilinear)):
        for field, exact in ((lambda x: 0.5 + 0 * x[:, 0], True), (case._blob, False)):
            whole, pieces = make(field)
            share = [p for k, p in enumerate(pieces) if k % comm.size == comm.rank]
            renderer = tr.MeshRenderer(td.PartitionedDataSet(share, world), "f")
            table = case._flat_table(0.05) if exact else case._ramp_table()
            options = {"unit_distance": 2.0} if exact else {"sample_distance": 0.25}
            got = renderer.render(case.VIEW, case.SIZE, table, 0.0, 1.0, **options)
            if comm.rank != 0:
                assert got is None
                continue
            want = tr.MeshRenderer(whole, "f").render(case.VIEW, case.SIZE, table, 0.0, 1.0,
                                                      **options)
            assert want[..., 3].max() > 0.2, name
            d = np.abs(got - want)
            if exact:
                assert d.max() < 2e-4, (name, d.max())
            else:
                assert d.max() < 0.03 and d.mean() < 1e-3, (name, d.max(), d.mean())
            checks.append(f"{name}{' (constant)' if exact else ''}: max {d.max():.2g}")
    if comm.rank == 0:
        print(f"ok on {comm.size} ranks: " + "; ".join(checks), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # A rank that fails leaves the others in a collective: end them all.
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
