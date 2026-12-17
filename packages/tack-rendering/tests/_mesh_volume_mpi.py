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


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    checks = []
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
