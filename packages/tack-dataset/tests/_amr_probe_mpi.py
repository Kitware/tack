# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_probe``'s checks over MPI ranks: ``mpiexec -n N python _amr_probe_mpi.py``.
Each rank holds a share of each level's boxes (2D and 3D, beside hidden cells, with
integer and vector fields; with 3 ranks one holds no level-0 box, with 4 one holds
none at all) and its share of the hard points. Its probe by the levels' lattices
must give what the box-by-box probe gives, bit for bit, over ranks; ``voxelize``
over the ranks must give what it gives over the whole hierarchy in one process.
Prints ``ok`` on rank 0, or fails."""

import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_amr_probe as case
from mpi4py import MPI
from test_amr import amr_of, hierarchy

import tack
import tack.dataset as td
from tack import communication as tc
from tack.dataset.algorithms._amr_probe import probe_hierarchy
from tack.dataset.algorithms._extract import _vertices
from tack.dataset.ghosts import Ghosts

# The module, not the function the package exports under its name.
probe_module = importlib.import_module("tack.dataset.algorithms.probe")


def _levels(d):
    """The whole hierarchy's boxes by level, hidden cells and the fields ``i`` (point
    integers) and ``v`` (cell vectors) added, the same on every rank."""
    rng = np.random.default_rng(d)
    levels = [list(level) for level in hierarchy(d=d).levels]
    for level in levels:
        for box in level:
            hidden = np.where(rng.random(box.num_cells) < 0.25, Ghosts.HIDDENCELL, 0)
            box.ghosts = Ghosts(cells=tack.array(hidden.astype(np.uint8)))
            box.fields["i"] = td.Field(td.H1(box), tack.array(
                np.round(box.positions()[:, 0] * 10).astype(np.int32)))
            box.fields["v"] = td.Field(td.Constant(box), tack.array(
                td.cell_centers(box).values.numpy().reshape(-1, 3).astype(np.float32),
                tack.vec3(tack.f32)))
    return levels


def _same(ours, theirs, what):
    assert list(ours.fields) == list(theirs.fields), (what, list(ours.fields))
    for name, field in theirs.fields.items():
        a, b = ours.fields[name].values.numpy(), field.values.numpy()
        assert a.dtype == b.dtype and ours.fields[name].unit == field.unit, (what, name)
        np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8),
                                      err_msg=f"{what}: {name}")


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    checked = 0
    for d in (2, 3):
        whole = amr_of(_levels(d), ratios=[2, 2])
        mine = [level[comm.rank::comm.size] for level in _levels(d)]
        amr = amr_of(mine, ratios=[2, 2], world=world)
        points = case._hard_points(whole, np.random.default_rng(10 + d))[comm.rank::comm.size]
        for fields in (None, ["i"]):
            ours = probe_hierarchy(amr, points, fields)        # by the lattices
            assert ours is not None
            _same(ours, case._box_by_box(amr, points, fields), f"{d}D {fields}")
            checked += len(points)
        # Points as datasets, two of them, the second on another origin.
        parts = np.array_split(points, 2)
        where = td.PartitionedDataSet([
            _vertices(parts[0], None, dtype=tack.f32),
            _vertices(parts[1] - 1.0, None, dtype=tack.f32, origin=(1.0, 1.0, 1.0))],
            world=world)
        ours = probe_hierarchy(amr, where, None)
        theirs = case._box_by_box(amr, where)
        for a, b in zip(ours, theirs):
            _same(a, b, f"{d}D pieces")
        # voxelize over the ranks is voxelize of the whole hierarchy in one process:
        # of one image on every rank (each rank sampling its share of the voxels),
        # and of an image of each rank's own (each sampling all of its own).
        for shift in (0.0, 0.1 * comm.rank):
            grid = td.uniform_grid((7, 9, 5) if d == 3 else (7, 9, 1),
                                   origin=(-0.3 + shift, -0.3, -0.3),
                                   spacing=(1.4, 1.1, 1.2) if d == 3 else (1.4, 1.1, 1.0))
            box_by_box = probe_module._probe_pieces
            probe_module._probe_pieces = None       # voxelize must not go box by box
            try:
                ours = td.voxelize(amr, grid, samples=3)
            finally:
                probe_module._probe_pieces = box_by_box
            _same(ours, td.voxelize(whole, grid, samples=3), f"{d}D voxelize {shift}")
            assert np.array_equal(ours.ghosts.cells.numpy(),
                                  td.voxelize(whole, grid, samples=3).ghosts.cells.numpy())
    total = comm.reduce(checked, root=0)
    if comm.rank == 0:
        print(f"ok: {total} points on {comm.size} ranks", flush=True)


if __name__ == "__main__":
    main()
