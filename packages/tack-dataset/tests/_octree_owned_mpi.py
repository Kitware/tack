# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_octree_owned``'s check under MPI: ``mpiexec -n 3 python _octree_owned_mpi.py``.
Each rank grows its part of a balanced octree (cut along the curve) by its ring;
the ranks' dual cells and contour pieces, gathered, are the whole's, the averages
over split trees are the whole's bit for bit, and rank 0 prints ``ok``."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_octree_owned as case
from mpi4py import MPI
from test_octree_ghosts import _balanced
from test_octree_local import local, parts

import tack.dataset as td
from tack import communication as tc
from tack.dataset.ghosts import Ghosts


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    for d in (2, 3):
        whole = _balanced(d)
        grown = td.ghost_cells(local(whole, parts(whole, "along the curve", world.size)
                                     [world.rank], world))
        cells = [c for part in comm.allgather(case._dual_cells(grown)) for c in part]
        assert sorted(cells) == sorted(case._dual_cells(whole))
        value = float(np.nanpercentile(whole.fields["s"].numpy()[whole.is_leaf], 45))
        mine = case._cells_by_points(td.contour(grown, "s", value), d)
        pieces = [c for part in comm.allgather(mine) for c in part]
        assert sorted(pieces) == sorted(case._cells_by_points(td.contour(whole, "s", value), d))
        up = td.average_up(grown)
        expected = dict(zip(case._named(whole, range(whole.num_nodes)),
                            td.average_up(whole).fields["s"].numpy()))
        held = case._held(up)
        for k, v in zip(case._named(up, np.flatnonzero(held)), up.fields["s"].numpy()[held]):
            assert v == expected[k] or (np.isnan(v) and np.isnan(expected[k])), k
        # Regions over ranks: the whole's, on every rank's own leaves and ghosts.
        islands = case._hidden_above(whole)
        regions = td.connected_components(islands).fields["region"].numpy()
        expected = dict(zip(case._named(islands, range(islands.num_nodes)), regions))
        part = td.ghost_cells(local(islands, parts(islands, "along the curve", world.size)
                                    [world.rank], world))
        out = td.connected_components(part)
        marks = out.marks.numpy()
        shown = out.is_leaf & ((marks & (Ghosts.HIDDENCELL | Ghosts.REMOTECELL)) == 0)
        for k, v in zip(case._named(out, np.flatnonzero(shown)),
                        out.fields["region"].numpy()[shown]):
            assert v == expected[k], k
    done = comm.gather(True, root=0)
    if comm.rank == 0 and all(done):
        print(f"ok: {comm.size} ranks", flush=True)


if __name__ == "__main__":
    main()
