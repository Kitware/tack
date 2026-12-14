# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_amr_dual``'s check under MPI: ``mpiexec -n 3 python _amr_dual_mpi.py
[device]`` (``cpu`` by default). Each rank holds a share of each level's boxes, dealt
in turn, in blocks, or all to the ranks but the last (which holds none); rank 0
checks that the ranks' contours together are one process's, triangle for triangle
(as sets of corner positions), with the same open edges, and that the ranks' dual
cells together are one process's, each on one rank (#557, step 2)."""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_amr_dual as case
from mpi4py import MPI
from test_amr import amr_of

import tack
import tack.dataset as td
from tack import communication as tc

#: The test hierarchies: (ratio, hide, centre, value).
CASES = {
    "a level jump of two": (2, 0.0, (3.2, 2.0, 1.9), 1.4),
    "ratio 4": (4, 0.0, (2.6, 2.4, 2.3), 1.6),
    "hidden cells": (2, 0.05, (3.2, 2.0, 1.9), 1.4),
    "more boxes than ranks": ("many", 0.0, (4.0, 4.0, 2.0), 1.7),
}


def hierarchy(ratio, hide, centre, keep=None, world=None):
    """The case's hierarchy, with ``keep(level, k)`` choosing the boxes this rank holds."""
    every = case._levels3(ratio, hide, as_levels=True)
    ratios = [4] if ratio == 4 else [2] * (len(every) - 1)
    chosen = [[box for k, box in enumerate(level) if keep is None or keep(lv, k, len(level))]
              for lv, level in enumerate(every)]
    return case._radial(amr_of(chosen, ratios, world=world), centre)


def deals(comm):
    """Ways to deal each level's boxes to the ranks: by name, ``keep(level, k, n)``."""
    r, size = comm.rank, comm.size
    return {
        "in turn": lambda level, k, n: k % size == r,
        "in blocks": lambda level, k, n: k * size // max(n, 1) == r,
        "none on the last": lambda level, k, n: k % (size - 1) == r if r < size - 1 else False,
        "levels apart": lambda level, k, n: level % size == r,
    }


def corners(points, rows):
    """Each row's corner positions, rounded, as a sorted tuple: a cell or triangle by
    where it is, whatever the points' numbering."""
    return [tuple(sorted({tuple(points[p]) for p in row})) for row in rows]


def triangles(surface):
    x = np.round(surface.positions().astype(np.float64), 5)
    rows = surface.topology.connectivity.numpy().reshape(-1, 3)
    return [t for t in corners(x, rows) if len(t) == 3]


def duals(dual):
    x = np.round(dual.positions().astype(np.float64), 6)
    return corners(x, dual.topology.connectivity.numpy().reshape(-1, 8))


def open_edges(tris):
    edges = Counter(tuple(sorted(e)) for a, b, c in tris for e in ((a, b), (b, c), (a, c)))
    return sum(1 for uses in edges.values() if uses == 1)


def main():
    comm = MPI.COMM_WORLD
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    tack.set_default_device(device)
    world = tc.World(comm)
    for name, (ratio, hide, centre, value) in CASES.items():
        alone = None
        if comm.rank == 0:
            whole = hierarchy(ratio, hide, centre)
            alone = (sorted(triangles(td.contour(whole, "r", value))),
                     sorted(duals(td.dual_grid(whole))))
        for deal, keep in deals(comm).items():
            amr = hierarchy(ratio, hide, centre, keep, world)
            mine = (triangles(td.contour(amr, "r", value)), duals(td.dual_grid(amr)))
            gathered = comm.gather(mine, root=0)
            if comm.rank == 0:
                tris = sorted(t for part, _ in gathered for t in part)
                cells = sorted(c for _, part in gathered for c in part)
                assert tris == alone[0], (name, deal, len(tris), len(alone[0]))
                assert cells == alone[1], (name, deal, len(cells), len(alone[1]))
                assert open_edges(tris) == open_edges(alone[0])
                print(f"ok: {name}, {deal}, {comm.size} ranks on {device}: "
                      f"{len(tris)} triangles {[len(p) for p, _ in gathered]}, "
                      f"{len(cells)} dual cells, {open_edges(tris)} open edges", flush=True)


if __name__ == "__main__":
    main()
