# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_particles_across_pieces``' check under MPI: ``mpiexec -n 2 python
_particles_mpi.py``. Each rank advects from its share of the seeds over its share
of the pieces; rank 0 compares with one process given all of both, and prints
``ok`` or fails."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import test_particles_across_pieces as case
from mpi4py import MPI

from tack import communication as tc


def main():
    comm = MPI.COMM_WORLD
    gathered = comm.gather(case.particles_across(tc.World(comm)), root=0)
    if comm.rank == 0:
        alone = case.particles_across(tc.World())
        particles, lines = {}, {}
        for p, ln in gathered:
            assert not set(p) & set(particles), "a particle on two ranks"
            particles.update(p)
            for s, v in ln.items():
                lines.setdefault(s, []).extend(v)
        assert particles == alone[0], (particles, alone[0])
        assert {s: sorted(v) for s, v in lines.items()} == alone[1]
        print(f"ok: {len(particles)} particles on {comm.size} ranks", flush=True)
    # Unstructured pieces, a rank's as one piece set: one process's particles and
    # paths (its set holds every piece), a path's stretches split where it crosses ranks.
    gathered = comm.gather(case.particles_across_unstructured(tc.World(comm)), root=0)
    if comm.rank == 0:
        alone, alone_lines = case.particles_across_unstructured(tc.World())
        particles, lines = {}, {}
        for p, ln in gathered:
            assert not set(p) & set(particles), "a particle on two ranks"
            particles.update(p)
            for s, parts in ln.items():
                lines.setdefault(s, []).extend(parts)
        assert sorted(particles) == sorted(alone)
        for s, (x, n, status, t) in alone.items():
            got = particles[s]
            assert got[1:3] == (n, status), (s, got, alone[s])
            assert max(abs(a - b) for a, b in zip(got[0], x)) < 1e-5, (s, got, alone[s])
        assert sorted(lines) == sorted(alone_lines)
        for s, parts in alone_lines.items():
            want, got = case.path_of(parts), case.path_of(lines[s])
            assert got.shape == want.shape, (s, got.shape, want.shape)
            assert np.abs(got - want).max() < 1e-5, s
        print(f"ok: {len(particles)} particles and {len(lines)} paths over unstructured "
              f"pieces on {comm.size} ranks", flush=True)


if __name__ == "__main__":
    main()
