# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""Streamlines through AMR-Wind's hierarchy over MPI ranks: each rank reads its share of
the boxes (the reader's deal, or DEAL=space for slabs of space balanced by cells), and
the particles go through each rank's boxes and halo, routed to the rank of the finest
leaf holding them. Rank 0 gives every seed. CHECK=1 also runs one process on rank 0
and compares each path. `mpiexec -n N python amrwind_mpi.py [seeds] [steps]`."""
import os
import resource
import sys
import time

import numpy as np
from mpi4py import MPI

# The AMReX plotfile reader (``amrex_reader``), installed or checked out where
# AMREX_READER names.
if os.environ.get("AMREX_READER"):
    sys.path.insert(0, os.environ["AMREX_READER"])
import vtkmodules.vtkCommonDataModel  # noqa: F401
from amrex_reader import read_plotfile

import tack
import tack.dataset as td
from tack import communication as tc
from tack.interop.vtk import vtk_to_dataset

F = "velocity"
comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
PLOT = os.path.expanduser("~/Data/amrwind/plt255900")


def phase(label, f):
    comm.Barrier()
    t = time.perf_counter()
    out = f()
    tack.sync()
    times = comm.gather(time.perf_counter() - t, root=0)
    comm.Barrier()
    if rank == 0:
        print(f"  {label}: {max(times) * 1e3:.0f} ms slowest rank "
              f"({min(times) * 1e3:.0f} fastest)", flush=True)
    return out


owner = None
if os.environ.get("DEAL") == "space":
    from amrex_reader import read_header
    plot = read_header(PLOT)
    scale, centres, cells = 1.0, [], []
    for k, lv in enumerate(plot.levels):
        lo, hi = lv.boxes[:, 0], lv.boxes[:, 1] + 1
        centres.append((lo + hi) / 2 / scale)
        cells.append(np.prod(hi - lo, axis=1))
        if k < len(plot.ratios):
            r = plot.ratios[k]
            scale *= r if np.isscalar(r) else r[0]
    centres, cells = np.concatenate(centres), np.concatenate(cells)
    axis = int(np.argmax(centres.max(axis=0) - centres.min(axis=0)))
    order = np.argsort(centres[:, axis], kind="stable")
    share = np.cumsum(cells[order]) / cells.sum()
    owner = np.empty(len(cells), np.int64)
    owner[order] = np.minimum((share * size - 1e-12).astype(np.int64), size - 1)
vtk_amr = phase("read_plotfile", lambda: read_plotfile(PLOT, fields=[F], comm=comm,
                                                       owner=owner))
amr = phase("vtk_to_dataset", lambda: vtk_to_dataset(vtk_amr, copy=True,
                                                     world=tc.World(comm)))
boxes = [b for _, b in amr]
corners = []
for box in boxes:
    image = box.geometry.values
    start = np.asarray(box.origin) + image._origin
    corners.extend((start, start + (np.asarray(image.dims) - 1) * image._spacing))
bounds = comm.allgather((np.min(corners, axis=0), np.max(corners, axis=0)) if corners else None)
lo = np.min([b[0] for b in bounds if b is not None], axis=0)
hi = np.max([b[1] for b in bounds if b is not None], axis=0)
side = round(n ** (1 / 3))
axes = [np.linspace(lo[a] + 0.1 * (hi[a] - lo[a]), hi[a] - 0.1 * (hi[a] - lo[a]), side)
        for a in range(3)]
every = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
seeds = every if rank == 0 else np.zeros((0, 3))
cells = comm.gather(sum(b.num_cells for b in boxes), root=0)
if rank == 0:
    print(f"{size} ranks, {os.environ.get('TACK_CPU_THREADS', 'all')} threads a rank; {amr}; "
          f"deal {os.environ.get('DEAL', 'reader')}; cells a rank {min(cells)}-{max(cells)}; "
          f"{len(every)} seeds, {steps} RK4 steps of 0.5 s", flush=True)


def stretches(lines):
    out = {}
    for part in (lines if size > 1 else [lines]):
        x = part.geometry.values.numpy().reshape(-1, 3)
        offsets = part.topology.line_offsets.numpy()
        points = part.topology.line_points.numpy()
        segment = (part.fields["segment"].values.numpy() if size > 1
                   else np.zeros(len(offsets) - 1, dtype=int))
        for c, s in enumerate(part.fields["seed"].values.numpy().tolist()):
            out.setdefault(s, []).append((int(segment[c]),
                                          x[points[offsets[c]:offsets[c + 1]]]))
    return out


for run in range(3):
    lines = phase(f"streamlines, call {run + 1}", lambda: td.streamlines(amr, F, seeds, 0.5, steps))
    mine = stretches(lines)
    total = comm.allreduce(sum(len(x) - (k > 0) for v in mine.values() for k, x in v))
    pieces = comm.allreduce(sum(len(v) for v in mine.values()))
    if rank == 0:
        print(f"    {total} points in {pieces} stretches", flush=True)
halo_cells = amr._advection_layout[1].halo_cells if size > 1 else 0
halo = comm.gather((halo_cells, sum(b.num_cells for b in boxes)), root=0)
if rank == 0:
    print("  halo cells a rank (own cells): " + ", ".join(f"{h:,} ({o:,})" for h, o in halo),
          flush=True)
rss_unit = 1 if sys.platform == "darwin" else 1024
peak = comm.gather(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_unit / 2**30, root=0)
if rank == 0:
    print(f"peak RSS a rank {min(peak):.1f}-{max(peak):.1f} GiB", flush=True)
if os.environ.get("CHECK") == "1":
    del amr, boxes, vtk_amr, lines
    gathered = comm.gather(mine, root=0)
    if rank == 0:
        whole = vtk_to_dataset(read_plotfile(PLOT, fields=[F]), copy=True, world=tc.World())
        alone = td.streamlines(whole, F, every, 0.5, steps)
        x = alone.geometry.values.numpy().reshape(-1, 3)
        offsets = alone.topology.line_offsets.numpy()
        points = alone.topology.line_points.numpy()
        expected = {s: x[points[offsets[c]:offsets[c + 1]]]
                    for c, s in enumerate(alone.fields["seed"].values.numpy().tolist())}
        joined = {}
        for part in gathered:
            for s, v in part.items():
                joined.setdefault(s, []).extend(v)
        same = 0
        differ = len(expected.keys() - joined.keys())
        worst = 0.0
        for s, parts in joined.items():
            path = np.concatenate([x if k == 0 else x[1:] for k, (_, x)
                                   in enumerate(sorted(parts, key=lambda p: p[0]))])
            if s in expected and len(path) == len(expected[s]) and np.array_equal(path, expected[s]):
                same += 1
            else:
                differ += 1
                if s in expected and len(path) == len(expected[s]):
                    worst = max(worst, float(np.abs(path - expected[s]).max()))
        print(f"check: {same} paths as one process's bit for bit, {differ} not "
              f"(largest difference of equal-length ones {worst:.3g}); one process has "
              f"{len(expected)}, the ranks {len(joined)}", flush=True)
        if differ:
            raise SystemExit(1)
