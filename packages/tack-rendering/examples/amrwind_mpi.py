# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""AMR-Wind's mag_vorticity volume rendered over MPI ranks: each rank reads its share of
the boxes (the reader's deal, or DEAL=space), renders its kd region and the ranks
composite by direct send. CHECK=1 also renders the whole on rank 0 in one process and
compares. BALANCE=1 cuts the regions for the transfer function (``balance=``);
MEASURED=N then cuts them again N times by each rank's last march.
`mpiexec -n N python amrwind_mpi.py`."""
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
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkRenderingCore import vtkCamera, vtkColorTransferFunction

import tack
import tack.rendering as tr
from tack import communication as tc
from tack.interop.vtk import vtk_to_dataset

F = "mag_vorticity"
PLOT = os.path.expanduser("~/Data/amrwind/plt255900")
comm = MPI.COMM_WORLD
rank, size_ = comm.Get_rank(), comm.Get_size()
tack.set_default_device(os.environ.get("DEVICE", "cpu"))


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
    owner[order] = np.minimum((share * size_ - 1e-12).astype(np.int64), size_ - 1)
source = phase("read_plotfile", lambda: read_plotfile(PLOT, fields=[F], comm=comm, owner=owner))
amr = phase("vtk_to_dataset", lambda: vtk_to_dataset(source, copy=False, world=tc.World(comm)))
lo, hi = 0.4, 2.0
color, opacity = vtkColorTransferFunction(), vtkPiecewiseFunction()
color.SetColorSpaceToDiverging()
color.AddRGBPoint(lo, 0.23, 0.30, 0.75)
color.AddRGBPoint(0.5 * (lo + hi), 0.86, 0.86, 0.86)
color.AddRGBPoint(hi, 0.71, 0.02, 0.15)
for x, a in ((0.0, 0.0), (lo, 0.0), (0.5 * (lo + hi), 0.05), (hi, 0.4)):
    opacity.AddPoint(x, a)
table = tr.vtk_table(color, opacity, lo, hi)
balance = (table, lo, hi) if os.environ.get("BALANCE") else None
renderer = phase("AMRRenderer (exchange and tables)",
                 lambda: tr.AMRRenderer(amr, F, balance=balance))

# The whole domain's bounds, as one process's view takes them.
o, s = renderer._lattice
dlo, dhi = (np.asarray(c, np.float64) for c in amr.domain)
b = np.empty(6)
b[0::2] = o + dlo * s
b[1::2] = o + dhi * s
centre = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
span = max(b[1] - b[0], b[3] - b[2], b[5] - b[4])
eye = centre + np.array([-0.9, -1.3, 0.9]) * span
camera = vtkCamera(position=tuple(eye), focal_point=tuple(centre), view_up=(0, 0, 1))
camera.view_angle = 30
distance = np.linalg.norm(eye - centre)
camera.SetClippingRange(0.05 * distance, distance + span)
size = (1280, 800)
view = tr.vtk_view(camera, size[0] / size[1])
if rank == 0:
    print(f"{size_} ranks, {os.environ.get('TACK_CPU_THREADS', 'all')} threads a rank, "
          f"{os.environ.get('DEVICE', 'cpu')}; deal {os.environ.get('DEAL', 'reader')}; "
          f"{'balanced for the table' if balance else 'balanced by cells'}; "
          f"{size[0]}x{size[1]}", flush=True)
for options in ({}, {"min_step": 4 * renderer.cell}):
    phase(f"first frame {options or 'full'}",
          lambda: renderer.render(view, size, table, lo, hi, **options))
    frames, marches, composites = [], [], []
    for _ in range(5):
        comm.Barrier()
        t = time.perf_counter()
        picture = renderer.render(view, size, table, lo, hi, **options)
        frames.append(time.perf_counter() - t)
        marches.append(renderer.timings["march_ms"])
        composites.append(renderer.timings["composite_ms"])
    frame = comm.gather(np.median(frames) * 1e3, root=0)
    march = comm.gather(np.median(marches), root=0)
    comp = comm.gather(np.median(composites), root=0)
    if rank == 0:
        print(f"  {options or 'full'}: frame {max(frame):.1f} ms (rank 0's median); march "
              f"{min(march):.1f}-{max(march):.1f} ms by rank, composite "
              f"{min(comp):.1f}-{max(comp):.1f} ms", flush=True)
        if os.environ.get("CHECK"):
            if "alone" not in globals():
                whole = vtk_to_dataset(read_plotfile(PLOT, fields=[F]), copy=False)
                alone = tr.AMRRenderer(whole, F)
            expected = alone.render(view, size, table, lo, hi, **options)
            diff = np.abs(picture - expected)
            print(f"    against one process: largest difference {diff.max():.3g}, mean "
                  f"{diff.mean():.2g}, alpha max {expected[..., 3].max():.3f}", flush=True)
            if os.environ.get("SAVE"):
                np.save(os.environ["SAVE"] + f"_{len(options)}.npy",
                        np.stack([picture, expected]))
for step in range(int(os.environ.get("MEASURED", "0"))):
    # Cut again by what each rank's last full frame took, then time full frames.
    renderer.render(view, size, table, lo, hi)
    phase(f"rebalance(measured=True), step {step + 1}",
          lambda: renderer.rebalance(measured=True))
    renderer.render(view, size, table, lo, hi)
    frames, marches = [], []
    for _ in range(5):
        comm.Barrier()
        t = time.perf_counter()
        renderer.render(view, size, table, lo, hi)
        frames.append(time.perf_counter() - t)
        marches.append(renderer.timings["march_ms"])
    frame = comm.gather(np.median(frames) * 1e3, root=0)
    march = comm.gather(np.median(marches), root=0)
    if rank == 0:
        print(f"  measured step {step + 1}, full: frame {max(frame):.1f} ms; march "
              f"{min(march):.1f}-{max(march):.1f} ms by rank", flush=True)
peak = comm.gather(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, root=0)
if rank == 0:
    print(f"peak RSS a rank {min(peak):.1f}-{max(peak):.1f} GiB", flush=True)
