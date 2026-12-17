# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_vtk_volume_mapper``'s check over MPI ranks: ``mpiexec -n 3 python
_vtk_mapper_mpi.py``. Every rank gives a ``TackVolumeMapper`` its part of an octree
(grown by its ghost ring); rank 0 draws it in a WebGPU window while the others
serve, and compares the window with the mapper's picture of the whole octree in one
process; it prints ``ok``."""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "..", "tack-dataset", "tests"))

import numpy as np
from mpi4py import MPI
from test_octree_local import local, parts
from test_octree_volume import octree

import tack.dataset as td
from tack import communication as tc
from tack.interop.vtk.octree_data import vtkTackOctreeGrid
from tack.interop.vtk.volume import TackVolumeMapper


def main():
    comm = MPI.COMM_WORLD
    world = tc.World(comm)
    whole = octree()
    part = td.ghost_cells(local(whole, parts(whole, "along the curve", world.size)[world.rank],
                                world))
    mapper = TackVolumeMapper(field="f", sample_distance=0.1)      # a fragment starts its steps
    mapper.SetInputDataObject(vtkTackOctreeGrid(part))
    if world.rank != 0:
        mapper.serve()
        return
    import test_vtk_volume_mapper as case

    window, _, _ = case._scene(mapper, case._property())
    window.Render()
    window.Render()                                   # a second frame, the renderer kept
    shown = case._pixels(window).astype(int)
    mapper.stop()
    alone = TackVolumeMapper(field="f", sample_distance=0.1)
    alone.SetInputDataObject(vtkTackOctreeGrid(whole))
    window1, _, _ = case._scene(alone, case._property())
    window1.Render()
    expected = case._pixels(window1).astype(int)
    assert (np.abs(expected[..., :3] - 255) > 10).any()
    difference = np.abs(shown[..., :3] - expected[..., :3]).max()
    assert difference <= 6, difference
    print(f"ok: {world.size} ranks", flush=True)


if __name__ == "__main__":
    main()
