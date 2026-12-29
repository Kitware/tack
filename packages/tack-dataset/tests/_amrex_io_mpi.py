# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Check plotfile ownership, empty ranks and collective read errors."""

import sys
from pathlib import Path

from mpi4py import MPI

from tack.communication import World
from tack.io.amrex import read_plotfile

comm = MPI.COMM_WORLD
world = World(comm)
path = Path(sys.argv[1])
for partition in ("space", "file"):
    amr = read_plotfile(path, "density", world=world, partition=partition)
    local = [(level, box.num_cells) for level, box in amr]
    every = comm.allgather(local)
    assert [] in every
    assert sorted(box for rank in every for box in rank) == [(0, 64), (1, 16)]
    assert [len(amr.boxes(i)) for i in range(2)] == [1, 1]
    try:
        import vtkmodules.vtkCommonDataModel  # noqa: F401
    except ImportError:
        continue
    from tack.interop.vtk import dataset_to_vtk

    vtk_amr = dataset_to_vtk(amr)
    assert vtk_amr.IsA("vtkOverlappingAMR")
    assert [vtk_amr.GetDataSetAsCartesianGrid(i, 0) is not None
            for i in range(2)] == [bool(boxes) for boxes in amr.levels]

try:
    from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkDataObjectSummary

    from tack.interop.vtk import amrex as vtk_reader
except ImportError:
    pass  # Stock VTK (9.7) may lack vtkPythonDataObject and vtkDataObjectSummary.
else:
    # Use the MPI world even on an external-data-object build without VTK MPI.
    from unittest.mock import patch

    with patch.object(vtk_reader, "world", return_value=world):
        source = vtk_reader.TackAMReXReader()
        source.SetFileName(path)
        source.UpdatePiece(world.rank, world.size, 0)
        out = source.GetOutputDataObject(0)
        summary = vtkDataObjectSummary()
        assert all(comm.allgather(out.Describe(summary)))
        total = comm.allreduce(summary.GetNumberOfElements(vtkDataObject.FIELD_ASSOCIATION_CELLS))
        assert total == 64 - 4 + 16
        local = [level for level, _ in out.dataset]
        assert sorted(lv for rank in comm.allgather(local) for lv in rank) == [0, 1]

# Read into the cuts a read by space carries: the same boxes on every rank (#707).
space = read_plotfile(path, "density", world=world)
again = read_plotfile(path, "density", world=world, partition=space.cuts)
assert space.cuts is not None and again.cuts is space.cuts
assert ([(level, tuple(box.topology.offset)) for level, box in again]
        == [(level, tuple(box.topology.offset)) for level, box in space])

if comm.rank == 0:
    p = path / "Level_1" / "Cell_D_00000"
    p.write_bytes(p.read_bytes()[:-1])
comm.Barrier()
try:
    read_plotfile(path, "p", world=world)
except EOFError as exc:
    assert "short FAB" in str(exc)
else:
    raise AssertionError("all ranks should report the truncated FAB")
