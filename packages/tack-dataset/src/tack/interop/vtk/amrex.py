# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""VTK source for AMReX plotfiles read by Tack."""

from pathlib import Path

from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import vtkDataArraySelection
from vtkmodules.vtkCommonDataModel import vtkDataObject
from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

from tack.interop.vtk import world
from tack.interop.vtk.amr_data import vtkTackAMRDataSet
from tack.io import amrex


class TackAMReXReader(VTKPythonAlgorithmBase):
    """Read a plotfile or a directory of plotfiles as a `vtkTackAMRDataSet`.

    Time steps use the physical times in the plotfile headers. The first field is
    enabled initially. Use `GetCellDataArraySelection()` to select fields and
    `SetMaxLevel()` to limit the finest level read.
    """

    def __init__(self):
        super().__init__(nInputPorts=0, nOutputPorts=1, outputType="vtkTackAMRDataSet")
        self._filename = None
        self._steps = {}
        self._selection = vtkDataArraySelection()
        self._selection.AddObserver("ModifiedEvent", lambda *_: self.Modified())
        self._max_level = None

    def SetFileName(self, path):
        path = str(Path(path).expanduser()) if path else None
        if path != self._filename:
            steps = {}
            if path:
                root = Path(path)
                paths = ([root] if (root / "Header").is_file() else
                         sorted(p for p in root.iterdir() if (p / "Header").is_file()))
                if not paths:
                    raise ValueError(f"no AMReX plotfiles in {root}")
                for p in paths:
                    header = amrex.read_header(p, max_level=0)
                    if header.time in steps:
                        raise ValueError(f"duplicate AMReX time {header.time} in {root}")
                    steps[header.time] = p, header.fields
            self._filename = path
            self._steps = dict(sorted(steps.items()))
            self._selection.RemoveAllArrays()
            names = dict.fromkeys(n for _, fields in self._steps.values() for n in fields)
            for k, name in enumerate(names):
                self._selection.AddArray(name, k == 0)
            self.Modified()

    def GetFileName(self):
        return self._filename

    file_name = property(GetFileName, SetFileName)

    def GetCellDataArraySelection(self):
        return self._selection

    def SetMaxLevel(self, level):
        level = None if level is None or level < 0 else int(level)
        if level != self._max_level:
            self._max_level = level
            self.Modified()

    def GetMaxLevel(self):
        return self._max_level

    max_level = property(GetMaxLevel, SetMaxLevel)

    def RequestDataObject(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), vtkTackAMRDataSet):
            info.Set(vtkDataObject.DATA_OBJECT(), vtkTackAMRDataSet())
        return 1

    def RequestInformation(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        info.Remove(SDDP.TIME_RANGE())
        info.Set(vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST(), int(world().size > 1))
        times = tuple(self._steps)
        if times:
            info.Set(SDDP.TIME_STEPS(), times, len(times))
            info.Set(SDDP.TIME_RANGE(), (times[0], times[-1]), 2)
        return 1

    def RequestData(self, request, inInfo, outInfo):
        if not self._steps:
            raise ValueError("set the AMReX plotfile name before updating the reader")
        info = outInfo.GetInformationObject(0)
        time = next(iter(self._steps))
        if info.Has(SDDP.UPDATE_TIME_STEP()):
            wanted = info.Get(SDDP.UPDATE_TIME_STEP())
            time = min(self._steps, key=lambda t: abs(t - wanted))
        path, available = self._steps[time]
        fields = [name for name in available if self._selection.ArrayIsEnabled(name)]
        output = self.GetOutputData(outInfo, 0)
        output.dataset = amrex.read_plotfile(path, fields, max_level=self._max_level, world=world())
        output.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), time)
        return 1
