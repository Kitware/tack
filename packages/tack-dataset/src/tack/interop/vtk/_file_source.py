# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Single-output time-series source shared by Tack mesh and particle readers."""

import operator
import weakref
from pathlib import Path

from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import vtkDataArraySelection
from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkPartitionedDataSetCollection
from vtkmodules.vtkCommonExecutionModel import vtkAlgorithm
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP


class FileSource(VTKPythonAlgorithmBase):
    def __init__(self, mode="mesh"):
        if mode not in ("mesh", "particles"):
            raise ValueError("mode must be 'mesh' or 'particles'")
        if mode == "mesh":
            from tack.interop.vtk.amr_data import vtkTackAMRDataSet
            self._output_class = vtkTackAMRDataSet
        else:
            self._output_class = vtkPartitionedDataSetCollection
        super().__init__(nInputPorts=0, nOutputPorts=1, outputType=self._output_class.__name__)
        self._mode = mode
        self._filename = None
        self._steps = {}
        self._selection = vtkDataArraySelection()
        self._species = vtkDataArraySelection()
        owner = weakref.ref(self)
        def modified(*_):
            if (reader := owner()) is not None:
                reader.Modified()
        for selection in (self._selection, self._species):
            selection.AddObserver("ModifiedEvent", modified)
        self._max_level = None

    @property
    def mode(self):
        return self._mode

    def SetFileName(self, path):
        path = str(Path(path).expanduser()) if path else None
        if path != self._filename:
            steps = {}
            for time, index, fields, species in self._scan(path) if path else ():
                if time in steps:
                    raise ValueError(f"duplicate time {time} in {path}")
                steps[time] = index, fields, species
            self._filename = path
            self._steps = dict(sorted(steps.items()))
            self._selection.RemoveAllArrays()
            self._species.RemoveAllArrays()
            fields = dict.fromkeys(n for _, names, _ in steps.values() for n in names)
            for k, name in enumerate(fields):
                self._selection.AddArray(name, self.mode == "particles" or k == 0)
            for name in dict.fromkeys(n for _, _, species in steps.values() for n in species):
                self._species.AddArray(name, True)
            self.Modified()

    def GetFileName(self):
        return self._filename

    file_name = property(GetFileName, SetFileName)

    def GetCellDataArraySelection(self):
        return self._selection

    def GetPointDataArraySelection(self):
        return self._selection

    def GetParticleArraySelection(self):
        return self._selection

    def GetSpeciesSelection(self):
        return self._species

    def SetMaxLevel(self, level):
        level = None if level is None or level < 0 else operator.index(level)
        if level != self._max_level:
            self._max_level = level
            self.Modified()

    def GetMaxLevel(self):
        return self._max_level

    max_level = property(GetMaxLevel, SetMaxLevel)

    def RequestDataObject(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        if not isinstance(info.Get(vtkDataObject.DATA_OBJECT()), self._output_class):
            info.Set(vtkDataObject.DATA_OBJECT(), self._output_class())
        return 1

    def RequestInformation(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        info.Remove(SDDP.TIME_STEPS())
        info.Remove(SDDP.TIME_RANGE())
        info.Set(vtkAlgorithm.CAN_HANDLE_PIECE_REQUEST(), int(self._world().size > 1))
        times = tuple(self._steps)
        if times:
            info.Set(SDDP.TIME_STEPS(), times, len(times))
            info.Set(SDDP.TIME_RANGE(), (times[0], times[-1]), 2)
        return 1

    def RequestData(self, request, inInfo, outInfo):
        if not self._steps:
            raise ValueError("the reader needs a file containing at least one timestep")
        info = outInfo.GetInformationObject(0)
        time = next(iter(self._steps))
        if info.Has(SDDP.UPDATE_TIME_STEP()):
            wanted = info.Get(SDDP.UPDATE_TIME_STEP())
            time = min(self._steps, key=lambda t: abs(t - wanted))
        index, available, records = self._steps[time]
        species = None
        if self.mode == "particles":
            species = [n for n in records if self._species.ArrayIsEnabled(n)]
            available = dict.fromkeys(n for s in species for n in records[s])
        fields = [n for n in available if self._selection.ArrayIsEnabled(n)]
        data = self._read(index, fields, species)
        out = self.GetOutputData(outInfo, 0)
        if self.mode == "mesh":
            out.dataset = data
        else:
            from tack.interop.vtk import dataset_to_vtk
            out.ShallowCopy(dataset_to_vtk(data))
        out.GetInformation().Set(vtkDataObject.DATA_TIME_STEP(), time)
        return 1
