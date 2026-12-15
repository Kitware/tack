# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""VTK source for openPMD series read by Tack."""

import operator

from tack.interop.vtk import world
from tack.interop.vtk._file_source import FileSource
from tack.io import openpmd


class TackOpenPMDReader(FileSource):
    """Read openPMD meshes as vtkTackAMRDataSet or particles as named species."""

    def __init__(self, mode="mesh"):
        super().__init__(mode)
        self._number_of_thetas = 12
        self._collection = False
        self._coordinates = None

    def _world(self):
        return world()

    def _scan(self, path):
        steps = openpmd.read_steps(path, self.mode)
        self._collection = any(step.collection for step in steps)
        for step in steps:
            names = (step.meshes if self.mode == "mesh" else
                     dict.fromkeys(n for ns in step.particles.values() for n in ns))
            yield step.time, step.iteration, names, step.particles

    def RequestDataObject(self, request, inInfo, outInfo):
        super().RequestDataObject(request, inInfo, outInfo)
        if self.mode == "mesh":
            self.GetOutputData(outInfo, 0)._convert_as_collection = self._collection
        return 1

    def SetNumThetas(self, value):
        value = operator.index(value)
        if value < 2:
            raise ValueError("number_of_thetas must be at least two")
        if value != self._number_of_thetas:
            self._number_of_thetas = value
            self.Modified()

    def GetNumThetas(self):
        return self._number_of_thetas

    number_of_thetas = property(GetNumThetas, SetNumThetas)

    def SetPositionCoordinates(self, x, y, z):
        """Map named openPMD position components to world axes, using None for zero."""
        coordinates = (x, y, z)
        if coordinates != self._coordinates:
            self._coordinates = coordinates
            self.Modified()

    def GetDataArraySelection(self):
        return self._selection

    def _read(self, index, fields, species):
        return openpmd.read_series(self.file_name, fields, iteration=index, mode=self.mode,
                                   species=species, max_level=self.max_level, world=self._world(),
                                   number_of_thetas=self.number_of_thetas, coordinates=self._coordinates)
