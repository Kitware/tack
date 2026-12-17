# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A native Tack octree carried through the VTK pipeline."""

import numpy as np
from vtkmodules.util.numpy_support import get_vtk_array_type
from vtkmodules.vtkCommonCore import VTK_HYPER_TREE_GRID
from vtkmodules.vtkCommonDataModel import vtkDataObject

from tack import arrays
from tack.dataset import Ghosts, OctreeDataSet

try:
    from vtkmodules.vtkFiltersPython import vtkPythonDataObject
except ImportError as exc:
    raise ImportError("vtkTackOctreeGrid requires a VTK build with vtkPythonDataObject "
                      "in vtkFiltersPython") from exc

#: The leaves a piece describes and ranges over: its own visible ones.
_SKIPPED = int(Ghosts.REFINEDCELL | Ghosts.HIDDENCELL | Ghosts.REMOTECELL |
               Ghosts.DUPLICATECELL)


class vtkTackOctreeGrid(vtkPythonDataObject):
    """VTK external data object holding an `OctreeDataSet` in its native representation.

    Tack's octree filters (the VTK wrappers whose ``OCTREE_PORTS`` take one) take it
    and give one, so a chain of them never converts; VTK's own algorithms, views and
    writers get a ``vtkHyperTreeGrid`` through ``vtkExternalDataToDataObject``. Copies
    of the wrapper retain the same native octree.
    """

    def __init__(self, dataset=None):
        self.dataset = dataset

    @property
    def dataset(self):
        return self._dataset

    @dataset.setter
    def dataset(self, data):
        if data is not None and not isinstance(data, OctreeDataSet):
            raise TypeError("vtkTackOctreeGrid holds a tack.dataset.OctreeDataSet")
        self._dataset = data
        self.Modified()

    def OnInitialize(self):
        self.dataset = None

    def OnShallowCopy(self, source):
        self.dataset = getattr(source, "dataset", None)

    def OnDeepCopy(self, source):
        self.OnShallowCopy(source)

    def _shown(self):
        """The leaves this piece describes: its own visible ones."""
        return (self.dataset.marks.numpy() & _SKIPPED) == 0

    def OnDescribe(self, summary):
        octree = self.dataset
        if octree is None:
            return False
        summary.SetKind("tack.octree")
        cells = vtkDataObject.FIELD_ASSOCIATION_CELLS
        # Over ranks a consumer adds up the pieces' counts: each counts its own leaves.
        summary.SetNumberOfElements(cells, int(np.count_nonzero(self._shown())))
        for name, values in octree.fields.items():
            summary.AddArray(name, cells, arrays.width_of(values) or 1,
                             get_vtk_array_type(arrays.dtype_of(values).numpy_dtype))
        from tack.dataset.octree import _root_cells

        lo, size = _root_cells(octree.roots)               # a 2D octree's plane included
        origin = np.asarray(octree.origin, np.float64)
        bounds = np.column_stack((lo.min(axis=0), (lo + size).max(axis=0))) + origin[:, None]
        summary.SetBounds(np.sort(bounds, axis=1).ravel())
        return True

    def OnGetActualMemorySize(self):
        octree = self.dataset
        if octree is None:
            return 0
        structure = sum(a.nbytes for a in (octree.tree, octree.level, octree.key, octree.marks))
        return (structure + sum(v.nbytes for v in octree.fields.values())) // 1024

    def OnComputeRange(self, name, association, component):
        """Range on this piece over its own visible leaves."""
        octree = self.dataset
        if (octree is None or association != vtkDataObject.FIELD_ASSOCIATION_CELLS
                or name not in octree.fields):
            return None
        values = octree.fields[name]
        width = arrays.width_of(values) or 1
        if component < -1 or component >= width:
            return None
        values = np.asarray(values.numpy()).reshape(-1, width)[self._shown()]
        values = (np.linalg.norm(values.astype(np.float64), axis=1) if component == -1
                  else values[:, component])
        usable = values[~np.isnan(values)]
        return (float(usable.min()), float(usable.max())) if usable.size else None

    def OnGetConvertedDataObjectType(self):
        return VTK_HYPER_TREE_GRID

    def OnConvertTo(self, output):
        from tack.interop.vtk import dataset_to_vtk

        if self.dataset is None or not output.IsA("vtkHyperTreeGrid"):
            return False
        output.ShallowCopy(dataset_to_vtk(self.dataset))
        return True


def is_native_octree(data):
    """Whether ``data`` (a VTK data object) is a ``vtkTackOctreeGrid``."""
    return hasattr(data, "IsDataType") and data.IsDataType("vtkTackOctreeGrid")
