# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A native Tack AMR hierarchy carried through the VTK pipeline."""

import numpy as np
from vtkmodules.util.numpy_support import get_vtk_array_type
from vtkmodules.vtkCommonCore import VTK_OVERLAPPING_AMR
from vtkmodules.vtkCommonDataModel import vtkDataObject

from tack import arrays
from tack.dataset import AMRDataSet, Constant, Ghosts

try:
    from vtkmodules.vtkFiltersPython import vtkPythonDataObject
except ImportError as exc:
    raise ImportError("vtkTackAMRDataSet requires a VTK build with vtkPythonDataObject "
                      "in vtkFiltersPython") from exc


class vtkTackAMRDataSet(vtkPythonDataObject):
    """VTK external data object holding an `AMRDataSet` in its native representation.

    The pipeline can inspect the hierarchy or request conversion to vtkOverlappingAMR.
    Copies of the wrapper retain the same native hierarchy.
    """

    def __init__(self, dataset=None):
        self.dataset = dataset

    @property
    def dataset(self):
        return self._dataset

    @dataset.setter
    def dataset(self, data):
        if data is not None and not isinstance(data, AMRDataSet):
            raise TypeError("vtkTackAMRDataSet holds a tack.dataset.AMRDataSet")
        self._dataset = data
        self.Modified()

    def OnInitialize(self):
        self.dataset = None

    def OnShallowCopy(self, source):
        self.dataset = getattr(source, "dataset", None)

    def OnDeepCopy(self, source):
        self.OnShallowCopy(source)

    def OnDescribe(self, summary):
        amr = self.dataset
        if amr is None:
            return False
        summary.SetKind("tack.amr")
        cells = vtkDataObject.FIELD_ASSOCIATION_CELLS
        if amr.world.size == 1:
            counts = [np.prod(b[:, 1] - b[:, 0], axis=1).sum()
                      for b in (amr.boxes(i) for i in range(amr.num_levels))]
            covered = sum(n // np.prod(r) for n, r in zip(counts[1:], amr.ratios))
            count = sum(counts) - covered
        else:
            # A distributed consumer adds up per-piece counts. A coarse cell
            # covered by a different rank's fine box is already marked here.
            count = 0
            for _, box in amr:
                marks = box.ghosts.cells if box.ghosts is not None else None
                count += box.num_cells if marks is None else np.count_nonzero(
                    (marks.numpy() & Ghosts.SKIPPED_CELLS) == 0)
        summary.SetNumberOfElements(cells, int(count))
        first = next(iter(amr), None)
        if first is not None:
            _, box = first
            for name, field in box.fields.entries():
                if isinstance(field.space, Constant):
                    values = field.values
                    summary.AddArray(name, cells, arrays.width_of(values) or 1,
                                     get_vtk_array_type(arrays.dtype_of(values).numpy_dtype))
        if amr._image_lattice is not None:
            spacing, zero = amr._image_lattice
            lo, hi = amr.level_domain(0)
            bounds = np.column_stack((zero + lo * spacing, zero + hi * spacing))
            if amr.dimension == 2:
                bounds[2] = zero[2]
            summary.SetBounds(np.sort(bounds, axis=1).ravel())
        return True

    def OnGetActualMemorySize(self):
        if self.dataset is None:
            return 0
        return sum(field.values.nbytes for _, box in self.dataset
                   for _, field in box.fields.entries()) // 1024

    def OnComputeRange(self, name, association, component):
        """Range on this piece, excluding hidden, duplicate and refined cells."""
        if self.dataset is None or association != vtkDataObject.FIELD_ASSOCIATION_CELLS:
            return None
        lo, hi = np.inf, -np.inf
        for _, box in self.dataset:
            field = box.fields.get((name, Constant))
            if field is None:
                continue
            width = arrays.width_of(field.values) or 1
            if component < -1 or component >= width:
                return None
            values = field.values.numpy().reshape(-1, width)
            marks = box.ghosts.cells if box.ghosts is not None else None
            if marks is not None:
                values = values[(marks.numpy() & Ghosts.SKIPPED_CELLS) == 0]
            values = (np.linalg.norm(values.astype(np.float64), axis=1) if component == -1
                      else values[:, component])
            usable = values[~np.isnan(values)]
            if usable.size:
                lo, hi = min(lo, usable.min()), max(hi, usable.max())
        return (float(lo), float(hi)) if lo <= hi else None

    def OnGetConvertedDataObjectType(self):
        return VTK_OVERLAPPING_AMR

    def OnConvertTo(self, output):
        from tack.interop.vtk import dataset_to_vtk

        if self.dataset is None or not output.IsA("vtkOverlappingAMR"):
            return False
        if any(len(set(r[:self.dataset.dimension])) > 1 for r in self.dataset.ratios):
            return False
        converted = dataset_to_vtk(self.dataset)
        if not output.IsA(converted.GetClassName()):
            return False
        output.ShallowCopy(converted)
        return True
