# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A native Tack AMR hierarchy carried through the VTK pipeline."""

import numpy as np
from vtkmodules.util.numpy_support import get_vtk_array_type
from vtkmodules.vtkCommonCore import VTK_OVERLAPPING_AMR, VTK_PARTITIONED_DATA_SET_COLLECTION
from vtkmodules.vtkCommonDataModel import vtkDataObject

from tack import arrays
from tack.dataset import H1, AMRDataSet, Constant, Ghosts

try:
    from vtkmodules.vtkFiltersPython import vtkPythonDataObject
except ImportError as exc:
    raise ImportError("vtkTackAMRDataSet requires a VTK build with vtkPythonDataObject "
                      "in vtkFiltersPython") from exc


class vtkTackAMRDataSet(vtkPythonDataObject):
    """VTK external data object holding an `AMRDataSet` in its native representation.

    The pipeline can inspect the hierarchy or request conversion to a native VTK object.
    Copies of the wrapper retain the same native hierarchy.
    """

    def __init__(self, dataset=None):
        self._convert_as_collection = False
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
        self._convert_as_collection = getattr(source, "_convert_as_collection", False)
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
                if isinstance(field.space, (Constant, H1)):
                    values = field.values
                    assoc = cells if isinstance(field.space, Constant) else vtkDataObject.FIELD_ASSOCIATION_POINTS
                    summary.AddArray(name, assoc, arrays.width_of(values) or 1,
                                     get_vtk_array_type(arrays.dtype_of(values).numpy_dtype))
            if any(isinstance(f.space, H1) for _, f in box.fields.entries()):
                count = 0
                for _, part in amr:
                    marks = part.ghosts.points if part.ghosts is not None else None
                    count += part.num_points if marks is None else np.count_nonzero(
                        (marks.numpy() & Ghosts.SKIPPED_POINTS) == 0)
                summary.SetNumberOfElements(vtkDataObject.FIELD_ASSOCIATION_POINTS, int(count))
        if amr._image_lattice is not None:
            spacing, zero = amr._image_lattice
            lo, hi = amr.level_domain(0)
            bounds = np.column_stack((zero + lo * spacing, zero + hi * spacing))
            bounds[amr.dimension:] = zero[amr.dimension:, None]
            summary.SetBounds(np.sort(bounds, axis=1).ravel())
        elif first is not None:
            low, high = np.full(3, np.inf), np.full(3, -np.inf)
            for _, box in amr:
                xyz = box.world_positions()
                low, high = np.minimum(low, xyz.min(axis=0)), np.maximum(high, xyz.max(axis=0))
            summary.SetBounds(np.column_stack((low, high)).ravel())
        return True

    def OnGetActualMemorySize(self):
        if self.dataset is None:
            return 0
        return sum(field.values.nbytes for _, box in self.dataset
                   for _, field in box.fields.entries()) // 1024

    def OnComputeRange(self, name, association, component):
        """Range on this piece, excluding hidden, duplicate and refined cells."""
        cell = association == vtkDataObject.FIELD_ASSOCIATION_CELLS
        if self.dataset is None or not (cell or association == vtkDataObject.FIELD_ASSOCIATION_POINTS):
            return None
        lo, hi = np.inf, -np.inf
        for _, box in self.dataset:
            field = box.fields.get((name, Constant if cell else H1))
            if field is None:
                continue
            width = arrays.width_of(field.values) or 1
            if component < -1 or component >= width:
                return None
            values = field.values.numpy().reshape(-1, width)
            if box.ghosts is not None:
                marks = box.ghosts.cells if cell else box.ghosts.points
                skipped = Ghosts.SKIPPED_CELLS if cell else Ghosts.SKIPPED_POINTS
                if marks is not None:
                    values = values[(marks.numpy() & skipped) == 0]
            values = (np.linalg.norm(values.astype(np.float64), axis=1) if component == -1
                      else values[:, component])
            usable = values[~np.isnan(values)]
            if usable.size:
                lo, hi = min(lo, usable.min()), max(hi, usable.max())
        return (float(lo), float(hi)) if lo <= hi else None

    def OnGetConvertedDataObjectType(self):
        return VTK_PARTITIONED_DATA_SET_COLLECTION if self._convert_as_collection else VTK_OVERLAPPING_AMR

    def OnConvertTo(self, output):
        from tack.interop.vtk import dataset_to_vtk

        if self.dataset is None:
            return False
        if self._convert_as_collection and output.IsA("vtkPartitionedDataSetCollection"):
            output.ShallowCopy(dataset_to_vtk({f"level{i}": lv for i, lv in enumerate(self.dataset.levels)}))
            return True
        if not output.IsA("vtkOverlappingAMR"):
            return False
        if any(len(set(r[:self.dataset.dimension])) > 1 for r in self.dataset.ratios):
            return False
        converted = dataset_to_vtk(self.dataset)
        if not output.IsA(converted.GetClassName()):
            return False
        output.ShallowCopy(converted)
        return True
