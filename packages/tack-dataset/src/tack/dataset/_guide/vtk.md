# VTK: converting datasets and writing Tack filters as VTK algorithms

`tack.interop.vtk` moves datasets between VTK and Tack, and
`tack.interop.vtk.algorithms` makes Tack filters into VTK algorithms that sit
in a VTK pipeline beside VTK's own. A custom algorithm subclasses
`TackAlgorithm` and writes `compute(self, data)`: it gets a Tack dataset,
runs Tack's filters or its own kernels, and returns a Tack dataset. The
conversions on both sides happen for it. The data model is in `datasets`,
the filters in `filters`. Tack needs VTK 9.7.1 or later.

<!-- tack-check: vtk-convert -->
```python
import numpy as np
import vtkmodules.vtkCommonDataModel  # registers VTK's pythonic constructors
from vtkmodules.vtkImagingCore import vtkRTAnalyticSource

import tack
import tack.dataset as td
from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset

tack.set_default_device("cpu")

image = vtkRTAnalyticSource(whole_extent=(-10, 10, -10, 10, -10, 10))()
data = vtk_to_dataset(image)                       # a copy, floats as f32
assert isinstance(data.geometry.values, tack.arrays.UniformCoordinates)
shared = vtk_to_dataset(image, dtype=None, copy=False)   # VTK's own memory, read-only
assert shared.fields["RTData"].values.numpy()[0] == np.asarray(image.point_data["RTData"])[0]

surface = td.contour(data, "RTData", 160.0)
grid = dataset_to_vtk(surface)                     # a vtkUnstructuredGrid of triangles
assert grid.number_of_cells == surface.num_cells
assert "RTData" in grid.point_data.keys()
assert "missing" not in grid.point_data.keys()     # point_data["missing"] is a NoneArray
back = dataset_to_vtk(data, copy=False)            # an image again, sharing Tack's arrays
assert isinstance(back, vtkmodules.vtkCommonDataModel.vtkImageData)
```

## What converts to what

| VTK | Tack |
|---|---|
| `vtkImageData` | `StructuredTopology` over `UniformCoordinates` (direction matrix kept) |
| `vtkRectilinearGrid` | `StructuredTopology` over a `CartesianProduct` |
| `vtkStructuredGrid` | `StructuredTopology` with a position per point |
| `vtkUnstructuredGrid`, `vtkPolyData` | `UnstructuredTopology` (polyhedra and polygons beside shaped cells), `PolylineTopology` for lines |
| point data, cell data | `H1` fields, `Constant` fields; a point and a cell array of one name are two fields |
| `vtkGhostType`, `GlobalIds` | `data.ghosts`, `data.global_ids` |
| an array's `UNITS_LABEL`, `DATA_TIME_STEP` | the field's `unit`, `data.time` |
| `vtkConstantArray`, `vtkAffineArray` | `ConstantArray`, `CountingArray` |
| `vtkPartitionedDataSet` | `PartitionedDataSet`; a collection becomes a `dict` of them by block name |
| `vtkOverlappingAMR`, `vtkHyperTreeGrid` | `AMRDataSet`, `OctreeDataSet` |
| `vtkNonOverlappingAMR` (leaves alone, images) | `AMRDataSet`, completed; back with `dataset_to_vtk(amr, leaves=True)` |

`dataset_to_vtk` goes back to the matching type. `L2` fields and fields on
faces or edges have no VTK form and are left out. Integer arrays keep their
type. `vtk_to_dataset(grid, dtype=...)` sets the float type: f32 by default
(the default float, which `tack.set_default_float` changes), or each array's
own with `dtype=None`. It also takes `origin=`, `polyhedral=`,
`merge_points=` and `orient=` for meshes from simulation codes.

`copy=False` shares memory instead of copying, both ways, wherever an array
is one contiguous block of the type Tack keeps. Arrays shared from VTK are
read-only to Tack: a kernel that may write one is refused with `ValueError:
Kernel 'k': parameter 'out' may be written, but its array is read-only`.

## Write a VTK algorithm

A subclass of `TackAlgorithm` declares:

- `OUTPUT`: the output's VTK type for a dataset input. `None` keeps the
  input's type (a filter that adds fields). `"vtkPolyData"` suits points,
  lines and surfaces. The default is `"vtkUnstructuredGrid"`, so a filter
  that returns an image with the default raises `TypeError: ... made a
  vtkImageData, where its output is a vtkUnstructuredGrid`.
- `FIELDS`: the names of the parameters that are fields, in the order
  `SetInputArrayToProcess` numbers them.
- Parameters, as class attributes `name = Parameter(default, doc)`. They are
  set in the constructor (`Normalize(field="p")`) or later
  (`alg.field = "q"`). Setting one marks the algorithm modified, so the
  pipeline runs again. An unknown keyword raises `TypeError`.
- `compute(self, data)`: a Tack dataset in, a Tack dataset out.

Inside `compute`, `self.input_field(data)` gives the chosen field as a
`td.Field`. It reads the first of `FIELDS`, or the one named
(`self.input_field(data, "other")`). The parameter's value wins: a name, or
`(name, "points")` / `(name, "cells")` for a name a point and a cell array
share. Without one, it takes the array VTK's `SetInputArrayToProcess` chose.
It returns `None` if neither names a field, and raises `KeyError` for a name
both a point and a cell array have when no association is given.

<!-- tack-check: vtk-algorithm -->
```python
import copy

import numpy as np
import vtkmodules.vtkCommonDataModel as dm   # registers VTK's pythonic constructors
from vtkmodules.vtkFiltersCore import vtkContourFilter
from vtkmodules.vtkImagingCore import vtkRTAnalyticSource

import tack
import tack.dataset as td
from tack.arrays import size_of
from tack.interop.vtk.algorithms import Parameter, TackAlgorithm

tack.set_default_device("cpu")


@tack.kernel
def rescale(values, low, scale, out):
    for i in range(len(values)):
        out[i] = (values[i] - low) * scale


class Normalize(TackAlgorithm):
    """The chosen field mapped onto [0, 1], as a new field."""

    OUTPUT = None                      # the input's VTK type: an image stays an image
    FIELDS = ("field",)                # field parameters, in SetInputArrayToProcess's order
    field = Parameter(None, "the field: a name, or (name, 'points' | 'cells')")
    name = Parameter("normalized", "the new field's name")

    def compute(self, data):
        f = self.input_field(data)     # a td.Field, or None when nothing is chosen
        if f is None:
            raise ValueError("Normalize needs a field: set field= or SetInputArrayToProcess")
        return self.scaled(data, f, td.statistics(data, f))

    def scaled(self, data, f, s):
        values = tack.empty((size_of(f.values),), tack.f32, device=data.device)
        scale = 1.0 / (s.max - s.min) if s.max > s.min else 0.0
        rescale(f.values, s.min, scale, values)
        out = copy.copy(data)          # never change data or data.fields
        out.fields = {**data.fields, self.name: td.Field(f.space, values)}
        return out


source = vtkRTAnalyticSource(whole_extent=(-10, 10, -10, 10, -10, 10))   # held in a variable
normalize = Normalize(field="RTData")
image = (source >> normalize)()                     # runs the pipeline, gives the output
assert normalize.error is None and isinstance(image, dm.vtkImageData)
rt = np.asarray(image.point_data["RTData"])
assert np.allclose(np.asarray(image.point_data["normalized"]),
                   (rt - rt.min()) / (rt.max() - rt.min()), atol=1e-6)

# Choose the field as VTK's filters do, and feed a VTK filter downstream.
by_vtk = Normalize()
by_vtk.SetInputArrayToProcess(0, 0, 0, dm.vtkDataObject.FIELD_ASSOCIATION_POINTS, "RTData")
half = vtkContourFilter(compute_scalars=False)
half.SetValue(0, 0.5)
half.SetInputArrayToProcess(0, 0, 0, 0, "normalized")
surface = (source >> by_vtk >> half)()
assert by_vtk.error is None and surface.number_of_cells > 0
```

What `compute` gets and must do:

- `data` is the VTK input converted with `copy=False, dtype=None`: arrays are
  shared with VTK and read-only, and floating-point arrays keep VTK's
  precision. An image's geometry is then f64. So allocate outputs in the
  field's type (`dtype_of(f.values)`), or choose one, and with
  `device=data.device`. Never write into an input array.
- Return a new dataset. The same Tack dataset is kept for the VTK input and
  reused by every run and every Tack algorithm reading it, so changing
  `data.fields` in place leaks into later runs. Use `copy.copy(data)` and
  assign `fields`.
- Call Tack's filters freely: `td.contour(data, f, value)` with
  `OUTPUT = "vtkPolyData"` returns a surface VTK's polygonal filters take.
- `device` is a parameter of every algorithm: `Normalize(field="p",
  device="cuda")` moves the input there once. By default the filter runs
  where the input's memory is, on the CPU for VTK's host arrays.
- An exception in `compute` is VTK's error. It is printed, the output is
  left empty, `Update()` returns false, and `alg.error` keeps the exception
  (it is `None` after a run that succeeded). Check `error` after running.

## Pieces, trees and whole answers

A `vtkPartitionedDataSet` input runs `compute` once per piece and gives a
`vtkPartitionedDataSet`. A multiblock or a partitioned collection, as the
Exodus, CGNS and OpenFOAM readers give, keeps its tree shape. A filter whose
answer needs every piece overrides `execute(self, data)`, where `data` may
be a `td.PartitionedDataSet`. `Normalize` above scales each piece by its own
range; this subclass scales every piece by the whole's:

```python
class NormalizeOverPieces(Normalize):
    def execute(self, data):                       # a DataSet or a PartitionedDataSet
        if not isinstance(data, td.PartitionedDataSet):
            return self.compute(data)
        select = self.input_field

        class SelectedField:
            def on(self, piece):
                return select(piece)

        s = td.statistics(data, SelectedField())   # resolve the VTK selection on each piece
        return td.PartitionedDataSet([self.scaled(p, self.input_field(p), s) for p in data],
                                     world=data.world)
```

Shared points count once only where ghost marks or global ids say who owns
them: put the built-in `GhostCells` or `GenerateGlobalIds` upstream of pieces
cut without them. Over MPI ranks, the `world` parameter takes an mpi4py
communicator or a `tack.communication.World`.

## Tack's own algorithms in a pipeline

Nearly every Tack filter has an algorithm named in CamelCase
(`point_elevation`'s is `Elevation`):
`from tack.interop.vtk.algorithms import Contour, Gradients, Threshold`.
Each has a parameter per argument of its function, with the function's
defaults: `Contour(field="p", value=0.5)`, `Gradients(field="p",
at="points", name="grad")`. To wrap a `tack.dataset` function as it is, set
`FUNCTION = "threshold"` and `FIELDS = ("field",)` instead of writing
`compute`. VTK's implicit functions (`vtkPlane`, `vtkSphere`, `vtkBox`, ...)
work where a Tack filter takes one, as `Clip(by=vtkSphere(...))`.
`Calculator` evaluates a `tack.expr` expression in VTK's calculator syntax.

## VTK traps

- **A port does not keep its producer alive.**
  `alg.SetInputConnection(vtkRTAnalyticSource().GetOutputPort())` lets the
  source be collected, and the next `Update()` can crash the process. Hold
  every algorithm you connect in a variable for as long as the pipeline runs,
  in `a >> b >> c` chains too: the pipeline object keeps only its first and
  last algorithms.
- **Use the pythonic API**: keyword constructors
  (`vtkRTAnalyticSource(whole_extent=...)`), properties
  (`grid.number_of_cells`), `grid.point_data["p"]` with `np.asarray`,
  pipelines `(a >> b)()`, and a filter called on its input (`alg(dataset)`).
  Import `vtkmodules.vtkCommonDataModel` first, which registers the pythonic
  constructors.
- **A missing array reads as a `NoneArray`**, not `None`, so `is None` is
  false. Test `"p" in grid.point_data.keys()`.
- `point_data["p"] = array` stores a copy without the array's `UNITS_LABEL`,
  and naming an array does not make it active: call `SetActiveScalars`.
- `vtkPoints(data=numpy_array)` stores doubles whatever the array's type.
  Pass `vtkFloatArray(x)` to keep f32.
- An XML writer called on its input returns `None` even when it fails.
- `vtkPartitionedDataSet(number_of_partitions=n)` is ignored: set the
  property after constructing.

## More

- https://kitware.github.io/tack/visualization/vtk/
- https://kitware.github.io/tack/visualization/write-a-filter/
- https://kitware.github.io/tack/visualization/over-pieces/
- https://kitware.github.io/tack/vis-guide/reference/interop/
- https://kitware.github.io/tack/data/devices/
