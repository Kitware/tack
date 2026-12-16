# Tack's filters as VTK algorithms

`tack.interop.vtk.algorithms` makes each of Tack's filters a VTK algorithm, so
it sits in a VTK pipeline beside VTK's own: a reader, then Tack's gradients and
contour, then VTK's mapper. The aim is that a VTK user gets Tack's filters,
devices and pieces without leaving VTK's model, and pays no copy at the
boundary. This page records how the wrappers are built, what was decided and
why, and what was considered and not done.

The user's view of the same thing is in
[Put Tack's filters in a VTK pipeline](../../visualization/vtk.md#put-tacks-filters-in-a-vtk-pipeline).
Making a filter of one's own into a VTK algorithm, with the same bases, is the
plan [VTK wrappers of one's own filters](../../design/plans/vtk-wrappers-of-ones-own.md).

## The parts

```mermaid
flowchart LR
    V[VTK input] -->|vtk_to_dataset, copy=False| C{kept for this dataset?}
    C -->|yes| D[Tack dataset]
    C -->|no: convert, remember| D
    D --> F[Tack filter]
    F -->|dataset_to_vtk, copy=False| O[VTK output]
```

**`TackAlgorithm`** subclasses VTK's `VTKPythonAlgorithmBase`. A wrapper is a
subclass that names its Tack function (`FUNCTION = "contour"`) and says what
is special about it in class attributes: which parameters are fields
(`FIELDS`, in `SetInputArrayToProcess`'s order), implicit functions
(`IMPLICIT`) or VTK datasets (`DATASETS`), its output type (`OUTPUT`), its
input ports (`INPUTS`, `REQUIRED_INPUTS`), and how it takes an AMR hierarchy
(`AMR_PORTS`, `BY_BOX`). `TackAlgorithm.__init_subclass__` reads the
function's signature (`inspect.signature`) and gives the class a `Parameter`
for every argument, with the function's defaults. It skips the data and what
the wrapper supplies itself (`_SUPPLIED`: the device, a locator, the
communicator). A `Parameter` is a descriptor: it reads as the value set or the
default, and setting it calls `Modified()`, so the pipeline runs again.

**The bases** cover the kinds of filter:

| Base | What it is | Output |
|---|---|---|
| `TackAlgorithm` | a filter that makes a dataset, run on each piece | `OUTPUT`'s type |
| `_FieldAlgorithm` | a filter that computes fields (`new_fields`) | the input, shallow-copied, with the new arrays |
| `_Whole` | a filter whose function takes a partitioned dataset whole | as `TackAlgorithm` |
| `_Seeded` | particles from seeds, on input port 1 or `seeds=` | `vtkPolyData` |
| `_OverPieces` | an answer that needs every piece: ghost cells, global ids, the merge | a `vtkPartitionedDataSet` |
| `_Reduction` | one answer for all the input: statistics, entropy, integrals | a `vtkTable`, or one vertex |
| `_OnFaces` | fields on faces or edges | every face as a polygon, or every edge as a line |
| `_OfAComponent` | a filter of a scalar that takes a vector's component | as `TackAlgorithm` |
| `_Temporal` | a filter fed one step at a time | per step, or after the last |

Every algorithm on the [algorithms reference](../reference/algorithms.md) has
a wrapper but four (see "Considered and not done"), and `Calculator` runs
`tack.expr`. A wrapper is named as the Tack function in CamelCase
(`CellGeometry`, `ExtractCells`). The first wrappers keep the names they were
made with (`SlicePlane`, `Elevation`). Each docstring names
the VTK counterpart and says how it differs.

**Data in and out.** An input becomes a Tack dataset sharing VTK's memory
(`vtk_to_dataset(..., copy=False)`), and the result goes back sharing Tack's
(`dataset_to_vtk(..., copy=False)`). No array is copied either way where both
sides store its values alike.

**One Tack dataset per VTK dataset.** `_as_dataset` keeps the Tack dataset as
an attribute of the VTK dataset's Python wrapper (`_CACHE`), with the
modification time and time step it was made at (`_key`). Several filters on
one input, or one filter run again after a parameter changes, share it, and
so share what Tack derives from its topology: locators, faces, point links.
The entry also keeps a copy on each device a filter asked for (`device=`), so
the data moves there once.

**Composite data.** A `vtkPartitionedDataSet` is one `PartitionedDataSet`.
A `vtkMultiBlockDataSet` or `vtkPartitionedDataSetCollection`, as the Exodus,
IOSS, CGNS, EnSight and OpenFOAM readers give, is walked by the wrapper
(`_tree`). Each partitioned dataset in it, a `vtkMultiPieceDataSet` block
too, is filtered whole, and each block that is one dataset alone (`_unit`).
The output is a tree of the same shape, with the blocks' names and a
collection's data assembly.

**AMR.** A `vtkOverlappingAMR` is one Tack `AMRDataSet`. Wrappers that take
the hierarchy whole include `Probe` (as its source), `Statistics`, `Entropy`,
`Integrate`, `Voxelize`, `GhostCells` and `AverageDown`. Wrappers using the
default `_by_box` path take each level's boxes as the pieces of a partitioned dataset, the
cells finer boxes cover left out by their marks. A field filter gives the
hierarchy back with its fields. A filter that makes a dataset gives a
`vtkPartitionedDataSetCollection`, a partitioned dataset per level, named
`level0`, `level1`, and so on.

**Octrees.** A `vtkHyperTreeGrid` is one Tack `OctreeDataSet`. A wrapper
takes one on the ports in `OCTREE_PORTS`, which add `vtkHyperTreeGrid` to the
port's required types (`AverageUp`, `LimitDepth`, `AxisSlice`, `ExtractBox`,
`ProjectAlong`, `Threshold`, `ConnectedComponents`, `Slice`, `SlicePlane`,
`Contour`, `DualGrid`, `Histogram`); the output is `OCTREE_OUTPUT`'s type
(`_output_type`), a `vtkHyperTreeGrid` but for the slices' and contour's
polydata and the dual grid's unstructured grid. Every other port names none, so
VTK's executive refuses one before the filter runs.

**The world.** `tack.interop.vtk.world()` gives the `World` of VTK's
processes. An MPI controller of more than one process gives `World(comm)`, its
communicator made mpi4py's by VTK's
`vtkMPI4PyCommunicator.ConvertToPython`. No controller, another kind, or one
process gives `World()`. A wrapper's `world=` (a `World` or an mpi4py
communicator) overrides it.

**Time.** Every wrapper passes `TIME_STEPS` and `DATA_TIME_STEP` through, and
a step's time is part of the cache key. The temporal filters
(`RunningStatistics`, `TimeDerivative`, `Advection`, `Pathlines`,
`Streaklines`) derive from `_Temporal`, described under the decisions.

## The decisions

**One class per algorithm, its mechanics derived.** Each wrapper is a
module-level class in `__all__`, with its own docstring, so the reference page
(`::: tack.interop.vtk.algorithms`) and IDEs see it. What is mechanical comes
from the Tack function: its parameters, their defaults, which are required.
`test_every_argument_of_the_tack_function_is_a_parameter` holds the two
together, so a new argument of a Tack function is a new parameter of its
wrapper without an edit. A required argument left unset is named when the
filter runs.

**Names are Tack's.** A wrapper is named for its Tack function, not for VTK's
filter. Tack's filters often do more or less than VTK's counterpart, and some
have none. The docstring names the counterpart instead.

**Share memory, never copy at the boundary.** The input is converted with
`copy=False` and the output given back the same way. A chain of these filters
on a GPU stays there, and a chain on the CPU reads VTK's arrays in place.

**Keep the Tack dataset on the VTK dataset's wrapper.** VTK keeps a wrapper's
attributes while its C++ object lives, on every later wrapper of it (the one
`GetInputData` gives the next filter), and frees them with the object. So an
entry lives exactly as long as its dataset, with no observer to call. An entry
is stale when the dataset's modification time or time step differs. That
follows VTK's contract: a change made with `Modified()` is seen, and so are
arrays added or removed. Values written in place without `Modified()` reach
Tack's fields, which share the memory, but what Tack derived from the old state
(a locator, the faces) is kept. So a caller calls `Modified()` after changing
a dataset in place, as VTK's own filters need.

**An AMR hierarchy's entry is kept on its metadata.** VTK shares an
`vtkOverlappingAMRMetaData` between a hierarchy and its shallow copies, and
calling a filter gives one, made of new blocks over the same arrays. The
hierarchy's own modification time does not follow its blocks'. So the entry is
keyed by each block's place, lattice and arrays, each array by address and
modification time (`_signature`). A hierarchy `GhostCells` grew reaches the
next filter this way, which could not convert it again, since VTK's blocks
with ghost layers are refused.

**A field filter's output keeps its input's topology.** The output is a
shallow copy of the input with the new arrays (`_FieldAlgorithm._with_fields`),
and its Tack dataset is the input's with the new fields, remembered for the
output. A filter after it reuses the topology and everything derived from it.
Where a new field takes the name of one the input has, nothing is remembered,
since a fresh conversion would differ.

**Outputs of VTK's types.** Filters of points, lines and surfaces (contours,
slices, surfaces, edges, tubes, glyphs, streamlines, point clouds) give
`vtkPolyData`, as VTK's do, so they feed `vtkPolyDataMapper` and VTK's
polygonal filters (`_as_polydata`). A filter that keeps the cells' structure
keeps an image, rectilinear or structured grid's type (`OUTPUT =
"structure"`). Field filters give their input's type. The outputs also get the
active attributes VTK's filter would set (`_keep_active`): Tack keeps no roles,
and mappers, glyphs and lighting read them.

**VTK's ways of naming things.** A field is given by name, or with where VTK
keeps it, `("p", "points")` or `("p", "cells")`, for a point array and a cell
array of one name. `SetInputArrayToProcess(index, 0, 0, association, name)`
works too, the wrapper's field parameters numbered in order, so code written
for VTK's filters works unchanged. VTK's implicit functions (`vtkPlane`,
`vtkSphere`, `vtkBox`, `vtkCylinder`, `vtkPlanes`, `vtkImplicitSelectionLoop`,
`vtkImplicitBoolean`, any of them with a linear transform) are converted to
Tack's (`_implicit`). They are the same functions, so a clip at any value
matches. Anything else is refused by name. Seeds come on input port 1
(`SetSourceConnection`), as `vtkStreamTracer` takes them.

**A vtkPlane's normal is made a unit vector.** Tack's `Plane` takes a unit
normal. A `vtkPlane` of another length has the same zero set, and its values
are VTK's divided by the normal's length; a clip or slice at a value other
than 0 differs by that factor. A `vtkImplicitSelectionLoop` with a normal not
of unit length is refused, since VTK projects along it unnormalized.

**Trees are walked by the wrapper.** The wrappers walk VTK's tree themselves,
so every filter takes every tree, and a filter over pieces sees each
partitioned dataset's pieces together. A partitioned dataset with no
partitions on any rank, such as the node and side sets an IOSS reader leaves
unread, stays empty without running the filter (`_unit_of`): a filter over
pieces has none to start from. The question is asked of every rank in the
tree's order, so it is collective.

**The world comes from VTK.** VTK's own parallel NumPy reductions
(`vtkmodules/numpy_interface/algorithms.py`) take the world the same way, and
`pvbatch` sets the global controller. A VTK without MPI, which is every VTK
wheel, has no controller to ask, so there the world is `world=` or one
process. `World(comm)` duplicates the communicator, so a communicator given as
`world=` is kept with its `World`, one per communicator (`_given_worlds`).

**A wrapper declares which ports take an AMR hierarchy.** A port listed in
`AMR_PORTS` passes the whole hierarchy to the Tack algorithm. For example,
`Statistics` can count each region once. The VTK `Contour` and
`Slice` wrappers run box by box, so their surfaces can crack where levels
meet. Native [AMR cell-field contouring](amr.md#the-decisions) takes the
whole hierarchy. `GenerateGlobalIds`, `Streamlines` and
`Advect` refuse a hierarchy (`BY_BOX = False`), since box by box their answers
would mislead: ids repeated from level to level, paths ending where a finer
box begins. Converting a hierarchy over ranks is collective, so if one rank
must convert again, every rank does.

**An AMR hierarchy is refused explicitly where it is not taken.** In VTK a
`vtkOverlappingAMR` is a `vtkPartitionedDataSetCollection`. Without a check it
would go through the tree path level by level into an output of the
hierarchy's type that cannot hold the result: an empty hierarchy, and no
error. `_check_amr` raises instead.

**The temporal filters have two modes, one filter.** *In situ*, the filter
cannot drive the pipeline. Each execution takes the step its input holds and
gives the output at that step, stamped with its time. *Driving*, the filter
asks its input for the steps it needs, one per pass (`CONTINUE_EXECUTING`).
The Tack object is the same; only who advances time differs. A filter drives
where its input has time steps, unless VTK's `NO_PRIOR_TEMPORAL_ACCESS` says
the pipeline cannot go back in time, as an in situ adaptor sets it. `mode=`
chooses either.

- **Accumulating filters** (`ACCUMULATES`: `RunningStatistics`, `Advection`,
  `Pathlines`) driving take every step, or those in `time_range`, and give one
  output after the last, with no time on it and no time steps downstream. The
  time is in the data: each path point's time, each particle's step and time.
  In situ they give the output so far, stamped with the step's time.
- **Filters answering at a time** (`Streaklines`, `TimeDerivative`) give the
  answer at the time requested, in both modes, stamped with it.
- **No step is asked for twice.** A filter never requests several steps at
  once, nor a step it has taken since it last started over. A derivative
  takes the step before and then the step; streaklines advance from their
  state through every step to the one requested (`NEEDS_EVERY_STEP`).
- **Going back starts over.** A request before the steps taken, a changed
  parameter, another input, or VTK's reset starts the filter over from the
  first step it needs. In situ, an execution at the time of the step taken
  last gives the kept output again.
- **Driving to a step gives what the same steps give in situ.** A tree gives a
  tree: each unit in it has a Tack filter of its own, fed its part of each
  step (`_UnitState`). An AMR hierarchy is refused.

**Summaries in VTK's shapes.** `Statistics` and `Entropy` give a `vtkTable`, a
row per field and component, with columns named as Tack names the statistics
(`kurtosis` is not the excess) and the field's unit. `Integrate` gives what
`vtkIntegrateAttributes` gives: a `vtkUnstructuredGrid` of one vertex at the
input's centroid, each point field's integral as point data and each cell
field's as cell data, and the measure as `Length`, `Area` or `Volume`. All
three reduce every dataset of the input on every rank, and every rank gets the
answer.

**Devices by capability, not by version.** An algorithm runs where its
input's memory is: on the CPU for VTK's host arrays, and on the GPU for arrays
in device memory, which Tack shares through DLPack. Whether an array is in
device memory is asked of the array (`GetMemorySpace`, `_device_type`), so a
VTK without device arrays, such as the 9.7.1 wheel, works by copies with the
same results and the same API. `device=` runs the filter elsewhere, the input
moved there once and the copy kept in the entry. The interop targets VTK
master: CI runs the VTK tests against VTK master's nightly wheel beside the
9.7.1 wheel. The master job warns rather than fails, since VTK's own breakage
on master must not block a merge.

**An exception is VTK's error.** It is printed, the output is left empty and
`Update()` returns false. It is also kept as the algorithm's `error`, `None`
after a run that succeeded, for Python callers. It is kept without its
traceback (`_without_tracebacks`): the traceback holds the run's frames, and
with them the algorithm and the pipeline's information objects, a cycle
through VTK objects that crashed Python's collector when it freed them.

**Higher-order cells go out at their nodes.** VTK's higher-order cells have a
point at each node. A field filter's point field is put into the space the
import made (`project`, exact for an `H1` field of that order or below), and
each VTK point takes its node's value, a copy (`_vtk_values_of`). An integer
field at the corners has no value between them, so it is refused there.

**An image on a device without f64.** VTK keeps an image's origin and spacing
in doubles, which converts to an f64 geometry that Metal refuses. For such a
device the image's geometry is made f32, relative to the origin an f32
conversion takes, so a grid far from zero keeps its precision
(`_image_in_f32`).

**A grid with polyhedra is read with every cell a polyhedron**
(`_converted`), because not every filter takes polyhedra beside shaped cells.

## Measurements

**Keeping entries on wrappers.** On VTK master a wrapper costs the same
however many objects keep attributes, 0.6 µs. VTK 9.7.1 sweeps the kept
attributes every time it makes a wrapper: 50 µs with 10,000 of them. It
sweeps the attributes the pythonic API gives every wrapper the same way, so
the entries add to a cost 9.7.1 pays anyway.

**VTK's own tests, with Tack in place.** `tools/vtk_test_ports/` runs VTK's
Python tests with Tack's algorithms standing in for VTK's filters, each
stand-in running the real VTK filter beside it and comparing the outputs. Of
VTK's 444 Python tests that use a filter Tack has, 239 pass. The rest are
expected differences (integrators, triangulations, exact higher order), VTK's
names and cell orders, or settings the stand-ins do not translate. This tests
the filters' robustness on the data and pipelines VTK's tests build, not that
Tack replaces VTK's filters one for one: Tack keeps its own array names and
conventions. See its README.

## Tests

- **Every wrapper against its Tack call**
  (`test_each_wrapper_gives_its_tack_filters_output`): one test, parametrized
  over a table of every wrapper with small data of the kinds it takes. The
  output is converted back and compared array for array. It is the same code,
  so the comparison is exact.
- **Every algorithm has a wrapper** (`test_every_algorithm_has_a_wrapper`):
  the algorithms reference page is read and every name checked.
- **The machinery**: composite structure kept (block names, the data
  assembly); fields by association and `SetInputArrayToProcess`; each VTK
  implicit function against its Tack twin; seeds from port 1; time passed
  through; the cache entry shared, made again after `Modified()` or a new
  time, and freed with its dataset; AMR whole and box by box; the temporal
  modes, step by step.
- **MPI**: `_vtk_algorithms_mpi.py` under `mpiexec -n 3`. Each rank holds a
  slab of VTK's wavelet, and global ids, ghost cells and the merge must give
  the whole's; then each holds blocks of an AMR Gaussian pulse. The world is
  given as `world=` (`comm`), or taken from VTK's controller (`vtk`), which
  needs a VTK built with MPI and `vtkParallelMPI4Py`. No wheel has those, so
  CI runs `comm`.
- **Not repeated: comparisons with VTK's own filters.** The Tack algorithms'
  own tests have them.

## Considered and not done

- **Dropping an entry with a `DeleteEvent` observer.** When a VTK object's
  wrapper is in a reference cycle that Python's collector frees, the observer
  callables the object holds are treated as garbage with it, since only the
  object refers to them. The collector clears them (emptying a function's
  globals and closure) before the wrapper is freed. Freeing the wrapper then
  deletes the VTK object, its `DeleteEvent` calls the cleared function, and
  Python crashes. A failing test's traceback is such a cycle. An attribute of
  the wrapper needs no observer.
- **Wrapping `update_ghosts`.** It refreshes values in place, through the
  plans `ghost_cells` keeps on Tack's objects. In a pipeline, `GhostCells`
  runs again instead.
- **Wrapping the finite-volume operators on faces** (`net_flux`, `divergence`,
  `perot`). They take values on faces, which VTK keeps nowhere.
- **Octrees** (`vtkHyperTreeGrid`) as an input type. Tack has octrees, but no
  wrapper takes one; AMR hierarchies are taken.
- **A cache of past steps in the temporal filters**, so that a request back
  in time need not start over. Starting over is always right and needs no
  memory beyond the filter's state. A cache can be added under the same
  modes.
- **Running every filter on an AMR hierarchy box by box**, the native ones
  included. A region a finer box covers would count twice in a reduction, and
  a probe would not take the finest box.
- **Requiring VTK master** for the device arrays. The copy fallback gives the
  same results on 9.7.1, so the interop's lower bound stays there.
