# AMR hierarchies and octrees

Adaptive mesh refinement (AMR) puts fine cells where a simulation needs
them and coarse cells elsewhere. Codes do it in two ways. Block-structured
codes such as AMReX, Chombo and Enzo cover regions with finer boxes, level
after level. Tree-based codes such as RAMSES, and the CEA codes ParaView
reads as HyperTreeGrids, split single cells into children wherever more
resolution is needed. Tack holds the first as an `AMRDataSet` and the second
as an `OctreeDataSet`. This page explains both: how each is described, what
Tack checks when you make one, and how ghost marks make every region count
once. After reading it you can build either from a code's output and know
which of its values a reduction counts. It assumes
[Data in pieces](pieces.md), whose ghost marks both use.

## Two ways to refine

| | `AMRDataSet` (block-structured) | `OctreeDataSet` (tree-based) |
|---|---|---|
| refines | boxes of cells, by a ratio per level | single cells, into 2 along each axis |
| holds | levels, each a `PartitionedDataSet` of structured boxes | a grid of root cells and every node of its trees |
| a fine region | a finer box over coarse cells | a node's children |
| the covered coarse data | marked `REFINEDCELL` and `REFINEDPOINT` | the node marked `REFINEDCELL` |
| fields | any, on each box | cell data, one value per node |
| VTK | `vtkOverlappingAMR` | `vtkHyperTreeGrid` |

```mermaid
flowchart TD
    A[AMRDataSet] --> L0[Level 0: PartitionedDataSet of boxes]
    A --> L1[Level 1: finer boxes]
    L0 --> C[Coarse cells under fine boxes: REFINEDCELL]
    O[OctreeDataSet] --> R[Root grid: one tree per cell]
    R --> N[Nodes: tree, level, Morton key]
    N --> P[Refined nodes: REFINEDCELL]
    N --> F[Leaves: the finest regions]
    F -. leaves .-> D[DataSet of voxels]
```

In both, a coarse value that a finer one covers stays stored and valid, but
is *superseded*: a reduction over the whole leaves it out. That is the one
rule to remember, and the ghost marks carry it.

## Block-structured AMR

An `AMRDataSet` is a list of levels. Each level is a `PartitionedDataSet`
of boxes, or a plain list of datasets, and each box is a dataset with a
`StructuredTopology`. `ratios[l]` is how much finer level `l + 1` is than
level `l`: one whole number, or one per axis.

<!-- tack-check: amr-build -->
```python
import tack
import tack.dataset as td
from tack.dataset import Ghosts

tack.set_default_device("cpu")


def box(lo, cells, spacing):
    """An image box of ``cells`` cells whose first cell is at index ``lo`` of its level."""
    corner = tuple(i * spacing for i in lo)
    image = td.uniform_grid(tuple(n + 1 for n in cells), origin=corner, spacing=(spacing,) * 2)
    return td.DataSet(td.StructuredTopology(tuple(n + 1 for n in cells), offset=lo),
                      image.geometry.values)


# Two 4 x 8 boxes at level 0, and one box at level 1 across their seam, twice as fine.
amr = td.AMRDataSet([[box((0, 0), (4, 8), 1.0), box((4, 0), (4, 8), 1.0)],
                     [box((4, 4), (8, 8), 0.5)]], ratios=[2])
print(amr)

found = []
for level, piece in amr:                  # this rank's boxes, coarsest level first
    cells, points = piece.ghosts.cells.numpy(), piece.ghosts.points.numpy()
    found.append((level, int((cells & Ghosts.REFINEDCELL != 0).sum()),
                  int((points & Ghosts.REFINEDPOINT != 0).sum()),
                  int((points & Ghosts.DUPLICATEPOINT != 0).sum())))
    print(f"level {found[-1][0]}: {found[-1][1]} refined cells, {found[-1][2]} refined "
          f"points, {found[-1][3]} points a sibling owns")
assert found == [(0, 8, 15, 0), (0, 8, 15, 9), (1, 0, 0, 0)]
```

The fine box covers four by four coarse cells, half in each coarse box, so
each coarse box has 8 refined cells. The 15 refined points in each are the
points of those cells, the edge of the refined region included. The second
coarse box shares its left column of 9 points with the first, which owns
them.

### Leaves alone

Some block-structured codes, Athena++ among them, keep no coarse data under a
refined block: its children replace it. `AMRDataSet.from_leaves` takes such boxes
and adds the coarser ones under them. Their cells are marked refined, and their
values are the finer data averaged down, so every algorithm takes the result:

<!-- tack-check: amr-leaves -->
```python
import numpy as np
import tack
import tack.dataset as td

tack.set_default_device("cpu")


def block(lo, spacing, value):
    """A block of 4 x 4 cells holding ``value``, its first cell at index ``lo``."""
    corner = tuple(i * spacing for i in lo)
    image = td.uniform_grid((5, 5), origin=corner, spacing=(spacing,) * 2)
    out = td.DataSet(td.StructuredTopology((5, 5), offset=lo), image.geometry.values)
    out.fields["density"] = td.Field(td.Constant(out), tack.full((16,), value, tack.f32))
    return out


# One block of level 0, and beside it the four that replaced its neighbour.
amr = td.AMRDataSet.from_leaves(
    [[block((0, 0), 1.0, 1.0)],
     [block((8 + 4 * i, 4 * j), 0.5, 2.0 + i) for j in range(2) for i in range(2)]], ratios=[2])
print(amr, amr.added(0))
parent = amr.levels[0][1]                 # the block added under the four
print(parent.fields["density"].values.numpy().reshape(4, 4)[0])
assert amr.added(0).tolist() == [False, True] and not amr.added(1).any()
assert np.array_equal(parent.fields["density"].values.numpy().reshape(4, 4)[0], [2, 2, 3, 3])
```

The leaves are images or rectilinear grids, with the same fields on points or cells.
Over MPI ranks, each rank gives its own leaves, and an added block goes to the rank
of its first child.

A hierarchy of image leaves is kept as a table: one array for each field, every box's
values end to end. A box becomes a `DataSet` when you ask for it (`amr.levels[0][1]`, or
`for level, box in amr`), so filters that run over the whole hierarchy need not make
tens of thousands of them. Writing into a box's array writes the hierarchy's. Replacing
something on a box (a field, its marks, its time) works too, but the hierarchy is then
read box by box, which `print(amr)` tells you. To give every box a new field, use
`amr.with_field(name, field)`, which keeps the table.

### From arrays

A simulation or a file reader often has its boxes as a list of indices, and each field
as one array. `AMRDataSet.from_arrays` takes them as they are, without a `DataSet` for
each box:

<!-- tack-check: amr-from-arrays -->
```python
import numpy as np
import tack
import tack.dataset as td

tack.set_default_device("cpu")

# The hierarchy of the last section: blocks of 4 x 4 cells, [lo, hi) in their level.
lo = [np.array([[0, 0]]), np.array([[8, 0], [12, 0], [8, 4], [12, 4]])]
boxes = [np.stack([corner, corner + 4], axis=1) for corner in lo]
# A value for each cell of every block, of shape (blocks, ny, nx).
density = tack.array(np.repeat([1.0, 2.0, 3.0, 2.0, 3.0], 16).reshape(5, 4, 4).astype(np.float32))

amr = td.AMRDataSet.from_arrays(boxes, {"density": density}, spacing=(1.0, 1.0), ratios=[2],
                                leaves=True, units={"density": "kg/m**3"})
print(amr, amr.added(0))
parent = amr.levels[0][1]
assert np.array_equal(parent.fields["density"].values.numpy().reshape(4, 4)[0], [2, 2, 3, 3])
```

- **The arrays** hold every box's values end to end, level 0's boxes first, with x
  fastest within a box. A field is on cells; name it `("velocity", td.H1)` for one on
  points.
- **The boxes** are images. `spacing` is level 0's cell size, and `origin` is where every
  level's index 0 is.
- **Nothing is copied**, so writing to your array writes the hierarchy's. The exception
  is `leaves=True` where boxes are added: the fields are then copied, to make room.
- **Over MPI ranks**, each rank gives its own boxes and arrays. A rank without boxes
  gives empty arrays of the same types.

### Reading AMReX plotfiles

The `tack-dataset` package reads AMReX plotfiles directly into an `AMRDataSet`.
Give it the directory containing `Header`. Each box carries the physical time
from the plotfile and its cell fields on the selected Tack device.

```python
import tack
from tack.io.amrex import read_header, read_plotfile

header = read_header("plt255900")
print(header.time, header.fields)
amr = read_plotfile("plt255900", fields=["velocity"], max_level=2, dtype=tack.f64)
```

Level zero is the coarsest and `max_level` is inclusive. Matching x/y/z fields
such as `velocityx`, `velocityy`, and `velocityz` form a vector. You can also
select any component by name. Pass `fields=[]` for geometry alone. Under MPI,
pass the same Tack `world` on every rank. Each rank reads its own boxes, dealt by
space by default (`partition="space"`): a kd-tree of the domain balanced by cells,
each rank the boxes of every level whose centres lie in its region. What a filter
needs of a rank's neighbours then stays a few boxes deep, and the volume renderer
over ranks cuts the same regions from the same boxes, so its ranks already hold
their data. On AMR-Wind (15,598 boxes) at 16 ranks, `partition="file"` (each rank
one stretch of the files) left a rank needing most of the hierarchy from the
others. The openPMD reader deals a refined series' chunks the same way. The
reader supports 2D and 3D cell-centred HyperCLaw plotfiles with VisMF version 1
FABs, IEEE single- or double-precision values, and zero stored ghost layers.

To put the hierarchy in a VTK pipeline, use a VTK build that provides
`vtkPythonDataObject` in `vtkFiltersPython`.

```python
from tack.interop.vtk.amrex import TackAMReXReader

source = TackAMReXReader()
source.SetFileName("plt255900")
selection = source.GetCellDataArraySelection()
selection.DisableAllArrays()
selection.EnableArray("velocity")
source.Update()
output = source.GetOutputDataObject(0)  # vtkTackAMRDataSet
amr = output.dataset
```

A directory of plotfiles exposes their header times to the pipeline.
The output holds the native hierarchy until a consumer requests conversion.
Isotropically refined image hierarchies can be converted to `vtkOverlappingAMR`.

Both AMReX modes read up to 16 data files concurrently per node, shared among
the node's MPI ranks (16 divided by the ranks on the node, at least 1 each), so
many ranks a node do not crowd a parallel file system's metadata server. Set
`threads=1` on `read_plotfile` for serial I/O, or give a number, which is then each
rank's. The VTK source accepts the same constructor argument and
`SetNumberOfThreads(n)` (`None` for the node's share). Each worker opens one file and reads the rank's
chunks in offset order. Multiple species share the particle reader's pool.
A plotfile with a single payload file uses one worker per rank.

### Reading Athena++ output

Install `tack-dataset[athena]` to read Athena++'s HDF5 output, one `.athdf`
file per time.

```python
from tack.io.athena import read_athdf

amr = read_athdf("Blast.out1.00010.athdf", fields=["rho", "vel"])
```

Athena++ keeps only the finest blocks of a refined mesh. The reader adds the
coarser blocks under them, holding averages, as `from_leaves` does. Variables
that end in 1, 2 and 3 form vectors: `vel1`, `vel2` and `vel3` are read as
`vel`. Ghost zones in the file are left out. Passing a Tack `world` divides the
blocks among ranks by their place.

The mesh is a uniform Cartesian one in 1D, 2D or 3D. Curvilinear coordinates,
a stretched root grid (`x1rat`), and slices or sums are refused.
`read_header` gives the mesh and the variables' names without reading values.

### Reading openPMD and particle species

Install `tack-dataset[openpmd]` to read an openPMD data file, a series pattern
such as `openpmd_%T.bp`, or a `.pmd` file containing that pattern.
`read_steps` lists iteration indices and their physical times in seconds.

```python
from tack.io.openpmd import read_series, read_steps

path = "diags/diag1/paraview.pmd"
step = read_steps(path)[0]
mesh = read_series(path, fields=["rho"], iteration=step.iteration)
clouds = read_series(path, mode="particles", species="electrons", fields=["id"],
                     iteration=step.iteration)
electrons = clouds["electrons"]  # PartitionedDataSet of Tack point clouds
```

Cartesian and cylindrical thetaMode meshes both produce an `AMRDataSet`.
A single-level mesh has point fields at the sampled locations. The reader
interpolates staggered components to nodes and reconstructs thetaMode Fourier
planes in 3D. WarpX refinement records such as `rho_lvl1` supply cell fields on
refined boxes. ADIOS2 records their written extents. For HDF5 the reader warns
and returns level zero, since the backend omits those extents.

AMReX plotfiles use the same particle-mode interface:
`read_plotfile("plt00020", mode="particles", species="electrons", fields=["id"])`.
Species names are the AMReX particle subdirectory names. Each particle becomes
a vertex with its selected records as point fields. Passing a Tack `world` to
either native reader divides the particles among ranks.

For a file containing both meshes and particles, create two VTK sources.
Each has one output port and its own selections and requested timestep.

```python
from tack.interop.vtk.openpmd import TackOpenPMDReader

mesh = TackOpenPMDReader()
particles = TackOpenPMDReader(mode="particles")
mesh.SetFileName(path)
particles.SetFileName(path)
particles.GetSpeciesSelection().DisableAllArrays()
particles.GetSpeciesSelection().EnableArray("electrons")
particles.GetPointDataArraySelection().DisableAllArrays()
particles.GetPointDataArraySelection().EnableArray("id")
mesh.Update()
particles.Update()
```

`TackAMReXReader` takes the same mode argument. Mesh output is a
`vtkTackAMRDataSet` holding the native Tack hierarchy. Particle output is
a `vtkPartitionedDataSetCollection` with a named entry per enabled species.
Particle mode works with standard VTK.

### The hierarchy lives in index space

A box is placed in its level by cell indices alone. Its topology's `offset`
is the index of its first cell in the level, and its point dimensions give
its extent. Level 1's box above starts at cell `(4, 4)` of level 1, which is
cell `(2, 2)` of level 0. Because the hierarchy needs nothing but indices, a
box's geometry can be an image, a rectilinear grid or a curvilinear grid.
`domain` is level 0's index box, `(lo, hi)` with `hi` exclusive; by default
it is the bounding box of level 0's boxes.

The values Tack makes for a hierarchy live in one array per device, levels
in order, and each box's field is a view of its rows (`array[i:j]`): the
ghost marks, the fields `vtk_to_dataset` copies from a `vtkOverlappingAMR`,
and the boxes `ghost_cells` grows. A write through one box lands in that
array, and a filter such as `statistics` reduces each level as one array
rather than box by box. `vtk_to_dataset(..., copy=False)` still shares VTK's
arrays box by box.

Tack checks the hierarchy when it is made, and refuses:

- boxes of one level that overlap;
- a fine box that, coarsened by the ratio, is not inside its coarser level's
  boxes (*proper nesting*);
- image boxes of one level that do not share one spacing, one origin and one
  orientation, which is VTK's model (rectilinear and curvilinear boxes have no
  such constraint);
- boxes that already have ghost cells.

### Each region once

Making the hierarchy computes each box's ghost marks:

- `REFINEDCELL` on each cell a finer box covers.
- `REFINEDPOINT` on each point at whose location a finer level has a point,
  the edge of the refined region included. VTK has no such point bit; Tack
  adds it.
- `DUPLICATEPOINT` on each point two sibling boxes share, owned by the
  lower-numbered box.

So every region and every location belongs to exactly one box, at the
finest level that holds it. Reductions over the hierarchy count each once.
Filters leave refined cells out of what they make. The boxes the hierarchy
holds are copies of those you gave, with these marks, sharing their topology,
geometry and fields.

### Filters over every box at once

`amr.box_set()` is the hierarchy's boxes as one `DataSet`, over a
`BoxSetTopology`: every box's cells and points end to end, in the hierarchy's
order, with the fields and marks joined, so refined cells are masked as they
are in each box. Positions are implicit, each box's from its image. Any filter
runs over it as over any dataset, every box in one launch.

A field's join copies nothing. Where the boxes' values are views of one
buffer, as the readers and `vtk_to_dataset` lay them out, the join is a view of
it. Where each box holds an array of its own, as a simulation's patches or
arrays shared box by box do, the box set reads them where they are, through a
table of their addresses (`tack.ArrayTable`; Warp devices copy). Either way a
write into a box's values is seen by the next filter.

### A simulation's patches, ghost layers and all

A simulation such as AMReX keeps each box's values in an array of the box grown
by its ghost layers (a FAB), a vector's components one after another. Give each
box its own cells and point its fields at the inside of that array with
`tack.arrays.Window`, a vector's components joined with
`tack.arrays.Components`. The box set reads them where they are, every step,
and never reads a ghost cell.

<!-- tack-check: amr-fabs -->
```python
import numpy as np
import tack
import tack.dataset as td
from tack.arrays import Components, Window

tack.set_default_device("cpu")
G = 1                                    # ghost layers


def patch(lo, n, h):
    """A box of n^3 cells, its first cell at ``lo`` in its level, and its FAB:
    density and a velocity, components slowest, over the box grown by G."""
    grown = n + 2 * G
    fab = np.full((4, grown, grown, grown), np.nan)      # ghosts the solver fills
    k, j, i = np.meshgrid(*(np.arange(n) + lo[a] for a in (2, 1, 0)), indexing="ij")
    fab[0, G:-G, G:-G, G:-G] = i + j + k
    fab[1:, G:-G, G:-G, G:-G] = 1.0
    values = tack.from_dlpack(fab.reshape(-1))           # the FAB's own memory
    size = grown ** 3

    def window(c):
        return Window(values[c * size:(c + 1) * size], (grown,) * 3, (G,) * 3, (n,) * 3)

    grid = td.uniform_grid((n + 1,) * 3, origin=tuple(np.multiply(lo, h)), spacing=(h,) * 3)
    box = td.DataSet(td.StructuredTopology((n + 1,) * 3, offset=lo), grid.geometry.values)
    box.fields["density"] = td.Field(td.Constant(box), window(0))
    box.fields["velocity"] = td.Field(td.Constant(box),
                                      Components(window(1), window(2), window(3)))
    return box, fab


(a, fab_a), (b, fab_b) = patch((0, 0, 0), 4, 1.0), patch((4, 0, 0), 4, 1.0)
amr = td.AMRDataSet([[a, b]])
total = td.integrate(amr, ["density"]).values["density"]
assert total == np.nansum(fab_a[0]) + np.nansum(fab_b[0])     # ghosts never read
fab_b[0] *= 2                                                 # the solver's next step
assert td.integrate(amr, ["density"]).values["density"] > total
speed = td.magnitude(amr, "velocity")
assert np.allclose(speed.values.numpy(), np.sqrt(3.0))
```

A box alone reads its window the same way, through the implicit array. Copies
of the windows' values are never made: a table records the arrays' addresses,
so a FAB the simulation frees or regrids needs a new hierarchy, as a new step
gives.

```python
data = amr.box_set()                     # image boxes, 2D or 3D
kept = td.threshold(amr, "density", 0.5, 2.0)   # over the box set, one dataset
speed = td.magnitude(amr, "velocity")           # a field on the box set's points
```

Some filters take the hierarchy itself, over its box set, each checked to give
what it gives box by box:

- **Fields an entity:** `magnitude`, `dot`, `cross`, `log_values`,
  `implicit_values`, `point_elevation`, `values_at_centers`, `cell_centers`,
  `cell_geometry`, `cell_quality`, `project`, `gradients`, `flow_quantities`.
  Each gives a field on the box set, which `amr.with_field` puts on the boxes.
- **Finite differences:** `finite_differences` of point or cell data, orders 2, 4
  and 6, first and second derivatives, each box's points (cells) as the box grown
  by `order // 2` ghost cells (`ghost_cells`) gives them, so the stencils cross box
  faces instead of turning one-sided there. No grown box set is made: a stencil
  reads a neighbour outside its box where it is, a sibling's or the coarser
  level's, by the rules `ghost_cells` fills ghosts with (over MPI ranks, from a
  halo of the one field). For all but order 2's gradient the boxes are grown a few
  at a time into a scratch of about 10 MB (20 MB in f64), whatever the hierarchy's
  size.
- **Integrals:** `integrate`, each region counted once, at its finest level (the
  box set masks refined cells); over MPI ranks the ranks' sums added.
- **New geometry:** `threshold`, `contour`, `slice`, `slice_plane`, `clip`,
  `isovolume`, `extract_surface`, `extract_geometry`, `extract_points`,
  `extract_cells` (by the box set's cell ids), `tetrahedralize`, `subdivide`,
  `mask`, `mask_points`. Each gives one dataset (one a rank over MPI), with each cell's
  level on request (`level_field=True`).
  - `extract_surface` of a 3D hierarchy is its boundary: the faces whose cell
    beyond is in no box of their level or a coarser one, not those between sibling
    boxes or around refined regions; `each_box=True` gives every box's own surface.
  - `tetrahedralize` splits each box's hexahedra in 5 by their parity in the box's
    level, as each box alone splits them.
  - `subdivide` cuts each box as it is alone and joins the results, box after box.
  - `mask` and `mask_points` take every n-th cell or point of the box set, its
    boxes' end to end (of each rank's set, over MPI), not every n-th of each box.

**Faces.** A box set's faces are each box's own, numbered by index: each box's
x faces, then its y faces, then its z faces, x fastest, the boxes end to end. A
face two sibling boxes share is in both, as AMReX keeps fluxes per box. Every
normal is along +x, +y or +z, so a face's side 0 is the cell below it. Nothing
is derived: `face_geometry` and `face_centers` give implicit arrays computed from
each box's image, and `net_flux`, `divergence` and `perot` of a field on the faces
(`td.Values(data, "faces")`) give each box's answer.
The faces' points, sides and shapes are computed from a face's number too, so the
filters written for any mesh's faces (`jump`, `upwind_flux`, a kernel over
`"faces"`, `extract_surface(faces=...)`) take a box set; a boundary face's one cell
is its side 0, as on any mesh, even on a box's lower boundary.

Given the hierarchy itself, they work across boxes and levels:

- **`upwind_flux(amr, name, velocity)`** reads each face's two cells across box
  faces, from a sibling or the coarser level, where they are (as
  `finite_differences` reads its neighbours), so the two copies of a face siblings
  share agree.
- **The reflux.** `net_flux`, `divergence` and `perot` of the hierarchy replace a
  coarse face against a finer level with the fine faces over it: their sum, so what
  leaves the fine region enters the coarse cell, or for `perot` their mean.
  `reflux=False` gives each box's own faces.
- **Requirements.** The reflux needs properly nested levels, as AMReX makes them,
  fine boxes on their coarse cells' lattice (each coarse face whole fine faces), no
  ghost layers (the hierarchy `ghost_cells` was given, not its result), and one MPI
  rank. A hierarchy of one level has nothing to reflux, over ranks too.

```python
flux = td.upwind_flux(amr, "temperature", (8.0, 2.0, 0.5))
div = td.divergence(amr, flux)                   # refluxed
```

AMR-Wind's 183M cells have 570M faces. On an RTX 4060 Ti, `divergence` of a flux on
them takes 23 ms box by box and 165 ms refluxed.

`statistics`, `entropy`, `probe`, `voxelize`, `streamlines`, `advect`,
`ghost_cells`, `update_ghosts` and `average_down` their own way. Any other
filter refuses a hierarchy, by its name: run it on `amr.box_set()`, on each box
(`for level, box in amr`), or on a level (`amr.levels[k]`). On AMR-Wind's
183M cells over 15,598 boxes, on the CPU, a threshold takes 0.43 s over the box
set against 13.6 s box by box, and on Metal 0.85 s against 86 s.

A filter that makes a field over the box set gives that field, as it does on
any dataset; `amr.with_field(name, field)` puts it on the boxes, each box's
share a view of the field's one array, nothing copied:

```python
amr = amr.with_field("speed", td.magnitude(amr, "velocity"))
```

On 3D axis-aligned image hierarchies, `td.contour(amr, "mag_vorticity", 0.5)`
contours the cell field directly on the dual mesh, joining cell centres
across levels. To contour that cell field on the original points, project it first.
`project` finds each point's surrounding cells by index and averages their
values. The target is a space's class or a space of the box set:

```python
amr = amr.with_field("vorticity_p", td.project(amr, "mag_vorticity", td.H1))
surface = td.contour(amr, "vorticity_p", 0.5)
```

A point's cells are found in its level, across box faces: a cell outside the
point's own box is read in the sibling box of the same level that holds it,
found by the level's bins of boxes, so boxes that share a point give it one
value and a contour has no seams along box faces. Where every cell around a
point lies in its level, the value is what a ghost layer (`ghost_cells(amr, 1)`)
and a projection of each grown box give, bit for bit, without copying the
siblings' cells. At a coarse-fine face each level averages its own cells,
so a contour of the projected point field can crack there. Under MPI, a halo
one cell deep supplies sibling cells from other ranks in one exchange per
call. The projection agrees with the single-process result.

Derivatives build on that: a cell field goes to the points across box faces,
then `gradients` at the cells and `flow_quantities` give, say, the vorticity of
an AMR code's velocity, with no seams between sibling boxes:

```python
amr = amr.with_field("u", td.project(amr, "velocity", td.H1))
amr = amr.with_field("grad_u", td.gradients(amr, "u"))
vorticity = td.flow_quantities(amr, "grad_u").vorticity
```

`gradients` of a cell field itself is refused (it is zero in each cell).
Gradients at the points of a hierarchy's point data, in 2D and 3D, read across
box faces as projection does: a point's cells are found in its level, and a
sibling's cell gives its gradient at the point as the sibling computes it, so
boxes sharing a point give it one gradient. Inside a box it is box by box's, bit
for bit; where every cell around a point is in its level, a ghost layer's.

Point-field `contour` and `slice` stack each group of same-shaped boxes into one
structured grid, the layers of cells between boxes hidden, so flying edges runs
on it as on one image; a slice leaves out the boxes its plane cannot cut. Each
box's surface is what box by box gives, its points its own (no point is merged
between boxes, and a point field's contour still cracks between levels). On
AMR-Wind, a contour of the vorticity (projected to points) takes 1.0 s over the
box set against 21 s box by box, with the same 21.8M triangles, and a slice
through the middle 0.14 s against 15.5 s.

Box-set filters such as `threshold` can record which level produced each
output cell in a `level` field. Use `level_field=True` to keep that field,
or `level=k` to take only level `k`'s boxes and omit their refined cells:

```python
surface = td.threshold(amr, "density", 0.5, 2.0, level_field=True)
finest = td.threshold(amr, "density", 0.5, 2.0, level=amr.num_levels - 1)
```

To compare a coarse level with the finer data, `amr.box_set(level=k,
refined=True)` takes the level's boxes with the cells a finer level covers
unmasked, as the level's own; any filter runs over it as over a dataset:

```python
coarse = td.threshold(amr.box_set(["density"], level=0, refined=True),
                      "density", 0.5, 2.0)
```

Over MPI ranks, a rank's box set holds its own boxes; `threshold` gives a
`PartitionedDataSet` of one dataset a rank.

Over MPI ranks, each rank passes its own boxes of each level and a `world`
(see [Blocks and worlds](../communication/blocks-and-worlds.md)). The
hierarchy gathers every rank's box extents when it is made, so the marks are
right across ranks. `amr.boxes(level)` gives the index boxes of a level on
every rank, each as its `(lo, hi)` cell indices.

`vtk_to_dataset` reads a `vtkOverlappingAMR`, and `dataset_to_vtk` writes one
back for images and rectilinear boxes. A hierarchy with curvilinear boxes
goes to VTK as a `vtkPartitionedDataSetCollection` with one partitioned
dataset per level. `td.amr_gaussian_pulse` makes VTK's Gaussian-pulse test
hierarchy. In a VTK pipeline, Tack's AMR filters take a `vtkOverlappingAMR`
whole (see [VTK](../visualization/vtk.md)).

A `vtkNonOverlappingAMR` holds a hierarchy's leaves alone. `vtk_to_dataset`
reads one of axis-aligned images, places each block by its origin and spacing,
takes the refinement ratios from the levels' spacings, and completes the
hierarchy as `from_leaves` does. `dataset_to_vtk(amr, leaves=True)` writes the
leaves back, without the added boxes and the marks the hierarchy made.

## Tree-based AMR

An `OctreeDataSet` holds a grid of trees. The *roots* are an image or a
rectilinear grid, 2D or 3D, and each of its cells is the root of one tree.
A node splits into 2 along each axis: 8 children in 3D, 4 in 2D.

Tack stores the trees as a *linear octree*, a form suited to GPUs. Every
node is three numbers: its tree, its level (0 at the root), and its *Morton
key*, its integer coordinates within the tree at its level interleaved bit
by bit, x in the lowest bit. A child's key is its parent's key shifted left
by the dimension, plus the child's index, x fastest. Tack sorts the nodes so
that each subtree is one contiguous run, parents before their children. A
node is a leaf when the next node is not its child. Positions and sizes are
computed from the keys and the roots; nothing about position is stored.

<!-- tack-check: octree-build -->
```python
import numpy as np

import tack
import tack.dataset as td

tack.set_default_device("cpu")

# Two root cells side by side. The first is refined once, and its last child
# (child 7, at the far corner) is refined again.
roots = td.uniform_grid((3, 2, 2))
tree = [0] + [0] * 8 + [0] * 8 + [1]
level = [0] + [1] * 8 + [2] * 8 + [0]
key = [0] + list(range(8)) + [(7 << 3) | child for child in range(8)] + [0]
octree = td.OctreeDataSet(roots, tree, level, key,
                          fields={"level": np.array(level, np.float32)})
print(octree)                             # 2 trees, 18 nodes, 16 leaves

leaf = octree.is_leaf
assert leaf.sum() == 16 and octree.finest == 2
assert np.isclose(octree.measures()[leaf].sum(), 2.0)    # the leaves fill both roots

leaves = octree.leaves()                  # the leaves as a mesh of voxels
print(leaves.num_cells, "cells,", leaves.num_points, "points")
assert leaves.num_cells == 16 and leaves.num_points == 27 + 19 + 4
```

The leaves tile the two unit cubes, so their volumes sum to 2. The nodes
that are not leaves, the first root and its seventh child, are marked
`REFINEDCELL`. So reductions count each region once, over the leaves.

### Values on every node

An octree holds cell data, one value per node, refined nodes included, as
the codes store them. `fields` maps names to one value per node in the
order you give the nodes; Tack sorts them with the nodes. `mask=`, one value
per node, hides the nodes where it is nonzero (`HIDDENCELL`). `units=` gives
the fields' units, and the spatial unit is the roots'.

Codes often write only cells, not the tree.
`OctreeDataSet.from_cells(roots, level, position, fields)` takes each cell's
level and a position inside it, as a RAMSES reader or yt gives them, over a
grid of root cells. It adds the ancestors no cell gives, with NaN values.

### Leaves as a mesh

`octree.leaves()` is the leaves as an unstructured `DataSet` of voxels, or
pixels in 2D, with every field as cell data. Cell `c` is the `c`-th leaf in
the nodes' order, and hidden leaves are marked `HIDDENCELL`. Corners that
coincide are one point, so the cells are connected. A corner that lies on a
finer neighbour's face stays where it is, a *hanging* point, as the tree has
it. Every filter that reads cell data works on the leaves.

Over MPI ranks, each rank holds whole trees, and `world=` says where the
others are. `vtk_to_dataset` reads a `vtkHyperTreeGrid` with branching
factor 2, and `dataset_to_vtk` writes one back, a mask as hidden cells.

## Counting and weighting

Both kinds of data count a region once, but their cells differ in size. An
octree's leaves differ in volume by a factor of 8 a level, and so do an AMR
hierarchy's levels by the cube of the ratio. A plain mean over the cells
weighs a tiny cell as much as a huge one. A volume-weighted mean answers a
different question, and a density's volume-weighted sum is a mass. The
reductions take `weights=` for this; [Reduce](../visualization/reduce.md)
shows them.

## Details

### What the marks leave out

| Mark | Set on | Kept? | Counted by reductions? |
|---|---|---|---|
| `REFINEDCELL` | coarse AMR cells under a finer box; octree nodes with children | yes, valid data | no |
| `REFINEDPOINT` | coarse AMR points where a finer level has a point | yes, valid data | no |
| `DUPLICATEPOINT` | AMR points a lower-numbered sibling also holds | yes | no |
| `HIDDENCELL` | masked octree nodes; cells whose data is not valid | yes | no, and filters skip them |

`Ghosts.MASKED_CELLS` (hidden and refined) is what filters that make cells
leave out. `Ghosts.SKIPPED_CELLS` and `Ghosts.SKIPPED_POINTS` are what
reductions leave out.

### Limits

AMR point-field contours can crack at level boundaries. Periodic domains,
tagging, regridding and conservative interpolation are open work.
Octrees: point data, coarse values computed from the leaves (what
HyperTreeGrid calls `EvaluateCoarse`) and contours on the dual grid are not
there yet.

## Where to go next

- [Adaptive data](../visualization/adaptive-data.md) grows AMR boxes by ghost
  cells, averages fine levels down, and probes and resamples both kinds.
- [Data in pieces](pieces.md) explains the ghost marks and owners these
  hierarchies build on.
- [VTK](../visualization/vtk.md) converts `vtkOverlappingAMR` and
  `vtkHyperTreeGrid` both ways.
