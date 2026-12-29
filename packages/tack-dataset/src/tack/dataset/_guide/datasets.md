# Datasets: the data model of tack.dataset

A `DataSet` is a mesh and the data on it: a topology (how points join into
cells), a geometry (the points' positions) and named fields. It plays the part
of a `vtkDataSet`, with cells and positions held apart and every field naming
where its values live. This topic shows how to read a dataset, make one, loop
over its cells in a kernel, and return a new one with fields added. The kernel
language and arrays have their own topics (`kernels`, `arrays`).

<!-- tack-check: datasets-first -->
```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")

data = td.uniform_grid((5, 4, 3), spacing=(0.25, 0.5, 1.0), unit="m")   # 60 points, 24 cells
xyz = data.positions()                                   # host copy, (60, 3)
data.fields["height"] = td.Field(td.H1(data), tack.array(xyz[:, 2], dtype=tack.f32), unit="m")
data.fields["material"] = td.Field(td.Constant(data), tack.zeros((data.num_cells,), tack.i32))
# A point field and a cell field may share a name, as in VTK; then give the space.
data.fields["p", td.H1] = td.Field(td.H1(data), tack.zeros((data.num_points,)))
data.fields["p", td.Constant] = td.Field(td.Constant(data), tack.ones((data.num_cells,)))

print(list(data.fields))   # ['height', 'material', ('p', H1(order=1)), ('p', Constant())]
assert data.fields["p", td.Constant].space.size == data.num_cells == 24
```

## What a dataset holds

| Attribute | What it is |
|---|---|
| `data.topology` | the cells (kinds below) |
| `data.geometry` | a `Field` of 3-vectors, one per point; `data.geometry.values` is its array |
| `data.fields`, `data.sets` | named fields; named `Set`s of points, cells, faces or edges |
| `data.ghosts`, `data.global_ids` | ghost marks and global ids of a piece, or `None` |
| `data.origin`, `data.unit` | a position is `origin + geometry value`; the spatial unit, or `None` |
| `data.time`, `data.time_unit` | the step's time and its unit, or `None` |
| `data.device`, `data.dtype` | the one device every part is on; the geometry's float type |
| `data.num_points`, `data.num_cells` | counts |
| `data.positions()`, `data.world_positions()` | positions on the host, relative to the origin, or absolute in f64 |

Every algorithm runs and allocates on `data.device`. Allocate your own arrays
with `device=data.device`. `data.to_device("cuda")` copies a dataset to
another device.

## Fields and spaces

`td.Field(space, values, unit=None)`. The **space** says where the values
live and how many there are (`space.size`). The **values** are a Tack array,
stored or implicit, of scalars or vectors (`dtype=tack.vec3()`). The **unit**
is a string such as `"m/s"`, or `None` for unknown.

| Space | Values | VTK |
|---|---|---|
| `td.H1(data)` | one per point, linear in each cell (an `H1` field of order 1) | point data |
| `td.Constant(data)` | one per cell | cell data |
| `td.L2(data)` | each cell's own corner values (discontinuous, DG) | none |
| `td.Values(data, on)` | one per `"points"`, `"cells"`, `"faces"` or `"edges"`, no interpolation | none for faces, edges |
| `td.H1(data, order=2)` and up | higher order, more values than points | Lagrange cells |

- A NumPy array as values raises `TypeError: field values must be a Tack array
  or an implicit array, not ndarray`. Wrap it: `tack.array(host, dtype=tack.f32)`.
- A wrong length raises `ValueError: H1(order=1) holds 343 values, not 10`.
  Allocate with `space.size`.
- `data.fields["p"]` raises `KeyError: 'p' names 2 fields ...` when a point
  and a cell field share the name. `data.fields["p", td.Constant]` picks one.
  Keys are names, or `(name, space)` for a shared name, so `{**data.fields}`
  keeps every field.
- Read values with `field.values.numpy()`, or `tack.arrays.to_host(values)`
  for any array. An implicit array has no `.shape`: use
  `tack.arrays.size_of` and `tack.arrays.dtype_of`.
- `gradients(..., at="points")` and `magnitude` of such a field give
  `Values(data, "points")`, not `H1`. `for_each` over cells refuses a `Values`
  field (`TypeError: a field on Values(on='points', ...) cannot be viewed while
  iterating cells`). Pass `field.values` and index it by `cells.point_id(c, j)`,
  or wrap it: `td.Field(td.H1(data), field.values, field.unit)`.

## Kinds of topology

| Topology | Made from | VTK |
|---|---|---|
| `StructuredTopology(point_dims)` | point counts, x fastest | `vtkImageData`, `vtkRectilinearGrid`, `vtkStructuredGrid` |
| `UnstructuredTopology(types, offsets, connectivity)` | VTK's cell types, corner order and three arrays | `vtkUnstructuredGrid`, `vtkPolyData` |
| `PolygonalTopology`, `PolyhedralTopology`, `PolylineTopology` | every cell a polygon, a polyhedron, a chain of points | polygons, `VTK_POLYHEDRON`, polylines |

A point cloud (`td.point_cloud`) is an `UnstructuredTopology` of vertex
cells. A topology's arrays may be implicit, so read them with
`tack.arrays.to_host`. The geometry's values tell the structured kinds apart:

| `data.geometry.values` | Kind | Holds |
|---|---|---|
| `tack.arrays.UniformCoordinates` | image | `dims` (point counts), spacing `sx, sy, sz`, origin `ox, oy, oz` |
| `tack.arrays.CartesianProduct` | rectilinear grid | the axes `xs, ys, zs` |
| a Tack array of 3-vectors | curvilinear or unstructured | a position per point |

## Refined data: AMR hierarchies and octrees

`td.AMRDataSet(levels, ratios=[2])` holds block-structured AMR. Each level
is a `PartitionedDataSet` (or a list) of boxes, each a dataset whose
`StructuredTopology(point_dims, offset=lo)` places it in its level.
`tack.io.amrex.read_plotfile(path, fields=[...])` and `vtk_to_dataset` of a
`vtkOverlappingAMR` make one. `for level, box in amr` walks this rank's
boxes, coarsest first, and `amr.levels[k]` is one level. Coarse cells a finer
box covers keep their values but are marked `td.Ghosts.REFINEDCELL`, so
reductions count each region once. A code that keeps only its leaves (Athena++)
gives boxes that are not nested: `td.AMRDataSet.from_leaves(levels, ratios)` adds
the coarse boxes under them, averaged down. Image boxes whose data are in arrays need
no `DataSet` each: `td.AMRDataSet.from_arrays(boxes, {"rho": values}, spacing,
ratios=[2])` takes each level's `(n, 2, 3)` boxes `[lo, hi)` and an array of every box's
values end to end (`leaves=True` for leaves alone). Either way boxes become `DataSet`s
only when asked for, so work on `amr.box_set()` and `amr.with_field`, not on each box,
where there are many. `amr.box_set()` is every box as one
`DataSet` (over a `BoxSetTopology`), and most filters take the hierarchy
itself, running over its box set in one launch. A field computed there goes
back onto the boxes with `amr.with_field(name, field)`. `td.OctreeDataSet`
holds tree-based AMR (VTK's `vtkHyperTreeGrid`): `octree.leaves()` is its
leaves as a mesh of voxels, which any filter of cell data takes.

## Images: point index to i, j, k

A grid of `(nx, ny, nz)` points numbers point `(i, j, k)` as
`p = i + nx * (j + ny * k)`, as VTK does: `i = p % nx`, `j = (p // nx) % ny`,
`k = p // (nx * ny)`. A C-ordered NumPy volume of shape `(nz, ny, nx)` is in
this order. An image's `UniformCoordinates` goes to a kernel as it is:
`grid.dims[0]`, `grid.sx` and `grid.ox` are readable there, and `grid[p]` is
point `p`'s position. `ox, oy, oz` are relative to `data.origin`.

<!-- tack-check: datasets-image -->
```python
import numpy as np

import tack
import tack.dataset as td
from tack.arrays import UniformCoordinates

tack.set_default_device("cpu")


@tack.kernel
def d_dx(grid, u, out):
    for p in range(len(u)):
        nx = grid.dims[0]
        i = p % nx                          # point p is (i, j, k), x fastest
        lo = p - 1 if i > 0 else p
        hi = p + 1 if i < nx - 1 else p
        out[p] = (u[hi] - u[lo]) / ((hi - lo) * grid.sx)


data = td.wavelet(6, spacing=0.5)           # an image of 13^3 points, point field RTData
grid = data.geometry.values
assert isinstance(grid, UniformCoordinates)
nx, ny, nz = grid.dims
u = data.fields["RTData"].values
dudx = tack.empty((data.num_points,), tack.f32, device=data.device)
d_dx(grid, u, dudx)

volume = u.numpy().reshape(nz, ny, nx)      # indexed [k, j, i]
expected = np.gradient(volume, grid.sx, axis=2).ravel()
assert np.allclose(dudx.numpy(), expected, rtol=1e-4, atol=1e-3)
```

This is a teaching stencil: `td.gradients` and `td.finite_differences` give
derivatives already.

## Make a dataset

- `td.uniform_grid(dims, origin, spacing)`: an image. `dims` counts points.
- `td.rectilinear_grid(x, y, z)`: one coordinate array per axis.
- `td.DataSet(td.StructuredTopology(dims), positions)`: a curvilinear grid.
- `td.DataSet(td.UnstructuredTopology(types, offsets, connectivity), positions)`:
  any cells. `offsets` has one entry more than there are cells.
- `td.point_cloud(positions, fields={"mass": host_array})`: points.
- `td.wavelet(extent)` (VTK's `vtkRTAnalyticSource`, point field `RTData`)
  and `td.tangle(dims)`: sources for tests.

`positions` is a NumPy `(n, 3)` array (copied) or a Tack array of 3-vectors.
The constructors take `unit=`, `dtype=` and `device=`. `DataSet` also takes
`fields=`, `sets=`, `origin=` and `time=`.

## Loop over cells in a kernel

`td.for_each(kernel, data, domain, *args)` runs a kernel over `"cells"`,
`"faces"`, `"edges"` or a set's name, one launch per cell shape. The kernel's
first argument is the **domain view**. Each `Field` among `args` becomes a
**field view** of the same cells; arrays and numbers pass through. The loop
variable `c` is the cell's place in its launch, so write at
`cells.entity_id(c)`, the global id. The kernel never switches on cell types.

<!-- tack-check: datasets-for-each -->
```python
import numpy as np

import tack
import tack.dataset as td

tack.set_default_device("cpu")

# A unit cube and a wedge sharing its x = 1 face, in VTK's corner order.
points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1],
                   [1, 0, 1], [1, 1, 1], [0, 1, 1], [2, 0, 0], [2, 0, 1]], np.float32)
topology = td.UnstructuredTopology(
    types=np.array([td.shapes.HEXAHEDRON, td.shapes.WEDGE], np.uint8),
    offsets=np.array([0, 8, 14]),
    connectivity=np.array([0, 1, 2, 3, 4, 5, 6, 7, 1, 8, 2, 5, 9, 6]))
data = td.DataSet(topology, points, unit="m")
data.fields["T"] = td.Field(td.H1(data), tack.array(points @ np.float32([1, 2, 3])))


@tack.kernel
def cell_stats(cells, u, mean, center_value):
    for c in cells:
        total = 0.0
        for j in range(cells.NUM_POINTS):           # 8, then 6: one launch per shape
            total += u.corner_value(c, j)
        e = cells.entity_id(c)
        mean[e] = total / cells.NUM_POINTS
        center_value[e] = u.value(c, cells.parametric_center())


mean = tack.zeros((data.num_cells,), tack.f32, device=data.device)
center = tack.zeros((data.num_cells,), tack.f32, device=data.device)
td.for_each(cell_stats, data, "cells", data.fields["T"], mean, center)
assert np.allclose(mean.numpy(), [3.0, 3.5]) and np.allclose(center.numpy(), mean.numpy())

data.sets["wedge"] = td.Set(data, "cells", [1])        # a set is a domain too
only = tack.zeros((data.num_cells,), tack.f32, device=data.device)
td.for_each(cell_stats, data, "wedge", data.fields["T"], only, tack.zeros_like(only))
assert np.allclose(only.numpy(), [0.0, 3.5])
```

| View | Methods |
|---|---|
| any cells | `entity_id(c)`, `num_faces(c)`, `face_id(c, k)`, `side_num_points(c, k)`, `side_position(c, k, j)` |
| shaped cells | `NUM_POINTS`, `DIMENSION`, `point_id(c, j)`, `corner_position(c, j)`, `position(c, pc)`, `parametric_center()` |
| polyhedra, polygons | `num_points(c)`, `point_id(c, j)`, `point_position(p)` |
| faces | `num_sides(f)`, `side_cell(f, s)`, `point_id(f, j)`, `corner_position(f, j)` |
| `H1`, `L2`, `Constant` fields | `value(c, pc)`, `corner_value(c, j)`, `parametric_gradient(c, pc)` |
| `Values` fields | `at(i)`, over their own entities only |

`pc` is a parametric coordinate in the cell's reference element, not a world
position. `td.world_gradient(cells, u, c, pc)` is the world gradient. A
kernel over shaped cells that reads `face_id` or `edge_id` passes
`incidence="faces"` or `"edges"` to `for_each`. There is no `"points"`
domain: loop over `field.values` with a plain kernel. To launch groups
yourself, use `data.launch_groups("cells", [field])`,
`data.domain_view("cells", group)` and `field.view(group)`.

## Return a new dataset with fields added

A filter never changes its input. Copy the dataset shallowly and assign a new
fields mapping. The copy shares the topology, geometry, sets, marks, origin,
unit and time; the input keeps its own fields.

<!-- tack-check: datasets-add-field -->
```python
import copy

import tack
import tack.dataset as td

tack.set_default_device("cpu")


def with_cell_means(data, name):
    means = td.project(data, name, td.Constant(data))     # a new Field of cell data
    out = copy.copy(data)                                 # shares topology, geometry, sets, marks
    out.fields = {**data.fields, name + "_mean": means}   # a new mapping; data.fields untouched
    return out


data = td.wavelet(3)
result = with_cell_means(data, "RTData")
assert "RTData_mean" in result.fields and "RTData_mean" not in data.fields
assert result.topology is data.topology and result.num_cells == len(result.fields["RTData_mean"].values)
```

The wrong idiom is `data.fields["x"] = field` on the input. It changes the
caller's dataset, and in a VTK algorithm the dataset Tack keeps for the VTK
input, so every later run sees the field. A filter that makes new cells
builds its output with `td.carry` (see `filters`).

## Sets, ghosts, units, origin and time

- **Sets**: `td.Set(data, "cells", ids)`, `td.Set.from_flags(data, "cells",
  flags)`, `td.boundary_faces(data)` (a face set). Filters carry them.
- **Ghost marks**: `data.ghosts.cells` and `.points`, `u8` arrays of VTK's
  `vtkGhostType` bits (`td.Ghosts.DUPLICATECELL`, ...), on pieces.
  `td.owned_values(data, field)` gives the values a piece owns.
- **Units** are meaning, not storage: strings or `None`, never seen by kernels.
- **Origin**: kernels see positions relative to `data.origin`. Convert a world
  point on the host, in f64: `np.asarray(point, np.float64) - data.origin`.
- **Time**: `data.time`, a float or `None`.

## Mistakes to avoid

- Changing `data.fields` or a field's values in place inside a filter.
- Allocating on the default device instead of `device=data.device`.
- Sizing a field by `num_points` when its space is not order-1 `H1`.
- Writing an output at `c` instead of `cells.entity_id(c)`.
- Decoding cells from the topology's arrays by hand instead of using views.

## More

- https://kitware.github.io/tack/data/fields/
- https://kitware.github.io/tack/data/topology-and-geometry/
- https://kitware.github.io/tack/data/build-meshes-and-fields/
- https://kitware.github.io/tack/data/units-coordinates-time/
- https://kitware.github.io/tack/data/pieces/
- https://kitware.github.io/tack/visualization/write-a-mesh-algorithm/
- https://kitware.github.io/tack/vis-guide/reference/dataset-api/
