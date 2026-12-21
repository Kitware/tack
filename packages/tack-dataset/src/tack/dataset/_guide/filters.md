# Filters: Tack's algorithms and your own

`tack.dataset` has more than eighty algorithms, the counterparts of VTK's and
Viskores' filters: contours, clips, gradients, statistics, probes,
streamlines and more. Each takes a dataset and returns a new dataset, a
field or Python numbers, running on the dataset's device. This topic lists
them by group, shows the conventions they share, and then shows how to
write your own computation over a dataset with kernels. The data model is in
`datasets`.

<!-- tack-check: filters-first -->
```python
import numpy as np

import tack
import tack.dataset as td

tack.set_default_device("cpu")

data = td.wavelet(8)                                  # an image, point field "RTData"
surface = td.contour(data, "RTData", 160.0)           # a DataSet of triangles
hot = td.threshold(data, "RTData", 200.0, 300.0)      # the cells wholly in the range
ball = td.clip(data, td.Sphere((0, 0, 0), 5.0), inside=True)
cut = td.slice_plane(data, (0, 0, 0), (0, 0, 1))      # a plane's cut, as triangles
grad = td.gradients(data, "RTData", at="points")      # a Field, not a dataset
s = td.statistics(data, "RTData")                     # Python numbers: s.mean, s.max, ...
probed = td.probe(data, np.array([[0.0, 0.0, 0.0], [99.0, 0.0, 0.0]]))

print(surface.num_cells, hot.num_cells, ball.num_cells, cut.num_cells, round(s.mean, 2))
assert np.allclose(surface.fields["RTData"].values.numpy(), 160.0, atol=1e-3)
assert probed.fields["valid"].values.numpy().tolist() == [1, 0]   # the second point is outside
assert s.min <= 160.0 <= s.max and grad.values.dtype == tack.vec3()
```

## Conventions

- The dataset comes first. A field argument is a `Field`, a name, or
  `(name, space)` for a name a point and a cell field share.
- A filter that makes a dataset carries every field, set, ghost mark and
  global id it can, and the origin, unit and time. `fields=` limits the
  carried fields: a name, a list of names, or `[]`.
- A filter that computes a field returns a `Field` (add it to a copy of the
  dataset, as `datasets` shows). Several fields come as a named tuple or a dict. A
  summary returns Python numbers, and a selection a `Set`.
- Nothing changes its input, except `update_ghosts` and `average_down`.
- Hidden cells, and AMR cells a finer level covers, are never processed.
  Ghost cells and points are left out of summaries.
- Positions given to a filter (implicit functions, probe points, seeds) are
  world positions. Most lengths, step sizes and field values (`threshold`'s
  bounds, `contour`'s values, point-cloud radii) also take a quantity
  (`"10 cm"`, `(10, "cm")`), converted to the data's or the field's unit;
  an implicit function's parameters do not. A plain number is used as it is.

## The algorithms by group

| Group | Algorithm: what it gives |
|---|---|
| Cells kept whole | `threshold(data, field, lower, upper, all_points=True)`: cells whose field lies in the range. `extract_cells(data, cells)`: cells by ids or a cell `Set`. `extract_geometry(data, function, inside=True)`: whole cells inside an implicit function. `extract_extent(data, extent)`, `mask(data, stride)` |
| Cutting | `contour(data, field, value)`: isosurfaces or isolines; `value` may be a list. `slice_plane(data, origin, normal)`, `slice(data, function)`: cuts. `clip(data, by, value=0.0, inside=False)`: the part above a field's level, or inside a function with `inside=True`. `isovolume(data, by, lower, upper)` |
| Surfaces and edges | `extract_surface(data)`: the boundary as polygons. `boundary_faces(data)`: a face set. `extract_edges`, `feature_edges(data, angle=30.0)`, `surface_normals(data)` |
| Drawing | `tubes(data, radius)`, `glyphs(data, vectors, scale=1.0)` |
| Connectivity | `connected_components(data)`: the dataset with `region` on cells and `point_region` on points. `merge_points(data, tolerance=0.0)`, `check_winding` |
| Cell types | `tetrahedralize`, `triangulate`, `shrink(data, factor=0.5)`, `subdivide(data, level)`, `as_polyhedra`, `as_polygons` |
| Moving points | `transform(data, matrix)`, `warp(data, direction, scale=1.0)`, `cylindrical`, `spherical` |
| Measures | `cell_geometry(data)`: `.measure` and `.centroid` fields. `face_geometry`, `cell_centers`, `face_centers`, `edge_lengths`, `cell_quality(data)`: a dict of fields. `point_elevation(data, low_point, high_point)`, `implicit_values(data, function)`, `cell_ids`, `point_ids` |
| Fields from fields | `gradients(data, field, at="cells")`: 3 values per scalar, 9 per 3-vector (`d(v_i)/d(x_j)` at `3i + j`). `flow_quantities(data, gradient)`: `.divergence`, `.vorticity`, `.q_criterion`. `finite_differences(data, field, order=2)` on structured grids. `project(data, field, space)`: point to cell data and back. `values_at_centers`, `interpolate(data, func, space)`: a `@tack.func` of position. `magnitude`, `dot`, `cross`, `composite`, `log_values`, `convert(data, unit, field)` |
| Finite volumes | `jump(data, field)`, `upwind_flux(data, field, velocity)`: values on faces. `net_flux`, `divergence`, `perot`: cell values from face fluxes |
| Summaries | `statistics(data, field, weights=None)`: `.n`, `.min`, `.max`, `.mean`, `.sample_variance`, ... `entropy(data, field, bins=10)`. `integrate(data, fields=None)`: `.measure` and `.values[name]` |
| Probing and particles | `probe(data, where)`: fields at points or another dataset's points, plus `valid`. `streamlines(data, field, seeds, step_size, steps)`: polylines with `seed` and `time`. `advect(...)`: the particles where they stopped. `voxelize(data, grid)` |
| Point clouds | `extract_points`, `threshold_points`, `mask_points`, `point_normals`, `outliers`, `voxel_downsample`, `deposit(data, grid)`, `sph_density`, `sph_interpolate`, `halo_catalog` |
| Pieces | `split(data, pieces, ghost_layers=0)`, `ghost_cells(pieces)`, `update_ghosts`, `remove_ghosts`, `generate_global_ids(pieces)`, `merge_pieces(pieces)`, `ghost_points` |
| AMR | `average_down(amr, field)`: the finer levels' values averaged into the coarse cells they cover, in place. `dual_grid(amr)`: the cells' centres joined across boxes and levels, whose contours do not crack. Most filters above also take an `AMRDataSet` (see `datasets`) |
| Over time | `RunningStatistics`, `TimeDerivative`, `Advection`, `Pathlines`, `Streaklines`: objects fed one step at a time with `update(data)` |

Implicit functions for `clip`, `slice` and `extract_geometry`: `td.Plane(origin,
normal)`, `td.Sphere(center, radius)`, `td.Box(lower, upper)`,
`td.Cylinder(center, axis, radius)`, `td.Planes(origins, normals)`, and
`td.Union`, `td.Intersection`, `td.Difference` of them. `help(td.<name>)` has
every parameter.

## Derived fields

<!-- tack-check: filters-derived -->
```python
import numpy as np

import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.func
def swirl(x):                                    # x: a world position
    return tack.vec3(-x[1], x[0], 0.5)           # rotation about z, drifting up


data = td.uniform_grid((11, 11, 11), origin=(-1, -1, 0), spacing=(0.2, 0.2, 0.1), unit="m")
data.fields["v"] = td.interpolate(data, swirl, td.H1(data), dtype=tack.vec3(), unit="m/s")

grad = td.gradients(data, "v")                   # at cells: 9 values per cell
flow = td.flow_quantities(data, grad)            # divergence, vorticity, q_criterion
assert np.allclose(flow.vorticity.values.numpy(), [0, 0, 2], atol=1e-4)
assert flow.vorticity.unit == "1/s"

paths = td.streamlines(data, "v", np.array([[0.5, 0.0, 0.0]]), step_size=0.05, steps=40)
xyz = paths.world_positions()                    # one polyline, the seed first
assert np.allclose(np.hypot(xyz[:, 0], xyz[:, 1]), 0.5, atol=1e-3)
```

To keep a computed field, add it to a copy: `out = copy.copy(data)`, then
`out.fields = {**data.fields, "vorticity": flow.vorticity}`.

## Write your own computation

Use a built-in where one exists. When none does, write kernels (see
`kernels`) and run them through the views (see `datasets`). Three shapes
cover most filters.

**A field from fields.** Loop over `field.values` with a plain kernel for a
value per point or per cell. Use `td.for_each` with views when a value needs
its cell's corners, its parametric centre or its faces. Return a
`td.Field(space, values, unit)`, or a copy of the dataset with it added.

**A subset of cells.** Compute a flag per cell, make a `Set` of it, and let
`extract_cells` carry everything:

<!-- tack-check: filters-subset -->
```python
import numpy as np

import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def any_corner_above(cells, u, level, keep):
    for c in cells:
        above = 0
        for j in range(cells.NUM_POINTS):
            if u.corner_value(c, j) > level:
                above = 1
        keep[cells.entity_id(c)] = above


def cells_reaching(data, name, level):
    """The cells with a corner above level, as a new dataset."""
    keep = tack.empty((data.num_cells,), tack.i32, device=data.device)
    td.for_each(any_corner_above, data, "cells", data.fields[name], float(level), keep)
    return td.extract_cells(data, td.Set.from_flags(data, "cells", keep))


data = td.wavelet(6)
mine = cells_reaching(data, "RTData", 250.0)
theirs = td.threshold(data, "RTData", 250.0, np.inf, all_points=False)
assert mine.num_cells == theirs.num_cells > 0
```

**New cells or points.** Start from `td.visible(data)`, which leaves out
hidden cells and AMR cells a finer level covers. Count each cell's output in one kernel. Turn the counts into
starts with `tack.algorithms.exclusive_scan` (it returns the total), and fill
the slots in a second kernel: no atomics, and the output is in input order.
Build a topology from the arrays (`ConstantArray` types and `CountingArray`
offsets when every cell has one shape). Then `td.carry(data, out, points=...,
cells=...)` makes the dataset and brings every field, set, ghost mark and id
its maps allow:

| Map | Output entity `i` is |
|---|---|
| `td.Same()` | input entity `i` |
| `td.Take(ids)` | input entity `ids[i]` |
| `td.Pieces(ids)` | a piece of input cell `ids[i]` |
| `td.Interpolate(ends, weights)` | a point `weights[i]` of the way from point `ends[i][0]` to `ends[i][1]` |

A kind of entity without a map carries nothing. Pass `geometry=` when the
filter computes positions itself:

<!-- tack-check: filters-carry -->
```python
import tack
import tack.dataset as td
from tack.arrays import ConstantArray, CountingArray

tack.set_default_device("cpu")


def centers_as_points(data):
    """Each cell's centre as a vertex cell, with the cell fields."""
    data = td.visible(data)
    n, device = data.num_cells, data.device
    centers = td.cell_centers(data)                  # a Field of 3-vectors on the cells
    vertices = td.UnstructuredTopology(
        ConstantArray(int(td.shapes.VERTEX), n, dtype=tack.u8, device=device),
        CountingArray(n + 1, dtype=data.id_dtype),
        CountingArray(n, dtype=data.id_dtype))
    geometry = td.Field(td.H1(vertices), centers.values, data.unit)
    return td.carry(data, vertices, cells=td.Same(), geometry=geometry)


data = td.wavelet(4)
data.fields["mean"] = td.project(data, "RTData", td.Constant(data))   # cell data
points = centers_as_points(data)
assert points.num_points == data.num_cells and list(points.fields) == ["mean"]
```

A filter that builds a `DataSet` on the input's own cells and points without
`carry` passes its output through `td.keep_marks(data, out)`, which keeps the
ghost marks, origin, unit and time. When the output's entities do not
correspond to the input's, `td.drop_marks(data, out, reason)` records the
loss, so reductions over pieces refuse it rather than count twice.
`td.edge_crossing` places a point on an edge as the built-in cuts do.

## Pieces

A `td.PartitionedDataSet` is a list of whole datasets (`for piece in
pieces`), each on its own device, possibly spread over MPI ranks
(`world=`). Run per-piece work in a loop over the pieces. Algorithms whose
answer needs every piece take the container: `statistics`, `entropy`,
`integrate`, `probe`, `streamlines`, `connected_components`, `ghost_cells`,
`generate_global_ids`, `merge_pieces`, and the point-cloud filters that need
neighbours. They count a point or cell shared by two pieces once only where
ghost marks say who owns it: run `ghost_cells` or `generate_global_ids`
first on pieces cut without them. In your own reductions use
`td.owned_values(piece, field)` and `tack.communication.Blocks` with
`all_reduce`, never raw MPI.

## Mistakes to avoid

- Writing a loop or a kernel for what a built-in computes. Check the table first.
- Changing the input dataset or its fields. Filters return new objects.
- Giving kernel-relative positions to a filter that takes world positions,
  or world positions to a kernel. Subtract `data.origin` on the host, in f64.
- Expecting `gradients(..., at="points")` to be an `H1` field: it is
  `Values` on points (see `datasets`).
- Reading a structured layout after a filter that makes cells: `contour`,
  `clip`, `threshold` and the rest give an `UnstructuredTopology`.
- Leaving out `device=data.device` on your own arrays, or calling
  `.numpy()` inside a loop over pieces or steps (a device-to-host copy each time).
- Expecting integer fields to interpolate: cuts leave them behind on new points.
- Asking for f64 arithmetic on Metal, which has none.

## More

- https://kitware.github.io/tack/vis-guide/reference/algorithms/
- https://kitware.github.io/tack/visualization/derive/
- https://kitware.github.io/tack/visualization/extract/
- https://kitware.github.io/tack/visualization/sample-and-trace/
- https://kitware.github.io/tack/visualization/write-a-filter/
- https://kitware.github.io/tack/visualization/write-a-mesh-algorithm/
- https://kitware.github.io/tack/visualization/over-pieces/
