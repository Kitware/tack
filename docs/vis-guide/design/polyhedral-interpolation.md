# Interpolation inside a polyhedron

A shaped cell gets a field's value at any point from its reference element:
the point's parametric coordinates, and the shape functions there. A
polyhedron has no reference element, so every algorithm that needs a value
or a derivative inside a cell needs another answer for it: gradients, cell
centers, probing, advection, integrals. Tack's answer is to cut each
polyhedron into sub-tetrahedra and make point data linear on each. This page
records that design, the measurements behind it, and what was considered and
not done.

The user's view of the same thing is in
[What a field means inside the cell](../../data/polyhedra.md#what-a-field-means-inside-the-cell).
The polyhedral topology itself, its faces and their sides, is recorded in
[Polyhedral meshes](polyhedra.md).

## What VTK does

`vtkPolyhedron` interpolates by mean value coordinates: Ju, Schaefer and
Warren's (2005) where every face is a triangle, and Langer, Belyaev and
Seidel's spherical barycentric coordinates (2006) for polygonal faces. Each
query loops over the cell's faces and gives a weight to every point. The
result is smooth inside the cell, exact for linear fields, and defined for
non-convex cells.

VTK's "parametric coordinates" for a polyhedron are the point's place in the
cell's bounding box. There is no reference element behind them.
`Derivatives` takes finite differences of the interpolant at offsets of 0.01
in those coordinates. `InterpolateFunctions` takes a world position, unlike
every other cell's, which takes parametric coordinates.

## The interpolant: linear on sub-tetrahedra

Each face is fanned into triangles from its *face point*, the mean of the
face's points. Those triangles are joined to the cell's *cell point*, the
mean of the cell's distinct points. Sub-tetrahedron *t* is (cell point, face
point, *a*, *b*) for the edge *ab* of one face. Sub-tetrahedra are numbered
face by face and edge by edge, in the order `side_point_id` walks a cell's
faces outward (`_PolyhedralCells.tet_face` turns *t* back into a face and an
edge).

Point data (`H1` of order 1) is linear on each sub-tetrahedron. Its values at
the cell's points are the stored values. The face point takes the mean of its
face's values, and the cell point the mean of the cell's points' values. Cell
data (`Constant`) is the cell's one value in every sub-tetrahedron.

Three properties follow.

- **A linear field is exact.** The two extra points take the same weights
  for values as for positions, so a linear field has exactly its own values
  there, and the pieces reproduce it.
- **The field is continuous across faces.** A face is stored once, and both
  of its cells fan it from the same face point. So the two cells agree on the
  face, non-planar faces included. This holds by construction.
- **No scratch memory.** A query loops over the cell's faces and their edges
  and holds only scalars: the two means and the coordinates in one
  sub-tetrahedron.

The face point is the apex `face_centers` and `cell_geometry` already fan
from. So the triangles are the same ones that measure the cell's volume and
its faces' areas, and their area vectors sum to the face's Newell vector,
whatever the fan's apex.

Polygons and polylines get the same treatment one dimension down. A polygon
is fanned from its cell point into triangles (`views._PolygonLocation`). A
polyline is its segments (`views._PolylineLocation`, `_PolylinePointField`).

## Locating a point

As on shapes, the cell view locates and the field view evaluates.

- **The cell view** of a polyhedral group mixes in `views._PolyhedralLocation`.
  `locate(c, x, slack)` gives `(t, pc, inside)`: the sub-tetrahedron, the
  point's coordinates in it, and 1 if it holds the point or 0 if the point is
  only within `slack`. `pc` holds the weights of the face point, *a* and *b*.
  The cell point's weight is what is left, so `pc` is a place in a reference
  tetrahedron with the cell point at its origin. `cell_point`, `face_point`
  and `tet_jacobian` (the sub-tetrahedron's 3x3 derivative of position by
  `pc`) are there too. `locate_from` takes the cell point as an argument, for
  a caller testing many points against one cell.
- **The field view** evaluates from values alone. `Space.mixin_for(key,
  shape)` gives `views._PolyhedralPointField` for `H1` of order 1 on
  polyhedra and polygons, and `views._PolyhedralCellField` for `Constant`.
  `tet_value(c, t, pc)` is the value there. `tet_parametric_gradient(c, t)`
  is the derivative by `pc`; the gradient in world coordinates is
  `tet_jacobian(c, t)`'s inverse transpose times it.
- **`CellLocator.find`** gives `Locations(cells, pcs, tets)`. On polyhedral
  data `tets` holds each point's sub-tetrahedron, -1 where none holds it and
  for a shaped cell beside polyhedra. On cells with a reference element
  `tets` is `None`. `probe` evaluates each field with `tet_value` from the
  one location.
- **Advection** reads the cells by id through `by_id._PolyhedralMesh`, a
  device class made of the same mixins with the positions and velocities it
  reads. So a particle is located exactly as `find` locates a point.

The coordinates in a sub-tetrahedron are ratios of triple products (Cramer's
rule), not a matrix inverted. A location takes two sweeps over the
sub-tetrahedra (`_PolyhedralLocation._sweep`). The first stops at the first
sub-tetrahedron that holds the point, within `shapes.HOLD_TOLERANCE` (1e-5)
on its weights. Only where none holds it does the second sweep run, to find
the sub-tetrahedron whose face triangle is nearest the point. The point's
coordinates in that sub-tetrahedron are extrapolated, not clamped, so a
linear field stays exact just outside a cell, as shape coordinates are
extrapolated. `locate_held_from(..., near=0)` skips the second sweep for a
caller that wants only a cell that holds the point.

A point that a cell holds ranks ahead of a point it is only near, as on
shapes. The search from the points (`by_id._MeshSearch`) stops at a
polyhedron that holds the point by `shapes.WELL_INSIDE` (each weight at
least 1e-3, `_well_inside_fan`): the sub-tetrahedra tile the cell, so no
other cell holds that point.

## Gradients without the interpolant

A polyhedron's gradient (`gradients._polyhedral_gradients`) is Green–Gauss
over its fanned faces:

    grad u = (1/V) Σ_t A_t ū_t

over every boundary triangle *t*, with `A_t` its outward area vector and `ū_t`
the mean of its three values. By the divergence theorem this is the
volume-weighted mean of the sub-tetrahedra's gradients, and it is exact for
linear fields. On a parallelepiped it equals the trilinear gradient at the
center. It needs no interpolant at all, and it is how finite-volume codes
compute a cell's gradient.

Each face is walked once. With *F* the mean of the face's points, triangle
*j*'s doubled area vector is `p_j × p_j+1 + (p_j+1 − p_j) × F`. So the
face's share of the sum is `S + W × F + u_F N`, from sums that do not need
*F*:

- `S = Σ (p_j × p_j+1)(u_j + u_j+1)`,
- `W = Σ (p_j+1 − p_j)(u_j + u_j+1)`,
- `N = Σ p_j × p_j+1`, the face's Newell vector.

The face's share of six times the volume is `F · N`. Positions are taken
relative to the cell's first point, and values relative to its value there,
so cells far from the origin keep their precision. A cell of no volume gets
NaN, as a singular Jacobian does on shapes.

A polygon's gradient lies in its plane: in-plane Green–Gauss over its edges,
`Σ (u_k + u_k+1)((p_k+1 − p_k) × N) / |N|²` with `N` the Newell vector, exact
for a linear field on a planar polygon (`_polygon_gradients`). A polyline's
gradient is zero, as a line's is on shapes. At the points, the cells'
gradients are averaged over the cells around each point, as on shapes.

The shape path uses the same sum. A shaped cell whose map folds over, or
whose corner is flat, takes its Green–Gauss gradient as a polyhedron
(`_shape_green_gauss`), since the Jacobian's inverse is wrong or undefined
there.

## Centers, integrals and projections

- **`cell_centers` and `values_at_centers`** give the cell point and the
  points' mean value. The cell point is not the volume centroid, which has
  no such weights on the points. So these match the shape path only where
  its parametric center maps to the corners' mean: tetrahedra and
  parallelepipeds, not pyramids. `cell_geometry(data).centroid` is the
  centroid on every topology.
- **`integrate`** integrates point data exactly on the sub-tetrahedra: each
  one's volume times the mean of its four values (`_polyhedron_integrals`).
- **`project`** goes between point data and cell data, in both directions.
  A cell's average is its integral over its measure, or with
  `average="nodes"` the mean over its distinct points.
- **`interpolate`** fills point values only.
- **`traces`** refuses a polyhedral topology. In a mixed mesh, polyhedra
  beside shaped cells give their faces' point values, for faces of at most
  four points, which `SideTraces` holds.

## Cells that are not star-shaped from their cell point

The sub-tetrahedra tile a cell only if the cell is star-shaped from its cell
point: every fan triangle must be seen from inside. Otherwise some
sub-tetrahedra are inverted and overlap the others, and neither the search
nor the interpolant holds. `CellLocator` checks every polyhedron when it is
made (`locator._not_star_shaped`). A cell is flagged when the sum of its
sub-tetrahedra's signed volumes is not positive, or when one is negative by
more than 1e-5 of that sum.

**Moving the cell point into the cell's kernel.** A flagged polyhedron is
fanned from a point of its *kernel* instead: a point from which every fan
triangle is on its inner side. snappyHexMesh's concave cells at walls are
like this. `locator._kernel_points` runs one kernel over the flagged cells.
It maximizes the soft minimum of the triangles' clearances by Newton's
method, starting from the mean and sharpening the soft minimum in five
stages, with a line search on each step.

**The point as weights.** The moved point is stored as weights on the cell's
points: the mean's weights plus the least change that moves the mean there,
`w_j = 1/n + d_j · G⁻¹ q`. Here `d_j` is point *j* less the mean, `G` the sum
of `d_j d_jᵀ`, and `q` the moved point less the mean. A point field's value
at the cell point is then the same weighted sum of the points' values, so
linear fields stay exact. The weights are `CellLocator.moved_cell_points`, a
pair `(starts, weights)` with `starts` -1 for a cell that keeps the mean.
They depend only on the geometry, which the locator already records. The
point is formed as the first point plus the others' differences from it
(`locator._cell_point`), because in f32 a sum of whole positions loses a thin
kernel at a wall. The search from the cells, the by-id `_PolyhedralMesh`
(compiled with `MOVED`), and probe's evaluation
(`probe._evaluate_in_moved_tets`, `tet_value_from`) all read them. A mesh
without such cells compiles the path out.

**Cells with no kernel hold points by their winding number.** These are
tangled or inside-out cells, and cells with a face whose own fan folds over.
After the cell points move, the locator checks again, and a cell still
flagged gets `starts` -2 (`locator._SKIPPED`).

- `locate_by_winding` sums the solid angles of the cell's face triangles over
  4π, by Van Oosterom and Strackee's formula (`winding_number`). Each face is
  fanned from its face point, as its neighbour fans it, so the cells'
  surfaces meet. A point is held where the sum is 1 or -1, so an inside-out
  cell holds its points too. A point outside but within the slack of a face
  triangle is near, as in other cells.
- The location's sub-tetrahedron is `views.NO_KERNEL_TET`, positive and past
  any fan's, so callers that test `t >= 0` need no change. Its `pc` is the
  point less the cell point.
- Point data there is `mvc_value`: mean value coordinates over the same
  triangles, in the robust form `vtkMeanValueCoordinatesInterpolator` uses.
  They are defined in any closed polyhedron and exact for a linear field. A
  face point takes the mean of its face's values. A point on a triangle takes
  its barycentric weights, within VTK's angle tolerance of 1e-8.
- The search from the points does not stop early at such a cell
  (`_well_inside_fan`), since it may overlap its neighbours.

**Cells with no volume hold nothing.** A cell whose faces lie on each other,
flat or folded back on itself, winds round no point. But its faces' slack
would still take near points, and mean value coordinates are undefined there,
since its faces' weights cancel in pairs. `_not_star_shaped` flags a cell with
no kernel 2 where six times its signed volume is at most 1e-5 (`_FLAT`) of
the sum of its fan triangles' `|f| |a| |b|`, the size its volume's terms
round against. Such a cell gets `starts` -3 (`_NO_VOLUME`), and both searches
leave it out. A tangled cell whose parts, wound either way, have equal
volumes is left out too.

Polygons that are not star-shaped from their cell point are refused: making
the locator raises `NotImplementedError`. A polyline needs no fan, so it has
no such failure.

## The decisions

**Linear on sub-tetrahedra, not mean value coordinates.** Both are exact for
linear fields. The fan is continuous across faces by construction, also on
non-planar faces, where mean value coordinates would need checking. It needs
no scratch memory. Locating a point and finding its weights are one search.
Its derivative is constant on each piece and needs no finite differences.
Mean value coordinates remain, as a second evaluation of the same location,
for the cells where the fan does not hold.

**Gradients by Green–Gauss, not by the interpolant.** A cell's gradient
needs only its faces and the values on them. It is exact for linear fields,
and it is more accurate than a single sub-tetrahedron's gradient (see the
measurements below).

**The cell point is the mean of the points.** It takes the same weights for
values as for positions, which the volume centroid has no equivalent of. The
cost is that `cell_centers` differs from the centroid on uneven cells, as
documented.

**The cell view locates, the field view evaluates.** A field view holds
values, not positions, so it cannot find the sub-tetrahedron or the weights.
This is the shape path's split, where the cell view maps to parametric
coordinates and the field view evaluates there. One location then serves
every field: `probe` finds each point once and evaluates each field from it.
`mvc_value` is the one evaluation that needs positions, so it is a method of
the cell view that takes the field view as an argument.

**Extrapolate just outside a cell, don't clamp.** A point outside every
sub-tetrahedron but within `slack` of a face triangle is extrapolated in
that triangle's sub-tetrahedron. Clamping to the triangle made a linear field
wrong by 6e-4.

**Move the cell point, then fall back to winding numbers.** Refusing cells
that are not star-shaped from their mean lost real meshes' wall cells. Moving
the point keeps them on the fast, linear path. Only cells with no kernel pay
for winding numbers and mean value coordinates.

## Measurements

**Cost against hexahedra.** `benchmarks/polyhedra_compare.py` runs 64³
unstructured hexahedra, their points moved by up to 15% of the spacing,
against the same cells as polyhedra: 200,000 probe points, 10,000 advected
seeds, 1,000 streamlines. Warm medians on an M1 Max. Polyhedra take, relative
to hexahedra:

| algorithm | CPU | Metal |
|---|---:|---:|
| `gradients` (cells) | 4.9× | 2.6× |
| `flow_quantities` | 3.7× | 1.5× |
| `cell_centers`, `values_at_centers` | 0.9–1.1× | 1.3–1.4× |
| `probe` | 1.3× | 1.3× |
| `advect` | 1.4× | 1.7× |
| `streamlines` | 1.3× | 1.6× |

Both paths find the same probe points. A linear field is exact on both (5e-7
in probe, 3e-5 and 1e-5 in gradients), and advected particles end within
2e-7 of each other.

- **The cell gradient** walks 6 faces of 4 points, each point reached through
  cell, face, face offsets and face points; a hexahedron reads 8 ids and
  inverts one Jacobian. Walking each face once (the sums above) instead of
  twice took it from 6.9× to 4.9× on the CPU and from 3.1× to 2.6× on Metal,
  and `flow_quantities` from 5.2× to 3.7× and 2.2× to 1.5×.
- **Locating** tests up to 24 sub-tetrahedra. Solving by triple products,
  stopping at the first sub-tetrahedron that holds the point, and finding the
  cell point once per cell took `probe` from 1.4× to 1.3× on the CPU and from
  1.8× to 1.3× on Metal, and `streamlines` from 2.0× to 1.6× on Metal.
- **Point gradients** cost less on polyhedra on the CPU (0.81×): a
  hexahedron evaluates 8 corner Jacobians.
- **Resolving each face once**, a start and a step into `face_points`, did
  not help: 0.972 against 0.983 ms on Metal and 3.58 against 3.60 ms on the
  CPU, in an A/B of 40 repeats. The compilers already share those loads.

**Precision.** In f32 one thin sub-tetrahedron's gradient is accurate to
about 1e-3 on Voronoi columns 0.01 thick. Green–Gauss over the whole cell
gives 2e-5.

**Cells that are not star-shaped, on AhmedML.** Read as polyhedra, an
AhmedML volume has 131 flagged cells. Of these, 119 have a kernel, 7.7% of a
cell's size wide at the median, and 12 have none: wall cells 2–3 mm across at
the nose's four corners. The default reading keeps 10 of the 12 as polyhedra
and reads the other two, which VTK holds as shaped cells, as shapes. Each of
the 10 holds its centre and the points a third of the way from it to each of
its points, 80 points in all. None of them is found in a neighbour, and every
interpolated `UMean` is within the range of the cell's own point values.
VTK's `vtkStreamTracer` traces through such cells without a word: in 9 of the
12 its `FindCell` returns a neighbour for the cell's centroid. Summing whole
positions in f32, rather than differences from the first point, lost the
kernel of 5 of the 119 cells.

**Cells with no volume.** f32 rounds a flat cell's signed volume to a few
1e-7 of the size its terms round against, hence `_FLAT`'s 1e-5. Mean value
coordinates beside a flat cell are meaningless. At a point 1e-4 above a flat
cube beside a cube, where the field is 3.5, they gave 2.0 on the CPU and -12
on CUDA.

**The angle tolerance.** The arcs' shortfall from 2π shrinks as the square of
the distance to the triangle. A tolerance of 1e-5 snapped points 0.3% of a
triangle away onto it, so `_MVC_ANGLE` is VTK's 1e-8.

## Tests, and why not VTK

Comparing with `vtkProbeFilter` and `vtkGradientFilter` on linear fields was
the obvious check. On VTK 9.7.1 neither works on polyhedra.

- `vtkPolyhedron::Derivatives` is wrong in each component whose parametric
  coordinate is 1. Its forward differences likely step out of the cell. So
  `vtkGradientFilter`'s point gradients are wrong at every corner of a box but
  the first: a box's gradient of *x* is -3.2 at its second corner.
- `vtkPolyhedron::EvaluatePosition` reports points outside a convex cell as
  inside, while its own `IsInside` disagrees. So `vtkProbeFilter` accepted 55
  of 800 points outside Voronoi columns, and got a linear field wrong by up to
  0.18 at 83 of the rest.

The tests (`test_polyhedra.py`, `test_probe.py`, `test_flow.py`) use other
references:

- `Derivatives` at each cell's parametric center, where it is exact;
- convex-hull membership of the Voronoi cells, which are convex;
- the shape path on the same cells (`as_polyhedra`): the same probe points,
  all of them where faces are planar, and the same paths for advection,
  leaving the mesh included;
- exact RK4 through a linear field on every shape as polyhedra and on
  Voronoi cells;
- every sub-tetrahedron's gradient and value for a linear field;
- a C-shaped prism, which has no kernel: probes find its points by winding
  number and not the points in its notch, and a particle runs along it;
- a cell star-shaped from a point other than its mean, and a cell of no
  volume.

## Considered and not done

- **Field views that evaluate at world positions**, `value_at(c, x)` and
  `gradient_at(c, x)`, with the locator returning the world position as the
  location. A field view holds values, not positions, so each would need the
  cell view as well, and each field would locate the point again.
- **Mean value coordinates everywhere**, which would match VTK's values for
  fields that are not linear. They have no continuity guarantee on
  non-planar faces, need a loop over every face for each value, and have no
  closed-form derivative. Tack's values agree with VTK's for linear fields and
  differ by the interpolant otherwise.
- **The volume centroid as the cell point.** It has no weights on the points,
  so values there could not be formed as positions are, and linear fields
  would not be exact.
- **Clamping coordinates just outside a cell** to its face triangle: wrong by
  6e-4 for a linear field.
- **Refusing every cell that is not star-shaped from its mean.** Simple, but
  it refused wall cells of real meshes, which moving the cell point keeps.

## Not built

- **Gradients at a point in a cell with no kernel.** Nothing reads a
  polyhedral location's gradient yet. `tet_jacobian` and
  `tet_parametric_gradient` give it in cells with a kernel.
- **Traces and projections into spaces with a basis** on polyhedra, polygons
  and polylines. `L2`, `H1` above order 1 and `SideTraces` each need nodes on
  a reference element.
- **Polygons that are not star-shaped** from their cell point, which the
  locator refuses.
