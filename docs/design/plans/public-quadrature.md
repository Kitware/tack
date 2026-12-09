# Public quadrature

**Status: proposed.** Issue [#544](https://github.com/Kitware/tack/issues/544),
2026-12-06.

## Summary

[Write a filter](../../visualization/write-a-filter.md) promises that Tack's
built-in filters use the same public names a user has, so a filter of one's
own can do anything theirs do. Integration is the exception. `integrate`,
`project` and `cell_geometry` integrate over curved and high-order cells exactly,
through each cell's own map, but they do it with private pieces of
`integrate.py`: the Gauss rules, the point counts that make a rule exact for a
field on a given geometry, the measure element, and the one-cell quadrature
loop. A filter that needs an integral per cell, an inner product, a
projection or a finite element assembly cannot reach them, and copying them
means copying the part that is easy to get wrong.

This plan makes those pieces public, as five names in `tack.dataset`, gives
field views the basis functions an assembly needs, and rewrites `integrate`,
`project` and `cell_geometry` on them, so there is one implementation:

1. `quadrature_rule`: a Gauss rule on a reference element, by degree, or the
   rule exact for a field of an order on a dataset's geometry;
2. `measure_element` and `cell_integral`: device functions for kernels;
3. `quadrature_points`: every cell's quadrature points as a dataset, with
   weights and fields evaluated there (VTK's `vtkQuadraturePointsGenerator`);
4. `integration_weights`: each point's or cell's integration weight, what
   `integrate` sums point and cell data by;
5. `basis_values` and `basis_gradients` on field views, and
   `gradient_to_world`: each basis function's value and gradient at a point.

Nothing existing changes behaviour. Rules on a cell's faces are left to a
plan of their own (D12).

## Why

- **Integrals per cell.** `integrate` gives totals over a dataset (or a set).
  An error norm per cell or a cell average of a nonlinear expression needs the
  quadrature inside a kernel of one's own. Today that means
  `tack.dataset.algorithms.integrate._tables`, `_element` and
  `_points_per_axis`.
- **Finite element assembly.** A Galerkin method on Tack's meshes (a Poisson
  solve, a projection other than `project`'s, an eigenproblem) assembles
  integrals of basis products cell by cell. It needs the rule, the measure
  element, each basis function's value and gradient at the points (D11), and
  the point count that makes the integrals exact through a curved cell's map
  where they can be (D2).
- **Weights for point and cell data.** `integrate` already weighs each cell by
  its measure and each point by its shape function's integral (`_Weights`,
  ghost-aware). A reduction over time steps (a decomposition, a correlation)
  needs those weights without integrating anything else. For cell data they
  give the L2 inner product; for point data, its lumped-mass approximation
  (D5).
- **Quadrature points as data.** VTK has `vtkQuadraturePointsGenerator` and
  `vtkQuadraturePointInterpolator`: the points, their weights and fields
  evaluated there, as a point dataset. Tack has none; with one, a sum over the
  points is an integral, and any point algorithm (a histogram, a probe, a
  reduction) works on quadrature data.

## What exists today

All in `algorithms/integrate.py`, none in `__all__` but `integrate` and
`Integrals`:

- `quadrature(shape, n)`: Gauss-Legendre points and weights on a reference
  element, NumPy, `(m, 3)` points, `n` points along each axis; collapsed onto
  triangles, tetrahedra and wedges (Duffy: the triangle `(u, v (1 - u))`
  weighted by `1 - u`). A pyramid takes the cube's, unweighted: its
  parametric coordinates are the cube's, and its map's Jacobian carries the
  collapse. A vertex gives one point of weight 1.
- `_points_per_axis(data, field_order, shape)`: enough points an axis for a
  field of `field_order` on `data`'s geometry. It counts the measure
  element's degree (the dimension times the geometry's order, one less along an
  axis of a tensor shape) and the point a collapsed rule loses. A pyramid
  counts as a collapsed shape.
- `_per_axis(shape, n)`: at least `_QUAD_POINTS` (4) on a quad, whose area
  element out of plane is a square root no rule integrates exactly.
- `_tables(data, shape, n)`: the rule as device arrays in the geometry's float
  type.
- `_element(m, dimension)` (`@tack.func`): the measure element, `|det J|`,
  `|J0 x J1|` or `|J0|`.
- `_cell_integral(cells, u, c, points, weights)` (`@tack.func`): cell `c`'s
  integral of a field and its measure; `integrate` and `project` share it.
- `_Weights`: each cell's measure and each point's shape-function integral,
  zero on cells not owned (ghost marks) and on cells below the mesh's
  dimension; polyhedra and polygons by their decomposition.
- `cell_measures(data, n)`: each reference cell's measure and centroid, which
  `cell_geometry` uses for curved cells.

`integrate` also has sum-factorized paths for tensor bases on hexahedra
(`_tensor_integrals`); they stay private.

Field views give a field's value and parametric gradient at a point
(`value(c, pc)`, `parametric_gradient(c, pc)`), its world gradient
(`td.world_gradient`) and its nodes (`NODES`, `dof(c, k)`, `dof_index(c, k)`),
but not one node's basis function. Each view computes those inside (the
tensor views' `node_weight` and `node_gradient`, the simplices', wedges' and
pyramids' own) and sums them with the values.

## Decisions

### D1. A rule on a reference element

`td.quadrature_rule(shape, degree=None, *, points_per_axis=None)` gives a
`QuadratureRule(points, weights, points_per_axis)` named tuple: NumPy arrays,
`points` `(m, 3)` in the shape's parametric coordinates (unused ones zero),
`weights` `(m,)` summing to the measure of the shape's parametric domain: 1 on
segments, quads and hexahedra, 1/2 on triangles and wedges, 1/6 on
tetrahedra, and 1 on pyramids (below). Exactly one of `degree` and
`points_per_axis` is given:

- `degree`: the fewest points an axis that integrate every polynomial of that
  total degree exactly on the reference element: `ceil((degree + 1) / 2)` on
  a tensor shape (segments, quads, pixels, hexahedra, voxels), and
  `ceil((degree + k) / 2)` on a shape collapsed `k - 1` times (a triangle 1, a
  tetrahedron 2, a wedge 1 along its triangle, a pyramid 2), since the
  collapse multiplies the integrand by `(1 - u)^(k - 1)`.
- `points_per_axis`: that many along each axis, as `quadrature(shape, n)` does
  today.

**Pyramids.** Tack's pyramid has the cube's parametric coordinates: at order 1
its map takes `(r, s, t)` in the unit cube to `(1 - t)` times the base's
bilinear map plus `t` times the apex, and at every order the cube's whole top
face collapses onto the apex. Every pyramid space Tack has is polynomial in
these coordinates (order 1; the 18-node order 2, #431; Bergot's space above
order 2, #436, in review), and every view, `geometry_jacobian` included, takes
them. So a pyramid's rule is on the cube: its points are the cube's Gauss
points, and its weights are the cube's and sum to 1, not the pyramid's 1/3.
The collapse enters through the map: the Jacobian's columns along `r` and `s`
carry a factor `1 - t`, so the measure element `|det J|` carries `(1 - t)^2`
(at any order, since the map is constant on the top face), and the rule is
exact on a pyramid only together with `measure_element` (D3), which is how
`cell_integral` uses every rule. Weighing the points by `(1 - t)^2` as a Duffy
rule would count the collapse twice.

The `(1 - t)^2` adds 2 to the integrand's degree along `t`: a polynomial of
degree `d` on a straight pyramid needs `ceil((d + 3) / 2)` points along `t`
(and `ceil((d + 1) / 2)` along `r` and `s`). `degree` gives the pyramid the
`t` count on every axis, as a tetrahedron's, so `points_per_axis` stays one
number for every shape; a count per axis would cut a rule of degree 4 from
64 points to 36, and can come with the other rule families (Not in this plan).

`shape` is one of `td.shapes`' classes (`td.shapes.Hexahedron`) or its VTK
type number. A shape without a reference element (`POLYHEDRON`, `POLYGON`,
`POLY_LINE`) is refused, naming D6.

**Recommendation: yes,** pyramids on the cube with the tetrahedron's count.
`degree` is how a rule is usually asked for; the points per axis stay
available because Tack's own code thinks in them.

### D2. The rule for a field on a dataset

`td.quadrature_rule(shape, order=..., data=...)`: the rule that integrates a
field of polynomial `order` along an axis exactly through `data`'s geometry
(`_points_per_axis` and `_per_axis`): the field's order plus the measure
element's, curved and high-order geometry included, and four points an axis
on quads. A pyramid counts as a collapsed shape, as it does today, which
covers its `(1 - t)^2` and its order-2 functions' degree 3 along `t`. `order`
may be a space (`H1(data, 2)`, `Constant(data)`) instead of a number, read as
`integrate` reads it (an evaluated field's `integration_order`). With `data`,
the rule's arrays are also available on `data`'s device, in its float type, as
`rule.arrays(data)` -> `(points, weights)` (a `vec3` array and a scalar
array), which is what a kernel takes.

**Products and gradients.** `order` is the order of the integrand without the
measure element, which D2 adds. The docstring and the guide say what that is
for an assembly:

- A product of two fields of order `p` (a mass matrix entry, `φ_i φ_j`) has
  order `2p`: `order=2 * p`, or `p + q` for two orders. On a cell of full
  dimension (a solid in 3D, a polygon in 2D) with a polynomial map the measure
  element `|det J|` is a polynomial, so this is exact through curved cells too.
  On a surface or line cell it is `|J t1 × J t2|` or `|J t|`, a square root,
  which is a polynomial only where the cell is flat (a planar surface cell, a
  straight line): exact there, and on a curved surface or line no rule is
  exact.
- A product of gradients (a stiffness entry, `∇φ_i · ∇φ_j`) goes through the
  inverse Jacobian: `J^-T ∇̂φ_i · J^-T ∇̂φ_j |det J|`, whose `J^-T` is the
  cofactor matrix over `det J`. Where the map is affine and the Jacobian
  constant (straight simplices, parallelograms, parallelepipeds, and wedges
  whose ends are translates) that is a polynomial, and `order=2 * p` is exact
  (a derivative lowers the degree along one axis only, so on a tensor shape
  the order along an axis stays `2p`). A straight pyramid on a parallelogram
  gives a polynomial too: its `(1 - t)^2` cancels. Anywhere else, curved or
  not (any curved cell, a quad that is not a parallelogram, a hexahedron that
  is not a parallelepiped), the integrand is rational and no rule is exact.
  `order=2 * p` then integrates it as if it were the mass entry's degree,
  which is the usual choice; a caller wanting more passes a higher `order` or
  `points_per_axis`.

**Recommendation: one function, two ways to ask,** and no count of its own
for products of gradients, since on most cells none is exact. A separate name (`field_rule`) was
considered; keeping one keeps the two from drifting, since the second calls
the first with a computed `points_per_axis`.

### D3. Device functions for kernels

`td.measure_element(jacobian, dimension)` and `td.cell_integral(cells, u, c,
points, weights)`, `@tack.func`s, the present `_element` and `_cell_integral`
under public names: in a kernel, `cell_integral(cells, view, c, points,
weights)` returns `(integral, measure)` of field view `view` over cell `c`,
`cells` a cell view (`data.domain_view("cells", group)`), and
`measure_element(cells.geometry_jacobian(c, p), cells.DIMENSION)` the measure
element at parametric point `p`. A worked example joins Write a filter: a
per-cell L2 error between two fields on curved cells.

**Recommendation: yes,** with the example. They are three and twelve lines;
their value is that they are the ones `integrate` uses.

### D4. Quadrature points as a dataset

`td.quadrature_points(data, order=1, fields=None)` gives a point dataset (one
vertex cell a point) of every cell's quadrature points for a field of `order`
(D2's rule, per cell shape):

- positions: each point's world position through its cell's map;
- `weight`: the reference weight times the measure element, so a cell's weights
  sum to its measure (in the spatial unit to the cell's dimension), and the sum
  of `weight * f` over the points is `integrate`'s integral of `f`;
- `cell`: the source cell's id;
- `fields`: each named field (all with a basis by default) evaluated at the
  points by its own basis, units kept; cell data copied.

Ghost marks: a point of a cell not owned is marked `DUPLICATEPOINT`, so a sum
over owned points is the integral over a partitioned dataset; over pieces it
runs per piece. VTK wrapper `QuadraturePoints`. Its row in the reference page
names `vtkQuadraturePointsGenerator` and `vtkQuadraturePointInterpolator`.

With `order=2 * p` it also gives the inner product of two fields of order
`p`, the sum of `weight * a * b` over the points, exact wherever D2's rule is
(cells of full dimension, and flat surface and line cells: D2, "Products and
gradients"; D5).

**Recommendation: yes.**

### D5. Integration weights

`td.integration_weights(data, on="points")` (or `"cells"`): `_Weights` made
public, a field on the points or cells: each point's shape-function integral
(the sum over its cells of their corner weights), or each cell's measure. Cells
not owned and cells below the mesh's dimension weigh 0, so the sum of
`weights * values` over a partitioned dataset's pieces is the integral of
point or cell data, exactly.

A product of two fields is another matter:

- **Cell data** is constant on each cell, so `sum(w * a * b)` over the cells
  is the L2 inner product of two cell fields, exactly.
- **Point data** is linear on each cell, and its inner product is `aᵀ M b`,
  `M` the mass matrix of the order-1 basis. The shape functions add to 1, so a
  point's weight is the sum of its row of `M`, and `sum(w * a * b)` is the
  lumped-mass (row-sum) approximation `aᵀ M_L b`, not the inner product. On
  one segment with `a = b = x` it gives 1/2 against `∫x² = 1/3`. It is what a
  decomposition or a correlation of point data often takes (cheap, positive,
  and the same weights `integrate` sums one field by), and the docstring says
  so. The exact inner product is D4's sum at `order=2`.

The weights are for point data, one value a point, and cell data. There are
none for a higher order's nodes: some of their shape functions integrate to
negative numbers (each corner of an order-2 tetrahedron to `-V/20`), so
lumping breaks down there altogether. For those, D4's sum at `order=2 * p` is
the inner product, and D11 assembles `M`.

**Recommendation: yes,** named for what it is. It needs no quadrature points
of its own and is the one way to weigh point data consistently with
`integrate`.

### D6. Cells without a reference element

Polyhedra and polygons have no reference element, so `quadrature_rule`
refuses them (D1). `quadrature_points` and `integration_weights` give them
what `integrate` gives them: the points of their decomposition (the
tetrahedra and triangles `tetrahedralize` and `triangulate` make, each a
reference cell), with `cell` the polyhedron's or polygon's id.

**Recommendation: decompose,** as `integrate` already does, so a sum over
`quadrature_points` agrees with `integrate` on every mesh. Refusing them was
the alternative; it would make the two disagree on mixed meshes.

### D7. The order of the points

Cell by cell, in cell order, each cell's points contiguous and in its rule's
order, so the points of cell `c` are one range. A kernel that loops over the
source's cells wants that range without a search, so
`quadrature_points(..., offsets=True)` also returns the ranges as an array of
`num_cells + 1` offsets (a cell with no points, such as a hidden one, has an
empty range): `points, offsets = td.quadrature_points(data, 2, offsets=True)`.

**Recommendation: cell order, offsets on request.** The `cell` field alone
would do, but finding a cell's range from it is a search per cell.

### D8. Devices without f64

The rules are computed in f64 on the host (NumPy's `leggauss`) and converted
once to the dataset's float type; on Metal that is f32, whose rules are exact
to f32 rounding. `quadrature_rule` without `data` returns f64 NumPy.

**Recommendation: yes;** nothing more is needed.

### D9. One implementation

`integrate`, `project`, `cell_geometry` and `cell_measures` call the public
names (`quadrature_rule`, `measure_element`, `cell_integral`,
`integration_weights`) in place of the private ones, and the private names
go. The sum-factorized tensor paths stay private. A test checks that
`integrate`'s results are bit-for-bit what they were.

**Recommendation: yes,** in the same pull request as D1-D3 and D5, so the
public names are exercised by every existing integration test from the start.

### D10. Where the names live

A module `tack.dataset.quadrature` holding the names, all re-exported from
`tack.dataset` (`td.quadrature_rule`, ...). `quadrature_rule`,
`QuadratureRule`, `measure_element`, `cell_integral`, `integration_weights`
and `gradient_to_world` get a section of their own ("Quadrature") on the
Visualization Guide's data model page, beside "Filters of your own";
`quadrature_points`, which makes a dataset, is an algorithm and takes a row in
the algorithms page's "Probing, sampling and particles" group. D11's view
methods join the views' row in the dataset API reference.

**Recommendation: yes.**

### D11. Basis functions at a point

An assembly needs each basis function's value and gradient at a quadrature
point, `φ_k(p)` and `∇φ_k(p)`. They are not public (What exists today). Every
field view of a space with a reference element (`H1`, `L2`, `Constant`) gets
them:

- `u.basis_values(c, pc, out)`: each `φ_k` at parametric `pc` of cell `c`,
  into a local array of `u.NODES` entries, `k` as in `dof(c, k)`, so
  `value(c, pc)` is the sum of `dof(c, k) * out[k]`;
- `u.basis_gradients(c, pc, out)`: their parametric gradients, `vec3`s,
  likewise, so `parametric_gradient(c, pc)` is the sum of
  `dof(c, k) * out[k]`;
- `td.gradient_to_world(jacobian, g, dimension)`, a device function: a
  parametric gradient in the world, `J^-T g` on a solid and in the tangent
  plane on a surface, what `world_gradient` does to a field's (the same code,
  which `world_gradient` then calls). A line gives zero, as `world_gradient`
  does today.

A view fills all of a cell's functions in one call, as it computes them in one
pass; one function a call would rebuild the per-axis tables for each. The cell
is an argument because a cell's functions can depend on it: an order-2
pyramid's triangle face beside a tetrahedron or a wedge keeps no centre of its
own (`dof_index(c, k)` negative), and its view already folds that function
into the face's corners and edges for `value`; `basis_values` folds it the
same way and gives 0 at `k`, so every entry pairs with a value the space
stores. A field with an order per cell is refused, with the reason. The basis
is the space's, so a space gives a view of its own: `H1(data, p).view()` (and
`view(group)`, as a field's), with the geometry, `basis_values`,
`basis_gradients` and `dof_index` but no values, so `value` and `dof` are not
on it. An assembly then needs no field whose values it never reads. A field's
view is a space's view with its values added, so the two share one class
hierarchy and cannot drift.

**Recommendation: yes, in a second pull request,** since it touches every
field view. Without it the assembly in Why is not covered; with it, a mass
matrix is `basis_values`, D2's rule at `order=2 * p` and `measure_element`.

### D12. Rules on a cell's faces: a plan of their own

A flux through each face of a curved mesh, or the face terms of a
discontinuous Galerkin method, need a rule on a face: points on face `f` in
the cell's parametric coordinates, weights in the face's own reference
measure, and at each point the face's measure element and outward normal
through the cell's map (`|J t1 x J t2|` and its direction, `t1` and `t2` the
face's tangents in parametric coordinates; on a 2D cell's edge, `|J t|` and
the in-plane normal). Nothing in Tack integrates over curved faces today
(`face_geometry`'s areas and normals are a straight face's, by Newell), so
there is nothing private to make public, and the decisions are new: the order
of a face's points, so both its cells agree (the face's canonical frame, as
`L2` traces take it, #418); a pyramid's triangle faces, which are whole faces
of its cube collapsed along `t`, as D1's rule is; and normals where a curved
face folds.

**Recommendation: a plan of its own,** after this one, built on D1 (a face's
rule is a segment's, a triangle's or a quad's, placed in the cell's
coordinates) and D3 (a `face_element(cells, c, f, pc)` giving the measure
element and normal, beside `measure_element`). Why no longer lists face
fluxes.

## Tests

- **Exactness:** every monomial up to a rule's degree integrates exactly on
  every reference element (segment, triangle, quad, tetrahedron, wedge,
  hexahedron), and weights sum to the parametric domain's measure; one point
  fewer an axis is not exact (the count is the fewest). On the pyramid the
  weights sum to 1, and the weights times the straight pyramid's `(1 - t)^2`
  sum to 1/3 and integrate every monomial in `(r (1 - t), s (1 - t), t)` up to
  the degree.
- **Fields on curved geometry:** D2's rule integrates a field of each order up
  to 4 exactly on order-2 and order-3 curved cells, against `integrate`; and a
  product of two fields at `order=2 * p`, against D4's sum at a higher order.
- **Agreement:** the sum of `weight * f` over `quadrature_points` equals
  `integrate`'s integral of `f`, to rounding, on shaped, curved, mixed,
  polyhedral and polygonal meshes, and over pieces with ghost cells.
- **Weights:** `integration_weights(..., "cells")` equals `cell_geometry`'s
  measures; `"points"` sums to the measure, and `sum(w * f)` equals
  `integrate` for point fields. On a segment with `a = b = x`, `sum(w * a * b)`
  is 1/2 (lumped) and D4's sum at order 2 is 1/3; on cell data the two agree.
- **Basis functions:** on every view kind (tensor, simplex, wedge, pyramid of
  orders 1 and 2, serendipity, Bernstein, `Constant`), `basis_values` and
  `basis_gradients` summed with `dof(c, k)` give `value` and
  `parametric_gradient` at random points, a pyramid face without a centre
  included; a mass matrix assembled from them has `1ᵀ M 1` the measure and
  `aᵀ M b` D4's inner product.
- **Kernels:** the Write a filter example, checked by the guide's checker.
- **Unchanged:** `integrate` and `project` give identical bits before and
  after D9 over the existing tests' datasets.
- **Coverage:** every device (`test_dataset_devices`), units (`test_units`),
  the VTK wrapper and the reference pages.

## Not in this plan

- Rules on faces (D12).
- Other rule families (Gauss-Lobatto, simplex-native rules such as
  Dunavant's or Grundmann-Moeller), which would cut point counts on
  triangles and tetrahedra, and a count per axis (D1's pyramid).
  `quadrature_rule` could take a `family` later.
- Adaptive quadrature, and integration over a cut cell (a clip's part of a
  cell) without the clip's mesh.
- A rule a caller passes to `integrate`.

## Decided after review

- **D11's place** (2026-12-07): basis functions stay in this plan, as its second
  pull request, so that assembly is covered.
- **D12's place** (2026-12-07): face rules are a plan of their own, not this one.

## Work

Two pull requests after this plan is accepted: the first the module, D1-D10,
their tests, the Write a filter example, the reference group and a
`changelog.d` entry; the second D11, with its tests and its own entry.
