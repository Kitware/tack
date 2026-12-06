# Public quadrature

**Status: proposed.** Issue [#ISSUE](https://github.com/Kitware/tack/issues/ISSUE),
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

This plan makes those pieces public, as five names in `tack.dataset`, and
rewrites `integrate`, `project` and `cell_geometry` on them, so there is one
implementation:

1. `quadrature_rule`: a Gauss rule on a reference element, by degree, or the
   rule exact for a field of an order on a dataset's geometry;
2. `measure_element` and `cell_integral`: device functions for kernels;
3. `quadrature_points`: every cell's quadrature points as a dataset, with
   weights and fields evaluated there (VTK's `vtkQuadraturePointsGenerator`);
4. `integration_weights`: each point's or cell's integration weight, what
   `integrate` sums point and cell data by.

Nothing existing changes behaviour.

## Why

- **Integrals per cell.** `integrate` gives totals over a dataset (or a set).
  An error norm per cell, a cell average of a nonlinear expression, or a flux
  through each face of a curved mesh needs the quadrature inside a kernel of
  one's own. Today that means `tack.dataset.algorithms.integrate._tables`,
  `_element` and `_points_per_axis`.
- **Finite element assembly.** A Galerkin method on Tack's meshes (a Poisson
  solve, a projection other than `project`'s, an eigenproblem) assembles
  integrals of basis products cell by cell. It needs the rule, the measure
  element and the field's basis at the points, and the point count that makes
  the integrals exact through a curved cell's map.
- **Inner products of point and cell data.** The L2 inner product of two
  point fields weighs each point by its shape function's integral; of two cell
  fields, each cell by its measure. `integrate` already computes both weights
  (`_Weights`, ghost-aware), and a reduction over time steps (a decomposition,
  a correlation) needs them without integrating anything else.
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
  weighted by `1 - u`); a pyramid takes the cube's, since its map collapses
  the top itself. A vertex gives one point of weight 1.
- `_points_per_axis(data, field_order, shape)`: enough points an axis for a
  field of `field_order` on `data`'s geometry. It counts the measure
  element's degree (the dimension times the geometry's order, one less along an
  axis of a tensor shape) and the point a collapsed rule loses.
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

## Decisions

### D1. A rule on a reference element

`td.quadrature_rule(shape, degree=None, *, points_per_axis=None)` gives a
`QuadratureRule(points, weights, points_per_axis)` named tuple: NumPy arrays,
`points` `(m, 3)` parametric coordinates (unused ones zero), `weights` `(m,)`
summing to the reference element's measure. Exactly one of `degree` and
`points_per_axis` is given:

- `degree`: the fewest points an axis that integrate every polynomial of that
  total degree exactly on the reference element: `ceil((degree + 1) / 2)` on
  a tensor shape (segments, quads, pixels, hexahedra, voxels), and
  `ceil((degree + k) / 2)` on a shape collapsed `k - 1` times (a triangle 1, a
  tetrahedron 2, a wedge 1 along its triangle), since the Duffy map
  multiplies the integrand by `(1 - u)^(k - 1)`. A pyramid counts as a
  hexahedron.
- `points_per_axis`: that many along each axis, as `quadrature(shape, n)` does
  today.

`shape` is one of `td.shapes`' classes (`td.shapes.Hexahedron`) or its VTK
type number. A shape without a reference element (`POLYHEDRON`, `POLYGON`,
`POLY_LINE`) is refused, naming D6.

**Recommendation: yes.** `degree` is how a rule is usually asked for; the
points per axis stay available because Tack's own code thinks in them.

### D2. The rule for a field on a dataset

`td.quadrature_rule(shape, order=..., data=...)`: the rule that integrates a
field of polynomial `order` along an axis exactly through `data`'s geometry
(`_points_per_axis` and `_per_axis`): the field's order plus the measure
element's, curved and high-order geometry included, and four points an axis
on quads. `order` may be a space (`H1(data, 2)`, `Constant(data)`) instead of
a number, read as `integrate` reads it (an evaluated field's
`integration_order`). With `data`, the rule's arrays are also available on
`data`'s device, in its float type, as `rule.arrays(data)` -> `(points,
weights)` (a `vec3` array and a scalar array), which is what a kernel takes.

**Recommendation: one function, two ways to ask.** A separate name
(`field_rule`) was considered; keeping one keeps the two from drifting, since
the second calls the first with a computed `points_per_axis`.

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

**Recommendation: yes.**

### D5. Integration weights

`td.integration_weights(data, on="points")` (or `"cells"`): `_Weights` made
public, a field on the points or cells: each point's shape-function integral
(the sum over its cells of their corner weights), or each cell's measure. Cells
not owned and cells below the mesh's dimension weigh 0, so the sum of
`weights * values` over a partitioned dataset's pieces is the integral, and
`sum(w * a * b)` is the L2 inner product of two point (or cell) fields.

**Recommendation: yes.** It needs no quadrature points of its own and is the
one way to weigh an inner product of point data consistently with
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
`QuadratureRule`, `measure_element`, `cell_integral` and
`integration_weights` get a section of their own ("Quadrature") on the
Visualization Guide's data model page, beside "Filters of your own";
`quadrature_points`, which makes a dataset, is an algorithm and takes a row in
the algorithms page's "Probing, sampling and particles" group.

**Recommendation: yes.**

## Tests

- **Exactness:** every monomial up to a rule's degree integrates exactly on
  every reference element (segment, triangle, quad, tetrahedron, wedge,
  hexahedron, pyramid as hexahedron), and weights sum to the element's
  measure; one degree more is not exact (the count is the fewest).
- **Fields on curved geometry:** D2's rule integrates a field of each order up
  to 4 exactly on order-2 and order-3 curved cells, against `integrate`.
- **Agreement:** the sum of `weight * f` over `quadrature_points` equals
  `integrate`'s integral of `f`, to rounding, on shaped, curved, mixed,
  polyhedral and polygonal meshes, and over pieces with ghost cells.
- **Weights:** `integration_weights(..., "cells")` equals `cell_geometry`'s
  measures; `"points"` sums to the measure, and `sum(w * f)` equals
  `integrate` for point fields.
- **Kernels:** the Write a filter example, checked by the guide's checker.
- **Unchanged:** `integrate` and `project` give identical bits before and
  after D9 over the existing tests' datasets.
- **Coverage:** every device (`test_dataset_devices`), units (`test_units`),
  the VTK wrapper and the reference pages.

## Not in this plan

- Other rule families (Gauss-Lobatto, simplex-native rules such as
  Dunavant's or Grundmann-Moeller), which would cut point counts on
  triangles and tetrahedra. `quadrature_rule` could take a `family` later.
- Adaptive quadrature, and integration over a cut cell (a clip's part of a
  cell) without the clip's mesh.
- A rule a caller passes to `integrate`.

## Work

One pull request after this plan is accepted: the module, D1-D10, the tests,
the Write a filter example, the reference group and a `changelog.d` entry.
