# The enriched order-2 basis (VTK's F2)

**Status: proposed.** Issue [#666](https://github.com/Kitware/tack/issues/666),
2026-12-15.

## Summary

VTK's cell grids have a third order-2 basis beside the complete one (`C2`,
Tack's order 2) and serendipity (`I2`, Tack's `basis="serendipity"`): `F2`,
the complete order 2 plus bubble functions. Two of VTK's classic cell types,
the 13-node quadratic and the 19-node triquadratic pyramid, live in its
pyramid space, and a third, the 7-node biquadratic triangle, is its triangle.
Tack reads none of them exactly today: `vtk_to_dataset` refuses an `F2` cell
grid shape, leaves out an `F2` attribute, and refuses both pyramid types,
since reading them into Tack's complete order 2 would lose the bubbles; the
triangle it reads into its order 3, which raises every cell of the grid.

This plan adds the basis as `basis="enriched"`, at order 2, on every shape. It
is the complete space but on tetrahedra, wedges, pyramids and triangles, which
gain one value per triangle face and one inside. Besides reading VTK's data
exactly, every face of it holds the same functions from both sides: a triangle
face's trace is the same seven functions from all three shapes that have one.
Tack's complete order 2 conforms only through a workaround on the pyramid's
triangle faces beside a tetrahedron or a wedge, which the enriched space does
not need.

The decisions are the name (D1), the shapes and their nodes (D2), the layout
(D3), the pyramid's faces (D4), the functions on the device (D5), `L2` (D6),
what the filters do (D7), VTK's data in and out (D8), and quadrature (D9).

## Where things stand

The numbers below are least-squares fits at 600 random points, of the bases
transcribed from VTK's `Filters/CellGrid/Basis/HGRAD` headers and of the
classic cells' `InterpolateFunctions`, against Tack's spaces.

**What `F2` is.**

| Shape | `F2` | Tack's order 2 | Bubbles |
|---|---|---|---|
| tetrahedron | 15 | 10 | one per face (cubic), one inside (quartic) |
| wedge | 21 | 18 | one per triangle face, one inside |
| pyramid | 19 | 18 | one inside |

VTK has no `F2` on hexahedra, quads, triangles and edges. Its nodes add the
triangle faces' centroids and the cell's centroid to the complete space's, and
each basis is nodal there (checked at the centroids). The numbering differs by
shape: `vtkTriQuadraticPyramid`'s first 18 nodes are Tack's order-2 pyramid's,
in Tack's order (`shapes.Pyramid.quadratic_node`), but `WdgF2` numbers its
nodes otherwise than `WdgC2` (its function 15 is a triangle face's, where
`WdgC2`'s node 15 is a quad face's).

**VTK's quadratic pyramids are the `F2` pyramid.** `vtkTriQuadraticPyramid`
spans the same 19 functions as `PyrF2Basis.h` (each in the other's span to
2e-15). `vtkQuadraticPyramid`'s 13 lie inside them (1.2e-15), and not inside
Tack's 18-node pyramid (0.069; the two share 12 of the 13 dimensions). All of
them are polynomials in Tack's collapsed coordinates, of degree at most 2 in
`r` and `s` and 3 in `t`, though VTK writes them with powers of `1 / (t - 1)`.

**No order of Tack's holds the `F2` pyramid.** Above order 2, Tack's pyramid
is Bergot's space, which does not contain the 18-node space it has at order 2:

| Fit | Worst error |
|---|---|
| `F2` pyramid in Tack's pyramid order 3 (30 values) | 0.27 |
| `F2` pyramid in order 4 (55) | 0.16 |
| `F2` pyramid in order 8 (285) | 0.03 |
| `F2` pyramid's bubble in order 3 plus the 18-node space | 6e-16 |

Tetrahedra and wedges do fit a higher order (`TetF2` is of total degree 4,
`WdgF2` cubic on the triangle and quadratic along the axis), but a field has one
order on every cell: an `F2` tetrahedron beside hexahedra would make every
hexahedron order 4 (125 values against 27), and the data would go back to VTK
as its `A` basis, not as `F2`.

**`F2` conforms; Tack's order 2 does not.** The traces on a shared face:

| Face | `F2` | Tack's order 2 (`C2`) |
|---|---|---|
| tetrahedron's triangle | quadratics + bubble (7) | quadratics (6) |
| wedge's triangle | quadratics + bubble (7) | quadratics (6) |
| pyramid's triangle (each of four) | quadratics + bubble (7) | quadratics + bubble (7) |
| wedge's quad, pyramid's base | biquadratics (9) | biquadratics (9) |

A hexahedron's face is biquadratic in both. So in Tack's order 2 a pyramid's
triangle face has one function more than the tetrahedron or wedge beside it.
Tack stores no value there (`face_dofs` is `-(2 + face)`,
`_pyramid_face_markers`) and the pyramid computes it from the face's edges and
corners (`views._PyramidCentres.dof_value`), so its trace is the neighbour's.
In `F2` every triangle face has the same seven functions from every side.

The pyramid's row is checked with `vtkTriQuadraticPyramid`: on each of its
four triangle faces, 7 of its 19 functions are alive, and their traces lie in
the quadratics plus the cubic bubble to 5e-15. Its first 18 functions are not
Tack's order-2 functions: they are zero at the 19th node, `(0.5, 0.5, 0.625)`,
where the 19th is one, so alone they do not reproduce a constant inside the
cell. But the 19th, the interior bubble, is zero on the boundary, so on each
face the first 18 span all 7 traces. So the pyramid's face function and the
tetrahedron's face bubble have the same trace, which D4 rests on.

**VTK's seven-node triangle is the enriched triangle.**
`vtkBiQuadraticTriangle` (34)'s functions lie in the quadratics plus the cubic
bubble to 1.6e-15, with rank 7. `_lagrange._CLASSIC` reads it into Tack's
order 3 today (`34: ("Triangle", 3)`), which raises the order of every cell in
the grid.

**Today's refusals** ([#665](https://github.com/Kitware/tack/pull/665), for #346): `_cellgrid._refuse_shape_basis`
refuses an `F` shape; an `F` attribute is left out with a warning; types 27
and 37 are in `_lagrange.REFUSED`.

## Decisions

### D1. The name

`H1(data, order=2, basis="enriched")`, a family in `bases.FAMILIES` beside
`"serendipity"`, with a constant `bases.ENRICHED`. VTK's own name, "full",
would clash with Tack's docs, which say "the full order 2" for the complete
space (and serendipity "is the full space" on simplices). Any order but 2 is
refused, as serendipity's is.

**Recommendation:** `"enriched"`.

### D2. The shapes and their nodes

The enriched space is defined on every shape Tack has at order 2:

- **Tetrahedra, wedges, pyramids:** VTK's `F2`, on VTK's nodes, so a reader
  copies values without evaluating anything, matching nodes by their
  coordinates (D3).
- **Triangles:** the seven-node triangle (corners, edge middles, centroid). VTK
  has no triangle `F2`, but it is the trace of the three above and VTK's
  `vtkBiQuadraticTriangle` (34), and a surface
  of an enriched volume (`extract_surface`, the face traces) needs it.
- **Hexahedra, quads, edges, vertices:** the complete space, whose faces
  already have a node at their centres.

So a mixed mesh has one enriched space, and every face of it conforms. Like
any `H1` space, it can be a dataset's geometry: an `F2` cell grid's shape is
one. Its geometry views (beside `_H1SimplexGeometry`, `_H1WedgeGeometry`,
`_H1PyramidGeometry`) come with Newton's inversion (`_SimplexNewton`,
`_WedgeNewton`, `_CurvedNewton`) and `control_box`, so the cell locator, and
through it `probe`, `voxelize` and advection, take enriched cells. Polyhedra
and polygons have no enriched space, as they have no `H1` above order 1.

**Recommendation:** as above.

### D3. The layout

The complete order 2's layout plus one value per triangle face (whichever
shapes meet there) and one inside per tetrahedron, wedge, pyramid and triangle.
`bases.dof_tables` gains the new nodes as face and interior entries, so a cell
reads a face value the way it reads an order-3 face's today; `stored_nodes`
and `view_order` follow. The nodes are numbered Tack's way, the complete
space's first: on the pyramid that is `vtkTriQuadraticPyramid`'s numbering
(its first 18 are Tack's), on the tetrahedron and the wedge not VTK's. Readers
match VTK's nodes to Tack's by their reference coordinates, as `_node_matrix`
and `_copied_pyramids` do today.

**Recommendation:** as above.

### D4. The pyramid's faces

In an enriched space a pyramid's triangle face always stores its value, beside
a tetrahedron, a wedge, another pyramid or nothing, so `_pyramid_face_markers`
and `_PyramidCentres` do not apply to it. The complete space keeps them: its
tetrahedra and wedges have no such value to share.

**Recommendation:** the enriched space stores every triangle face's value; the
complete space is unchanged.

### D5. The functions on the device

There are two ways to evaluate them:

- **(a) Bernstein tables for every function,** as the order-2 pyramid's are
  today (`shapes._PYRAMID_QUADRATIC`): each function's Bernstein coefficients
  in the cell's own form, as small tables: simplex Bernstein of degree 4 on
  tetrahedra and 3 on triangles, triangle degree 3 times segment degree 2 on
  wedges, tensor degree (2, 2, 3) in the collapsed coordinates on pyramids.
  Values, gradients and Hessians are Bernstein sums. A tetrahedron's table is
  15 functions of 35 coefficients each.
- **(b) The complete space's functions plus corrected bubbles,** VTK's own
  form: each `F2` function is a `C2` function plus multiples of the bubbles,
  so a field is a quadratic, which Tack's views evaluate today, plus a sum of
  bubbles (five on a tetrahedron, three on a wedge, one on a triangle), each
  weighted by a combination of the cell's values.

Either way `value_range`, `flatness` and `control_box` read Bernstein
coefficients in the cell's form above, so the cutting filters bound enriched
cells as they bound others. In (b) the bubbles keep their Bernstein
coefficients as tables, and a cell's coefficients are its quadratic part's,
raised to the cell's degree, plus each bubble's times its weight. Since a
polynomial's Bernstein coefficients are unique, these are the numbers (a)
reads, and the bounds are the same. Coefficients are computed in exact
arithmetic and stored scaled to integers where they can be, so f32 loses
nothing in the tables themselves.

**Recommendation:** (b) on tetrahedra, wedges and triangles, where it reuses
the quadratic views and keeps kernels small; (a) on pyramids, whose 19th
function fits the same table as the 18 at no cost.

### D6. `L2`

`L2(data, order=2, basis="enriched")`: the same functions per cell, in the
blocks layout, for cell grids' per-cell `F2` attributes. It needs no sharing
and comes with the views of D5. An `L2` order per cell (`order=array`) keeps
one basis for every order, so `"enriched"`, which is order 2 alone, is refused
there.

**Recommendation:** in the same work, after `H1`.

### D7. What the filters do

Every filter that evaluates a field goes through its views, so it takes an
enriched field once D5 is in. What needs more is what lists a space's nodes:
`interpolate`, `project`, `carry` (`_node_indices`, `_carry_h1`), ghost cells
and `update_ghosts` (`_node_plans`, `_cell_nodes`), `merge_pieces`, the node
views of `for_each`, subdivision's traces (a seven-node triangle face in
`_trace_values`, `_trace_simplex_values`), the exact crossings (`_crossings`),
`extract_surface`'s traces, node gradients (`_node_gradients`),
`DataSet.to_device`, and the VTK and MFEM interop; and the spaces' own checks
(`_refuse_bernstein`, `_refuse_simplex_nodes`, `_any_order`) learn the family.
`traces` and `jump` read a face's corner values (`SideTraces` holds four a
side), so they are unaffected. Each takes the enriched space in turn (Work);
until it does it refuses an enriched field by name, never reads it as the
complete space. No one place sees every node-listing path today
(`_cell_nodes.field_kind` is shared by ghost cells and merging pieces alone),
so Work item 2 gives them one: a check in the space (`stored_nodes`, which
`carry`, `project`, `update_ghosts`' plans and the VTK and MFEM readers start
from, is the likely place) rather
than one per filter.

`project` between the enriched and the complete space is exact one way
(complete into enriched) and the least-squares fit the other, as between any
two spaces.

**Recommendation:** as above.

### D8. VTK's data in and out

- **In:** cell grids' `F2` shapes and attributes copied node by node, as
  pyramids' `C2` are (`_copied_pyramids`); `vtkTriQuadraticPyramid` (37) copied;
  `vtkQuadraticPyramid` (27) evaluated at the enriched pyramid's six nodes it
  lacks with VTK's own functions, exactly (the numbers in "Where things
  stand"); `vtkBiQuadraticTriangle` (34) copied, no longer read into order 3.
  A grid of other
  order-2 cells beside them reads into the enriched space, the complete cells'
  missing nodes from VTK's functions, as `_lagrange.to_dataset` fills a hex20's
  today.
- **Out, unstructured grids:** triangles as `vtkBiQuadraticTriangle` (34),
  pyramids as `vtkTriQuadraticPyramid` (37), and the complete shapes as today,
  all exactly, so a surface of an enriched volume (`extract_surface`) goes out
  whole. An unstructured grid has no 15-node tetrahedron or 21-node wedge.
  Lagrange cells of the orders that hold them (4 and 3) would each be exact,
  but their nodes do not meet a neighbour's on a shared triangle face, so the
  grid would be cracked; writing every cell at one order that holds them all
  raises the hexahedra too; and projecting onto the complete order 2 loses the
  bubbles. So `dataset_to_vtk(higher_order=True)` refuses an enriched field on
  tetrahedra or wedges alone, naming `cell_grid=True`. This holds for the
  geometry and `H1` fields, which are one value at each shared node. An
  enriched `L2` field may have two values at a node two cells share (a jump
  across an edge), and a VTK point has one tuple a field, so it is refused,
  naming the field, rather than averaged or left out as `L2` fields are today.
- **Out, cell grids:** `F2` on tetrahedra, wedges and pyramids and `C2` on
  hexahedra, quads and edges, exactly. Cell grids have no triangle `F2`, and
  `C2` would drop the bubble, so an enriched field on triangles is refused,
  naming `higher_order=True`.
- **MFEM** has no such spaces: refused.

**Recommendation:** as above.

### D9. Quadrature

Tack chooses its quadrature from a space's order (`integrate._order`,
`_points_per_axis`, used by `integrate`, `project` and `cell_measures`), and
an enriched space's functions are of higher degree than its order: 4 on the
tetrahedron, 3 on the wedge's triangle, 3 along the pyramid's axis (which the
18-node pyramid already is). A field alone is safe: the rule on a collapsed
shape is generous (five points an axis on a tetrahedron for order 2, exact to
degree 7 after the collapse). A product of two enriched fields (a mass matrix
in `project`) or a curved enriched geometry (its Jacobian's determinant is of
degree 9 on a tetrahedron) is not. Spaces already have `integration_order`
for evaluated spaces, which `_order` reads: the enriched space gives its own,
per shape, and every quadrature path reads it in place of `order`.

**Recommendation:** as above, with a test of each path against a rule of many
points on enriched data.

## Tests

Every test runs in CI without the cell grid build: VTK's cell grid accessors
are newer than 9.7.1, and no CI job has them, so a test that needs them checks
nothing on a pull request.

- **The functions:** enriched fields reproduce every quadratic plus each bubble
  exactly; values are 1 at their node and 0 at the others; the pyramid's 19
  against `vtkTriQuadraticPyramid`'s `InterpolateFunctions` (in the wheel).
  VTK 9.7.1 has no tetrahedron or wedge `F2` cell, so theirs are held to VTK's
  closed forms (`TetF2Basis.h`, `WdgF2Basis.h`), written out in the test.
- **Promotion:** a complete order-2 field of ones, projected into the enriched
  space, is one at every new node, the pyramid's interior node among them.
- **Conformity:** on every triangle face of a mixed tetrahedron, wedge and
  pyramid mesh, the field from each side agrees at random points of the face.
- **Reading:** types 27, 34 and 37 against VTK at random points
  (`test_vtk_higher_order.py`, which runs on 9.7.1); cell grid `F2` through
  stand-in attributes, as `_refuse_shape_basis` is tested today.
- **Writing:** an enriched surface as type 34 and back, geometry and `H1`
  fields bit for bit; two seven-node triangles with an `L2` field that jumps
  across their edge refused by name, so neither leaving it out nor averaging
  passes.
- **The filters:** each filter of D7 as it takes the space, against the same
  filter on the complete space where the data has no bubble, and
  `test_dataset_devices.CALLS` on an enriched mesh on the second device and on
  the device without f64.
- **With the cell grid build**, when one exists again: `dgPyramid19.dg` reads,
  and its strict xfail (VTK's `C2` pyramid bug) is revisited.

## Not in this plan

- Enriched bases above order 2: VTK has none.
- VTK's Lagrange and Bezier pyramids (74, 81), whose bases are rational.
- Changing the complete space's pyramid faces (D4).
- The enriched space on polyhedra and polygons (D2), and in Bernstein form.

## Work

1. `bases` and `shapes`: the enriched nodes, `dof_tables`, the functions' tables
   (D2, D5), with the function tests.
2. `H1` enriched: layout, views, bounds (D3, D4), `interpolate`, node views,
   the one refusal the node-listing paths share (D7); conformity tests.
3. Geometry and quadrature: geometry views, Newton's inversion, the cell
   locator (D2), `integration_order` read by `integrate`, `project` and
   `cell_measures` (D9).
4. `carry`, `project`, ghost cells, `update_ghosts`, `merge_pieces` (D7).
5. Subdivision, exact crossings, `extract_surface` traces, node gradients,
   with the seven-node triangle (D7).
6. `L2` enriched (D6).
7. VTK in and out (D8): types 27, 34 and 37 and cell grids' `F2` read; cell
   grids written, enriched triangles refused; unstructured grids written as 34
   and 37, refused with tetrahedra or wedges, enriched `L2` fields refused by
   name; the `F` refusal goes.
