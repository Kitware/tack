# Variable-order H1: shared values with an order per cell

**Status: proposed.** Issue [#600](https://github.com/Kitware/tack/issues/600),
2026-12-13.

## Summary

`L2` takes an order per cell (#423); `H1` takes one order. A continuous field
whose order varies from cell to cell -- a p-adaptive continuous solve, or a
field read back at a different order per cell from a hierarchical store --
has nowhere to go but `L2`, stored per cell. The dataset API's design
([section 11](../../vis-guide/design/dataset-api.md#11-variable-order-p-adaptivity))
chose per-cell storage on purpose, "H1, stored per cell", and deferred a
shared layout until memory demanded it. Three things now argue for the shared one:

- **Continuity by construction.** A continuous field stored per cell is
  continuous only as far as its copies agree. Copies drift: nekRS's own
  pressure copies differ at its solver's tolerance (by up to 3e-5 on its
  turbPipe example, at a bulk velocity of 1), and lossy compression per cell
  makes every field's copies differ by up to twice its bound. A shared value
  cannot disagree with itself.
- **Memory.** Per-cell storage repeats every shared value: `(p+1)^3 / p^3` on
  hexahedra, 1.5x at order 7, 2x at 4, 8x at 1.
- **Reduced storage.** Storing each shared node once compresses 1.3-1.5x
  better than per-element values (SZ3, ZFP and MGARD alike, on nekRS's
  turbPipe), and it is what lets a field be stored as levels of increasing
  order and read back at the order each cell needs: on turbPipe at a tolerance
  of 1e-2 of the range, pressure needs 55% of the uniform order-7 values,
  a passive scalar 43%, velocity 94-98%.

This plan adds **`H1(data, order=orders, basis="hierarchical")`**: values
shared and numbered by entity as `H1`'s are today, each edge and face at its
own order (the lowest of the cells around it, MFEM's minimum rule), in a
**hierarchical basis** (integrated Legendre polynomials). In that basis a
lower-order entity's functions are a subset of a higher-order cell's, so a
cell of order `p` reads an entity of order `q < p` as its stored coefficients
and zeros above `q`: no constraints, no interpolation in the views, and the
field is exactly continuous. It comes in stages: the hierarchical basis at one
order first, held to its Lagrange twin; then an order per cell; then filters'
outputs, pieces and ghosts, and readers and writers.

## What exists today

- **Per-cell keys (#423).** A space that `varies` gives each cell a key
  (`cell_keys`, its order); `DataSet.launch_groups(..., keys=)` and
  `dataset._subgroups` split every shape group by key (keys 0 to 15, at most
  seven varying spaces in one launch), and each subgroup launches with the view
  `space.mixin_for(key, shape)`, specialized as a fixed space's. `L2` uses it:
  `at_order(p)` gives each subgroup its tables, `orders()` and `max_order`
  serve what needs one number (`subdivide._order`, `integrate._order`), and
  `project` and `_bernstein._converted` work per subgroup.
- **`H1` numbered by entity.** Points first; edges at a fixed stride,
  `edge_base + edge * (p - 1)`; faces and cell interiors through offsets
  (`face_dofs`, `cell_dofs`) from scans of per-entity counts (`_face_counts`,
  `_interior_counts`), which already differ per entity (triangle against quad
  faces, pyramid faces).
- **Views.** `views._TensorDofs.dof_index(c, n)` finds node `n` of a cell
  through `bases.dof_tables` (its kind -- corner, edge, face, interior -- its
  local entity and its place `(a, b)` there); an edge is read from its lower
  point id (`a -> p - a` when the cell runs it the other way) and a face in
  its row's frame (`face_orientation`). `_TensorBasis.value`,
  `parametric_gradient`, `parametric_hessian` and `parametric_jet` sum
  `dof(c, n) * node_weight(n)` over the `(p + 1)^d` nodes, the 1D functions
  from a polynomial mixin (`lagrange_values`, `lagrange_derivatives`,
  `lagrange_second_derivatives`), which `_BernsteinPolynomials` replaces for
  Bernstein spaces. `_TensorRange` bounds a cell through a 1D matrix to
  Bernstein form (`basis_bernstein`).
- **A basis of coefficients, not values.** Bernstein spaces hold coefficients;
  `interpolate` and `project` fill the equispaced Lagrange companion of the
  same layout and convert per entity, in frames the corners' positions fix, so
  every piece holding an entity writes the same bits (`_bernstein.py`).
  `subdivide`'s traces and `_crossings`' terms switch families with a flag
  (`_axis(..., bern)`, `_Nodes.bern`). Bernstein touches eleven files, most in
  `subdivide.py`; a hierarchical family visits the same places.
- **Missing.** `H1._params` makes the order one integer; there is no
  hierarchical family; nothing derives an order per edge or face.

## Why a hierarchical basis

With a Lagrange basis, an order-7 hexahedron beside an order-3 face needs its
36 face-interior node values, at Gauss-Lobatto points of order 7, while the
face holds 4, at points of order 3. Each of the 36 is a combination of the
face's 16 lattice values: a constraint. MFEM keeps such constraints as
matrices, with the machinery of non-conforming h-refinement. In Tack's views
it would turn `dof(c, n)` from a read into a 16-term sum on such faces, and it
would break what writers, `carry` and node views rely on: that a node's value
is stored somewhere.

The integrated Legendre basis has no such problem. Its 1D functions are the
two linear hats and bubbles of degree 2 to `p`, which vanish at both ends; the
degree-`k` bubble is the same function whatever `p` is. Tensor products of
them belong to corners, edges, faces and interiors exactly as lattice nodes do
(1D index 0 and `p` the hats, 1 to `p - 1` the bubbles of degree 2 to `p`), so
`bases.dof_tables` and the entity numbering are unchanged. An entity of order
`q` stores its bubbles up to degree `q`; a cell of order `p >= q` reads them
and reads zero for degrees above `q`. Both cells around a face read the same
coefficients, so the field is continuous to the bit.

Two things differ from Lagrange:

- **Orientation is a sign, not a reversal.** A bubble of degree `k` satisfies
  `phi_k(1 - t) = (-1)^k phi_k(t)`: a cell running an edge backward reads the
  same coefficient, negated for odd `k`. A face reflected along an axis negates
  odd degrees along it; a face transposed swaps its two indices.
- **Values are coefficients.** A corner's coefficient is its value (the
  bubbles vanish there), so a cell's corners are still its points' values; the
  rest have no positions. Filling such a space goes through a Lagrange
  companion and a conversion, as Bernstein spaces do.

Evaluation costs what a uniform order-`p` cell costs: the same `(p + 1)^d`
terms, the missing ones zero.

## Decisions

### D1. A hierarchical basis, not a nodal one with constraints

**Recommendation: yes.** Variable-order `H1` is defined in the hierarchical
basis only. Nodal data converts on the way in, exactly and per entity (D8).

Alternatives:
- Nodal values with each lower-order entity interpolated in the view:
  every face-node read becomes a sum, and every writer and node list needs a
  special case for values that are not stored. Rejected.
- The design's section 11, `H1(data, order=orders)` stored per cell: this
  plan replaces it. Per-cell storage stays available as `L2(order=orders)`
  for data that is not conforming, but as `H1` it would be continuous only as
  far as its copies agree.

### D2. The name and the scaling

**Recommendation: `basis="hierarchical"`**, documented as the integrated
Legendre (Lobatto) shape functions of Szabo and Babuska: on `[0, 1]` the hats
`1 - t` and `t`, and for `k >= 2` the bubble `(L_k - L_{k-2})(2t - 1) /
sqrt(2(2k - 1))`, `L_k` Legendre's polynomial. That scaling gives the bubbles
derivatives of unit norm on `[-1, 1]`, which keeps the basis well conditioned
at high order in f32.

Alternatives: `"integrated_legendre"` (exact, long); `"lobatto"` (Solin's
name, but easy to confuse with `"gauss_lobatto"`); bubbles scaled to a maximum
of 1 (simpler error bounds on coefficients, worse conditioning).

### D3. Each entity's order: the minimum rule, or given

**Recommendation:** an edge's or face's order is by default the lowest order
of the cells holding it, derived on the device (an atomic minimum over the
cells' entities). It may also be given, `H1(..., edge_orders=, face_orders=)`,
and is then checked to be at most every holding cell's order (a cell cannot
read degrees above its own). Given orders are needed in two places:
- pieces without ghost cells, which do not see the neighbour across their
  boundary;
- filters' outputs (D7).

The minimum is the highest order every holding cell can represent; a lower
given order is legal and loses accuracy, never continuity.

### D4. Where it applies

**Recommendation:** tensor shapes (segments, quads, pixels, hexahedra,
voxels), fields only, numbered by entity:
- Triangles, tetrahedra, wedges and pyramids are refused with the remedy:
  their hierarchical bases exist, but a triangle face's orientation acts on its
  bubbles by more than a sign, a plan of its own.
- A variable-order geometry is refused: the geometry stays a space of one
  order (nekRS's is Gauss-Lobatto at the solver's order).
- `dofs=` tables are refused with an order per cell, as with Bernstein.

### D5. The hierarchical basis at one order first

**Recommendation:** a pull request of its own adds `H1(order=p,
basis="hierarchical")` at one order, before any order varies. It proves the
basis family, the signed orientations, the traces and exact crossings, the
bounds and the conversions against a twin: every algorithm on it is held to
the same field in `gauss_lobatto`, as `test_bernstein.py` holds Bernstein
spaces to their Lagrange twins. Everything after it changes only how much
each entity holds.

### D6. The layout

**Recommendation:**
- At one order, the hierarchical space numbers its values exactly as the
  Lagrange space of that order (the same counts per entity), so `size`, `carry`
  and the node lists are unchanged.
- With an order per cell, edges get offsets from a scan, `edge_dofs`, as faces
  and cells already have, from counts `q - 1` an edge, `(q - 1)^2` a quad
  face, `(p - 1)^d` an interior.
- Entity orders are kept as small arrays (`edge_order`, `face_order`) beside
  the offsets, since a face's order is not readable from its count cheaply.
- The cell orders are the space's `order` array and its `cell_keys`.

### D7. What filters output

**Recommendation:** a filter whose output numbers values by entity
(`extract_surface`, `extract_cells`, `threshold`, `clip`'s whole cells, and
`carry` in general) gives its output the cells' orders and the entities'
orders as given orders (D3).

A surface's own minimum rule could give an edge a higher order than the
solid's stored one, since fewer cells hold it there; giving the orders keeps
the output's values exactly the input's.

### D8. Readers and writers

**Recommendation:**
- **From nodal data**, `H1.from_nodal(data, values, orders, basis=...)`: per-cell
  nodal blocks (each cell at its own order, Lagrange on its family's nodes)
  converted entity by entity. An entity's coefficients come from its trace in
  one holding cell chosen alike by every piece (lowest global id, as
  `subdivide._evaluators` chooses). The largest disagreement among the holding
  cells' traces is returned beside the field, as a reader reports
  non-conforming copies. This is the reader for p-adaptive continuous solvers
  and for nekRS fields stored by levels.
- **To VTK**: Lagrange cells of each cell's order (`HigherOrderDegrees`), each
  cell's values evaluated at its own nodes.
- **MFEM** (whose variable-order spaces are nodal with constraints) and VTK
  cell grids (one order per cell type) are refused at first.

## Stages

Each is a pull request linking this plan.

1. **Hierarchical basis, one order** (D2, D5):
   - `bases`: the family's 1D functions and their first and second
     derivatives, and on the host its matrices to Bernstein form and to and
     from each Lagrange family, per order.
   - Views: a `_HierarchicalPolynomials` mixin (`lagrange_values` and its
     derivatives replaced, as `_BernsteinPolynomials` does), and signed edge
     and face mixins (`_TensorEdges`, `_TensorFaces` reading a sign beside the
     index).
   - `_TensorRange` through the family's matrix.
   - `_hierarchical.py`: the companion and the conversions, in position
     frames, as `_bernstein.py`.
   - `subdivide`'s traces and `_crossings`' terms: `bern` becomes a family
     code.
   - Tests: every algorithm on random fields against the Gauss-Lobatto twin;
     every face orientation (rotations and reflections) of a two-hexahedra
     mesh; f32 on a GPU.
2. **An order per cell** (D1, D3, D6):
   - The space: `order=array` with `basis="hierarchical"` (others refused with
     the remedy), entity orders by the minimum rule or given, counts and
     offsets, `varies` and `cell_keys`, `mixin_for(key)` giving the order-`key`
     view.
   - Views: read `edge_order`/`face_order` at run time and give zero above
     them; `dofs_into` and every sum stay as they are.
   - `orders()` and `max_order`, taken by `subdivide`, `integrate` and
     `_crossings` as for `L2`.
   - `project` into the space (into the companion at the highest order, then
     converted and cut per entity) and from it; `interpolate` likewise.
   - Refusals with the remedy wherever a filter does not take it yet.
   - The dataset API design's section 11 says `H1` with an order per cell is
     shared, in the hierarchical basis, and links this plan.
   - Tests:
     - a polynomial of degree at most the lowest order, reproduced exactly;
     - random orders: `jump` zero to rounding on every interior face;
     - contours with open ends only on the boundary;
     - an order array of one value equal to the fixed-order space;
     - `size` equal to the entity count formula.
3. **Filters' outputs** (D7): `carry`, `extract_surface`, `extract_cells`,
   `threshold`, `clip`'s whole cells keep the orders; tests against the input
   evaluated at the output's points.
4. **Pieces and ghosts:** `merge_pieces` and `ghost_cells` carry cell orders,
   entity orders and coefficients; pieces agree with the whole to the bit, as
   `test_l2_per_cell_order.py` checks for `L2`; MPI tests.
5. **Readers and writers** (D8): `H1.from_nodal`, the VTK writer, and an
   example reading a nekRS field stored by levels back at a per-cell order.

## Measurements the done plan records

- Memory against uniform order 7, and against per-cell storage, for turbPipe's
  pressure at a tolerance of 1e-2 of the range: about 55% of uniform's values
  expected.
- `contour`, `slice` and `integrate` time against the uniform field.
- Evaluation cost of the hierarchical basis against Lagrange at one order:
  `value`, `parametric_gradient` and `parametric_jet` on the CPU and one GPU.

## Risks

- **Places that assume a value sits at a node.** Node views, `interpolate`'s
  one kernel over them, `carry`'s node lists. The companion route handles them
  as it does Bernstein's; stage 1's twin tests are where a missed one shows.
- **Signs in face frames.** A sign wrong for one of the eight orientations
  passes most tests. Stage 1 tests each orientation explicitly.
- **Compiled variants.** One per (shape, cell order present, mixins), as with
  `L2`'s orders; orders 1 to 8 make a handful per shape.
- **f32.** Integrated Legendre polynomials by their recurrence are stable, but
  order 7 and up in f32 needs checking on Metal and CUDA.

## Not in this plan

- Simplices, wedges and pyramids (D4).
- Orders per direction (anisotropic).
- A geometry of variable order.
- Hanging nodes (h-adaptivity) and their constraints.
- MFEM's variable-order spaces.
- Compression: storing fields by levels belongs to readers and writers; this
  plan gives what they read back a space.
