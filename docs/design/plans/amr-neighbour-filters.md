# AMR filters that need neighbours: connected components and finite volumes

**Status: proposed.** Issue [#580](https://github.com/Kitware/tack/issues/580), 2026-12-09.

## Summary

The box set ([#549](https://github.com/Kitware/tack/pull/549) and its PRs) runs a
filter over every box of an AMR hierarchy at once. Filters that work a cell or a
point at a time need nothing more. Two kinds of filter need more, because their
answer depends on cells in other boxes:

- **`connected_components`**: a region continues from a box into its siblings and
  into the coarser or finer level beside it.
- **The finite-volume filters**: `net_flux`, `divergence`, `upwind_flux` and
  `perot` work on faces. The box set has no faces yet, and at a coarse-fine face
  the fine faces' fluxes must add up to the coarse face's, or the coarse cell's
  balance is wrong (AMReX's reflux).

`finite_differences` needed neighbours too; it reads a ghost layer, now one box set
(`amr.box_set(layers=n)`), and needs no decisions here. This plan settles what a
region is in a hierarchy (D1 to D3), how regions join over ranks (D4), what the box
set's faces are (D5, D6), and how fluxes are made conservative between levels (D7,
D8).

## Where things stand

- **`connected_components` over pieces** (on main) already joins regions that meet
  at shared points, matched by position. A hierarchy's boxes as pieces join their
  siblings that way. Across levels they join only where a fine cell has a corner on
  a coarse point. At a refinement ratio of 2 every fine cell against a coarse face
  has one; at 4 a fine cell spanning fine points 4m + 1 to 4m + 2 touches the coarse
  face without sharing a point, so its region does not continue into the coarse one.
- **The finite-volume filters** take a mesh's faces (`Values(data, "faces")`). A
  box set has no faces: the face-numbering filters fail on it, as `subdivide` did
  (#577 runs that one box by box instead).
- **What the box set offers:** the hierarchy's box table
  ([#569](https://github.com/Kitware/tack/pull/569)) finds the box of a level holding
  any cell index, and `find_scaled` the coarse box under a fine index. The ghost
  layer as one box set brings a sibling's or the coarser level's values next to
  each box face, over MPI ranks too.

## Decisions

### D1. What connects cells in a hierarchy

**Recommendation: two visible cells are connected where they touch, at a face, an
edge or a corner, within a level or between levels; refined cells are not part of
any region.**

- **Within a level:** as on one mesh, cells sharing a point, across box faces as
  inside a box (the siblings' points coincide).
- **Between levels:** a coarse cell and the fine cells against its faces, edges or
  corners at a coarse-fine boundary, whatever the ratio. Found by index (`find` and
  `find_scaled` on the box table), not by coincident points.
- **Refined cells** (`REFINEDCELL`) are hidden, as the box set masks them: a region
  is in the finest data where the data is.

### D2. What it takes and gives

**Recommendation: `connected_components(amr, ...)` labels the hierarchy's cells, as
on one mesh: a `region` field on the box set's cells and one on its points, which
`with_field` puts on the boxes; and `min_size` counting a region's finest-level
cells.**

A region's size is the number of finest-level cells it covers: a level-k cell
counts as the product of the ratios from level k to the finest (8 at one level
below the finest, ratio 2 in 3D). That is the region's volume over the finest
cell's, so the same region has the same size whichever levels it lies on, and it
stays an integer. Counting cells as on one mesh would make 10 coarse cells smaller
than 80 fine ones of the same volume. On one mesh it is the cell count, as now.

The common use is a threshold's regions (vortex cores, flames). Two ways to get
there:
- **Label, then select:** `connected_components` of the hierarchy, then `threshold`
  of `region` (and of the field). The regions follow the hierarchy's adjacency, D1.
- **Select, then label:** `threshold` of the hierarchy gives one unstructured dataset
  per rank with each box's points its own. `connected_components` of it with a small
  `radius` joins coincident points, but not D1's coarse-fine contacts at ratio 4.

The first is the right one for a hierarchy, so the filter labels the hierarchy
itself. An optional mask (a field and a range, as `threshold` takes) labels only the
cells in range, so the regions of a threshold come from one call.

### D3. Region numbering

**Recommendation: regions numbered in order of their lowest cell in the hierarchy's
global order (levels in order, each level's boxes in their global order, each box's
cells x fastest).** The same numbers on one rank and on many, as `statistics` sums
in global order.

### D4. Over MPI ranks

**Recommendation: as over pieces. Each rank labels its own cells, sends the region
pairs that meet across its boxes' faces with other ranks' boxes, and the region
graph, small, is joined on every rank.** The links come from the same halo the
faces' reads use (a cell layer of the siblings and the coarser boxes against this
rank's).

**As built (step 2).** The pairs come from the hierarchy's box table, not a halo:
every rank holds the table of every rank's boxes, so a cell on a box's surface finds
its neighbour's box, and that box's rank, as it finds its own. Each rank sends each
cell of another rank's box that one of its regions touches, and that rank answers
with its own region there. Contacts are made unique on the device by one 64-bit key
before they leave. On AMR-Wind's vortex cores (183M cells, 7,631 regions) the regions
are those of one process at 1, 2 and 4 ranks; the exchange and the join cost a rank
0.1 s on an RTX 4060 Ti and 0.6 s on the CPU.

### D5. The box set's faces

**Recommendation: each box's own faces, numbered by index (each box's x faces, then
y, then z, x fastest), the boxes' end to end; a face that two sibling boxes share is
in both, each box's own, as AMReX keeps fluxes per box.**

- **Face geometry by index:** centers, areas and normals from the box's spacing, no
  derived face table (AMR-Wind's 183M cells have 570M faces).
- **Shared faces:** the two copies hold the same flux when each box computes it with
  its neighbour's values in a ghost layer, as `upwind_flux` will (D6).

**As built (step 3).** `BoxSetTopology.faces()` numbers each box's faces this way
(`_box_faces.py`). A cell's faces come from its index (a mixin of the box set's
cell views), and `face_geometry` and `face_centers` of a box set are implicit
arrays, so a face stores nothing. Every normal is along +x, +y or +z, which makes a
face's side 0 the cell below it, even on a box's lower boundary, where the box has
no such cell. `perot` of a box set takes each axis's mean of a cell's two faces,
which is Perot's sum on a cuboid. On AMR-Wind (183M cells, 570M faces), on an RTX
4060 Ti, `net_flux`, `divergence` and `perot` take 15, 23 and 19 ms.

The tables every mesh's faces have are implicit arrays too, computed from a face's
number: `rows` (its points, going round outward from its side 0), `kinds` (all
quads, or edges in 2D), `sides` (`[cell0, local0, cell1, local1]`), `groups()`
(one group, whose view is the derived faces') and `boundary()`. So the filters
written for any mesh's faces run on a box set's: `jump`, `traces`, `upwind_flux`,
a kernel over `"faces"` or a set of them, and `extract_surface(faces=...)`. A
boundary face's one cell is their side 0, as on any mesh, so on a box's lower
boundary, where that cell is above the face, these tables' side differs from the
normal's (`face_side` 1, `face_slot` 0), and the face's row goes round outward from
the cell. Only the per-(cell, local face) tables (`side_face`, `side_slot`,
`side_orientation`, `group_starts`) do not exist: the cell views compute them.

### D6. Fluxes across box faces

**Recommendation: `upwind_flux` over the box set grown by one ghost layer, so a face
on a box's boundary reads its other side's value from the sibling, or the coarser
level; the two copies of a shared face agree.**

### D7. Conservation at coarse-fine faces

**Recommendation: `net_flux` and `divergence` of a coarse cell against a finer level
take the sum of the fine faces' fluxes over each coarse face it shares with the
finer level, in place of its own (AMReX's reflux). It's on by default and can be
turned off for comparison with box by box.**

A coarse face covered by a fine box is r² fine faces (r in 2D), found by
`find_scaled`. Without the reflux, mass leaving the fine region does not equal mass
entering the coarse cell, and a divergence-free field whose fine faces' fluxes do
not add up to the coarse face's (any nonlinear one) shows divergence along every
coarse-fine boundary.

### D8. `perot`

**Recommendation: `perot` (a cell vector from its faces' normal components) of a
coarse cell takes the fine faces' area-weighted mean normal component over each
coarse face shared with the finer level, as D7 sums fluxes.**

**As built (step 4).** `upwind_flux`, `net_flux`, `divergence` and `perot` take the
hierarchy itself (`algorithms/_amr_fluxes.py`):

- **D6:** `upwind_flux(amr, name, velocity)` reads each face's two cells in the box
  set grown by one ghost layer, so the two copies of a face siblings share agree. A
  face on the domain's boundary, beyond which the box is not grown, takes its one
  cell's value.
- **D7 and D8:** `reflux=True` is the default. A coarse face with a visible cell on
  one side and a refined cell on the other takes the sum (`net_flux`, `divergence`)
  or the mean (`perot`) of the fine faces over it, found through the box table.
- **What the reflux requires:** properly nested levels, as AMReX makes them, and
  fine boxes on their coarse cells' lattice. Both are checked once a hierarchy and
  refused otherwise, naming `reflux=False`. A hierarchy with ghost layers is
  refused too: its box set's faces are numbered over the grown boxes.
- **Over MPI ranks:** the reflux is not built yet, since a coarse face's fine faces
  may be another rank's (a hierarchy of one level has none to reflux).
  `upwind_flux` works over ranks.

On AMR-Wind (183M cells, 570M faces), on an RTX 4060 Ti, a constant field's upwind
fluxes give zero divergence in every visible cell. The reflux costs 84 ms,
`divergence` 165 ms, and `upwind_flux` 1.1-1.4 s, most of it making the grown box set.

## Not in this plan

- Faces of a box set for other face filters (`face_centers`, `face_geometry`,
  `boundary_faces`, `extract_edges`): they follow from D5 if wanted.
- Time stepping or solvers: these are analysis filters, not a finite-volume solver.

## Validation

- **D1, D3:** a hierarchy against its cells extracted into one unstructured mesh
  with coarse-fine contacts made explicit; regions equal, the same numbers.
- **D4:** over 2 and 3 MPI ranks, labels equal to one process.
- **D5 to D8:** a linear divergence-free field's divergence is zero to rounding
  everywhere, coarse-fine boundaries included (its midpoint fluxes are exact, so the
  fine faces' already add up to the coarse face's, with or without the reflux). A
  nonlinear divergence-free field (a Taylor-Green vortex) is where the reflux
  shows: with it, the net outflow over the whole hierarchy is the boundary's flux
  to rounding and each coarse-fine face's coarse flux is the sum of its fine faces';
  without it, both differ. Its cells' divergence is then not zero to rounding (the
  midpoint rule's error, which shrinks with the spacing), so that is not the test.
  A uniform field's `perot` is the field.

## Order

Each step a pull request:

1. **`connected_components` of a hierarchy on one rank** (D1 to D3). Done.
2. **Over MPI ranks** (D4). Done.
3. **The box set's faces and `net_flux`, `divergence`, `perot`** (D5, D8) without
   the reflux, checked against box by box. Done.
4. **`upwind_flux` across box faces** (D6) and **the reflux** (D7). Done, on one rank.
