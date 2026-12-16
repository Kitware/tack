# Non-overlapping AMR: leaves-only hierarchies, completed

**Status: proposed.** Issue [#640](https://github.com/Kitware/tack/issues/640), 2026-12-16.

## Summary

Many block-structured AMR codes keep only the leaves of their hierarchy: where a
block is refined, it is replaced by its children, and no coarser block lies under a
finer one. Athena++ and the Parthenon-based codes (AthenaPK, KHARMA) do this, and
so do ForestClaw and other codes built on p4est. Their blocks form an octree: every
block has the same n³ cells, and refining one replaces it with 8 children (4 in 2D).
VTK holds such data as `vtkNonOverlappingAMR`.

Tack's `AMRDataSet` is overlapping AMR, as VTK's `vtkOverlappingAMR` and AMReX's
hierarchies are. Its algorithms rely on that. This plan **completes** a leaves-only
hierarchy into an overlapping one:

- Each leaf gets its ancestors as boxes on the coarser levels.
- Their cells are marked refined (`REFINEDCELL`), as every covered cell is.
- Their values are the finer data averaged down.

The result is an ordinary, properly nested `AMRDataSet`, so every algorithm that
takes a hierarchy takes it unchanged:

- the box set's filters;
- the crack-free dual contour;
- `connected_components` and ghost cells;
- probe, advection and statistics;
- volume rendering.

The decisions:

- **D1:** completing, against teaching the algorithms leaves-only hierarchies.
- **D2, D3:** which boxes are added and how they are cut.
- **D4, D5:** their values and geometry.
- **D6 to D8:** the API, MPI ranks, and what the hierarchy remembers.
- **D9:** reading and writing `vtkNonOverlappingAMR`.

## Where things stand

- **`AMRDataSet` refuses a leaves-only hierarchy when it is made.** Each fine box,
  coarsened, must lie within the coarser level's boxes (proper nesting, with no
  buffer: `docs/vis-guide/design/amr.md`). A leaves-only hierarchy fails that by
  construction.
- **The neighbour searches look on a cell's own level, then on coarser ones.** The
  dual contour, `connected_components` of a hierarchy, ghost cells, probe and
  advection all do. Beside a coarse leaf, a leaves-only hierarchy can have finer
  blocks instead, which these searches would not find. A ghost cell that neither
  a sibling nor a coarser box holds is hidden today.
- **`average_down`** (in place, finest level first, over MPI ranks through a
  communication plan) already fills refined coarse cells from the fine ones:
  - cells take the volume-weighted mean;
  - extensive fields are summed;
  - points take the fine point's value at their location.
- **`OctreeDataSet`** (VTK's `vtkHyperTreeGrid`, cell-based octrees) already keeps
  every node, refined ones included, as `REFINEDCELL`. It is completed in the same
  sense, a cell at a time where this plan works a block at a time.
- **VTK's `vtkNonOverlappingAMR`** holds levels of image or rectilinear blocks. Its
  metadata is only the number of blocks per level: it has no `vtkAMRBox`, no
  refinement ratios and no origin. `vtk_to_dataset` does not take one yet.

## Decisions

### D1. Complete the hierarchy

**Recommendation: give the leaves their ancestors, so the result is an ordinary
`AMRDataSet`. Don't make a second, leaves-only kind of hierarchy that the
algorithms would also have to handle.**

The alternatives:

- **A leaves-only `AMRDataSet`:** every neighbour search would also look on finer
  levels. That touches the dual contour's snapping, `connected_components`' links,
  ghost-cell fills, the box table and probe, each with its own tests, and every
  future algorithm would pay for it too.
- **An `OctreeDataSet` of cells:** each n³ block would become a subtree of single
  cells. That loses the block structure the box set and the GPU kernels are built
  on: one image per box, cells x fastest.

Completing adds cells: for an octree of blocks at ratio r in d dimensions, at most
1/(r^d − 1) more, 1/7 in 3D and 1/3 in 2D at ratio 2, and fewer where little is
refined. Every overlapping hierarchy, AMReX's included, carries that overhead.
The ancestors' values are also what keeps ghost cells right (D4): a ghost cell
beside a finer region reads the averaged-down parent, as it would in an AMReX
hierarchy.

### D2. Which boxes are added

**Recommendation: from the finest level down, each level gets the coarsened boxes
of the next finer level (its leaves and the boxes already added there), less what
its own leaves hold. A coarsened box that overlaps a leaf of the coarser level is
refused, naming both.**

- **When such an overlap happens:** a fine box's face that borders a coarser leaf
  doesn't lie on a coarse cell's face, so one coarse cell would be partly a leaf
  and partly refined. Non-overlapping codes don't produce that. Aligned boxes make
  each coarsened box exactly the region of the leaves under it.
- **Holes stay holes:** level 0 need not cover the domain, as now.
- **Level jumps are allowed.** A leaf beside one two levels finer is fine, since
  nesting needs no buffer. Athena++'s 2:1 balance is not required.

### D3. How added boxes are cut

**Recommendation: for an octree of blocks, one added box per parent block, n³ cells
like the leaves. For other leaves, the coarsened boxes joined where two share a
whole face, as AMReX's `BoxList::simplify` does.**

- **An octree of blocks is recognised when:**
  - every leaf has the same cells per axis, n;
  - each leaf's `lo` is a multiple of n;
  - n is a multiple of the ratio.

  A parent is then the leaves' logical locations `p // r`, deduplicated. Over k
  levels, an ancestor is `p // r^k`, a whole block.
- **Otherwise:** coarsening each fine box alone would hand every box an ancestor on
  each coarser level, shrinking by r per level down to single cells. The joining
  keeps box counts near the leaves'. The strip round trip on AMR-Wind (see
  Validation) reports the counts.
- **Where it runs:** on the host from the gathered box lists, identically on every
  rank, as the marks are computed. Box lists are tens of thousands of entries at
  most.

### D4. The added boxes' values

**Recommendation: the added boxes get rows of their own in the hierarchy's one
array per device, and every field is averaged into them once, when the hierarchy
is completed, finest level first.**

- **Rows in the one array.** The hierarchy keeps each field in one array per
  device, level by level, each box a view of its rows
  (`docs/vis-guide/design/amr.md`, "One array per device"). The box set's join,
  the reductions by level and the in-place fills rely on a level being one stretch
  of it. Added boxes placed in that layout like any other box keep it so. The
  added boxes depend only on the box lists (D2, D3), so they are computed before
  any data is read, and the reader or `vtk_to_dataset` allocates the array with
  their rows: no second copy of the leaves.
- **Averaged when completed**, by `average_down`'s rules:
  - floating-point cells take the volume-weighted mean;
  - extensive cell fields (any type) are summed;
  - points take the fine point's value at their location.

  Integer fields that are not extensive (labels, material ids), which
  `average_down` refuses, take the value of the fine cell at the coarse cell's
  lowest corner.

Most algorithms never read a refined value: filters that make cells leave them
out, reductions skip them, the box set masks them, the dual contour and
`connected_components` take leaves only, and probe and advection take the finest
level holding a point. What does read them:

- **Ghost cells.** A ghost cell a sibling holds takes the sibling's value, as in
  AMReX's `FillBoundary`, and a leaf beside a finer region has an added parent as
  that sibling. So `ghost_cells`, the grown box set, the finite differences over
  it and #580's fluxes across box faces read the parents.
- **A coarse level taken on its own:** `box_set(level=k, refined=True)`, a level
  extracted, and `dataset_to_vtk` as a `vtkOverlappingAMR`, whose coarse levels
  ParaView can show.

**Considered and not done: constant parents, averaged when read.** Each added
box's fields would be a `ConstantArray` (NaN), averaged into explicit arrays only
by the readers above. It would save the parents' memory, but a level would no
longer be one stretch: the box set would copy every field on every call, and
`statistics` and `entropy` would fall back to their box-by-box path. Teaching
every fast path to read a level of views and constants is not worth at most 1/7
of the memory, and one averaging pass costs about as much as one cheap filter.

### D5. The added boxes' geometry

**Recommendation:**

- **Image leaves give image parents** on their level's lattice: the level's spacing
  from its leaves, or from the finer level's spacing times the ratio if the level
  has no leaves.
- **Rectilinear leaves give rectilinear parents**, each axis taking every r-th
  coordinate of its children. Athena++'s geometric spacing keeps every second fine
  face as a coarse face.
- **Curvilinear leaves are refused.**

The hierarchy already takes rectilinear and curvilinear boxes. The algorithms
that compute positions from an origin and a spacing take image boxes only; that is
[#641](https://github.com/Kitware/tack/issues/641), not this plan.

### D6. The API

**Recommendation: `AMRDataSet.from_leaves(levels, ratios=(), domain=None,
world=None)`, a class method with the constructor's arguments, which returns a
completed `AMRDataSet`.**

- **Arguments:**
  - a level may have no leaves;
  - `domain` defaults to the leaves' bounding box, coarsened to level 0.
- **The boxes of a level** are this rank's leaves in the order given, then the
  boxes added on this rank (D7). Global order is rank by rank, as now, so a leaf
  keeps its place among the rank's boxes.
- **Inputs that aren't leaves-only:** given an already nested hierarchy, it adds
  nothing and returns the same as the constructor would. Given overlapping leaves
  on one level, it refuses, as the constructor does.

A function (`complete(...)`) or a flag on the constructor would do the same. The
class method says what it is given, and leaves the constructor's checks as they
are.

### D7. Over MPI ranks

**Recommendation: an added box lives on the rank of its first child in global
order. `average_down`'s plan brings the other children's values when the
hierarchy is completed.**

- The readers deal boxes by space (`_kd.deal`), so a parent's children are usually
  on one rank, and the exchange is small.
- Placing each parent where most of its children's cells are would save a little
  more, at the cost of a second pass. It isn't worth it unless the measurements say
  otherwise.

### D8. What the hierarchy remembers

**Recommendation: `amr.added(level)`, a boolean per box of the level (every rank's,
like `boxes(level)`), true for boxes the completion added.**

- **Writing a hierarchy that has leaves** (`dataset_to_vtk(amr)`):
  - by default it gives a `vtkOverlappingAMR` of every box, which is valid and
    renders as one;
  - `leaves=True` gives a `vtkNonOverlappingAMR` of the leaves alone.
- **The VTK algorithm wrappers** given a `vtkNonOverlappingAMR` give one back
  (leaves only) wherever they would give a hierarchy, as `GhostCells` and
  `AverageDown` do, and filters that add fields do the same.
- **Not stored:** nothing per cell. The leaves' cells are the unrefined cells, as
  everywhere else.

### D9. Reading a `vtkNonOverlappingAMR`

**Recommendation: `vtk_to_dataset` of a `vtkNonOverlappingAMR` places each block
from its image's origin and spacing, then calls `from_leaves`. Rectilinear blocks
are refused until #641.**

VTK gives no boxes or ratios, so they come from the geometry:

- **Ratios:** each level's spacing is checked to be the same across its blocks,
  and the ratio is the spacing of one level over the next, a whole number per
  axis (within 1e-6). Across levels with no blocks, the ratios are taken as equal:
  the whole ratio's k-th root, refused if that isn't a whole number.
- **VTK's level numbers are kept,** and checked against the spacings.
- **Origin:** the lattice origin is the smallest corner over all blocks. Each
  block's `lo` is its corner's offset from it in its level's spacing, refused if
  it is more than 1e-6 of a cell off the lattice.
- **Ghost layers:** blocks with ghost layers are refused, as for
  `vtkOverlappingAMR`.

Rectilinear blocks carry no lattice to place them on. A reader that knows their
logical locations (the Athena++ one) gives `from_leaves` the offsets itself.

## Not in this plan

- **Algorithms over non-image boxes**
  ([#641](https://github.com/Kitware/tack/issues/641)): stretched, cylindrical and
  spherical coordinates.
- **The Athena++ reader** ([#642](https://github.com/Kitware/tack/issues/642)): its
  own issue, built on `from_leaves`. It reads uniform Cartesian runs first.
- **Materials from volume fractions**
  ([#643](https://github.com/Kitware/tack/issues/643), planned in
  [#646](https://github.com/Kitware/tack/pull/646)): the other half of what
  non-overlapping AMR data usually needs.
- **Cell-based octrees:** `OctreeDataSet` (#498) already keeps every node.

## Validation

- **A strip round trip (D2 to D4).** Take AMR-Wind and the test hierarchies, and
  remove every cell a finer box covers: each box less its coarsened children, cut
  into boxes. Complete the result again. Compared cell by cell, by level and
  index:
  - the leaves' values are bit for bit the original;
  - the refined cells equal `average_down` of the original;
  - each level's fields are one stretch of one array per device (D4).

  Report box counts per level, original against completed (D3's joining), and the
  completion's time and memory.
- **Octrees of blocks (D3).** Random 2:1-balanced block octrees in 2D and 3D, ratio
  2, n = 8 and 16. The added boxes are exactly the octree's internal nodes, one n³
  block each, and the added cells are within the 1/7 (3D) or 1/3 (2D) bound.
- **Algorithms on a completed hierarchy (D1, D4).**
  - The dual contour of a completed octree is watertight, by the crack-free tests'
    check.
  - `connected_components` gives the labels of the leaves' cells extracted into
    one unstructured mesh, with the coarse-fine contacts made explicit, as #580's
    validation does.
  - Ghost cells of a leaf beside a finer region hold the averaged-down values.
- **Over MPI ranks (D7).** On 2 and 3 ranks, the added boxes, their values and the
  marks are equal to one process.
- **VTK (D8, D9).**
  - A `vtkNonOverlappingAMR` built from a stripped `vtkOverlappingAMR` (VTK's
    Gaussian pulse source) gives back the source's hierarchy, cell for cell.
  - `dataset_to_vtk(amr, leaves=True)` gives back the blocks that were read.
  - Blocks off the lattice, inconsistent spacings and rectilinear blocks are
    refused, naming the cause.
- **Real data.** An adaptive Athena++ blast-wave run (#642), completed, contoured by
  the dual mesh, labelled by `connected_components`, and rendered over ranks.

## Order

Each step is a pull request:

1. **`AMRDataSet.from_leaves` on one rank, image and rectilinear boxes** (D1 to D6),
   with the strip round trip and the octree tests.
2. **Over MPI ranks** (D7).
3. **`vtkNonOverlappingAMR` in and out** (D8, D9), and the VTK wrappers.
4. **The Athena++ reader** (#642) on `from_leaves`, uniform Cartesian runs; then
   geometric spacing and curvilinear coordinates with #641.
