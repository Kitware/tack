# Octrees: filters, distributed forests and rendering

**Status: proposed.** Issue [#498](https://github.com/Kitware/tack/issues/498),
2026-12-05. It plans the move of a study (the branch `vis/octrees` on
berkgeveci/tack-fork, about 13,000 lines and 200 tests, written as a study and
never reviewed) into Tack. Simulating on octrees (#493) is not part of it: it
moves to a separate repository.

## Summary

Octree simulations (xRAGE, RAMSES, the codes VTK's `vtkHyperTreeGrid` reads)
write cell-centred, adaptive data with tens of millions of leaves, cut across
ranks without regard for trees. Tack holds such data today (`OctreeDataSet`) but
does little with it: everything beyond statistics and probes goes through
`leaves()`, a non-conforming mesh of voxels.

The study built the rest, and measured it:

- **Topology** that no filter has to search for: children, face neighbours and
  each node's neighbourhood, carried down the tree level by level, as VTK's
  hyper tree grid cursors are.
- **Filters**, every one faster than VTK's hyper tree grid filters on the same
  threads (below).
- **Distributed forests**: each rank's partial trees completed by placeholders,
  a one-leaf ghost ring fetched through `tack.communication`, and seams decided
  by ownership, so the output does not depend on the partition.
- **Rendering**: an octree sampler and marcher on every backend, and parallel
  compositing over `tack.communication`, interactive at 4 ranks on 82M cells.

This plan fixes the API before the study is split into pull requests. The
renderers go into a new package, `tack-rendering` (`tack.rendering`).

**Scope: forests other codes made.** Tack reads a forest as the simulation wrote
it and never changes its structure or its partition. So 2:1 balance is checked,
not enforced; owners are found in whatever partition the code wrote (D9); no
leaf moves between ranks; and the only new structures are the filters' outputs
(leaves hidden, levels dropped, subtrees extracted), never a refinement. Making
and changing forests (refine and coarsen, balance, partition along a
space-filling curve) is not in this plan; where it goes is an open question
below, answered there: a toolkit common to every simulation code, not Tack
and not one solver.

## What exists today

**On main** (the octree proposal's first two phases, #141, #142, #144):

- `OctreeDataSet`: a grid of trees on a root image or rectilinear grid, every
  node `(tree, level, Morton key)`, sorted in pre-order so a subtree is one run;
  one value per node (cell data); refined nodes `REFINEDCELL`, masked ones
  `HIDDENCELL`. `world=` for reductions, where each rank holds whole trees.
- `OctreeDataSet.from_cells` (cells' levels and positions, as RAMSES readers
  give them), `vtkHyperTreeGrid` interop, `statistics`, `entropy`, `probe` (one
  binary search of the keys), `leaves()`.

**On the study branch**, beyond that:

| Area | What |
|---|---|
| Topology | parents, subtree ends, a children table, face neighbours (6 a node), neighbourhoods (27 a node, built level by level and dropped), the face list, nodes per level |
| Octree to octree | `average_up`, `limit_depth`, `threshold`, `axis_slice` (a 2D octree), `extract_box` |
| Exact cell data | `plane_cut` (polygons), `project_along`, `histogram`, `clumps`, `deposit` |
| Reconstructed | `dual_grid`, `contour` (on the dual, other fields carried), `cell_gradients`, `vector_gradients`, `divergence`, `curl`, `covering_grid` |
| Other | `leaves_as_polyhedra` (conforming, hanging faces split), `with_fields` views |
| Rendering | `OctreeTents.sample(p)` (the AMR tent scheme), `corner_values` (its fast form), `OctreeRenderer.render(region=)`, a VTK WebGPU volume mapper |
| Distributed | local forests with placeholders, the ghost ring by `Routing` on the device, MPI rendering with direct-send compositing, an interactive view |

**Filters against VTK** (1M leaves, 8 CPU threads, VTK master's hyper tree grid
filters):

| | Tack (ms) | VTK (ms) |
|---|---:|---:|
| contour | 6 | 82 |
| dual grid | 54 | 1909 |
| coarse average | 2.6 | 22 |
| depth limit | 9.6 | 25 |
| plane cut | 2.0 | 2.8 |

**On real data**, the Deep Water Impact ensemble (LANL, SciVis Contest 2018;
xRAGE, 512 pieces a step):

- Step 2286, 22M leaves (8 CPU threads): the water surface (`contour`, 3.5M
  triangles) 358 ms, `average_up` 32 ms, `cell_gradients` 228 ms.
- Step 15159, 82M cells, volume rendered at 1280 × 800 (Apple M1 Max GPU):
  29 ms with per-leaf corner values, 247 ms with exact tents, 18 ms with leaf
  values (CPU: 131, 393, 89).
- Across ranks (MPI, every rank on one GPU): within 0.01 of one rank's picture
  at 2, 4 and 8 ranks, no pixel off by more than 8/255; interactive at 4 ranks,
  60 ms a still frame and 25 ms a moving one. The ghost ring on the device took
  0.6, 1.7 and 10.6 s at 2, 8 and 64 ranks, all simulated in one process; ranks
  held 1.02, 1.11 and 1.60 times their own nodes.

## Decisions

### The dataset and its filters

#### D1. The data model stays main's linear octree

Nodes in pre-order by `(tree, level, key)`, one value per node, the marks as
today. Added: `with_fields(names)`, an octree over the same structure with other
fields, sharing everything derived from the structure (D2) instead of deriving
it again. The study needed nothing else from the container, and a pointer-based
tree would give up the one-run subtrees every filter uses.

*Recommended.*

#### D2. Topology: derived once, cached, never searched by filters

Derived on the octree on first use and kept, as a mesh's `faces()` is:

- `parents()`, `subtree_ends()`, `children()` (each refined node's first child,
  by the run), `nodes_per_level()`;
- `face_neighbours()`: each node's 6 neighbours of equal or larger size, and the
  face list (each face once, the smaller side's square);
- neighbourhoods: each node's 27, built level by level from its parent's (VTK's
  supercursor), used inside a filter and dropped, since they are 27 ids a node.

Filters read these and never search keys. The study tried key searches first;
carrying neighbourhoods down was what made every filter faster than VTK's.

Public: `parents`, `children`, `face_neighbours`, as methods of `OctreeDataSet`,
for kernels of one's own. The neighbourhoods stay internal: their layout is a
filter's working storage.

*Recommended.*

#### D3. The `td` names where the meaning is the same

| Operation | Name |
|---|---|
| contour | `td.contour(octree, field, value)` |
| threshold (leaves hidden, trees kept) | `td.threshold(octree, ...)` |
| plane cut, as polygons with the leaves' values | `td.slice(octree, plane)` |
| cell gradients, vector gradients | `td.gradients(octree, field)` |
| divergence, curl of a cell vector | as `flow_quantities` names them |
| conforming polyhedra | `td.as_polyhedra(octree)` |
| deposit particles | `td.deposit(octree, positions, ...)` |

Octree-only operations take names of their own: `average_up`, `limit_depth`,
`axis_slice` (an octree of one dimension fewer), `extract_box` (whole subtrees),
`covering_grid` (an image at one level), `dual_grid`, `project_along` (column
sums, an exact 2D octree), `clumps`, and `histogram` (weighted bins of leaves),
until Tack has a general histogram to share the name with.

A shared name means a filter dispatches on the dataset's type, as `statistics`
and `probe` already do for octrees. The alternative, a `td.octree` namespace,
keeps the octree code apart but makes users learn a second name for the same
operation.

*Recommended: shared names.*

#### D4. Octree in, octree out

`threshold` (leaves outside the range hidden, `HIDDENCELL`), `limit_depth` (the
coarse values by `average_up`, the deeper nodes dropped), `average_up` (each
refined node the measure-weighted mean of its leaves: each refined node sums its
children's sums in child order, a level at a time from the finest; prefix sums
over the runs were tried first and lost 2e-9 of a deep node's sum in f64),
`extract_box`, `axis_slice`. Nothing is interpolated: the output is cell data on
an octree.

*Recommended.*

#### D5. Octree in, exact cell data out

`slice` by a plane (each leaf box cut, a polygon of 3 to 6 sides with the leaf's
value: the faithful picture of cell-centred data), `project_along` (an exact
adaptive 2D octree of column sums), `histogram`, `clumps` (connected leaves in a
range, through face neighbours), deposit.

*Recommended.*

#### D6. Reconstruction is explicit

Cell-centred values have no function between them until one is chosen, as
#513 says for lattice samples. Four, each named where it is used:

- **piecewise constant**: `leaves()`, and every D4 and D5 filter;
- **the dual grid**: leaf centres as points, a cell for each corner where leaves
  meet (VTK's hyper tree grid dual), linear on it. `dual_grid` and `contour` use
  it;
- **a local linear fit**: least squares over the leaves across a leaf's faces.
  The derivatives use it (D7);
- **tents**: for sampling at any point (D11), the AMR scheme's.

The derivatives could instead be taken on the dual (each dual cell's gradient,
averaged over the cells around a leaf). The fit is recommended: it is exact for
a linear field, as the dual's is, but needs only face neighbours, not the dual
cells around every corner of the leaf, and it gives a value on every leaf,
including one with no whole dual cell (at a hidden neighbour or the domain's
edge).

**A refined node's value is never read** by a reconstruction. Where a filter
meets a refined node (a face neighbour, an entry of a neighbourhood), it
descends to the leaves under it. A refined node's value is the file's, or none
(from `from_cells`), until `average_up` writes it.

*Recommended.*

#### D7. Contour on the dual, derivatives from face neighbours

`contour` builds no dual grid: it walks the neighbourhoods and makes each dual
cell's triangles where it is crossed, carrying other fields to the points. Its
triangles are VTK's hyper tree grid contour's (a test compares them).
`gradients` of a cell field is the local linear fit of D6, over the visible
leaves across the leaf's faces: an equal or larger face neighbour itself, a
refined one's leaves that touch the face (2^(d-1) of them with 2:1 balance, more
without). Each is weighted by inverse squared distance between centres. A
vector's gives `3k` values a leaf, the layout `flow_quantities` takes.

*Recommended.*

### Distributed octrees

xRAGE gives a rank a contiguous range of its global cell list, RAMSES an interval
of a Hilbert curve: in neither does a rank hold whole trees, and every filter
above reads a leaf's 26 neighbours, so on one rank's leaves alone it would crack
at the seams or make seam cells twice. Three pieces, the same for both codes.

#### D8. A local forest: placeholders for what other ranks hold

A rank keeps its leaves and rebuilds their ancestors, as `from_cells` does. A
rebuilt ancestor may have only some of its children here; the missing ones
become placeholder leaves marked **`REMOTECELL`**, a new mark every range,
ownership and visibility test treats as hidden: no value, never owned, never
emitted. The local forest is then whole, and every filter's assumption (a
refined node has all its children) holds.

`REMOTECELL` is Tack's own bit, past VTK's; written to VTK it becomes
`HIDDENCELL`. On the Deep Water Impact data the cut is nearly tree-aligned
(370 of 3.86M root cells are split), so placeholders are few and shallow.

*Recommended.*

#### D9. A one-leaf ghost ring, through `ghost_cells`

Each rank's leaves at its region's edge probe the centres of the finer cells in
the shell around them. `tack.communication`'s `Routing` sends each probe to the
ranks whose boxes hold it; the holder answers with the leaf there (tree, level,
key, values). The answers join the local forest as **`DUPLICATECELL`** leaves,
with their ancestors and placeholders as in D8.

- **The entry is the one meshes and AMR already have:** `ghost_cells(pieces,
  layers=1, world=)` of a `PartitionedDataSet` of octree pieces. No octree-only
  function.
- **One layer suffices with 2:1 balance**, which xRAGE and RAMSES enforce: every
  dual cell of an owned leaf lies in its neighbourhood. Balance is checked, and
  a reply that is itself refined is probed again one level deeper.
- **Owners are found by boxes** by default: `Routing` asks the ranks whose
  boxes hold a probe, and the one whose leaf holds it answers. This works for
  any partition, xRAGE's list partition included, which has no key-to-rank
  function.
- **An owner function where the partition has one.** `ghost_cells` takes an
  optional function from `(tree, level, key)` to rank. A probe then goes
  straight to its owner by `Blocks.exchange`: one exchange instead of
  `Routing`'s two, and no box search. Two kinds are planned: runs of root cells
  (each root cell's rank, the study's ring; a split root cell falls back to
  boxes), and a space-filling curve (the key's place on the curve, searched in
  the gathered first keys of each rank), for a forest partitioned along one,
  whoever made it. The ring is built the same way after the lookup: the same
  probes, answers, `DUPLICATECELL` leaves and placeholders.
- **The plan is kept:** between repartitions only values change, so the routing
  `Plan` is built once and run each step.
- **On the device:** the probes, answers, ancestors and placeholders are kernels
  and `tack.algorithms` (scans, `argsort`, `unique`); only `Routing`'s host
  interface is left on the host.

*Recommended.*

#### D10. Seams by ownership, never by rank

A rank emits a dual cell, a triangle, a face or a gradient only when its **owner
leaf** is its own: for a dual cell the finest leaf around its corner, the lowest
slot on a tie; for a face the smaller side, the lower on a tie; for a gradient
the leaf.

- **A slot is a place, not an index.** The 2^d cells meeting at a corner are
  numbered by where they lie around it, in a hexahedron's corner order (VTK's).
  A leaf's slot at a corner is that number. "The lower" side of a face is the
  one at the lower coordinate along the face's axis. Both are facts of geometry
  that every rank computes alike. A leaf itself is named by `(tree, level, key)`,
  never by its index in a local forest, which differs from rank to rank.

Every rank decides from the same neighbourhood, so nothing is made twice or
lost, and since ownership is by level and place, never by rank or local index,
the output does not depend on how the ranks are cut. The pieces' outputs
together equal the whole forest's, cell for cell and bit for bit (in another
order: each piece emits its own in its local order).

The filters do not change: they see ghosts as leaves and skip `DUPLICATECELL` at
emission, as they skip masked cells today. A caller wanting a ghost layer of
output (a contour without cracks on each rank) gets it by one switch: emit
owned or duplicate, and mark the duplicates.

**Reductions across ranks** are of two kinds, and only the first is bit for bit
across cuts:

- **Within a tree** (`average_up` and `limit_depth` over a split tree, the
  value ranges the contour and the marcher keep): each rank sums the subtrees it
  holds whole, in child order (D4). For a split node it sends the sums of its
  children it holds, as `(tree, level, key, sum, measure)`, to the ranks holding
  the tree's other parts (the owners of its placeholders there, found as D9
  finds owners), by `Blocks.exchange`, and each adds the children in child
  order, finest split level first. That is the same sequence of additions one
  rank makes, so the same bits. It moves a few records a split tree. Minima and
  maxima are exact anyway.
- **Across trees** (`project_along`'s columns, weighted histograms, as
  `statistics` over pieces today): each rank's partial sums go to where they
  are combined (`all_reduce` for small host values, `Blocks.exchange` for a
  column's partials) and are added in global-id order. `Blocks.all_reduce`
  gathers every block's value and combines them in order of global id, so the
  bits do not depend on which rank holds which block. But a different cut gives
  different partial sums, so across cuts these agree to rounding, not bit for
  bit. Counts (integers) are exact.

Bit for bit across trees would need every contribution moved to its column's or
bin's owner and summed in `(tree, level, key)` order (`sort_by_key`, then
`segment_reduce(..., ordered=True)`), or exact summation: a cost no measured use
needs yet.

*Recommended, with sums across trees documented as agreeing to rounding.*

### Rendering

#### D11. The octree sampler and marcher

- **`OctreeTents.sample(p, first, stop)`**: the field at any point by the AMR tent
  scheme (each leaf's value spread over a tent twice its size, normalized),
  continuous across sizes. A device class, so a marcher or a kernel of one's own
  calls it.
- **`corner_values(octree, field)`**: the tents' values at each leaf's corners,
  computed once, after which a sample is trilinear in its leaf. Exact at the
  corners; 29 ms a frame against 247 with the tents themselves. The
  interactive default; exact tents on request.
- **What the corner values cost, and where.** One kernel on the octree's
  device, never the host: each leaf's 27 neighbours found once and both fields'
  corners made from them. On the M1 Max's GPU, two fields at 78M nodes take
  2.3 s in one pass (4.6 s with eight descents a corner, the form before); on
  the CPU (8 threads) an earlier form took 27 s at 82M leaves. A time series pays it once a step, since the
  leaves change with the step, and again when the field changes; keeping every
  node's 27 neighbours between fields cost more (2.9 s, 8.4 GB) than the
  descents it spares. So: computed on first use per field and kept on the octree
  with its topology (D2), two fields in one pass when the caller names two; in
  launches of a bounded number of nodes (`chunk=`), so a viewer loading the next
  step keeps drawing (145 ms its longest frame while loading the largest step);
  drawn with leaf values (18 ms a frame) until they are ready. Across ranks each
  rank makes its own leaves' corners from its forest and ring, so the cost
  divides by the ranks.
- **`OctreeRenderer.render(camera, size, table, ..., region=None)`**: rays
  marched through the leaves with empty-space skipping by macro cells, an RGBA
  image, depth-aware over opaque geometry. `region=` marches one box, for D12.

*Recommended.*

#### D12. Parallel compositing over `tack.communication`

- **A fragment a box.** A rank renders one RGBA fragment for each box it holds
  (an xRAGE rank's cells are at most five boxes of its block order, plus a few
  fragments of shared blocks). The boxes of one raster order sit in one kd-tree,
  so a back-to-front order exists for every view with no data moved.
- **Direct send:** each rank takes a band of image rows, receives every fragment
  that covers it through `Blocks.exchange`, and composites them in kd order; rank
  0 gathers the bands.
- **One opacity unit** across ranks: the finest cell of any rank, so a rank with
  only coarse cells does not draw its region lighter.
- **The frame protocol:** rank 0 broadcasts each frame (camera, size, transfer
  function, depth), every rank renders and composites, rank 0 shows the picture;
  the others serve until it ends.

Nothing here is octree-specific: the AMR and mesh volume renderers being
prototyped need the same compositor, and three copies of it exist today. D13
makes it one.

*Recommended.*

#### D13. A new package, `tack-rendering`

Renderers go into a third package, `packages/tack-rendering` (`tack.rendering`
on PyPI as tack-rendering), a namespace portion depending on tack-dataset as
tack-dataset depends on tack-core:

- the octree marcher (D11), joined later by the AMR and mesh marchers, and one
  compositor (D12);
- users who only analyse data do not install it;
- the VTK volume mapper (a Python mapper on VTK's WebGPU renderer) stays in
  `tack.interop.vtk`, calling into `tack.rendering` when it is installed, and is
  tested where a WebGPU VTK is available.

The name was the archived path tracer's (`archive/tack-rendering`, outside the
workspace). That code stays archived; `tack.rendering` now names the new
package, and the path tracer, if it returns, joins it or takes another name,
since only one package may ship `tack/rendering/`. The new package needs its own
`pyproject.toml`, CI job, docs section and wheel, as tack-dataset has.

*Recommended.*

## Not in this plan

- **File I/O**: the study's ADIOS2 format (blocks of whole trees with per-block
  statistics). xRAGE's piece metadata stays where readers put it.
- **Demand-driven VTK reading**: the lazy reader that reads a file's metadata on
  open and only the fields a pipeline requests, and the VTK keys it needs.
- **Simulating on octrees** (#493): lattice Boltzmann and its refinement, to a
  separate repository.
- **Readers and adaptors**: a RAMSES reader keeping its files' boundary octs, an
  xRAGE in-situ adaptor. They hand cells to `from_cells` and pieces to
  `ghost_cells`; they are not Tack.
- **Making and changing forests**: refine and coarsen, 2:1 balance enforced,
  partition along a space-filling curve, leaves migrated between ranks (a
  p4est-like layer). This plan reads forests other codes made; the layer goes
  in a toolkit common to every simulation code (see the open question). A
  forest partitioned along a curve, whoever made it, gets D9's owner function.
- **Migrating rays between ranks**: not needed for the partitions measured.

## Open questions

- **Who makes forests?** A p4est-like layer (refine and coarsen, balance
  enforced, partition along a space-filling curve, ghosts) has two possible
  homes. In Tack, under both this plan and the octree simulations (#493), so
  that D8 to D10 and the solver share one forest; or with the solver, in its
  own repository, writing forests that this plan reads like any other code's.
  - *For Tack:* one forest type and one ghost ring, not two; balance and curve
    partitioning are about data layout, not physics, and analysis wants them too
    (repartitioning imported data whose placeholders cost 1.6 times a rank's
    nodes at 64 ranks; resampling onto a refined octree); a forest partitioned
    along a curve gets D9's cheaper owner lookup; it fits what `split`,
    `ghost_cells` and `merge_pieces` already do for meshes.
  - *Against:* Tack grows a meshing layer no filter here needs, whose pace (adapt
    every few steps, balance rippling across ranks, migration) a solver sets; it
    is a large piece of work (p4est is its own library) that this plan's
    filters do not wait on.
  - *Either way* D1 to D13 stand: the forest is D1's linear octree, and D9's
    owner function takes a curve partition whoever made it.
  - *Recommended:* the layout operations in Tack (balance, partition along a
    curve with migration through `tack.communication`, refine and coarsen as
    structure edits from flags the caller gives), in a plan of their own after
    step 6 here; refinement criteria and time stepping stay with the solver.
  - *Answer (2026-12-09):* a third home. The layout operations are the same for
    every adaptive code, so they go in a toolkit common to all simulation codes
    built on Tack, a package of its own beside Tack that every solver shares,
    rather than in Tack or in one solver (#493 is then one of its users). Its
    forest is D1's linear octree, so what it makes this plan's filters read
    directly, and its curve partitions get D9's owner function. Refinement
    criteria and time stepping stay with each solver. Analysis that needs to
    repartition or refine imported forests uses the toolkit too.
- **2:1 balance.** xRAGE and RAMSES give it; VTK's random hyper tree grids do
  not. The fallback (probing a level deeper) is planned; how often it fires on
  unbalanced data is not measured.
- **Placeholders' cost** at many ranks: 1.60 times a rank's own nodes at 64
  ranks, half of it placeholders. Fewer placeholders (only those a neighbourhood
  reads) is an optimization to measure.
- **The AMR and mesh marchers** join `tack.rendering` when their authors agree;
  the octree marcher and the compositor go first.

## Validation

- **Against VTK**: every filter with a hyper tree grid counterpart compared on
  VTK's sources and on Deep Water Impact steps (the same polygons, values and
  counts, to rounding), and the timing table re-measured on main before each
  filter merges.
- **Distributed**, on `tack.communication`'s thread world and under `mpiexec -n
  3`, as the communication tests run: every owned leaf's neighbourhood equal to
  the whole forest's; each piece's output the whole's restricted to what it owns;
  the pieces' outputs together the whole, bit for bit, and reductions within a
  tree too; sums across trees to rounding; a partition with split trees and one
  with whole trees; owners by boxes and by root cells, the same ring.
- **Rendering**: a composite within 0.01 of one rank's picture of the whole, at
  2 and 4 ranks; corner values exact at the corners; the opacity unit across
  ranks of different finest levels.
- **Devices**: the filters through `test_dataset_devices.py`'s calls on every
  backend; rendering on the CPU and the GPUs.

## Steps

1. **Topology and `with_fields`** (D1, D2), moved from the study's `tack-vis`
   paths to `tack-dataset`'s.
2. **Octree to octree** (D4) and the shared-name dispatch (D3).
3. **Exact cell data** (D5).
4. **Dual grid, contour, gradients** (D6, D7).
5. **Local forests and `REMOTECELL`** (D8).
6. **The ring through `ghost_cells`** (D9), owners by boxes and by an owner
   function.
7. **Ownership at emission and reductions across ranks** (D10).
8. **`tack-rendering`, the sampler and marcher** (D11, D13): the package, its CI
   and docs, and the VTK mapper beside it.
9. **Parallel compositing** (D12).

Steps 2 to 4 need 1; 5 to 7 need 4; 8 needs 1; 9 needs 6 and 8.
