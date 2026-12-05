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
refined node the measure-weighted mean of its leaves, a scan over the runs),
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
#513 says for lattice samples. Three, each named where it is used:

- **piecewise constant**: `leaves()`, and every D4 and D5 filter;
- **the dual grid**: leaf centres as points, a cell for each corner where leaves
  meet (VTK's hyper tree grid dual), linear on it. Contour and derivatives use it;
- **tents**: for sampling at any point (D11), the AMR scheme's.

*Recommended.*

#### D7. Contour on the dual, derivatives from face neighbours

`contour` builds no dual grid: it walks the neighbourhoods and makes each dual
cell's triangles where it is crossed, carrying other fields to the points. Its
triangles are VTK's hyper tree grid contour's (a test compares them).
`gradients` of a cell field uses face neighbours: a least-squares fit over the
face neighbours' centres, weighted by inverse squared distance, exact for a
linear field. A vector's gives `3k` values a leaf, the layout `flow_quantities`
takes.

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
- **Owners are found by boxes**, not by a key-to-rank function, which xRAGE's
  list partition does not have. A known partition (runs of root cells) is an
  optional fast path.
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
the leaf. Every rank decides from the same neighbourhood, so nothing is made
twice or lost, and since ownership is by level and slot, never by rank, the
output does not depend on how the ranks are cut. The pieces' outputs together
equal the whole forest's, cell for cell and bit for bit.

The filters do not change: they see ghosts as leaves and skip `DUPLICATECELL` at
emission, as they skip masked cells today. A caller wanting a ghost layer of
output (a contour without cracks on each rank) gets it by one switch: emit
owned or duplicate, and mark the duplicates.

Reductions across ranks (`average_up` over split trees, `project_along`'s
columns, histograms) go through `all_reduce` and `exclusive_scan` in global-id
order, so their bits too are the same however the ranks are cut.

*Recommended.*

### Rendering

#### D11. The octree sampler and marcher

- **`OctreeTents.sample(p, first, stop)`**: the field at any point by the AMR tent
  scheme (each leaf's value spread over a tent twice its size, normalized),
  continuous across sizes. A device class, so a marcher or a kernel of one's own
  calls it.
- **`corner_values(octree, field)`**: the tents' values at each leaf's corners,
  computed once (7 s at 82M cells), after which a sample is trilinear in its leaf.
  Exact at the corners; 29 ms a frame against 247 with the tents themselves. The
  interactive default; exact tents on request.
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
- **Repartitioning** data or migrating rays between ranks: not needed for the
  partitions measured.

## Open questions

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
  the pieces' outputs together the whole, bit for bit; a partition with split
  trees and one with whole trees.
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
6. **The ring through `ghost_cells`** (D9).
7. **Ownership at emission and reductions across ranks** (D10).
8. **`tack-rendering`, the sampler and marcher** (D11, D13): the package, its CI
   and docs, and the VTK mapper beside it.
9. **Parallel compositing** (D12).

Steps 2 to 4 need 1; 5 to 7 need 4; 8 needs 1; 9 needs 6 and 8.
