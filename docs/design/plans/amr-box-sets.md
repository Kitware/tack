# Filters over an AMR hierarchy at once

**Status: proposed.** Issue [#372](https://github.com/Kitware/tack/issues/372),
2026-12-07.

## Summary

Tack's geometry filters cost an AMR hierarchy a millisecond or more per box,
whatever the box holds. AMR-Wind's 15,598 boxes make a contour take 24 to 57 s
on the CPU, against well under a second for the same work in one launch per
pass. Prototypes in November did that work in one pass over every box, with
the same output. This plan makes it the library's: a **box set**, a topology
whose cells are every box's cells, so that the existing filters run over a
whole hierarchy unchanged, with a fast path where the structured one matters
(flying edges, and projection to points).

AMR then has two layers. The box set gives breadth: every filter that works a
cell or a point at a time runs over a whole hierarchy. Algorithms that need the
hierarchy itself, its levels, nesting and coarse-fine neighbours, are AMR's
own, written on the same tables: `probe` by the levels' lattices
([#548](https://github.com/Kitware/tack/pull/548)), `statistics` and `entropy` a
level at a time, the ghost fills and `average_down` already; crack-free
isosurfaces across levels next.

The decisions are what a filter sees (D1), over how much of the hierarchy (D2),
what it gives back (D3), how the values are stored (D4), which filters take a
hierarchy (D5), which fast paths come with it (D6), seams (D7), and what the box
set offers AMR's own algorithms (D8), and what it does across ranks (D9).

## Where things stand

AMR-Wind's `plt255900`: 5 levels, 15,598 boxes, 183M cells, about 12K cells a
box, `mag_vorticity` in f64. CPU of an M1 Max (8 performance cores), warm,
`main` with [#548](https://github.com/Kitware/tack/pull/548), VTK master with
the device arrays. Second of two runs.

**What already works on the whole hierarchy.** [#458](https://github.com/Kitware/tack/pull/458)
put each field in one array per device, every box a view of it. Since then the
algorithms that are AMR's own work level by level or in one launch:

| | November (#372) | Now |
|---|---:|---:|
| Marks (`AMRDataSet`) | 4.29 s | 0.69 s |
| `statistics`, volume weights | 11.7 s | 0.80 s |
| `ghost_cells(amr, 1)` | 28 s | 4.5 s |
| `average_down` | 11 s | 5.9 s |
| `probe`, 2M points | | 0.18 s |
| `voxelize` onto 128³, 2 samples a side | | 0.84 s |
| `entropy` (still box by box) | | 5.8 s |
| Plotfile to `vtkOverlappingAMR` (the AMReX reader) | | 1.0 s |
| `vtk_to_dataset(copy=False)` | 1.2 s | 1.8 s |

**What does not.** The geometry filters (contour, slice, clip, threshold,
gradients, and the rest) do not take an `AMRDataSet`: a caller loops over the
boxes, or Tack's VTK filters do it for a `vtkOverlappingAMR`
([#341](https://github.com/Kitware/tack/pull/341)). Each box pays the whole
host side of a filter, about a dozen launches and two dozen allocations for at
most 32³ cells:

| Box by box | Level 0 (3,328 boxes, 2K cells each) | Level 3 (4,104 boxes, 30K cells each) | All 15,598 boxes, at those rates |
|---|---:|---:|---:|
| `project` to points, then `contour` | 5.1 s, 1.5 ms a box | 15.1 s, 3.7 ms a box | 24 to 57 s |
| `threshold` | 2.0 s, 0.6 ms a box | 4.5 s, 1.1 ms a box | 9 to 17 s |

**What one launch per pass does.** Prototypes on the branch
[`scratch/fe-plus-level-buffers`](https://github.com/berkgeveci/tack-fork/tree/scratch/fe-plus-level-buffers/packages/tack-vis/examples/amr_batched)
(2026-11-17 to 20) ran projection to points and flying edges over every box at
once, reading each box's place from a table:

| All of AMR-Wind, value 0.5 | CPU f64 | Metal f32 |
|---|---:|---:|
| Projection to points (Metal: the kernel alone) | 0.15 to 0.30 s | 0.025 s |
| Flying edges, one surface out | 0.59 s | 0.24 s |
| Plotfile to surface | about 3 s | |

The surface is the box-by-box surface: 21,829,723 triangles and 11,764,508
points, compared as sets of triangles. Peak memory went from 7.3 to 13.4 GiB
box by box, through Tack's VTK filters, down to 6.3 GiB.

Writing a batched copy of each filter would work, but there are about 77
filters. An audit of `tack.dataset.algorithms` (452 kernels) found that most
kernels see a grid only through views (`domain_view`, `field.view`,
`launch_groups`), so a topology whose views walk every box could run them as
they are:

| Verdict | Filters |
|---|---:|
| Batch unchanged (threshold, extract_cells, clip, magnitude, cell_centers, cell_quality, warp, transform, gradients at cells, ...) | about 35 |
| Batch through derived faces, edges or point links, which the general paths already build (face_centers, divergence, gradients at points, integrate, project, extract_surface, ...) | about 17 |
| Need a small refactor: kernels given grid sizes as numbers (flying edges, finite_differences, connected_components, voxelize, deposit, tetrahedralize's parity) | about 9 |
| Mean something else over a box set (probe, statistics, entropy, connected_components, advect, streamlines, generate_global_ids, voxel_downsample, mask, extract_extent, merge_pieces) | about 10 |
| Not applicable, or already across boxes (ghost cells, split, merge_points, tubes, ...) | about 15 |

## A prototype (2026-12-07)

A prototype of D1 to D6, on study branches not yet published, checked against the
same filters run box by box and concatenated. On Tack's 3D test hierarchy (3
levels, 5 boxes, 3 shapes), every filter below ran unchanged:

- **The same bits, in the same order:** `cell_centers`, `cell_quality`,
  `gradients` (at cells and at points), `point_elevation`, `magnitude`, and
  `project` of cell values to points.
- **The same cells:** `threshold` (of a cell field and of a point field), `clip`,
  `contour`, `slice_plane` and `extract_surface`.
- **The same total:** `integrate`.

What it is:

- **`BoxSetTopology`.** The boxes' cells end to end, in the hierarchy's order, with one
  launch group per box shape. A group's view walks `(cx, cy, cz * boxes)`, and two
  tables give each cell's and point's box. Positions are implicit.
- **Corner positions in place.** The kind gives each cell's box and each corner's
  `(i, j, k)` in it, so geometry views compute positions as an image does, with no
  search for the box.
- **Arithmetic in place of point links.** A point's cells on a grid are its at most
  2^3 neighbours, for `project` of cell values to points and for gradients at
  points. This holds for any structured grid. They are summed in increasing cell id,
  as the links list them, so the result is the same bits.
- **Flying edges through stacked groups.** A group of same-shaped boxes stacked along
  z is a `StructuredTopology`, once the layers of cells between one box and the next
  are hidden (`HIDDENCELL`). `contour` and `slice` then run their flying-edges
  paths unchanged on each group, and the groups' results are appended.

AMR-Wind (`plt255900`, 15,598 boxes, 183M cells, `mag_vorticity`), CPU of an M1 Max,
warm:

| | Box by box | Box set |
|---|---:|---:|
| Building the box set | | 0.29 s |
| `threshold [0.5, inf)` | 14.9 s | **0.44 s** |
| `integrate` | 16.6 s | **0.07 s** |
| `project` cell values to points | | **0.14 s** (6.6 s through point links) |
| `contour` at 0.5 | 22.6 s, with each box's projection | **1.04 s** |
| `slice_plane` through the middle | 13.6 s | **22 ms** (the 416 boxes it cuts) |
| `clip` at 0.5 | 33.9 s, with each box's projection | **1.75 s** |
| `gradients` at points | | **3.4 s** (27.6 s through point links) |
| `cell_quality` | 20.4 s | **7.5 s** |
| `extract_surface` | 31 s | **1.72 s** |

- **The same output as box by box:** 11,043,842 cells from `threshold`;
  21,828,355 triangles from `contour`; 106,496 from the slice; 36,749,248 faces from
  `extract_surface`.
- **`extract_surface`:** it was the one that lost, at 65 s, deriving faces by sorting.
  Through the stacked groups, whose hidden layers bound each box, it takes 1.72 s:
  a structured grid with hidden cells finds each cell's open faces by index, with
  the same faces and points as through derived faces, array for array.
- **A slice stacks only the boxes its plane can cut,** judged from each box's
  bounds: 416 of 15,598 for a plane along z.
- **Memory:** point links cost 19 GiB at peak on this data. The arithmetic paths
  need none.

## Decisions

### D1. A box set, not a batched copy of each filter

**Recommendation: a topology, `BoxSetTopology`, whose cells are every box's
cells, and the filters unchanged.**

- **Cells and points:** box `b`'s cell `c` is cell `cell_start[b] + c` of the
  set, and its points likewise, so ids are the boxes' ids end to end, in the
  layout [#458](https://github.com/Kitware/tack/pull/458) gives fields and marks.
  Points on faces that boxes share are each box's own, as they are box by box.
- **One launch group per box shape.** `launch_groups` already splits launches by
  cell shape; a box set splits them by box shape too. A group's view walks
  `(cx, cy, cz * nboxes)`: the box is `k // cz` within the group, its own `k` is
  `k % cz`. AMR-Wind has 22 box shapes; 10 hold 95% of the boxes. Nothing is
  padded and nothing is searched.
- **Ids in the hierarchy's order; each group holds its boxes' ids.** The set's
  cells and points are numbered as the joined arrays are, so kernels that index
  by global id read those arrays directly (below). A group's boxes are then not
  contiguous: each group holds the list of its boxes, and its view reads
  `boxes[k // cz]`, one load a cell, so the permutation is inside the view. From
  a global id, the box is found by a table of buckets of 512 ids (each bucket's
  first box, then a step or two), not by a search: a binary search of 15,598
  boxes for every corner made `cell_quality` 2.6 times slower. This is what the
  prototype does.
- **Positions are implicit**, each box's from its origin and spacing, as an
  image's are. Image boxes only, at first; rectilinear and curvilinear boxes
  later (their positions are stored arrays, which join as fields do).
- **Not a `StructuredTopology` subclass.** The `isinstance` fast paths are then
  skipped, and filters take their general paths, which are built on views. A
  fast path a box set needs is ported to it on purpose (D6).
- **Kernels that index by global id** (magnitude, dot, composite, `carry`'s
  takes) read the joined arrays directly, so they work unchanged.

The prototype (above) confirms it: 14 filters ran unchanged. Two things
the views need beyond the plan's sketch are a cell's box and corner indices for
geometry (positions computed in place), and point grids for the cells around a point.

Other ways considered:

- **A batched copy of each filter**, as the prototypes are. Fastest per filter,
  but two of every filter to keep in step.
- **One launch per group of same-shaped boxes, filter by filter** (#372's
  option b). The same per-filter work, with the host side still repeated per
  group.
- **A level as one unstructured dataset** (#372's option a): the connectivity
  computed from the box table. Every filter runs, but every structured fast path
  is lost, and the general paths would build what a box set never needs.

### D2. One box set for the whole hierarchy

**Recommendation: one box set over every level; refined cells masked, as they
are in each box today.**

The levels differ in spacing, which each box carries anyway. One set gives one
output (one surface, not one a level) and one launch per pass for the
hierarchy. The `REFINEDCELL` marks are already in the joined marks, and the
filters that make cells already leave hidden and refined cells out, so a
surface is not drawn twice where levels overlap. Most do it by extracting the
other cells (`ghosts.visible`), which turns the set into an unstructured mesh;
flying edges does it in place. Nearly every box below the finest level has
refined cells, which is one more reason for D6. A caller wanting one level
passes `level=`, as `statistics` and `entropy` take it.

### D3. What a filter of a hierarchy gives back

**Recommendation: a filter that adds a field on the same cells or points
(`project`, `gradients`, `magnitude`, ...) gives back the hierarchy with the
field added, one array a device with every box a view of it. A filter that makes
new geometry (contour, slice, clip, threshold, ...) gives one `DataSet`, which
carries each cell's level only when asked, with one argument:
`level_field=True`.**

The new geometry keeps no box structure. VTK's contour of a
`vtkOverlappingAMR` gives a block of polygons per box; appended, that is the one
dataset a box set gives directly. The level is not carried by default, since
nothing needs it to be. But colouring by level is common, so asking for it is
one argument rather than the usual carry of a field the caller makes first. (The
prototype carried each triangle's box; the level follows from it.)

### D4. Values in one array a device

**Recommendation: the box set reads fields and marks as [#458](https://github.com/Kitware/tack/pull/458)
lays them out (`tack.arrays._joined`), and nothing else for now.**

`vtk_to_dataset` and the sources already give that layout, and a hierarchy
made from separate arrays is joined with one copy (`in_device_buffers`).
In situ data has one allocation per box (AMReX FABs, Conduit Blueprint domains).
On the CPU, the prototype read those in place through a table of addresses (a
new IR node, `tack.indirect_load`) at no measurable cost. That is a language
change, with bounds checks, stores and GPU tables still to design, so it is
**not in this plan**: in situ data is joined, one copy, until the next plan,
which takes pointer tables up (see Not in this plan).

### D5. Which filters take a hierarchy: a list, each checked

**Recommendation: a filter takes an `AMRDataSet` only once it is on a list, and
it goes on the list with a test that its output over the box set equals its
outputs box by box, concatenated.**

Some filters give valid output over a box set that does not equal the per-box
outputs, without any error:

- **tetrahedralize** splits a structured grid's hexahedra into five
  tetrahedra, alternating by each cell's parity in its grid; a box set, not
  structured, takes the general path's six.
- **mask and mask_points** take every n-th point by global id, not by each box's.
- **clip's centroid points and subdivide's nodes** come out in another order
  (equal up to a permutation of points).
- **Id types** are sized from the totals, so a large set may take i64 ids where
  each box took i32.
- **Filters that turn a masked dataset into an unstructured one**
  (`ghosts.visible`) still work over a box set, but no longer over boxes.

A filter not on the list refuses an `AMRDataSet` with a message saying so,
instead of today's `AttributeError`. The filters that mean something else over
a box set (probe, statistics, entropy, connected components, advection) keep
the hierarchy-aware versions they have or get, outside this plan.

### D6. Fast paths: flying edges and projection to points

**Recommendation: in this plan, flying edges (contour and slice of image
boxes) and projection of cell values to points; finite differences next.**

Over a box set, filters take general paths: correct, but slower than the
structured paths they replace. Two matter for AMR:

- **Flying edges** ([#401](https://github.com/Kitware/tack/pull/401), merged)
  takes the grid's sizes as numbers. Its kernels read them from the view
  instead, row by row: the prototype did this in about 150 of its 1,070 lines,
  with the shared rules (`_end_hit`, `_crossing`, the numbering) unchanged.
- **Projection to points** by quadrature, project's general path, is far more
  work than the mean of a point's cells. The prototype's kernel is
  bit-identical to `project(box, field, H1(box))` and takes 0.15 to 0.30 s for
  all of AMR-Wind.

Whether a general path over a box set beats a fast path box by box is measured
per filter as it joins the list (D5); a filter whose general path loses keeps
the per-box loop until its fast path is ported.

**The prototype found that neither needs porting.**
- **Flying edges** runs unchanged on each group of same-shaped boxes stacked
  into one structured grid, with the layers between boxes hidden: contour and
  slice of AMR-Wind in 1.0 s and 22 ms.
- **Projection to points** needs no links at all: on a grid, the cells around a
  point are its neighbours by index, for any structured grid. That is 0.14 s
  against 6.6 s on AMR-Wind, and on a single 256^3 image 14 ms against 49 ms.
  Gradients at points go the same way.

### D7. Seams

**Recommendation: a box set over a hierarchy with ghost layers
(`ghost_cells(amr, n)`) treats the ghost cells as ghosts, and that is how
seams within a level are closed. Between levels, they stay.**

Projection to points box by box averages only a box's own cells, so neighbouring
boxes disagree on their shared points and a contour has hairline cracks along
box faces. With a layer of ghost cells from the siblings, they agree. Between
levels a box set cannot close them, since a filter over it sees cells, not the
coarse cells beside a fine box: that is an AMR algorithm's job (D8).

**Within a level, projection reads across box faces instead of a ghost layer.**
Projection to points needs only the cells on the other side of a box face, and
the level's bins (D8) find the box holding any cell index. So projection reads a
neighbouring box's cells in place, with no ghost layer and no copy. Measured on
AMR-Wind (prototype, `examples/amr_box_set/faces_vs_ghosts.py`):
- **Time:** 0.77 s, against 4.19 s for `ghost_cells(amr, 1)` (3.56 s) followed by
  the projection.
- **Equal where it should be:** the 202,066,552 points whose cells all lie in
  their level match the ghost layer's projection bit for bit, since the cells are
  summed in the same order.
- **Different where intended:** the 3,527,702 points at coarse-fine faces differ,
  because the ghost layer holds coarse values there and this reads none. Between
  levels is D8's job either way.
- **What it fixes:** box by box, 40,124,740 points (20%) take other values, the
  seams.

Ghost layers stay for what needs more than one layer of cells (finite
differences of higher order).

### D8. What the box set offers AMR's own algorithms

**Recommendation: the box set's tables are public to `tack.dataset`'s AMR
algorithms, and a new AMR algorithm is written on them rather than on its own.**

What a box set holds is what those algorithms need: each box's level,
cell-index box, origin and spacing, and the starts of its cells and points in
the joined arrays; each level's lattice and the bins of its boxes
(`amr._box_bins`), which find the box holding an index; and the joined fields
and marks. `probe`'s search ([#548](https://github.com/Kitware/tack/pull/548))
builds its own copy of these today, and the ghost fills theirs
(`amr_ghosts._LevelBoxes`); once the box set exists they read its tables.

**Volume rendering** ([#554](https://github.com/Kitware/tack/pull/554),
`tack.rendering`, with the octree marcher of
[#517](https://github.com/Kitware/tack/pull/517) to follow): its `AMRRenderer`
builds its own copy of these tables (each level's bins of boxes, to find the box
holding a cell) before laying the values out as bricks for its march. Once the
box set exists it reads D8's tables for that. The bricks stay its own, a layout
for sampling, not a mesh.

**Crack-free isosurfaces across levels** is the first algorithm to write on
it, in a plan of its own: a contour that meets where levels do, from the coarse
and fine cells on both sides of a level's boundary (VTK's
`vtkAMRDualContour` is one way, over the dual grid of cell centres). It is not a
filter over a box set: it needs the nesting, which the box set's tables give
it.

### D9. Across ranks

**Recommendation: a rank's box set holds the rank's own boxes. Filters that work
a cell or a point at a time need no communication; new geometry is one dataset a
rank, as a `PartitionedDataSet` over the hierarchy's `world`; reductions
(`integrate`, `statistics`) go through `world`; the ghost fill (D7) is an
exchange through `tack.communication`; and D8's tables are global, from every
rank's boxes, which `AMRDataSet` already gathers.**

- A set's ids are its rank's own. Where an algorithm needs global ids, they are
  the hierarchy's global box order and the gathered counts, as `AMRDataSet`'s
  own boxes are numbered.
- **The partition matters more than the code.** The crack-free prototype's dual
  mesh over ranks takes a halo of the boxes touching a rank's own (found by one
  `_box_pairs` search). On AMR-Wind, with 8 cores in all, it took 1.32 s on one
  rank. With the boxes dealt in the plotfile's file order, which clumps levels
  on ranks so that a rank's halo is most of the hierarchy, it took 2.19 s on 2
  ranks and 5.44 s on 4. Dealt by slabs of space balanced by cells, as AMReX
  deals them, it took 1.09 s on both, with the same 27,176,964 triangles every
  time. The box set does not choose the partition, but what exchanges (D7, D8)
  is measured on both deals, and the readers say which deal they give.

## Not in this plan

- **Building the per-box datasets lazily.** After this plan, the conversion
  from VTK (1.8 s) is most of a plotfile-to-surface run, and most of that is
  Tack making a `DataSet` per box. A hierarchy built from a box table, its boxes
  made on first access, is the next step; the box set is built from the same
  table, so it does not need them.
- **The VTK round trip.** Writing a field back to a `vtkOverlappingAMR` makes
  15,598 VTK blocks (about 3.5 s). That needs bulk calls in VTK, to be
  designed with VTK's AMR maintainers.
- **Pointer tables** for per-box storage (D4): **the next plan after this one.**
  In situ (Catalyst with AMReX) is a main consumer of AMR, and there joining the
  FABs is one copy a step, which on a GPU doubles the field's memory.
- **Crack-free contours across levels** (D8), in a plan of their own;
  regridding; periodic domains.

## Validation

- **Equal to box by box:** for every filter on the list, its output over a box
  set equals the per-box outputs concatenated in box order, bit for bit, on the
  test hierarchies (2D and 3D, hidden cells, several box shapes), over VTK's
  Gaussian pulse and on every device. The order traps (D5) are compared up to
  the permutation they make, and documented.
- **AMR-Wind:** each step reports the table above for the filters it adds, on
  the CPU and Metal, and on CUDA, HIP and Level Zero when they are measured.
- **Across ranks:** under `mpiexec -n 3`, including a rank with no boxes, every
  filter on the list gives what one process gives, and the reductions the same
  values (D9).
- **Nothing else changes:** a dataset that is not a box set takes the same
  paths and gives the same bits as before.

## Order

Each step a pull request:

1. **The box set:** `BoxSetTopology` with groups by box shape, views, implicit
   positions, the joined fields and marks; `AMRDataSet` giving one. Three
   filters that batch unchanged on the list (threshold, magnitude,
   cell_centers), each checked against box by box. Others refuse a hierarchy by
   name.
2. **Outputs (D3):** fields back onto the hierarchy; new geometry as one
   dataset, with each cell's level on request (`level_field=True`). `level=`
   for one level.
3. **Projection to points** over a box set (D6).
4. **Flying edges** over a box set: contour and slice (D6). Then plotfile to
   surface is measured against the prototype's 3 s.
5. **The rest of the unchanged and derived-structure filters**, a few at a
   time, each measured against box by box (D5).
6. **Tack's VTK filters** take the box set for a `vtkOverlappingAMR`: one
   output where VTK gives one.
7. **Seams within a level** (D7): projection reading across box faces; ghost
   layers, exchanged across ranks (D9), for what needs more than one layer; and
   the remaining refactors (finite differences).
8. **AMR's own algorithms on the box set's tables** (D8): `probe`'s search and
   the ghost fills read them instead of their own copies. Then the plan for
   crack-free isosurfaces.
