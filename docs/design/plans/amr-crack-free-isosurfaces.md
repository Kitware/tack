# Crack-free isosurfaces of AMR hierarchies

**Status: proposed.** Issue [#557](https://github.com/Kitware/tack/issues/557),
2026-12-08.

## Summary

A contour of an AMR hierarchy's cell data cracks today. Each box is contoured on
its own, from cell values averaged to the box's points, so neighbouring boxes
disagree on the points they share, and two levels share no points at all. Ghost
layers close the seams within a level ([#549](https://github.com/Kitware/tack/pull/549)
D7), but nothing closes them between levels.

This plan makes `contour` of a hierarchy's cell field watertight, by Wald's
degenerate dual cells (2020).
- **The points:** the cells' centres, carrying the values exactly.
- **The dual cells:** a hexahedron for each corner of the cells. Where levels
  meet, its corners snap to the centre of the finest cell holding them, which
  collapses some of them.
- **The rules:** three integer rules make every dual cell come out exactly once.
- **The contour:** marching cubes contours the result.

It needs no ghost cells, no interpolated values and no case tables of its own. It
handles any level jump, any ratio and holes, and it runs a thread per cell.

A prototype gives closed surfaces on every test hierarchy. On AMR-Wind it builds
the dual mesh in 1.3 to 2.0 s on the CPU, where VTK's `vtkAMRContourFilter` had not
finished after an hour. Over MPI ranks it gives the single process's triangles.

The decisions are the method (D1), what the user calls (D2), how the dual cells are
made (D3), the domain's boundary (D4), the tables it reads (D5), and what it does
across ranks (D6).

## Where things stand

- **`contour` of an `AMRDataSet`** is not on #549's list yet. Box by box, a
  contour of a cell field averaged to points leaves 30 to 113 open edges on the
  test hierarchies, and a box set (#549) leaves the same cracks between levels.
  Contours of point data keep their cracks between levels: that was decided for
  #549, since such data is continuous only where its producer made it so.
- **VTK** has `vtkAMRContourFilter` (2026-06, distributed 2026-10-29), built on
  `vtkAMRInterfaceFilter`. Each coarse cell beside a finer one is split into
  pyramids and tetrahedra, whose face and cell centres are Shepard-interpolated.
  It needs point data that agrees across boxes, so cell data needs ghost cells and
  `vtkCellDataToPointData` first (14.1 s on AMR-Wind). It handles one level per
  voxel and edge, and builds its interface serially in C++ over blocks, with a
  point locator per interface cell.
- **Tack has the parts:**
  - The octree study's dual grid is the same construction. Its contour matches
    `vtkHyperTreeGridContour` polygon for polygon, with no open edge.
  - [#548](https://github.com/Kitware/tack/pull/548)'s level-lattice search is
    Wald's `snap`, with bins in place of binary searches.
  - [#401](https://github.com/Kitware/tack/pull/401)'s flying edges contours a
    box's cell-centred image.
  - The marks say which cells are not leaves (`REFINEDCELL`) and which are holes
    (`HIDDENCELL`).

### The methods compared

| Method | Values | Ghost cells | Level jumps, ratio | Parallel |
|---|---|---|---|---|
| Stitch cells (Weber et al. 2001; in VisIt, 2012) | exact, plus a centroid | one layer | one level; a parent cell around every child box | per box |
| ParaView's `vtkAMRDualContour` | exact | one layer, from coarse | ratio 2, one level, one block size | per block |
| VTK's interface layer (2026) | point data, Shepard centres | for the point data | one level per voxel and edge | per block, serial within a rank |
| **Degenerate duals (Wald 2020)** | **exact** | **no** | **any jump and ratio, holes** | **a thread per dual cell** |
| Tent functions (ExaBricks; Tack's volume renderer) | a weighted mean, not interpolating | no | any | per sample, ray marched |

AMR-Wind and AMReX data have level jumps, ratios other than 2 and boxes of many
sizes, which rule out the stitch cells and ParaView's dual contour as they stand.

### A prototype (2026-12-07)

Branch `study/amr-crack-free` (31b039a6) holds `algorithms/_amr_dual.py`, with
`dual_grid(amr, fields, crossing)`.

| Hierarchy | Dual mesh contour | Box by box | `vtkAMRContourFilter` |
|---|---|---|---|
| Three levels, a 2-level jump, sphere r = 1.4 | 162 triangles, **0 open edges** | 62 open | |
| Ratio 4, sphere r = 1.6 | 794 triangles, **0 open** | 113 open | |
| Three levels, 5% of cells hidden | open only around the holes (24) | 62 open | |
| VTK's Gaussian pulse (moved inside the domain) | 150 triangles, **0 open**, area 4.73 | 30 open | 414 triangles, 0 open, area 5.02 |

The areas differ from VTK's by 6%, since VTK contours averaged point values and
Shepard centres, and the dual mesh the cell values themselves.

**On AMR-Wind** (`plt255900`: 5 levels, 15,598 boxes, 183M cells; `mag_vorticity`
at 0.5; M1 Max):

| | Tack, CPU (8 threads, f64) | Tack, Metal (f32) | VTK |
|---|---:|---:|---:|
| Preparation | `vtk_to_dataset` 2.5 s | 1.9 s | `vtkCellDataToPointData` 14.1 s |
| Dual mesh (crossed cells) | **1.3 to 2.0 s** | **2.9 s** | not finished after 1 h |
| Contour of it | 0.6 to 1.0 s | 0.85 to 1.2 s | |
| Output | 13,181,155 dual cells, 27,176,964 triangles | the same | |

Every optimization gave the same counts. They took the dual mesh from 13 s to under
2 s on the CPU and from 7.8 s to 2.9 s on Metal:
- only the dual cells the value crosses;
- a cell inside its box makes only its eighth dual cell, from 8 loads;
- corners in the leaf's own box read there, unsnapped;
- snapping from the leaf's own level, with the last box found tried first;
- a row of a box a thread on the CPU, and a 2D launch with 32-bit indices on GPUs.

Peak memory on the CPU is 16.5 GiB. About 4.4 GiB of it is every cell's centre,
of which the contour reads 14M.

**Over ranks** (`examples/amr_dual/amrwind_mpi.py`, Open MPI, 8 cores in all): every
run gives the single process's 13,181,155 dual cells and 27,176,964 triangles.

| Ranks × threads | Boxes dealt in the plotfile's file order | Dealt by slabs of space |
|---|---:|---:|
| 1 × 8 | 1.32 s | 1.32 s |
| 2 × 4 | 2.19 s | 1.09 s |
| 4 × 2 | 5.44 s | 1.09 s |

File order clumps levels on ranks, so a rank's halo is most of the hierarchy (D6).

## Decisions

### D1. Wald's degenerate dual cells

**Recommendation: the dual mesh of Wald 2020. Its points are the cells' centres
with their values exactly. Each leaf's eight dual hexahedra have their corners
snapped to the centre of the finest leaf holding them, in integers (halves of the
finest cell). Three rules decide which dual cell emits each shape.**

The rules, for a dual cell of a leaf:
1. A corner that snaps to no leaf (outside the domain, or a hole) emits nothing.
2. A corner that snaps to a finer level leaves the shape to that level.
3. A corner that snaps to a lower leaf of the same level leaves the shape to that
   leaf's dual cell. "Lower" is by the cells' index on their level's lattice, (k, then
   j, then i), which every rank computes alike, never by a box id or a place in a
   rank's arrays. That is what lets each rank emit its own leaves' dual cells with no
   coordination (D6). The prototype compares exactly this.

The shapes are hexahedra with repeated corners (wedges, pyramids, tetrahedra,
degenerate ones), and `contour` takes them as they are. The surface is watertight
because neighbouring cells build their shared dual faces from the same snapped
corners.

**Cell data as samples at the centres.** AMReX and AMR-Wind write finite-volume
cell averages; the dual mesh reads them as point samples at the cells' centres,
which agree with the averages to second order. That is the same stand
[#513](https://github.com/Kitware/tack/pull/513) D4 takes, where `"multilinear"`
refuses `kind="average"`: the dual contour interpolates the values as given and
does not reconstruct from averages.

Other ways considered:
- **VTK's interface layer**, and Tack running `vtkAMRContourFilter`'s construction:
  point data and its ghost cells first, and the one-level limits.
- **Stitch cells:** a parent cell around every child box, and one level.
- **Contouring the tent field** the volume renderer draws: it is not interpolating
  (the isovalue's surface is not where the data says), and it has no mesh to
  march.

### D2. What the user calls

**Recommendation: `contour(amr, field, value)` of a cell field is the dual mesh's
contour, watertight, by default. `dual_grid(amr, fields=None)` is public too, the
dual mesh as an unstructured `DataSet` (points at the cells' centres, the fields
as point data), for any filter to take.**

- `contour` builds the dual cells the value crosses only (`crossing=`), as the
  prototype does, and contours those.
- A point field goes through #549's box set: point data keeps its cracks between
  levels.
- `dual_grid` without `crossing` makes every dual cell: what a clip or a slice of
  the dual mesh needs. On AMR-Wind that is all 183M cells' worth.

### D3. How the dual cells are made

**Recommendation: as the prototype makes them.**
- **One kernel, two passes:** count each leaf's crossed dual cells, scan, write.
- **Corners in the leaf's own box** are read there.
- **Corners outside it** are snapped from the leaf's own level, trying the last box
  found, then coarser levels. Finer boxes nest in their level's boxes, so none can
  hold a corner its own level does not.
- **A cell one cell or more inside its box** makes only its eighth dual cell.

Then `contour`'s general path runs over the dual hexahedra.

**Crossings named by their cells, snapped only at exact values.** The general
`contour` snaps a crossing to an edge's end when it lies within half an ulp of the
end (`_end_hit`), so that every cell, and every piece, names it as the same point
at the same bits. Where a value sits that close to the level, a triangle can land
in a face two dual cells share, and both emit it. AMR-Wind at 0.5 (f32 positions
near 1,000 m, half an ulp about 6e-5 m) has values like 0.5000075:

| Its surface (27.2M triangles) | Snapping within half an ulp | Only at exact values |
|---|---:|---:|
| Open edges inside the domain | 0 | 0 |
| Non-manifold edges | 34 | 0 |
| Duplicate triangles (pairs, oppositely oriented) | 15 | 0 |
| Edges walked the same way twice | 68 | 0 |
| Zero-area triangles | 2 | 596 |
| Points at another's position | 0 | 311 |

No crack either way: every open edge is on the domain's boundary (D4). Snapping
only at exact values gives a manifold, consistently oriented surface; what it costs
is slivers, zero-area triangles and points at one position, which marching cubes
makes anywhere a value is close to the level. So the dual contour names each
crossing by the global ids of the two cells whose centres its edge joins, as
`octree_contour` does (a cell's global id is its box's and its place there, the same
on every rank), and snaps only where a value equals the level. Points then match
across cells and ranks by name, not by position; within one process, naming by
edge with exact snapping is what the table's right column measured. Removing the
coincident pairs after snapping was tried and is not enough: on AMR-Wind it left
13 non-manifold edges and 26 edges walked the same way twice.

Two refinements wait until they are measured against this:
- **Interiors by flying edges:** the dual cells inside a box are its cell-centred
  image's cells, and flying edges contours them without making them. The seams (a
  layer a cell thick around each box) would then be the only dual cells made, and
  each crossing would be named by the pair of cells whose centres its edge joins,
  as `octree_contour` does, so the two parts write a shared point once. The
  prototype's dual mesh is already 1.3 to 2 s of the 2 to 3 s, so this is worth
  doing only if it beats that.
- **Positions of the points used only:** the prototype computes every cell's
  centre (4.4 GiB on AMR-Wind) for 14M points the contour reads.

### D4. The domain's boundary

**Recommendation: the dual mesh stops half a cell inside the domain's faces, as
VTK's HyperTreeGrid dual does. Nothing is stretched to the faces.**

VTK's interface filter reaches the faces, and ParaView caps them by stretching
boundary duals with clamped values. Clamping invents values the data does not
have, and the half cell is half of a level 0 cell at most. A caller who needs
the surface closed at the domain's faces can clip it or cap it.

**Periodic axes close instead.** AMR-Wind's atmospheric boundary layer cases are
periodic in x and y, and there the half cell is a slot that shows when the domain
is tiled. Where the hierarchy knows an axis is periodic, snapping wraps a corner's
index across the face (modulo the level's extent), so the dual cells across it are
made and the seam closes; over ranks the halo includes the boxes a rank's boxes
touch through the wrap. A plotfile's header does not say which axes are periodic,
so it comes from the reader or the caller, and `AMRDataSet` has to hold it:
[#549](https://github.com/Kitware/tack/pull/549) lists periodic domains as later
work, so this is a step after both, in this plan's order (step 5).

### D5. The tables it reads

**Recommendation: the box set's tables ([#549](https://github.com/Kitware/tack/pull/549)
D8) once they exist; until then, the hierarchy tables `probe` builds (#548),
which are the same thing.** For each box they hold its level, its cell-index box,
and its image's origin and spacing; for each level, its lattice and the bins of
its boxes. Through #548's search those give the box holding any index.

### D6. Across ranks

**Recommendation:**
- **A halo:** each rank receives the boxes other ranks own that overlap one of its
  own boxes, grown by one cell of the box's level. These are the leaves its seam
  corners can snap to.
- **No request round:** the box lists are global (`AMRDataSet` gathers them), so
  every rank works out alone what it sends and what it receives, and one
  `tack.communication` exchange does it.
- **Emitting is local and exactly once:** each rank emits only its own leaves' dual
  cells. Rule 3 makes a dual cell's lowest leaf of its finest level emit it, so
  across ranks every dual cell comes out once, with no coordination.
- **The output** is one dataset a rank. The pieces meet along rank boundaries,
  each rank with its own copy of a crossing there, until merged (`merge_pieces`).

**The cost to watch is the partition, not the code.**
- **Finding the halo:** working out which boxes are needed by testing box pairs on
  the host took 2.9 to 5.5 s on every rank; one `_box_pairs` search takes 30 ms.
- **The deal:** with that fixed, the remaining cost over ranks is the halo's size.
  - **File order:** a deal that clumps levels on ranks makes a rank's halo most of
    the hierarchy, because a coarse box grown by a cell overlaps every finer box
    inside it.
  - **By space:** a deal like AMReX's keeps the halo a few boxes deep.

  The table above is that difference.
- **Whole boxes:** the halo sends whole boxes, not only the part snapping reads.
  Trimmed to the part of each box within a cell of the receiver's boxes, the same
  triangles come out with 30 to 75% fewer halo cells and 0.3 to 0.7 GiB less a rank
  (boxes dealt by space). But on one machine it is no faster: 1.14 to 1.20 s
  against 1.06 to 1.18 s. Building the gather on the host costs what the smaller
  exchange saves, through shared memory. Across nodes the smaller halo should
  count for more; that is measured in step 2 before trimming is kept. Dealt in file
  order, trimming by boxes barely helps, since a coarse box grown by a cell still
  meets every finer box inside it. Only a criterion by leaves would leave those
  out.

## Not in this plan

- **Point data:** its cracks between levels stay (#549).
- **The volume renderer's field.** The tent field `tack.rendering`'s
  `AMRRenderer` draws ([#554](https://github.com/Kitware/tack/pull/554)) equals
  the dual mesh's trilinear field within a level, but not where levels meet. There
  an isosurface and a volume rendering can differ by up to a cell. Moving the
  renderer to the dual mesh's field (as the 2023 "gridlets" work does) is a choice
  for `tack.rendering`.
- **Normals:** the dual field's gradient jumps across dual cells. `contour`'s
  usual normals apply; analytic ones are later work.
- **2D:** contour lines on quads with repeated corners, by the same rules, once 3D
  is in.
- **Octrees:** the same construction on `OctreeDataSet`, which the octree plan
  ([#517](https://github.com/Kitware/tack/pull/517)) takes up.

## Validation

- **Watertight and a manifold:** on VTK's Gaussian pulse, the test hierarchies
  (level jumps of 1 and 2, ratios 2 and 4) and AMR-Wind, every edge is in exactly
  two triangles, walked once each way (consistently oriented), and no triangle is
  repeated. Open edges only on the domain's boundary (D4) and around holes; zero-area
  triangles counted and reported (D3's slivers), not forbidden. The prototype's
  checks (`examples/amr_dual/dual_check.py`, `amrwind_surface_checks.py`) count each.
- **Inside a box:** the same triangles as flying edges on the box's cell-centred
  image.
- **Over 2 and 3 MPI ranks** (a rank with no boxes among the cases): the ranks'
  triangles together are the single process's, triangle for triangle. Each rank
  keeps its own copy of a crossing on a rank boundary, so the edge checks above run
  on the ranks' surfaces merged (`merge_pieces`, by the crossings' names), not on
  each rank's.
- **Against references:**
  - **Wald's CUDA code:** the same construction, so the same triangles, up to
    order.
  - **`vtkAMRContourFilter`:** another construction, so the areas close and both
    without open edges.
- **AMR-Wind's cost:** reported for each step on the CPU and Metal (and CUDA, HIP
  and Level Zero when measured), against VTK's.

## Order

Each step a pull request:

1. **`dual_grid(amr)` and `contour` of a cell field**: one process, every device,
   the tables of D5 and the rules of D1. Watertight on the test hierarchies and the
   pulse; AMR-Wind measured.
2. **Across ranks** (D6): the halo by `_box_pairs`, emission by rule 3, one dataset a
   rank. Checked against one process on 2 and 3 ranks; AMR-Wind measured under both
   deals.
3. **Memory and the refinements of D3**, each kept only if it measures faster or
   smaller: positions of used points only, interiors by flying edges.
4. **2D** contour lines, and the octree's dual mesh with #517.
5. **Periodic axes** (D4), once `AMRDataSet` holds them (#549).

## Sources

- Wald, "A Simple, General, and GPU Friendly Method for Computing Dual Mesh and
  Iso-Surfaces of AMR Data", 2020: [arXiv](https://arxiv.org/pdf/2004.08475),
  [code](https://github.com/ingowald/cudaAmrIsoSurfaceExtraction).
- Weber, Kreylos, Ligocki, Shalf, Hagen, Hamann, Joy, "Extraction of crack-free
  isosurfaces from adaptive mesh refinement data", VisSym 2001.
- Weber, Childs, Meredith, LDAV 2012 (stitch cells per box, in VisIt):
  [LBNL-5799E](https://vis.lbl.gov/archive/Publications/2012/LBNL-5799E.pdf).
- Wald, Zellmann, Usher, Morrical, Lang, Pascucci, "Ray Tracing Structured AMR Data
  Using ExaBricks", TVCG 2021: [arXiv](https://arxiv.org/pdf/2009.03076).
- Zellmann, Wu, Ma, Wald, EuroVis 2023 (gridlets on the dual mesh).
- VTK master `Filters/AMR/vtkAMRInterfaceFilter` and `vtkAMRContourFilter`;
  ParaView `vtkAMRDualContour`.
