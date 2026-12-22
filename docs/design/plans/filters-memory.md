# Filters' working memory: images, curvilinear grids and meshes

**Status: proposed.** Issue [#720](https://github.com/Kitware/tack/issues/720),
2026-12-17. The companion of the AMR filters' plan (`amr-filters-memory.md`, #718,
in review in #719) for the other kinds of data. It holds the rules both plans share
(D1), and owns the paths the kinds share, the kept-cells path among them. It builds
on the cut filters' plan ([cut-filters-memory.md](cut-filters-memory.md), #318).

## Summary

On three datasets, a filter needs up to 24 times the data while it runs:

- **gradients at the points:** 15.8 GB on a 2.0 GB mesh, for a 559 MB result;
- **face geometry:** 12.5 GB on a 655 MB image, for nothing kept but faces;
- **boundary faces:** 10.9 GB on the mesh, for nothing kept but faces.

Many leave as much again behind on the dataset when they return: a face filter
leaves 10.9 GB on the image and 12.9 GB on the mesh.

The causes:

- **Derived topology made in full and kept:** faces, edges, point links, cells
  regrouped by shape. On a structured grid none of it need exist, since every face,
  edge and corner of an image or a curvilinear grid is index arithmetic.
- **Point gradients:** every cell corner's gradient is stored before the corners are
  averaged.
- **Kept cells:** the path behind `extract_cells` and `threshold` is sized by every
  cell, as on a hierarchy (#718).

This plan holds every filter to D1 and fixes the shared paths, largest first (D2 to
D9). Where a filter's working memory is per cell and its output small, it works in
batches sized by the memory there is, and whole when it fits (D10).

## What was measured

| Kind | Data | Size | In memory |
|---|---|---|---|
| Image | A generated 320³ grid: a scalar, a vector and a scalar on the points | 32.8M points | 655 MB |
| Curvilinear | LANL's fire, `comp.out.25500_part.vts`, 450×450×76: ten point fields and velocity as a vector | 15.4M points | 985 MB |
| Mesh | DLR's M6 wing, `m6.vtu`: tetrahedra, prisms and pyramids, eight point fields and velocity as a vector | 46.9M cells, 15.5M points | 2,032 MB |

**Setup:** each filter ran in a process of its own, on the CPU of an M1 Max, at
`main` 04d9f425. VTK read the files. The scripts and their JSON are in
`studies/filter_memory/` on the study branch (`study/amr-memory`, on the fork).

**Columns:** each cell gives peak / output / left, in MB.

- **Peak:** what the call allocates beyond what was live before it (Tack's count).
- **Output:** the output's own memory, not counting views of its input.
- **Left:** what stays cached on the dataset after the output is dropped.

**Arguments:** derived from each dataset's own bounds and values.

- a plane through the centre for `clip` and `slice`;
- a sphere of 0.15 of the diagonal for the extracts;
- the mean plus a standard deviation for `contour`, and that to the maximum for
  `threshold` and `isovolume`;
- 1,000 seeds for advection, 100,000 points for `probe`, a 128³ grid for `voxelize`.

**Marks in the table:**

- "Refused" is a filter that does not take that kind. On the M6, `as_polyhedra`
  refuses 447,693 faces both of whose cells wind them the same way.
- "Not run" is `subdivide` of the M6, about 375M cells, and `ghost_cells` of it,
  which `split` cannot cut.

| Filter | Image | Curvilinear | M6 |
|---|---:|---:|---:|
| `gradients` (velocity, at the points) | 13,907 / 1,180 / 1,170 | 6,483 / 554 / 545 | 15,798 / 559 / 2,108 |
| `face_geometry` | 12,497 / <1 / 10,934 | 5,834 / <1 / 5,104 | 14,290 / <1 / 12,893 |
| `shrink` | 8,310 / 8,310 / <1 | 7,741 / 7,741 / <1 | 14,124 / 13,007 / 1,117 |
| `edge_lengths` | 4,292 / 392 / 3,900 | 2,002 / 184 / 1,819 | 13,955 / 295 / 4,495 |
| `face_centers` | 12,106 / 1,172 / 9,371 | 5,652 / 548 / 4,374 | 13,869 / 1,262 / 11,210 |
| `subdivide` | 13,516 / 2,087 / <1 | 6,793 / 1,469 / <1 | not run |
| `as_polyhedra` | 9,432 / 3,058 / 5,854 | 4,401 / 1,427 / 2,731 | refused |
| `boundary_faces` | 6,639 / <1 / 5,857 | 3,098 / <1 / 2,733 | 10,905 / <1 / 7,425 |
| `voxelize` | 420 / 51 / <1 | 3,197 / 117 / 1,056 | 7,380 / 100 / 3,377 |
| `advect` | <1 / <1 / <1 | 3,136 / <1 / 1,056 | 6,978 / <1 / 3,377 |
| `streamlines` | 7 / 4 / <1 | 3,136 / 2 / 1,056 | 6,978 / 3 / 3,377 |
| `extract_surface` | 6,639 / 12 / 5,894 | 3,098 / 28 / 2,766 | 3,416 / 12 / 1,140 |
| `tetrahedralize` | 5,454 / 2,597 / <1 | 2,540 / 1,210 / <1 | 4,424 / 1,466 / 1,117 |
| `connected_components` | 4,969 / 261 / <1 | 2,316 / 122 / <1 | 1,850 / 250 / <1 |
| `integrate` | 4,062 / <1 / 1,689 | 1,893 / <1 / 787 | 4,887 / <1 / 2,858 |
| `clip` | 1,525 / 1,130 / <1 | 504 / 380 / <1 | 3,605 / 2,167 / 1,117 |
| `mask` | 1,368 / 521 / <1 | 834 / 439 / <1 | 2,904 / 843 / 1,117 |
| `cell_quality` | 779 / 779 / <1 | 363 / 363 / <1 | 2,627 / 1,125 / 1,117 |
| `probe` | 5 / 4 / <1 | 489 / 7 / 363 | 2,624 / 6 / 2,242 |
| `cell_centers` | 390 / 390 / <1 | 181 / 181 / <1 | 2,252 / 563 / 1,117 |
| `threshold` | 1,172 / 347 / <1 | 451 / 79 / <1 | 2,088 / 88 / 1,117 |
| `extract_geometry` | 1,082 / 151 / <1 | 583 / 144 / <1 | 2,053 / <1 / 1,117 |
| `extract_cells` | 783 / <1 / <1 | 366 / <1 / <1 | 1,991 / <1 / 1,117 |
| `merge_points` | refused | refused | 1,922 / 1,798 / <1 |
| `values_at_centers` | 130 / 130 / <1 | 60 / 60 / <1 | 1,877 / 188 / 1,117 |
| `cell_geometry` | 519 / <1 / 519 | 242 / <1 / 242 | 1,867 / <1 / 1,867 |
| `isovolume` | 776 / 415 / <1 | 321 / 103 / <1 | 1,824 / 191 / 1,117 |
| `slice`, `slice_plane` | 11 / 6 / <1 | 30 / 18 / <1 | 1,751 / 19 / 1,117 |
| `contour` | 60 / 20 / <1 | 25 / 11 / <1 | 1,689 / 26 / 1,117 |
| `gradients` (at cells) | 390 / 390 / <1 | 181 / 181 / <1 | 1,689 / 563 / 1,117 |
| `project` (to cells) | 130 / 130 / <1 | 60 / 60 / <1 | 1,689 / 188 / 1,117 |
| `ghost_cells` (8 pieces) | 932 / 1,308 / <1 | 1,131 / 1,307 / <1 | not run |
| `split` (8 pieces) | 728 / 695 / <1 | 1,025 / 1,009 / <1 | refused |
| `flow_quantities` | 655 / 655 / <1 | 308 / 308 / <1 | 310 / 310 / <1 |
| `threshold_points` | 462 / 178 / <1 | 182 / 55 / <1 | 174 / 47 / <1 |
| `finite_differences` | 393 / 393 / <1 | 185 / 185 / <1 | refused |
| `warp`, `cross`, `cylindrical`, `spherical` | 393 / 393 / <1 | 185 / 185 / <1 | 186 / 186 / <1 |
| `statistics` | 393 / <1 / <1 | 185 / <1 / <1 | 186 / <1 / <1 |
| `mask_points` | 380 / 105 / <1 | 228 / 98 / <1 | 217 / 87 / <1 |
| `extract_points` | 348 / 76 / <1 | 229 / 100 / <1 | 125 / <1 / <1 |
| `transform` | <1 / <1 / <1 | 185 / 185 / <1 | 186 / 186 / <1 |
| `extract_extent` | 117 / 83 / <1 | 143 / 127 / <1 | refused |
| `dot`, `implicit_values`, `log_values`, `magnitude`, `point_elevation` | 131 / 131 / <1 | 62 / 62 / <1 | 62 / 62 / <1 |
| `entropy`, `cell_ids`, `point_ids` | <1 / <1 / <1 | <1 / <1 / <1 | <1 / <1 / <1 |

Where the output is the result, the peak is near the output, and those stand:
`shrink`, `clip`, `cell_quality`, `cell_centers`, `gradients` at cells and the
one-field filters.

## Where the large peaks and what is left go

Traced by allocation site (`TRACE=1`), in MB:

| Filter | Kind | The largest parts |
|---|---|---|
| `gradients` at points | Image | Every cell corner's 3×3 gradient, `_vector_point_gradients` (9,349). Point links made by sorting every corner, `corner_keys` and `bucket_order` (2 × 1,039), and kept (1,170) |
| `gradients` at points | M6 | The same corners (8,362). Cell geometry vectors (2,787). The cells regrouped by shape, `_gathered` (2 × 929) |
| `face_geometry` | Image | The faces derived explicitly, `_derive_structured` and `groups` (4 × 1,563), and kept: `_faces.rows`, `sides`, `side_face` and the face groups (10,934 in all) |
| `face_geometry` | M6 | The same, derived through buckets (4 × 1,683), kept (12,893) |
| `edge_lengths` | M6 | The edges derived and sorted, `_derive` and `sorted_key_order` (2 × 2,787, 4 × 1,394). Kept: `_edges.side_edge` and `side_sign` (2 × 1,394), and the shape groups (1,117) |
| `boundary_faces`, `extract_surface`, `as_polyhedra` | Image | The faces derived explicitly and kept (5,857) |
| `connected_components` | Image | Every cell's point list, `_cell_points` (2 × 2,078): eight ids a cell of an image |
| `integrate` | Image | Point weights through the point links (3 × 1,039), kept (1,170). Cell geometry kept on the geometry, `_mesh_kept` (519) |
| `contour`, `slice`, `threshold` and most filters | M6 | Cells sorted by shape, `argsort` (2 × 375) and `_type_counts`. Then their connectivity copied into explicit i64 rows per shape and kept, `topology._groups` (1,117) |
| `advect`, `streamlines`, `voxelize` | M6 | The locator: cell bins and their sort (4 × 1,075), and per-cell boxes, `lo` and `hi` (2 × 563). Kept: 2,231 of locator and 1,117 of shape groups |
| `probe` | M6 | The same per-cell boxes, and the shape groups |
| `subdivide` | Image | The refined cells' families, `_refined_family` (3 × 2,078, 2 × 1,039) and a sort (1,039), for a 2,087 MB output |
| `statistics` | Image | Three copies of the field, at `statistics.py:290` (3 × 131) |

## Decisions

### D1. The rules, for every filter

These are the AMR plan's D1, held by every filter of `tack.dataset`. The AMR plan
refers here.

1. **Sized by counts, never by bounds.** A filter that keeps some cells or points
   counts them first, in batches where a count per entity would itself be large (the
   cut filters' D3), and sizes everything after by the count.
2. **Read in place.** Values, connectivity and positions are read where they are,
   through views and implicit arrays. A structured grid's faces, edges and corners
   are computed from their indices, never stored.
3. **Only what is asked for costs memory before the output.** The field a filter
   works on is read. Fields carried to the output are read for the entities it keeps,
   when it writes them.
4. **The narrowest type that holds it:** u8 flags, i32 ids and offsets where the count
   fits (`id_dtype`), and the field's own precision.
5. **Nothing cached on the dataset but search structures.** Derived topology (faces,
   edges, point links, cells regrouped by shape) and derived geometry (cell measures)
   are made for a call and dropped.
   - **The exception:** a search structure (a cell locator, a box table) is kept,
     since advection, streamlines and probing are run again on the same data
     (berk, 2026-12-17). It must be sized by the mesh and counted by
     `tack.memory_info`, and one call must free it.

6. **Batched where the working memory would be large, whole where it fits.** A
   filter whose intermediates are per input cell, point or corner, and whose output is
   much smaller, works through the input in batches when the whole would not fit
   (D10). Its peak is then its output plus one batch, whatever the input's size.
   Where an intermediate can be avoided altogether (computed from indices, D2; summed
   in place, D5), that comes first: batching only bounds a cost that should not exist.

*Recommended.* Each step's pull request reruns `studies/filter_memory` (and
`studies/amr_memory` where a hierarchy's path is touched) for the filters it touches,
and reports their peaks and what they leave against this plan's tables.

### D2. A structured grid's topology is computed, not derived

**Today:** an image's or a curvilinear grid's faces are made explicit for every
filter that asks for faces (`_derive_structured`): rows, sides, and each face's place
in its cell. Its point links and its cells' point lists are made explicit too
(`connected_components`'s `_cell_points`). That is 5.9 to 10.9 GB on a 655 MB image.

*Recommended:* the structured topology answers face, edge, corner and neighbour
queries by index arithmetic, as implicit arrays (`tack.arrays`) its filters read
through, and stores none of them.
- **Boundary faces:** the faces of the box's sides.
- **A face's cells:** its index along the axis it is normal to.
- **A point's cells:** at most eight, by index.

Expected: `boundary_faces`, `extract_surface`, `face_geometry`, `as_polyhedra` and
`connected_components` on an image or a curvilinear grid near their outputs, and
nothing left.

### D3. A mesh's derived topology made by counts and not kept

**Today:** a mesh's faces and edges are derived through sorts of every face and edge
of every cell, i64 throughout, and kept: 12.9 GB of faces and 4.5 GB of edges on the
M6. So are its point links.

*Recommended:*
- **The narrowest types:** i32 ids, offsets and sort keys where the counts fit.
- **Sized by the faces and edges made,** not by every cell's.
- **Dropped after the call** (D1, rule 5), with rebuild times measured. If a pipeline
  is shown to rebuild the same structure often enough to matter, it becomes a search
  structure under the exception, held and freed as one.

**Done in #748:** narrow types, records freed before the kept tables, edges by
buckets, face groups as id lists, point links made per call. Faces and edges are
kept as search structures (rebuilding them cost the filters that read them 3-70x
their own work), freed by `release_faces()` and `release_edges()`. The M6's faces
are 4.5 GB kept (a 9.3 GB peak before), its edges 2.2 GB.

### D3b. Faces as a side map, as VTK's

**Today, after #748:** a mesh's faces are six tables, the mapping in both directions
and what can be computed from it. Per face: `rows` (a vec4 of point ids, padded,
16 bytes), `sides` (two cells and their local faces, 16 bytes) and `kinds`. Per cell
side: `side_face` (4 bytes), `side_slot` and `side_orientation` (a byte each). On the
M6's 200M cell sides and 100M faces that is 3.3 GB per face and 1.2 GB per side.

VTK's `vtkUnstructuredGridSideMap` (with `vtkSideData`, side data beside point and
cell data) stores only the mapping:
- a half-side, a (cell, local side) pair, is addressed by arithmetic,
  `CellSideOffsets[cell] + localSide`;
- stored: `HalfSideToSide`, a side id per half-side, and the inverse, each side's
  half-sides, the first its representative;
- computed: a side's points from the representative cell's template
  (`vtkCellTypeSides`), its cells from the inverse, a cell's orientation by whether
  it is the representative (VTK's templates are wound outward, so the other cell
  sees the side reversed);
- derived from `vtkUnstructuredGridSides` when nothing supplies a numbering, or
  authored (`SetSideIds()`, a reader's own ids); pinned once side data exists.

*Recommended:* `Faces` on the same scheme.
- **Stored:** `side_face` per half-side, and per face its half-sides (two, the
  second -1 on the boundary), a half-side id holding the cell and its local face.
- **Computed:** `rows`, `kinds`, `sides`, `side_slot` and `side_orientation`,
  through implicit arrays, as #729's grids and #672's box sets already read theirs,
  so the filters read them as they do today.
- **Numbering:** today's, unchanged, so face fields keep their meaning.
- **Edges of a 2D mesh** (its sides) the same way.

Expected on the M6: about 0.8 GB per half-side and 0.8 GB per face, about 1.6 GB kept
in place of 4.5, and a cheaper build. Tack's face fields and VTK's side data would
then share one scheme, so exchanging them is a mapping of half-side ids, or none
where the numbering is authored.

### D3c. Faces as twins: measured, not adopted

**After D3b (#755):** the faces keep 2.0 GB on the M6, more than the mesh's 1.35 GB
of geometry. 0.84 GB is `side_face` (a face id per half-side, 210M) and 0.84 GB
`half_sides` (two half-sides per face, 105M): the same relation stored both ways.
The rest is two bytes: `side_info` (0.21 GB) and `kinds` (0.11 GB).

*Proposed:* store one direction only, a **twin** per half-side: the half-side across
its face, -1 on the boundary (a mesh's half-edge "twin", here per cell face). 0.84
GB on the M6.
- **A face** is its side 0's half-side, the lower id of the two (one direction: no
  search to find side 1, it is the twin).
- **Dense face ids** for face fields: a face's id is the rank of its side 0 among the
  half-sides that are side 0 (a bit per half-side, 26 MB on the M6, and a count every
  256 bits, 3 MB). A half-side's face (`side_face`) is the rank of its own id or its
  twin's. A face's half-sides (`half_sides`) are a select on the bits: a search over
  the counts, then within 256 bits (or a sample of every 256th face's half-side, 1.6
  MB, and a scan).
- **Kept:** the twins, the bits and counts, `side_info` (orientation needs side 0's
  row, which another cell holds) and `kinds`: about 1.2 GB.
- **Numbering changes:** faces are numbered in the order of their side 0's cells,
  not today's. Face fields keep their meaning (a face's value is the same), but their
  order differs from main's, so bit-for-bit checks compare through the permutation,
  and anything that persisted face ids (none known) would need it.
- **Polyhedra** keep `face_points` and `polyhedral_sides` as in D3b.

*Costs to measure first:* every read of a face by id (its `rows`, its `sides`) goes
through a select instead of an array read: `face_geometry` and `face_centers` (0.70
and 0.83 s against 0.48 before D3b), `jump`, `net_flux` and `boundary_faces`; a
cell's faces (`side_face`) go through a rank. The build changes too (twins from the
matching, then the bits, a scan).

*Decided (2026-12-22): measured, not adopted; D3b stays.* The prototype is on the fork's
branch `study/faces-twins-720`, shaped cells only. Each form was checked face for face
against D3b through the permutation (rows, kinds, sides, slots, orientations, and every
face filter's output), bit for bit. Measured on the M6, warm:

| | D3b | Twins, sampled select | Twins, searched select | Twins, 2-byte select table |
|---|---|---|---|---|
| Faces kept | 2.00 GB | 1.21 GB | 1.21 GB | 1.42 GB |
| Build | 3.49 s | 4.05 s | 4.04 s | 4.01 s |
| `face_geometry` | 0.71 s | 2.94 s | 3.20 s | 0.76 s |
| `face_centers` | 0.84 s | 9.58 s | 9.93 s | 0.87 s |
| `boundary_faces` | 0.12 s | 0.48 s | 0.57 s | 0.12 s |
| `jump` | 2.98 s | 2.89 s | 2.85 s | 2.75 s |
| `net_flux` | 0.09 s | 0.16 s | 0.14 s | 0.15-0.18 s |

- **The plan's two select forms** save the most and are 3 to 13 times slower than D3b.
  A kernel reads a face's points one by one, and each read runs a select. A select
  built from loops is not merged by the compiler, so `face_centers` ran about ten a
  face.
- **A select in straight code** fixes that: every 256th face's half-side, plus a 2-byte
  distance a face (the M6's largest is 2,725, so a byte does not hold it). The filters
  are then within 1.07 times D3b's, except `net_flux`, at 1.6 to 1.9 times. But the
  table costs 0.21 GB, so it saves 0.58 GB, not 0.8.
- **Numbering:** every form numbers faces in their cells' order. 48 existing tests
  assume today's numbering, and face fields would come out in another order than
  before.

For 0.58 GB (under a third of the faces, and much less of a finite-volume dataset with
several face fields), a numbering change and a slower `net_flux` do not pay, so D3b
stays. Kept for whoever comes back to this: a half-side's rank in one load (a u64 per
32 half-sides, holding the bits and the side-0 count before them); a side-1
half-side's entry holding its face id, not its twin; a half-side's cell read with no
branch on its group (every group's view read, one kept by arithmetic), which took
`face_centers` from 1.39 to 0.87 s.

### D4. A mixed mesh's cells read in place by shape

**Today:** most filters on the M6 first sort its cells by shape (`argsort`, 750 MB).
They then copy each shape's connectivity into explicit i64 rows (`topology._groups`),
which stay on the topology: 1,117 MB, left by `contour`, `slice`, `threshold` and
`probe` alike.

*Recommended:*
- each shape's cells are found by a counting pass over the types (i32 ids by shape)
  and read in place through the cell offsets, without copying their connectivity;
- what is kept for later calls is at most the ids by shape (4 bytes a cell), under
  D1's exception, if it is shown to pay.

### D5. Point gradients accumulated, not stored by corner

**Today:** `_vector_point_gradients` stores every cell corner's 3×3 gradient (9.3 GB
on the image, 8.4 GB on the M6). It then averages them per point through point links
made by sorting every corner (2 GB).

*Recommended:* each point's average is accumulated directly, either per point over
its cells (through D2's arithmetic on a structured grid) or by cell with ordered
adds, as the point averages of `tack.algorithms.segmented` keep their sums the same
bits on every backend. Nothing per corner is stored.

Expected: the output and the point links' transient.

### D6. Kept cells counted first

This is the AMR plan's D2, owned here since every kind takes this path.
`_extract._keep_cells` sizes six arrays by every cell and point:
- 783 MB to 1,991 MB for 1,000 cells, on the image and the M6;
- 1,172 to 2,088 MB for `threshold`.

*Recommended:*
- hidden cells folded into the flag kernel;
- the kept cells counted in batches;
- their ids written once, and everything after sized by them;
- the points used flagged as u8.

**Done in #730:** counted by chunks of 256, flags read in place, a byte a cell and a
point. A 1,000-cell `extract_cells` of the 320³ image peaks at 67 MB, most of it
those two bytes for every input cell and point (about 65 MB).

**An explicit list of cell ids**, then, gets a path of its own; a predicate over all
cells (`threshold`, `mask`, a dense selection) keeps #730's.
- The given ids are sorted and made unique in source order, and hidden cells dropped.
- Only their connectivity is gathered, and the point ids it names are compacted in
  source order.
- The remap reads that sorted point list.

Its scratch then scales with the cells asked for and their corners, not with the
input, independently of D10's batches. *Checked against #730:* the 1,000-id image
case, unsorted and duplicate ids, and cells sharing points: the same output, a
smaller peak. Where a list is dense enough that the whole-input path is cheaper,
that one is used.

### D7. The locator: kept, sized, releasable

**Today:** the cell locator is 2.2 GB on the M6: per-cell boxes (`lo`, `hi`, 24 bytes
a cell) and cell bins. Building it peaks at 7 GB (four 1 GB arrays for the bins and
their sort). It stays on the topology, as D1's exception allows.

*Recommended:*
- the bins built by counting, i32 throughout;
- the per-cell boxes measured against computing a cell's box from its corners
  during the search, which is slower but stores nothing per cell;
- one call frees it, and `tack.memory_info` counts it.

### D8. Derived geometry: measures kept, corner weights not stored

**Today:** `cell_geometry` and `integrate` leave the cells' measures on the geometry
(`_mesh_kept`): 519 MB on the image, 1,867 MB on the M6. A structured grid's cell
measures are its spacing's product, or arithmetic on its corners.

*Decided (2026-12-22): measures and centroids stay kept.* A first implementation kept
nothing and computed measures in every call. Repeat calls then paid for them each time:
a cell integral on the M6 went from 0.057 to 0.68 s, and `cell_geometry`'s other
callers (`divergence`, `perot`, `statistics`' volume weights, `project`, the VTK
interop, the expression parser) 0.66 s more each. They are fields the size of the
problem, 16 bytes a cell, used across calls and across the time steps of a fixed mesh,
so `cell_geometry` keeps them with the mesh as before. What `integrate` stops storing
is the corner weights below.

**`integrate`'s point weights** are a separate whole-input cost, which stays after
measures and point links are computed. `_point_weights` allocates one weight for every
cell corner (`corners`) before reducing them to points: 1.04 GB in f32 for a scalar
integral of the 320³ image.
- On a uniform Q1 image, a point's weight follows from its owned top-dimensional cells
  and their equal corner shares, with nothing per corner.
- On other cells, each corner's quadrature contribution is computed where the
  reduction reads it, as D5 does for gradients (#733), or summed in partial sums.

*Checked:* a point field on an image with hidden cells and on a warped mesh, the peak,
and the time when many fields reuse the weights.

### D9. Output-sized filters counted in batches, later

`subdivide` (6.5 times its output on the image) and `tetrahedralize` (2.1) store
their families and maps for every cell before writing.

*Recommended:* count in batches (the cut filters' D3) once the steps above are done.
`statistics`' three copies of the field (D1, rule 3) go with it.

### D10. Batches sized by the memory there is (a shared helper)

Rule 6 needs one answer to "how many cells at once?", not one per filter.

*Recommended:* a helper in `tack.dataset` that plans a filter's batches from the
work's size and the bytes it needs per entity:
- **Whole when it fits.** A filter runs in one pass when its intermediates fit the
  memory there is: `tack.set_memory_budget`'s budget if one is set, else the device's
  free memory (`tack.memory_info().device_free`), less a margin. The usual case pays
  nothing: one batch, the same launches as today.
- **Batches when it does not,** each as large as fits and at least a size that keeps a
  GPU busy (millions of cells; measured per backend), processed in order. Results are
  then the same, bit for bit, as one pass: batches are ranges of the input, and the
  output is appended in their order.
- **Count, then write.** A batched filter counts each batch's output, sizes the output
  once, and writes each batch at its offset.
- **Spilling (#387) is complementary:** it moves arrays out once the device is full;
  batching keeps a filter from filling it.

Where each step batches:

| Step | Batched over | What a batch bounds |
|---|---|---|
| D9, `subdivide`, `tetrahedralize` | ranges of cells | the families and maps written for every cell |
| D3, a mesh's faces and edges | ranges of a face's or edge's smallest point | the keys and their sort (both cells of a face see the same key, so a face is matched within one batch) |
| D7, the locator's build | ranges of cells | the bins' counting and sort |
| The AMR plan's clip, isovolume, contour | groups of boxes | the per-cell working arrays (a hierarchy is already in batches) |

Not batched: D2 and D5, which remove their intermediates instead, D4 and D8,
which store nothing per cell once done, and D6, whose cells are counted by chunks of
256 and leave a byte a cell and a point (#730): nothing per cell is left to batch.

The helper comes with the first step that needs it, and is held to its tests: a
filter run with a small budget gives the same output, bit for bit, as without one,
and its peak stays under the budget.

## Not in this plan

- **The ghost marks:** a byte a cell and a point (#715, closed).
- **Volume rendering:** the unstructured volume plan's D13 (#701).
- **The hierarchy's own paths:** the AMR plan (#718).

## Validation

- **Outputs:** each step's outputs are the same as before, bit for bit where the
  arithmetic is unchanged, and within the tests' tolerances where sums are reordered
  (D5, D8).
- **Peaks:** each step reports `studies/filter_memory` for the filters it touches.
- **Batches:** a batched filter gives the same output, bit for bit, under a small
  budget (`tack.set_memory_budget`) as without one, and stays under it.
- **GPUs:** steps that change kernels run on CUDA, HIP, Level Zero and Metal.

## Order

1. D2, a structured grid's topology computed: the largest and the simplest.
2. D6, kept cells, shared with the AMR plan.
3. D4, a mixed mesh's cells in place: almost every filter on a mesh.
4. D5, point gradients.
5. D3, a mesh's derived topology, with D10's batch helper if its keys still need it.
   D3b, faces as a side map, after it.
   D3c, faces as twins: prototyped and measured, not adopted (D3b stays).
6. D7, the locator.
7. D8, derived geometry: corner weights not stored; measures kept.
8. D9.
