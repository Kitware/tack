# Clip and isovolume of structured grids by their edges

**Status: done.** Issue [#573](https://github.com/Kitware/tack/issues/573), 2026-12-09.

Steps 2 and 3 are one pull request, by another route than D3 and D4 propose: each point owns four slots (itself, then its crossings along +x, +y and +z), each cell records the slots it uses in a private mask as it writes its pieces, and each point gathers the adjacent masks before a scan numbers its slots. That gives the general path's output in its order, which D2 did not ask for, and takes a box set's boxes as they are, so D6 (`appended` of any shapes) is not needed. Isovolume's first clip took it (D5), and then the ternary path was done too, as below.

**The ternary isovolume (D5), by another route than a table of three-state
cases.** A cell's part of the range is one clip's when its corners allow: every
corner clear below the upper end, and the upper clip keeps the lower one's pieces
whole; every corner at or above the lower end, and the lower clip keeps the cell
whole. One structured pass clips each cell at the end its corners say, through
both ends' tables, and a slot's crossing is at the upper end where both its edge's
ends are at or above the lower one. Only cells that cross the whole range (or come
within a millionth's margin of the upper end, or hold a NaN) are clipped twice:
their lower-end pieces go through the general path at the upper end, and its
crossings on grid edges become the slots the first pass made there. The output is
the two clips' cell for cell and bit for bit, in another order. 384³ image, warm,
on a 16-thread Xeon and its RTX 4060 Ti:

| | clip | isovolume, two clips | one pass |
|---|---:|---:|---:|
| CPU, range [-0.3, 0.6] | 1126 ms | 3035 ms | 828 ms |
| CPU, range [0.1, 0.15] | 911 ms | 2368 ms | 533 ms |
| CUDA, range [-0.3, 0.6] | 102 ms | 264 ms | 86 ms |
| CUDA, range [0.1, 0.15] | 89 ms | 197 ms | 56 ms |

Where most cells cross the whole range (a 256³ field of lognormal noise over a
smooth one, the range from its 90th to its 99th percentile; 5.7M of the first
pass's 19.5M cells clipped again) the one pass is about the two clips' time: 1161
against 1325 ms on the CPU, 126 against 136 ms on CUDA.

AMR-Wind's box set (183M cells, `mag_vorticity` projected to the points, read by
`tack.io.amrex`), M1 Max, warm: between the field's 90th and 99th percentiles,
1.40 s against the two clips' 1.98 (clip alone 0.93), 1.2M of the first pass's
64M cells clipped again. What remains is the second stage's passes over all the
first pass's cells and points (copying the cells that stay, a second carry), and
its peak memory, which holds the first pass's output and the joined one at once,
as the two clips hold theirs: between the 50th and 90th percentiles (167M cells,
64-bit connectivity) both ran into swap, 10.0 s against 21.8. Writing the cut
cells' pieces last, so the joined output reuses the first pass's arrays, would
remove both.

The implementation that gathers cell masks was checked on all five levels of
AMR-Wind’s `plt255900`. Clipping projected `mag_vorticity` at 0.5 produced
27,754,283 points and 42,862,216 cells. Point positions, cell types, offsets
and connectivity matched the general path byte for byte. With three CPU
threads, the warm clip took 2.13 s through the structured path and 3.32 s
through the general path.

## Summary

`contour` of a structured grid has its own path, flying edges
([#316](https://github.com/Kitware/tack/issues/316)). It classifies each point
once, numbers each crossing by its edge's index with a scan, and skips the rows
it cannot cut. `clip` and `isovolume` of the same grid take the general path:
each cell reads its eight corners and walks the case tables, and new points are
merged by sorting their edges' keys. On AMR-Wind's box set (183M cells), contour
takes 0.9 s, clip 1.6 s and isovolume 2.5 s.

This plan gives clip a structured path. Points are classified once, crossings
are numbered by edge index, cells are counted and written row by row, and rows
with nothing to cut are skipped. The output is the general path's up to the
order of points and cells. It covers images, rectilinear and curvilinear grids,
masked grids, and AMR box sets through their stacked groups.

## Where things stand

AMR-Wind's `plt255900` (5 levels, 15,598 boxes, 183M cells), `mag_vorticity`
projected to the points across box faces
([#568](https://github.com/Kitware/tack/pull/568)), clip at 0.5: 42,862,216
cells and 27,754,283 points kept. CPU of an M1 Max, warm, with
[#571](https://github.com/Kitware/tack/pull/571) and
[#572](https://github.com/Kitware/tack/pull/572).

| Clip's kernels | Time |
|---|---:|
| `_clip_emit` (each cell's pieces written) | 408 ms |
| `_clip_counts` (each cell's case and counts) | 331 ms |
| `_number_points` (crossings merged by edge key) | 249 ms |
| `_sort_buckets`, `_resolve_points` (the merge's sort) | 147 ms |
| Scans and the rest | ~400 ms |
| **Total** | **1.6 s** |

`isovolume` is two clips, the second over the first's 43M cells: 2.5 s.

What did not help:
- **The general path over the stacked groups** (each group of same-shaped boxes
  as one structured grid, as contour takes them): 1.65 s against 1.6 s. Finding
  a cell's corners is not the cost.
- **Culling boxes by their value range.** No box lies wholly above 0.5, and 48%
  of the cells are in boxes wholly below it. Leaving those boxes' cells out
  saved 120 ms of the two cell passes, and the ranges cost 80 ms. A culled cell
  still costs its pass.
- **Checking a cell's marks before reading its values** (on #572's branch)
  helps refined cells (12% here). It's kept, and it's small.

The costs a structured path removes are the eight reads per cell of what is a
point's value, the sort that merges crossings, and the passes over cells in rows
that make nothing.

## Decisions

### D1. Where the structured path applies

**Recommendation: in `clip`, for a `StructuredTopology` of hexahedra (3D) or
quads (2D) clipped by order-1 point data or an implicit function, `exact` or
not; anything else takes the general path as today.**

- **Taken:** images, rectilinear and curvilinear grids, masked grids (hidden and
  refined cells left out in place), and an AMR box set through its groups
  stacked into structured grids (`box_set.by_groups`, as contour and slice take
  them).
- **General path, unchanged:** subdivision, a tolerance, `L2` fields, higher
  orders, polyhedra, mixed and unstructured cells.

### D2. The same output as the general path, up to order

**Recommendation: every kept cell's corners, its carried values and its
points' positions equal the general path's bit for bit; only the order of
points and cells may differ.**

- **Same tables:** the case tables are the general path's (VisIt's, by way of
  VTK and Viskores), and so are the snapping tables with `exact=True`.
- **Same crossings:** each crossing is computed on its edge from the same end,
  with the same formulas (`edge_crossing`, `_end_hit`), so its position and
  values are the general path's. Flying edges does the same for contour.
- **Tested:** by cells compared by their corners and carried values, as
  contour's flying edges is tested against its general path. That covers
  images, rectilinear and curvilinear grids, masked grids, NaN values, values
  landing exactly on points, and box sets against box by box.

### D3. Points numbered by index

**Recommendation: no keys and no sort. Kept points are numbered by a scan of
per-point flags, crossings by per-edge flags scanned row by row (three edges a
point, +x, +y and +z, as flying edges does), and centroid points by a scan over
the cells that need one.**

- **Kept points:** a point is kept when it lies on the kept side and some
  visible cell uses it.
- **Crossings:** an edge's crossing is flagged once by its owner point. A cell
  finds the numbers of its edges' crossings from its corners' rows, with no
  table per point.
- **Centroid points:** some hexahedron cases add a point in the middle of the
  cell. They're numbered per cell, after the others.

### D4. Cells counted and written row by row

**Recommendation: each row of cells counts its pieces by case, a scan gives
each row its start, and one pass writes them. A row whose points are all on
the dropped side, or all hidden, is skipped from its points' flags.**

- **Like flying edges' triangles pass:** the row walks along x with running
  counts for the four rows of points around it.
- **The cost floor:** the output has to be written either way, 43M cells and
  28M points here. Contour writes 22M triangles in 0.9 s, so clip by this path
  should land near 0.6 to 0.9 s.

### D5. Isovolume

**Recommendation: the first of its two clips takes the structured path, and the
second stays general over the first's output. A ternary path (below, in, above
a range, in one pass) only if that is not enough.**

- **Why the second can't be structured:** the first clip's output is
  unstructured.
- **What it saves:** the first clip is the one over every cell; the second
  works on the 43M kept cells. Expected about 1.5 s on AMR-Wind, against 2.5.
- **The ternary path:** VTK and Viskores clip twice too, and a table of
  three-state cases (3^8 for a hexahedron) is a large piece of work. Decided
  later, on the measurement.

### D6. Joining a box set's groups

**Recommendation: `box_set.appended` joins datasets of any cell shapes: types,
offsets and connectivity, shifted.** Today it joins one shape (contour's
triangles, slice's) and refuses others (#572). Clip's pieces are hexahedra,
wedges, pyramids and tetrahedra.

### D7. Devices

**Recommendation: the same passes on every backend, a row a thread, as flying
edges runs.** Metal has no f64, so it takes f32 values as the general path
does.

## Not in this plan

- Subdivision, tolerances, `L2` and higher-order fields, polyhedra.
- A ternary isovolume (D5), unless the measurement asks for it.
- Threshold. It keeps whole cells, has no crossings to merge, and is 0.43 s on
  the same box set.

## Validation

- **Against the general path:** D2's tests on every kind of grid, on the CPU
  and on Metal, and on CUDA and HIP when the work is done.
- **Box sets:** clip and isovolume of a hierarchy against box by box, by
  corners, as #571's tests do now.
- **Timings:** AMR-Wind's box set, and a 512³ image (one grid, no boxes), each
  against the general path, on the CPU, Metal and a CUDA GPU.

## Order

Each step a pull request:

1. **`appended` for any cell shapes** (D6). Small, and useful on its own.
2. **Structured clip of 3D grids** (D1 to D4, D7): images, rectilinear and
   curvilinear grids, masked grids.
3. **2D grids (sheets) and box sets** through their stacked groups.
4. **Isovolume** (D5), measured; the ternary path decided then.
