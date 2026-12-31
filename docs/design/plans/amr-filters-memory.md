# AMR filters' working memory

**Status: proposed.** Issue [#718](https://github.com/Kitware/tack/issues/718),
2026-12-17. It applies the rules of the octree plan's D5 (#716) to the filters that
take an `AMRDataSet`, and builds on the cut filters' plan
([cut-filters-memory.md](cut-filters-memory.md), #318): its count of allocations
(D1) is how this was measured, and its batched counting (D3) is what several of the
steps here reuse.

## Summary

A filter over an AMR hierarchy should need little more than its output: on a
simulation's ranks the data hold most of the memory. Measured on AMR-Wind, a dozen
of them need 1 to 8 times the data while they run, for outputs of a few MB:

- **isovolume** of a sphere: 8.4 GB a rank for 47 MB;
- **the crack-free contour:** 2.4 GB for 6 MB;
- **`extract_cells`** of 1,000 cells: 1.3 GB.

The causes are the octree audit's (#716, D5):

- arrays sized by every cell or point, not by what is kept;
- inputs joined into copies, not read where they are;
- every field carried where one is asked for;
- i64 where i32 holds the count;
- caches left on the hierarchy.

This plan holds the filters over a hierarchy to six rules (D1), then fixes them
filter by filter, largest first (D2 to D13).

## What was measured

AMR-Wind `plt255900`, five levels, 183M cells, with velocity, temperature and
q_criterion as f32. It was read over 4 ranks by space, so a rank holds 1,017 MB:
the fields and the ghost marks.

**Setup:** an M1 Max, the CPU, 2 threads a rank. Each filter ran in a 4-rank
process of its own, at `main` 04d9f425. The scripts and their JSON are in
`studies/amr_memory/` on the study branch (`study/amr-memory`, on the fork).

**Not yet measured** (Jeff Lee's review):
- **Filters that merged after 04d9f425:** `connected_components` of a hierarchy (#639,
  #670) and the flux filters (`upwind_flux`, the reflux, #672 and #676). `upwind_flux`
  builds a grown box set on every call, which falls under the same rules as D5. They
  join the table at the first step's rerun.
- **A GPU:** the figures are the CPU's. On a discrete GPU the device's memory is the
  tighter limit, so the steps' reruns include CUDA (Validation).

**Columns,** each per rank, the largest over the ranks:

- **Peak:** what the call allocates beyond what was live before it (Tack's count,
  `tack.memory_info`).
- **Output:** the output's own memory, not counting views of its input.
- **Left on the hierarchy:** what the filter left cached on the `AMRDataSet` after
  its output was dropped, every NumPy and Tack array reached from it.

All figures are in MB.

| Filter | Peak | Output | Left on the hierarchy | Time |
|---|---:|---:|---:|---:|
| `tetrahedralize` | 15,118 | 10,710 | 1 | 14.2 s |
| `isovolume` | 8,407 | 47 | 1 | 9.1 s |
| `subdivide` | 6,578 | 3,289 | <1 | 19.6 s |
| `ghost_cells` | 3,184 | 2,673 | 18 | 4.8 s |
| `finite_differences` | 2,909 | 550 | 20 | 5.6 s |
| `contour` | 2,369 | 6 | 18 | 2.2 s |
| `mask` | 2,087 | 618 | 1 | 0.9 s |
| `clip` | 2,086 | 1,618 | 1 | 1.7 s |
| `average_down` | 1,903 | <1 | 18 | 3.8 s |
| `gradients` | 1,651 | 1,651 | <1 | 1.0 s |
| `extract_surface` | 1,378 | 7 | 20 | 2.6 s |
| `extract_geometry` | 1,374 | 25 | 1 | 0.8 s |
| `extract_cells` | 1,335 | <1 | 1 | 0.6 s |
| `threshold` | 1,154 | 3 | 1 | 0.7 s |
| `cell_quality` | 1,102 | 1,101 | 1 | 1.4 s |
| `integrate` | 964 | <1 | 1 | 0.9 s |
| `advect` | 937 | <1 | 54 | 2.6 s |
| `streamlines` | 937 | <1 | 54 | 2.7 s |
| `flow_quantities` | 917 | 917 | <1 | 0.6 s |
| `voxelize` | 771 | 21 | <1 | 87.6 s |
| `cell_geometry` | 735 | 734 | 1 | 0.6 s |
| `cell_centers` | 552 | 550 | 1 | 0.3 s |
| `cross` | 552 | 550 | 1 | 0.2 s |
| `mask_points` | 509 | 73 | 1 | 0.5 s |
| `entropy` | 468 | <1 | <1 | 0.4 s |
| `extract_points` | 419 | 7 | 1 | 0.5 s |
| `project` | 230 | 207 | 24 | 1.0 s |
| `point_elevation` | 209 | 207 | 1 | 0.4 s |
| `implicit_values` | 209 | 207 | 1 | 0.4 s |
| `log_values`, `values_at_centers`, `magnitude`, `dot` | 185 | 183 | 1 | 0.2-0.4 s |
| `probe` (100,000 points a rank) | 14 | 4 | <1 | 16.1 s |
| `update_ghosts` | 5 | <1 | <1 | 0.4 s |
| `slice`, `slice_plane` | 5 | 2 | 2 | 1.3 s |
| `box_set` | 1 | <1 | 1 | 0.3 s |
| `statistics` | <1 | <1 | <1 | 0.4 s |

**What the arguments were:**

- the contour at q_criterion = 5;
- the clip at a plane through the middle;
- the isovolume and the extracts inside a sphere of 300 m;
- the threshold at q_criterion ≥ 5;
- the masks with stride 10;
- the voxels a 128×104×64 grid;
- `advect` and `streamlines` from 250 seeds a rank;
- `gradients` and `flow_quantities` of velocity projected to the points.

**Not in question:** the box set every filter goes through reads the boxes in place
(1 MB of tables). Where the output is the size of the data, as for `cell_centers`,
`gradients` and the one-field filters, the peak is the output.

## Where the large peaks go

Traced by allocation site (`TRACE=1`: the allocations live at the peak, by the first
frame in `tack.dataset`):

| Filter | Peak | The largest parts |
|---|---:|---|
| `isovolume` | 8,407 | Every cell's explicit rows, `topology._gathered` (2,587 MB). Connectivity sized for every cell, `_clip_structured.structured_parts` (2,587). Carried fields sized by all points, `carry._like` (1,567). Point maps (718) |
| `contour` | 2,369 | Own values and the halo joined into new arrays, per field and the marks, `_amr_dual.joined` (1,381). The halo of every field, `_halo` (420). The dual mesh sized by all cells (526) |
| `ghost_cells` | 3,184 | Every field's grown arrays (1,173). Per-cell sources and parts (1,400) |
| `finite_differences` | 2,909 | The ghost layers of every field, for one (the same parts) |
| `mask` | 2,087 | Carried fields (469). The keep-cells path below (1,000) |
| `average_down` | 1,903 | Six i64 arrays an entry per fine cell, `amr_ghosts._down_parts` (6 × 307) |
| `extract_surface` | 1,378 | Fields copied per box (`carry._like`, 107 copies, 406). Per-box surfaces gathered (`_gathered`, 198) then appended (554) |
| `extract_geometry` | 1,374 | The implicit function's value per cell (205). The keep-cells path below (1,140) |
| `extract_cells`, `threshold` | 1,335, 1,154 | `_extract._keep_cells`, sized by every cell and point however few are kept: sizes, slots, starts (i32 and i64, 183 to 207 each) and `without_hidden`'s copy of the flags (183) |
| `integrate` | 964 | Every cell's geometry as vectors (550) and measures (2 × 183), to sum them |
| `advect`, `streamlines` | 937 | Halo sends of marks and values, `_amr_advection._ranges` (481). A joined copy of velocity, `_values` (448) |
| `voxelize` | 771 | A probe of every box, `probe._probe_pieces` (3,845 allocations, 338 MB), which is why it takes 88 s |
| `entropy` | 468 | Owned ids sized by every cell, three times (153 each) |
| `mask_points`, `extract_points` | 509, 419 | Flags and a compaction sized by every point (2 × 207) |

## Decisions

### D1. Six rules for filters over a hierarchy

Every filter that takes an `AMRDataSet` follows these rules, the octree plan's D5
with one more for the hierarchy's layout. They are the rules every filter holds to,
in the companion plan for images, curvilinear grids and meshes
(#721, issue #720, its D1; `filters-memory.md` once it merges):

1. **Sized by counts, never by bounds.** A filter that keeps some cells or points
   counts them first, in batches where a count per entity would itself be large (the
   cut filters' D3), and sizes everything after by the count.
2. **Read in place.** Box values are read where they are, through the box set's views
   or its tables (`box-set-tables.md`). A halo is read beside them, never
   concatenated with them into a copy.
3. **Only what is asked for costs memory before the output.** The field a filter
   works on is read. Fields carried to the output are read for the entities it keeps,
   when it writes them, not gathered beforehand.
4. **The narrowest type that holds it:** u8 flags, i32 ids and offsets where the count
   fits (`id_dtype`), and the field's own precision.
5. **Nothing cached on the hierarchy but search structures.** Derived topology and
   geometry are made for a call and dropped.
   - **The exception:** a search structure (advection's boxes and halo layout; a box
     table only where D11 keeps one, reused across calls) is kept, since advection,
     streamlines and probing are run again on the same data (berk, 2026-12-17). It
     must be sized by the hierarchy and counted by `tack.memory_info`, and one call
     must free it.

6. **Batched where the working memory would be large, whole where it fits.** A
   filter whose intermediates are per cell or point, and whose output is much
   smaller, works through the hierarchy in batches of boxes when the whole would not
   fit, sized by the companion plan's helper (its D10: whole when it fits the budget
   or the device's free memory, batches in order otherwise, the same output bit for
   bit). A hierarchy is in batches already, so a batch is a group of boxes. Reading
   in place (rule 2) comes first: batching only bounds a cost that should not exist.

*Recommended.* Each step's pull request reruns `studies/amr_memory` on AMR-Wind for
the filters it touches and reports their peaks against this plan's table.

### D2. Kept cells counted first (`extract_cells`, `threshold`, `mask`, `extract_geometry`)

*Moved:* every kind of data takes this path, so the companion plan owns it (#720, its
D6), and a hierarchy gets the fix with the rest. What follows is what it costs on a
hierarchy.

`_extract._keep_cells` sizes six arrays by every cell or point: the cells' sizes,
their slots and starts, the points used, their new ids, and `without_hidden`'s copy
of the flags. That is 1.0 to 1.1 GB on AMR-Wind for any selection, 1,000 cells
included.

*Recommended:*
- the hidden and refined cells folded into the flag kernel, with no copy;
- the kept cells counted in batches, so per-batch counts and a scan of them replace
  the per-cell slots;
- the kept cells' ids written once, and everything after sized by them;
- the points used flagged as u8, and the kept points counted the same way.

Expected: about the output, plus a byte a cell and a byte a point while the flags
live.

### D3. Clip and isovolume of a hierarchy, read as structured cells (`clip`, `isovolume`)

Clipping a hierarchy makes every box's cells explicit (`_gathered`: eight i64 ids
a cell, 2.6 GB). It then sizes the output's connectivity for every cell, not for the
cells the cut crosses or keeps, and copies the carried fields for every point.

*Recommended:*
- the structured clip (`structured-clip.md`) reads each box's cells by their
  (i, j, k) through the box set's views, as the contour does;
- the output is counted in batches of boxes before its connectivity is made, as the
  cut filters' D3 does for meshes, with the batches sized by rule 6's helper;
- the carried fields go through the kept-point map (the cut filters' D2).

Expected: isovolume of the sphere near its 47 MB output; the half-domain clip near
its 1.6 GB.

### D4. The crack-free contour reads its inputs in place

The dual mesh (`_amr_dual`) concatenates each box's own values with the halo into a
new array, per carried field and for the marks (1.4 GB). It fetches every field's
halo (420 MB), and makes its dual-cell arrays for every cell (526 MB).

*Recommended:*
- own values are read through the box set's views or tables, and the halo is held
  in arrays of its own, read beside them;
- the contoured field's halo is fetched first; carried fields' halos only for the
  halo cells next to dual cells the surface crosses;
- the dual cells the value crosses are counted first and sized by;
- on a hierarchy too large for that, the boxes go in batches (rule 6).

Expected: the halo of one field and the crossed cells, a few hundred MB at most.

### D5. Finite differences read their neighbours in place (`finite_differences`; `ghost_cells` itself)

`finite_differences` differentiates on `amr.box_set([name], layers=n)`: 2.9 GB a rank
for a 550 MB result. Most of that is not the grown field but the bookkeeping that
fills its ghosts (`amr_ghosts`): `_ghost_parts`, `_one_source` and `_counted` make
several i64 arrays per ghost entry (its source box, index, weight and part), 150 to
557 MB each. AMR-Wind's boxes are small, so one layer of ghosts is a large share of
all cells. The grown copy of the field and its cell centres come on top.

*Recommended:* no grown box set. The stencil reads each neighbour where it is, by the
rules `ghost_cells` fills ghosts with, so it sees the same values:
1. **Inside its box** (most stencil points): read directly.
2. **Outside, where a sibling holds the position:** that box's value, found through
   the box table (as the crack-free contour and the advection find boxes), as
   AMReX's `FillBoundary` gives a ghost.
3. **Where no sibling holds it:** the coarser level, as the fill does: a coarse
   cell's value for a cell (injection), the coarse cell's corners by the same linear
   weights for a point, computed at read time in the same arithmetic and order.
4. **Hidden sources** count as hidden, as a ghost of a hidden source is, so a stencil
   falls back to its one-sided form exactly as today.
5. **Over ranks:** a halo exchange of the one field, for the boxes within the
   stencil's reach across rank boundaries, held beside the own values and read
   through the same lookup (the contour's split halo, #744).
6. **Positions:** image boxes compute cell centres from (i, j, k); rectilinear and
   curvilinear boxes read their neighbours' geometry through the same lookup.

The output is the same bit for bit. Expected: the output and one field's halo, about
0.6 GB a rank.

**A shared neighbour reader.** The device function that reads a neighbour across box
faces and levels is written once, in the box set's code. `upwind_flux` of a hierarchy
(#676) builds a grown box set on every call today (Jeff Lee's review note there); it
takes the same reader.

**`ghost_cells` itself** gives grown boxes, so its output is the copy. Its bookkeeping
(`_ghost_parts`, `_one_source`, `_counted`) is counted by chunks in i32 and sized by
what is filled, bringing its peak from 1.2 times the output toward the output.

### D6. `average_down` without per-fine-cell i64 arrays

The in-place average allocates six i64 arrays an entry per fine cell (1.9 GB) to
find each coarse cell's children.

*Recommended:* one kernel a coarse cell that a finer box covers. A coarse cell's
children are found by index arithmetic from the ratio, and the coarse cells
covered are found from the box lists, so no per-fine-cell table is needed. Any list
that remains is i32 and sized by the covered coarse cells.

The same kernel also replaces the other whole-level arrays:
`_average_cells_in_place`'s `weighted` and `sums`, `n + m` long per group, and the
separate-box fallback's weighted copies of the field and copied measures. It sums
numerator and denominator from the fine values where they are and writes the coarse
value at once. Only contributions that cross devices or ranks are kept, to be sent.

*Checked against today's:* joined-buffer and separate-box inputs, a coarse cell whose
fine children are split across boxes, and an extensive integer field, so weighted
averages and exact counts are unchanged.

Expected: tens of MB.

### D7. `integrate` sums measures as it computes them

It makes every cell's geometry (vectors and measures, 916 MB) to sum it. A box's
cells all have one measure, its level's cell volume.

*Recommended:* the reduction computes each cell's measure in its kernel, from the
box, and nothing per cell is stored.

Expected: near zero.

### D8. Advection reads velocity in place; its search structures kept, sized

It copies velocity into a joined array (448 MB). It sends halos of marks and values
sized at 481 MB. It leaves 54 MB on the hierarchy for the next call. That last is a
search structure, which D1 allows.

*Recommended:*
- velocity is read through the box set's views or tables;
- the halo is a box's faces' cells, sized by them (the 481 MB is to be broken down
  in the step, which may show it already is);
- what is kept between calls stays on the hierarchy as a search structure under D1's
  exception, counted by `tack.memory_info` and freed by one call.

### D9. Owned ids and point flags counted first (`entropy`, `mask_points`, `extract_points`)

These build id lists and flags sized by every cell or point (two or three arrays of
150 to 210 MB) to keep a fraction.

*Recommended:* as D2: u8 flags, counted in batches, ids sized by the count.

### D10. `voxelize` through the hierarchy's probe

It probes box by box: 3,845 probes, 88 s, 771 MB.

*Recommended:* one probe of the hierarchy by lattices (#548), as `probe` does,
which took 16 s for 400,000 points over 4 ranks. That time is itself worth a look in
the step.

### D11. Box tables not kept on the hierarchy

`_box_tables` (18 to 24 MB a rank, mostly a 16 MB table of offsets) stays on the
hierarchy after `ghost_cells`, `contour`, `average_down`, `extract_surface` and
`project`.

*Recommended:*
- the table sized by boxes, not by the domain's bins;
- kept only where they are a search structure reused across calls (D1's exception),
  else made each call (the cost in ms to be measured).

### D12. Output-sized filters, later

`tetrahedralize` (1.4 times its output), `subdivide` (2.0) and `cell_quality`,
`cell_geometry` and `cell_centers` (1.0) are near their outputs. *Recommended:* batch
the first two's counting (the cut filters' D3) once the steps above are done; the
rest stand.

### D13. `extract_surface` of a hierarchy classifies faces before gathering fields

`_hierarchy_boundary` passes the requested fields into `by_groups(extract_surface,
...)`, then `_boundary_faces` discards the faces between boxes and between levels. So
a face that will be discarded pays for gathering its fields and assembling its
surface: 1,378 MB for a 7 MB output.

*Recommended:*
- the candidate faces are classified from geometry and source ids alone (a box's outer
  faces, then which of them another box or a finer level covers);
- the survivors are compacted;
- the requested fields are gathered once, from the survivors' source cells and points.

*Checked:* on AMR-Wind with `fields=[]` and with every field: the peak, and output
identical to today's in its order, its field values, and its coarse/fine and
cross-rank boundary decisions.

## Not in this plan

- **The hierarchy's ghost marks** (98 MB a rank here, a byte a cell and a point).
  They are a fixed cost per cell, small against the fields a real dataset carries
  (#715, closed 2026-12-17).
- **Volume rendering's memory,** which is the unstructured volume plan's D13
  (#701).

## Validation

- **Outputs:** each step's outputs are the same as before: bit for bit where the
  arithmetic is unchanged, and within the existing tests' tolerances where it is
  reordered (D7's sums).
- **Peaks:** each step reports `studies/amr_memory` on AMR-Wind for the filters it
  touches: peak, output and what is left on the hierarchy, against this plan's table.
- **Batches:** a batched filter gives the same output, bit for bit, under a small
  budget (`tack.set_memory_budget`) as without one, and stays under it.
- **GPUs:** the steps that change kernels run on CUDA, HIP, Level Zero and Metal, as
  usual. Each step's peak rerun also runs the filters it touches on CUDA, since a
  discrete GPU's memory is the tighter limit and the ranking may differ there.

## Order

1. D4, the crack-free contour: the AMR filter in most use, at 400 times its output.
2. D3, clip and isovolume.
3. D9, owned ids and point flags, after #720's D6 (#730, which also does D2 here).
4. D5, finite differences reading their neighbours in place.
5. D6, `average_down`.
6. D7, `integrate`.
7. D8, advection's copies and halos.
8. D13, `extract_surface` of a hierarchy.
9. D10 and D11, `voxelize` and the box tables.
10. D12.
