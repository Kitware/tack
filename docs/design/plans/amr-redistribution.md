# AMR hierarchies over ranks: kd cuts and redistribution as filters, and rendering in place

**Status:** Proposed. **Issue:** [#707](https://github.com/Kitware/tack/issues/707).
**Date:** 2026-12-17.

## Summary

An AMR hierarchy over MPI ranks is dealt into kd regions by private code in two places.
`tack.dataset._kd` (`kd_regions`, `deal`) cuts the domain, and the AMReX and openPMD
readers deal boxes by it. The volume renderer's `tack.rendering._ranks.region_boxes`
cuts the regions again, moves the boxes each region needs, marks refined cells across
ranks and finds the value range. Neither gives a `tack.dataset.Cuts`, so nothing else
can be distributed the way a hierarchy is: neither geometry drawn with it nor another
filter's output. Meshes have public `kd_cuts`, `redistribute` and `Cuts`
([#706](https://github.com/Kitware/tack/pull/706)), and octrees are getting the same
calls ([#705](https://github.com/Kitware/tack/pull/705)).

This plan gives AMR the same calls, readers that redistribute as they read, and a
second rendering mode that leaves the boxes where they are:

- **D1:** `kd_cuts` of a hierarchy, a `Cuts` in world coordinates.
- **D2:** `redistribute` of a hierarchy into a `Cuts`' regions, whole boxes, a ring
  of them within reach, the result carrying its `Cuts`.
- **D3:** readers that redistribute as they read, into kd cuts of their own or into a
  `Cuts` they are given.
- **D4:** any `Cuts` into any `redistribute`: geometry into a hierarchy's regions.
- **D5:** `AMRRenderer` over ranks on D1 to D3, with `region_boxes` retired.
- **D6:** `AMRRenderer(mode="fragments")`: each rank's boxes where they are, a ring of
  other ranks' boxes for the tents, and the rays' stretches composited by depth.
- **D7:** the API.

It depends on [#706](https://github.com/Kitware/tack/pull/706) (`Cuts`,
`redistribute`, `kd_cuts`) and [#704](https://github.com/Kitware/tack/pull/704) (the
compositors, fragments in the march, `mode="fragments"` for meshes; plan
[#701](https://github.com/Kitware/tack/pull/701)). Octrees go the same way in #705.

## Where things stand

- **Regions.** `kd_regions(lo, hi, boxes, weights, parts, whole)` cuts level 0's domain
  (integers) into one box a part, each cut across the longest axis where the weight
  is in proportion to the parts each side takes. With `whole`, a box weighs on the
  side its centre is on; otherwise its weight is spread over its volume. `deal` gives
  each box the region its centre is in.
- **Readers.** `tack.io.amrex.read_plotfile(..., partition="space")` (the default)
  and openPMD's mesh reader deal boxes by `deal`, each box whole by its cells, so a
  rank reads its region's boxes. `partition="file"` reads a stretch of the files a
  rank instead.
- **The renderer** (`AMRRenderer` over ranks) cuts the same regions from the same
  boxes (`kd_regions(..., whole=True)` by cells), so each rank already holds its
  region's boxes. `region_boxes` then moves every box of any level that meets the
  region grown by 2 cells of its level (`_REACH`, what a tent reads), masks coarse
  cells against every rank's children, and gathers the value range. `balance=` cuts
  by what a transfer function shows (`visible_weights`), and `rebalance` cuts again,
  by a table or by measured times (`measured_weights`), moving boxes once.
- **What the renderer keeps:** `region`, `regions` (level 0's cells) and `tree`, with
  no `Cuts` and no planes in world coordinates. Geometry cannot be clipped to them as
  `MeshRenderer.cuts.clipping_planes(rank)` allows.

## D1: `kd_cuts` of a hierarchy

**Recommendation:** `td.kd_cuts(amr, parts=None, weights=None)`, collective, gives a
`Cuts` whose planes lie on level 0's cell faces, in world coordinates.

- **The regions of today.** By default, `kd_regions` of every level's boxes, whole,
  by cells: the readers' `deal` and the renderer's regions. A hierarchy read by
  `partition="space"` then moves nothing. With `weights` (one a box, in
  `amr.boxes(level)`'s order level by level), the weights spread over the boxes'
  volumes, as `balance=` does now.
- **World coordinates.** Each plane is `origin + index * spacing` of level 0's
  lattice, and each region's box the same; the root region is the domain's box.
  `Cuts` gains nothing visible. It keeps the lattice privately (`_lattice`: origin,
  spacing, the integer regions), so that a hierarchy's own code recovers the integers
  exactly instead of dividing floats.
- `parts` defaults to the world's size, as the meshes' `kd_cuts` does.

## D2: `redistribute` of a hierarchy

**Recommendation:** `td.redistribute(amr, cuts=None, fields=None, ring=0)`,
collective, gives each rank its region as an `AMRDataSet` on the same world.

- **Whole boxes.** A box is never split: splitting would change the hierarchy's
  refinement and the reconstructions across it. It goes to every region it meets,
  and to every region within `ring` of its level's cells. Most boxes meet one region;
  the cost of the rest is the copies, measured in the validation.
- **Ownership, cell by cell.** A cell belongs to the region its centre lies in (the
  meshes' rule, and the octrees' in #705). In every other region that holds it, it
  is marked `DUPLICATECELL`, as a ghost is, so a filter counts each cell once.
- **Refined cells** (`REFINEDCELL`) are marked again against every rank's children,
  whose boxes all ranks gather (metadata, a few numbers a box): a coarse cell refined
  by a box that went to another region stays refined. This is what `region_boxes`
  does now, done once in the data.
- **Fields travel on their device**, through `tack.communication`'s `exchange` from
  each box's owner, GPU-aware where the world is. Only `fields` move, all by default.
- **The result carries its `Cuts`** (`amr.cuts`, `None` for a hierarchy that was
  never redistributed), so a later filter, a renderer or another dataset's
  redistribution finds its regions without cutting again (D4, D5).
- `cuts=None` cuts with D1 first.

## D3: readers that redistribute as they read

A hierarchy that is read can land in its regions, with no move afterwards.

**Recommendation:** the readers' `partition` takes `"space"`, `"file"` or a `Cuts`,
and a new `ring`:

- **`"space"`** (the default): D1's cuts by cells, as today, and the result carries
  them.
- **A `Cuts`**, from D1 of another hierarchy, a mesh's `kd_cuts` or an octree's: each
  rank reads the boxes whose cells' centres lie in its region, and with `ring` also
  those within reach, marked as D2 marks them.
- **`"file"`**: as today, no `cuts`.
- Reading with `partition=cuts, ring=r` gives what `redistribute(read(...), cuts,
  ring=r)` gives, but reads each box where it is needed instead of moving it.

## D4: any `Cuts` into any `redistribute`

Geometry drawn with a hierarchy (a surface, particles, a mesh of a body in the flow)
must be cut by the hierarchy's regions, so that each rank draws its region's part
and the pictures composite in order (#701, D7 and D12).

**Recommendation:** every `redistribute` takes any `Cuts`, whatever cut it:

- Meshes' `redistribute` (#706) already takes any `Cuts`. Its result carries its
  `cuts` as a hierarchy's does: a small change, once #706 is in.
- A hierarchy's `redistribute` takes a mesh's or an octree's `Cuts` too. Its planes
  need not lie on the lattice: boxes go to every region they meet, and cells belong
  by their centres.
- Octrees' `redistribute` (#705) takes any `Cuts`: its leaves belong by their
  centres too.
- So: `surface = td.redistribute(surface, amr.cuts)`, then each rank clips its
  drawing with `amr.cuts.clipping_planes(rank)`.

## D5: `AMRRenderer` on the calls

**Recommendation:** the renderer over ranks is
`redistribute(amr, cuts, ring=_REACH)` and a render of the rank's region.

- `cuts` is `amr.cuts` when the hierarchy carries one with the ring it needs, else
  `kd_cuts(amr)`. A hierarchy read with `partition="space", ring=2` renders without
  a move.
- `balance=` is `kd_cuts(amr, weights=visible_weights(...))`, and `rebalance` cuts
  again and redistributes: the same regions and moves as now.
- `region_boxes` goes. Its masks and its value range are the redistributed data's
  own, and the value range is gathered over the owned cells.
- `renderer.cuts` is the `Cuts`, as `MeshRenderer.cuts` is, for geometry (D4).
- The picture is the one now, bit for bit where the regions are the same.

## D6: `AMRRenderer(mode="fragments")`

In situ, a simulation spreads its boxes by its own load balancing, typically along a
space-filling curve, not by kd regions. Redistributing then moves most boxes every
step, where leaving them in place moves only a ring.

**Recommendation:** the meshes' fragments mode (#704), with the hierarchy's own ring:

- **The ring.** Each rank brings the other ranks' boxes within `_REACH` cells of its
  own boxes, of any level, marked `DUPLICATECELL`: what its tents read near its own
  boxes. It is the box exchange of D2, with each rank's own boxes in place of a
  region. Smaller than a redistribution, since the boxes in place stay.
- **Samples belong to their finest cell's owner.** The tents read the ring's cells
  as any others, but a sample counts as data (`valid`) only where the finest active
  cell holding it is the rank's own; elsewhere the ray's stretch ends, and the
  rank that owns that cell records it. A flag a cell in the tents (`level_sum`
  returns whether its finest holding cell is owned).
- **Fragments as for meshes.** The march records each stretch, its ends found
  between samples, and the re-entrant compositor merges every rank's by depth. The
  unit of opacity (the finest cell) and the value range are every rank's.
- **Rays** over the box of the rank's own boxes, the whole view.
- **The risk:** a rank's boxes scattered along a curve give a ray more stretches in
  it, and a ray holds 8; more join the last, counted. Measured on AMR-Wind's
  boxes dealt in file order, against the same boxes redistributed.
- **Not the ordered compositor.** A rank's part of the hierarchy is its boxes less
  the finer boxes over them, some of them other ranks'. It is not convex, and as
  disjoint boxes it would be hundreds of participants a rank. Octrees are different:
  their leaves are disjoint boxes already (#705).

## D7: the API

**Recommendation:** the meshes' names, one call each whatever the data:

- `td.kd_cuts(amr, parts=None, weights=None)`: D1.
- `td.redistribute(amr, cuts=None, fields=None, ring=0)`: D2, its result carrying
  `cuts`.
- `AMRDataSet.cuts`: the `Cuts` a hierarchy was redistributed or read into, or
  `None`.
- Readers' `partition="space" | "file" | Cuts` and `ring=0`: D3.
- `AMRRenderer(amr, field, ..., mode="redistribute" | "fragments")`, and
  `renderer.cuts`: D5, D6.
- `tack.dataset._kd` stays private, under `kd_cuts`.

## Validation

- **Cuts.** `kd_cuts(amr)` gives the regions `kd_regions` gives now, on hierarchies
  in one process and over 2 and 3 ranks, and with weights the regions `balance=`
  gives; planes in world coordinates on level 0's faces.
- **Redistribution.** Over 2 and 3 MPI ranks (CPU): every cell owned once over the
  ranks (`DUPLICATECELL` elsewhere), refined cells marked as in one process, fields
  equal to the source's, boxes within `ring` present; a hierarchy redistributed twice
  into the same `Cuts` unchanged; a mesh's `Cuts` into a hierarchy, and a
  hierarchy's into a mesh.
- **Readers.** `read_plotfile(partition="space", ring=2)` and `partition=cuts` give
  what reading and then redistributing gives, with no move (bytes exchanged 0).
- **Renderer, redistributed.** `test_amr_volume`'s MPI checks unchanged, and the
  pictures bit for bit as before where the regions are the same; `renderer.cuts`
  clips geometry; `balance=` and `rebalance` as before.
- **Renderer, fragments.** Over 2 and 3 ranks, boxes dealt round-robin and dealt by
  file order, against one process's picture, within a step at each crossing as the
  meshes' fragments are; overflow counted; progressive pictures ending in the whole
  one.
- **Measurements.** AMR-Wind (15,598 boxes over 5 levels), dealt in file order and by
  space, 4 to 16 ranks on one machine's CPU: bytes moved and time by `redistribute`
  against the ring alone, a picture's march and compositing in each mode, fragments
  per ray.
- **GPUs.** CUDA, HIP, Level Zero and Metal, as #704's step 10.

## Not in this plan

- **Splitting boxes at planes:** whole boxes keep the hierarchy's refinement.
- **Cuts kept across a time series, recut when unbalanced:** #705's D5 for octrees;
  the same for hierarchies once a reader's time series needs it.
- **Several regions a rank:** as #705's D7.

## Order

1. `kd_cuts(amr)` (D1), the readers' regions expressed by it.
2. `redistribute(amr, cuts, fields, ring)` (D2) and `AMRDataSet.cuts`; any `Cuts`
   into a hierarchy, and meshes' results carrying `cuts` (D4).
3. Readers: `partition=Cuts` and `ring` (D3), AMReX and openPMD.
4. `AMRRenderer` on the calls (D5), `region_boxes` retired, `renderer.cuts`.
5. `AMRRenderer(mode="fragments")` (D6): the ring, owned samples in the tents.
6. Measurements on AMR-Wind, and the GPU runs.
