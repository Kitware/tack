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
- **D2:** `redistribute` of a hierarchy into a `Cuts`' regions, each box whole to the
  region its centre lies in, the result carrying its `Cuts`.
- **D3:** readers that redistribute as they read, into kd cuts of their own or into a
  `Cuts` they are given.
- **D4:** any `Cuts` into any `redistribute`: geometry into a hierarchy's regions.
- **D5:** `AMRRenderer` over ranks on D1 to D3, its ring of other ranks' boxes the
  renderer's own, `region_boxes` retired.
- **D6:** `AMRRenderer(mode="fragments")`: each rank's boxes where they are, the same
  ring around them for the tents, and the rays' stretches composited by depth.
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

An `AMRDataSet`'s boxes of a level do not overlap, over every rank, and a box holds no
ghost cells (`DUPLICATECELL`): the constructor refuses both. So a box lives on one
rank, and a hierarchy cannot hold the copies a mesh's `redistribute` makes of a cell
that crosses a plane.

**Recommendation:** `td.redistribute(amr, cuts=None, fields=None)`, collective, moves
each box, whole, to the rank of the region its centre lies in, and gives the
hierarchy those boxes make, on the same world.

- **The readers' rule.** It is what `deal` does as the readers read; a hierarchy read
  by `partition="space"` moves nothing.
- **Whole boxes, one rank each.** A box is never split: splitting would change the
  hierarchy's refinement and the reconstructions across it. A box that crosses a
  plane lies partly outside its region. Work that needs everything in its region
  (the renderer) brings the other boxes that reach into it itself (D5); a filter
  that needs its neighbours has the ghost layers it has now (`ghost_cells`).
- **Refined cells** are marked again by the hierarchy that the moved boxes make, as
  any `AMRDataSet` marks them, against every rank's children.
- **Fields travel on their device**, through `tack.communication`'s `exchange` from
  each box's owner, GPU-aware where the world is. Only `fields` move, all by default.
- **The result carries its `Cuts`** (`amr.cuts`, `None` for a hierarchy that was
  never redistributed), so a later filter, a renderer or another dataset's
  redistribution finds its regions without cutting again (D4, D5).
- `cuts=None` cuts with D1 first.

## D3: readers that redistribute as they read

A hierarchy that is read can land in its regions, with no move afterwards.

**Recommendation:** the readers' `partition` takes `"space"`, `"file"` or a `Cuts`:

- **`"space"`** (the default): D1's cuts by cells, as today, and the result carries
  them.
- **A `Cuts`**, from D1 of another hierarchy, a mesh's `kd_cuts` or an octree's: each
  rank reads the boxes whose centres lie in its regions, and the result carries it.
- **`"file"`**: as today, no `cuts`.
- Reading with `partition=cuts` gives what `redistribute(read(...), cuts)` gives, but
  reads each box where it belongs instead of moving it.

## D4: any `Cuts` into any `redistribute`

Geometry drawn with a hierarchy (a surface, particles, a mesh of a body in the flow)
must be cut by the hierarchy's regions, so that each rank draws its region's part
and the pictures composite in order (#701, D7 and D12).

**Recommendation:** every `redistribute` takes any `Cuts`, whatever cut it:

- Meshes' `redistribute` (#706) already takes any `Cuts`. Its result carries its
  `cuts` as a hierarchy's does: a small change, once #706 is in.
- A hierarchy's `redistribute` takes a mesh's or an octree's `Cuts` too. Its planes
  need not lie on the lattice: a box goes to the region its centre lies in.
- Octrees' `redistribute` (#705) takes any `Cuts`: its leaves belong by their
  centres too.
- So: `surface = td.redistribute(surface, amr.cuts)`, then each rank clips its
  drawing with `amr.cuts.clipping_planes(rank)`.

## D5: `AMRRenderer` on the calls

**Recommendation:** the renderer over ranks renders each rank's region of a `Cuts`,
bringing what the region needs in one exchange (the ring); it does not call
`redistribute`.

- `cuts` is `amr.cuts` when the hierarchy carries a region a rank, else
  `kd_cuts(amr)`. A hierarchy read with `partition="space"` holds its region's boxes
  already, and the ring brings only those near it.
- **The ring** is every other rank's box of any level that meets the region grown by
  `_REACH` cells of its level (what a tent reads), its values and its marks, sent
  once from wherever it is. It is what `region_boxes` moves now. Redistributing first
  would move most of the same boxes twice; `redistribute` is for the data a pipeline
  keeps (D2, D4). D6 uses the ring with each rank's own boxes in place of a region.
- `balance=` is `kd_cuts(amr, weights=visible_weights(...))`, and `rebalance` cuts
  again and redistributes: the same regions and moves as now.
- `region_boxes` stops cutting: it takes the regions, in level 0's cells, from the
  `Cuts`, and keeps its exchange, masks and value range.
- `renderer.cuts` is the `Cuts`, as `MeshRenderer.cuts` is, for geometry (D4).
- The picture is the one now, bit for bit where the regions are the same.

## D6: `AMRRenderer(mode="fragments")`

In situ, a simulation spreads its boxes by its own load balancing, typically along a
space-filling curve, not by kd regions. Redistributing then moves most boxes every
step, where leaving them in place moves only a ring.

**Recommendation:** the meshes' fragments mode (#704), with the hierarchy's own ring:

- **The ring.** Each rank brings the other ranks' boxes within `_REACH` cells of its
  own boxes, of any level: what its tents read near its own boxes. It is D5's ring,
  with each rank's own boxes in place of a region; smaller than a redistribution,
  since the boxes in place stay.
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
- `td.redistribute(amr, cuts=None, fields=None)`: D2, its result carrying `cuts`.
- `AMRDataSet.cuts`: the `Cuts` a hierarchy was redistributed or read into, or
  `None`.
- Readers' `partition="space" | "file" | Cuts`: D3.
- `AMRRenderer(amr, field, ..., mode="redistribute" | "fragments")`, and
  `renderer.cuts`: D5, D6.
- `tack.dataset._kd` stays private, under `kd_cuts`.

## Validation

- **Cuts.** `kd_cuts(amr)` gives the regions `kd_regions` gives now, on hierarchies
  in one process and over 2 and 3 ranks, and with weights the regions `balance=`
  gives; planes in world coordinates on level 0's faces.
- **Redistribution.** Over 2 and 3 MPI ranks (CPU): every box on the rank of the
  region its centre is in, once; refined cells marked as in one process; fields equal
  to the source's; a hierarchy redistributed twice into the same `Cuts` unchanged; a
  mesh's `Cuts` into a hierarchy, and a hierarchy's into a mesh.
- **Readers.** `read_plotfile(partition="space")` and `partition=cuts` give what
  reading and then redistributing gives, with no move (bytes exchanged 0).
- **Renderer, redistributed.** `test_amr_volume`'s MPI checks unchanged, and the
  pictures bit for bit as before where the regions are the same; `renderer.cuts`
  clips geometry; `balance=` and `rebalance` as before.
- **Renderer, fragments.** Over 2 and 3 ranks, boxes dealt round-robin and dealt by
  file order, against one process's picture, within a step at each crossing as the
  meshes' fragments are; overflow counted; progressive pictures ending in the whole
  one.
- **Measurements.** AMR-Wind (15,598 boxes over 5 levels), dealt in file order and by
  space, 4 to 16 ranks on one machine's CPU: bytes moved and time by `redistribute`
  and the ring against the ring alone, a picture's march and compositing in each
  mode, fragments per ray.
- **GPUs.** CUDA, HIP, Level Zero and Metal, as #704's step 10.

## Outcome so far (steps 1 to 5, and AMR-Wind)

Steps 1 to 5 are on `vis/amr-redistribute-707` (stacked on #704), with the
corrections above: a box on one rank (D2), and the renderer rendering a `Cuts`'
region with its ring, not redistributing (D5). The renderer's pictures over 3 ranks
are bit for bit those before the change (plain, balanced, rebalanced by measured
times).

**AMR-Wind** (`plt255900`, 15,598 boxes over 5 levels, `velocityx` in f32), 4 ranks
on one Mac's CPU (2 threads each), 1280×800:

| Read | Rendered | Moved | Setup | Frame, warm | Slowest march |
|---|---|---|---|---|---|
| By space | regions | 180 MB | 2.8 s | 313-357 ms | 286-326 ms |
| In file order | regions | 803 MB | 4.0 s | 297-304 ms | 275-281 ms |
| In file order | `redistribute` (820 MB, 1.9 s), then regions | 180 MB | 2.5 s | 307-323 ms | 283-300 ms |
| By space | fragments | 297 MB | 11.2 s | 441-519 ms | 401-478 ms |
| In file order | fragments | 1,760 MB | 19.2 s | 759-782 ms | 708-714 ms |

- The regions' pictures are the same bit for bit however the boxes were read or
  moved. The fragments' differ from them by at most 0.17 (mean 1.3e-3 to 1.5e-3),
  with 640,000 to 870,000 fragments and none past the cap.
- **In file order** (the boxes as the simulation's ranks wrote them, the layout in
  situ), a rank's boxes lie all over the domain, so the ring around them is most of
  the hierarchy: 1,760 MB, twice what the regions' ring moves from the same layout
  (803 MB) and more than redistributing it (820 MB). Each rank then marches nearly
  the whole domain. D6's premise, that a ring around boxes in place moves less than
  a redistribution, does not hold for AMReX's layouts.
- **The regions need no redistribution:** from file order, their one exchange (803
  MB) is about what `redistribute` moves (820 MB), and the frames are the same.
- **The ring as shells** (`25307e58`): each box sent as its part within a tent's
  reach (level 0's whole), not whole. On the same CPU runs it moved, regions by space
  43 MB (from 180), regions in file order 682 MB (803), fragments by space 186 MB
  (297), fragments in file order 1,288 MB (1,760); the regions' pictures bit for bit
  as before. Fragments from file order still move more than the field (732 MB):
  their reach grows from each rank's whole own boxes, refined parts included, so a
  rank takes other ranks' fine boxes under its own coarse ones, whose samples it
  never owns. Even an exact shell of whole own boxes is 200M cells of 183M. Reach
  from the rank's own leaves (active cells), as the AMR streamlines' halo is
  (#561), is next.
- **On a GPU** (mustafar's RTX 4060 Ti, 1280×800, ranks sharing it), warm:

  | | 2 ranks: frame / march | 4 ranks: frame / march | Setup, 4 ranks |
  |---|---|---|---|
  | Regions, by space | 38-45 / 13-20 ms | 42-52 / 14-24 ms | 5.1 s |
  | Regions, file order | 30-33 / 5-7 ms | 39-41 / 10-13 ms | 10.4 s |
  | Fragments, by space | 50-59 / 16-23 ms | 70-81 / 22-30 ms | 47.2 s |
  | Fragments, file order | 51-55 / 13-17 ms | 79-80 / 30-31 ms | 57.6 s |

  Both are interactive. In fragments the compositing is most of the frame (31-46
  ms, 540,000 to 870,000 fragments), and the setup's 47-58 s is the ring's search
  on the host (every box against every rank's own, in Python), to move to
  `_box_pairs` on the device.
- **The ring near leaves** (`a7fdaa9f`): the pairs the AMR streamlines' halo finds
  (`_halo_pairs`, on the device, near the own box's leaves), each other box's part
  within two of its cells of the own box. Fragments moved 52 MB by space and 868 MB
  in file order (4 CPU ranks), against 186 and 1,288 MB with whole own boxes' shells
  and 43 and 682 MB for the regions; the same pictures. On mustafar's GPU (4 ranks
  sharing it) the setup is 6.2 s by space and 13.3 s in file order (from 47 and
  58), and a frame 70-82 ms: a march of 22-29 ms and a composite of 43-45 ms, now
  most of the frame.
- **Fragments stay** (berk, 2026-12-17): they are for in situ, where the data should
  not be moved around; post hoc, a reader redistributes into kd regions as it reads
  and everything after composites in order. The ring of whole boxes is what makes
  them move more here; a ring of the boxes' parts within a tent's reach (as the AMR
  streamlines' halo is, #561) would be a shell a few cells deep, measured next.

### Which mode, measured

Measured on AMR-Wind (`plt255900`, 4 ranks, 1280×800; above) and the
blunt fin (#701, step 9).

| | Sorted (ordered) | Re-entrant (fragments) |
|---|---|---|
| What it takes | convex, orderable pieces: kd regions, octree boxes, a redistributed mesh | any partition |
| Data moved | once: a redistribution or a region's ring (AMR-Wind in file order 682 MB, by space 43 MB) | meshes nothing (ghosts hidden); AMR a ring near the leaves (868 MB in file order, 52 by space) |
| A frame, GPU | 30-50 ms, compositing a small part | 70-82 ms: compositing 43-45, a march of 22-29 ms over the rank's own boxes' box |
| Accuracy | the same picture however the data was read or moved | within a step at each crossing (mean 0.0012, max 0.17 on AMR-Wind) |
| Limits | none past the redistribution | 8 fragments a ray (more joined, counted); about 200 MB of records a rank at 1280×800 |

**Guidance:**

- **Post hoc, anything:** redistribute as it is read (a reader's `partition=`), then
  composite sorted. The move is paid once and the frames after are the fastest and
  exact.
- **AMR and octrees, in situ or not:** sorted. Their regions or boxes order already,
  and in situ an AMR region's ring moves no more than the fragments' ring does: a
  simulation's own layout interleaves its small boxes over the ranks, so the field
  moves about once either way.
- **Meshes in situ, or meshes too large to move:** re-entrant. The only case where it
  moves strictly less.

**What would narrow the re-entrant cost,** in order of payoff: a merge on the device
(each round now joins tiles on the host and launches several kernels a join);
marching only the rank's own boxes rather than their box, which scattered layouts
need most; fewer fragments, by joining those that touch across ranks in the first
round.

## Not in this plan

- **Splitting boxes at planes:** whole boxes keep the hierarchy's refinement.
- **Copies of boxes in a hierarchy** (a box on two ranks): the data model refuses
  overlapping boxes and ghost cells, and the renderer's ring needs neither.
- **Cuts kept across a time series, recut when unbalanced:** #705's D5 for octrees;
  the same for hierarchies once a reader's time series needs it.
- **Several regions a rank:** as #705's D7.

## Order

1. `kd_cuts(amr)` (D1), the readers' regions expressed by it.
2. `redistribute(amr, cuts, fields)` (D2) and `AMRDataSet.cuts`; any `Cuts` into a
   hierarchy, and meshes' results carrying `cuts` (D4).
3. Readers: `partition=Cuts` (D3), AMReX and openPMD.
4. `AMRRenderer` on the calls (D5): regions from the `Cuts`, the ring as before,
   `renderer.cuts`.
5. `AMRRenderer(mode="fragments")` (D6): the ring around each rank's own boxes,
   owned samples in the tents.
6. Measurements on AMR-Wind, and the GPU runs.
