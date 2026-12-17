# Octrees redistributed into kd regions

**Status: proposed.** Issue [#498](https://github.com/Kitware/tack/issues/498),
2026-12-17.

## Summary

An octree over MPI ranks is rendered where its code put it
([#698](https://github.com/Kitware/tack/pull/698)). Each rank renders a fragment for
each box of its own partition, ordered by a tree of planes over every rank's boxes.
That is the in situ path, and it stays. For interactive use there is a faster
layout: one kd region a rank, which every ray crosses once and which opaque geometry
can be cut by too, as ParaView does. Getting there moves the leaves.

The octree plan ([#517](https://github.com/Kitware/tack/pull/517)) kept Tack from
moving leaves: forests are read as other codes made them, and "layout operations"
(refine, coarsen, balance, migrate) were left for a plan of their own. This is the
first: a migration, the leaves unchanged, into regions cut by a kd tree.

The decisions:

- **D1:** when to redistribute: on request, for interactive use; in situ renders
  in place.
- **D2:** the cuts: planes on a lattice finer than the roots, balanced by leaf
  count, from histograms every rank adds to.
- **D3:** leaves a plane crosses: duplicated, owned by their centre, not split.
- **D4:** moving the leaves: to every region they meet, then the ghost ring.
- **D5:** time series: the reader deals into regions where it can.
- **D6:** rendering a redistributed octree: one fragment, its region.
- **D7:** balance past leaf counts: not chased by more regions than ranks.
- **D8:** the API: `kd_cuts` and `redistribute`, the meshes' names.

## Where things stand

- [#698](https://github.com/Kitware/tack/pull/698) renders an octree over ranks in
  place: a rank's boxes follow its partition (its whole roots merged into boxes, the
  largest wholly owned nodes of roots it shares), and `_visibility_tree` orders every
  rank's boxes, cutting one only where no plane separates it.
- [#701](https://github.com/Kitware/tack/pull/701) (unstructured volume rendering)
  redistributes meshes into kd regions: `kd_cuts`, `redistribute` and `Cuts` in
  `tack.dataset`, on the branch `vis/mesh-volume-700`. `Cuts` holds the tree and the
  regions' boxes, with `region_of` and `clipping_planes` for geometry drawn with the
  volume. Its D10 adds the ordered compositor (radix-kr, sparse images), which takes
  one participant a region, and its D12 says how VTK's WebGPU renderer composites
  through it over ranks.
- AMR hierarchies are already dealt by kd regions: the readers deal boxes to ranks
  by `tack.dataset._kd.deal`, and the renderer cuts its regions the same way, so
  each rank already holds its region's boxes.

**Measured on Deep Water Impact** (LANL's xRAGE octree, step 15159: 93.6M nodes,
82.4M leaves, 230 × 140 × 120 roots, three levels below the roots). Each region was
marched alone on one M1 Max GPU, at 1920 × 1080, timed three times and the fastest
kept, from three views. The march time is the slowest region's over the mean.

| Cuts | Ranks | Leaves, slowest over mean | Leaves duplicated | March, oblique | March, along x | March, from above |
|---|---:|---:|---:|---:|---:|---:|
| Between roots | 64 | 1.40 | 0 | 2.48 (12.7 ms) | 1.94 (11.9 ms) | 1.84 (11.4 ms) |
| Every quarter root | 64 | 1.15 | 117,246 (0.14%) | 2.35 (14.7 ms) | 1.72 (12.1 ms) | 1.81 (11.7 ms) |
| Between roots | 512 | 1.89 | 0 | 4.71 (16.6 ms) | 6.68 (28.5 ms) | 2.99 (11.5 ms) |
| Every quarter root | 512 | 1.32 | 265,872 (0.32%) | 2.42 (8.6 ms) | 2.33 (9.6 ms) | 2.36 (8.2 ms) |

- **Finer planes balance the leaves and the time**, for a fraction of a percent of
  leaves duplicated. At 8 ranks the leaves balance to 1.08 (quarter roots) against
  1.26 (between roots), with 34,762 duplicated (0.04%).
- **Balanced by volume instead,** the leaves are 1.71, 6.1 and 16.4 times the mean
  at 8, 64 and 512 ranks, and the march no better.
- **About twice the mean remains**, and it moves with the view: no static weight
  removes it (D7).
- **In place, for comparison** (the study's fragments that follow xRAGE's partition,
  oblique view, 24 ranks sampled, so the slowest is a lower bound): at least 27.6 ms
  at 64 ranks and 16.9 ms at 512, against 14.7 and 8.6 ms in kd regions. Composited
  with opaque geometry spread over the ranks, a frame moves 1,379 MB at 64 ranks in
  place and 66 MB in kd regions, geometry cut by the same planes.
- **What moves:** 67%, 86% and 85% of the nodes at 8, 64 and 512 ranks, matching
  regions to xRAGE's ranks as well as they go. At about 53 bytes a leaf (its tree,
  level and key, and ten f32 fields), about 370 MB a rank at 8 ranks and 7 MB at 512.

## D1: when to redistribute

Redistribution costs a move of most of the data, once a time step. It pays where
many frames are drawn from one step: an interactive session. In situ a step is
drawn a few times and the solver needs its own partition back, so the move costs
more than it saves; there the octree renders in place (#698).

**Recommendation:** an explicit call, made by the application or the viewer, never
by the renderer behind its back. In situ renders in place. The renderer renders
whatever partition it is given, and a redistributed octree is one more partition
(D6).

## D2: the cuts

A kd tree over the leaves, one region a rank. Planes between roots keep every root
whole, but at 512 ranks they leave the slowest region's leaves 1.89 times the mean
and its march up to 6.7 times. Planes inside roots balance better.

**Recommendation:**

- **On a lattice:** every plane on level `L`'s lattice, default `L = min(2,
  finest)`, a quarter root. Positions are integers, so every rank computes the same
  planes, and a leaf at level `L` or finer never crosses one.
- **Weights:** one a leaf, at its centre. Leaf counts stand for the march's cost
  better than volume does (above), and are known without a view.
- **Exact medians from histograms:** each rank counts its own leaves' centres along
  the split axis on the lattice (a line of at most a few thousand bins), the ranks
  add their counts, and every rank picks the same plane. The splits of one depth of
  the tree go in one `all_reduce`, so the tree takes `log2(ranks)` collectives.
  The meshes' `kd_cuts` samples centres instead, since a mesh's centres have no
  lattice.
- **The axis:** the region's longest, in world units, as the meshes' cuts and AMR's
  `kd_regions` choose.
- **The result is a `Cuts`,** the meshes' type (#701): its planes in world
  coordinates, its regions' boxes. Geometry drawn with the volume is redistributed
  and clipped by the same `Cuts` (#701, D7 and D12).

## D3: leaves a plane crosses

A leaf coarser than the lattice may straddle a plane. Splitting it would refine the
forest, change its reconstructions (corners, tents) along the plane and make the
picture depend on the cut.

**Recommendation:** duplicated, as the meshes' `boundary="duplicate"` is. A leaf
belongs to the region its centre lies in; in every other region it meets it is
marked `DUPLICATECELL`, as a ghost is. Each rank marches its region only
(`region=`), so a duplicated leaf is sampled only on its own side of each plane, as
#698's fragments are. On Deep Water Impact that is 0.04% to 0.32% of the leaves.

## D4: moving the leaves

**Recommendation:**

- **Each owned leaf goes to every region its box meets** (`tack.communication`'s
  `Routing` and `exchange`), with its tree, level, key and fields. A rank's region
  then holds its owned leaves and the duplicates of D3.
- **Each rank's part is a local forest** (#517's D8): its leaves, and placeholders
  (`REMOTECELL`) for the rest of each tree it touches, made as a reader's part is.
- **Then the ghost ring** (`ghost_cells`, #517's D9), which corners and tents need
  near the region's edge. A second exchange, but the existing one; delivering the
  ring with the leaves in one exchange is for later, if the measurement says so.
- **Fields travel on their device.** Tree, level and key are host data a reader
  already holds; the fields go through `exchange` on the octree's device, GPU-aware
  where MPI is.

## D5: time series

A viewer of a time series loads one step after another, and each step's leaves
differ: the move is paid every step.

**Recommendation:**

- **Readers deal into regions where the format lets them.** A reader that can read
  a root's leaves on their own reads each rank's region directly, as the AMR readers
  deal boxes by kd (`tack.dataset._kd.deal`): no move. Leaves inside a root a plane
  crosses are read by the regions on both sides (D3). xRAGE's `.bp` files keep one
  block a solver piece, so a rank would read every piece its region meets whole and
  keep its own roots: the reads add up to more than the data, and are measured
  against reading in place and moving.
- **Elsewhere, redistribute after reading.**
- **The cuts are kept from step to step** while the leaves stay balanced (their
  slowest region within a factor the caller sets, 1.25 by default), and cut again
  when they do not: a kept cut moves only what the step changed between regions.

## D6: rendering a redistributed octree

`OctreeRenderer` over ranks takes a rank's boxes from its partition (#698). Inside
a region cut on a finer lattice, a root the plane crosses would be broken into many
nodes, and the region into many fragments.

**Recommendation:**

- **The redistributed octree carries its region** (its `Cuts` and the region's
  index), and `OctreeRenderer` renders that one box as its one fragment, ordered by
  the `Cuts`' tree. An octree without one renders as #698 does.
- **The ordered compositor** (#701, D10) composites one participant a rank: in kd
  order, radix-kr over sparse images.
- **Geometry** redistributed and clipped by the same `Cuts`: each rank ends its rays
  at its own geometry's depth, and nothing is composited before the march (#701,
  D12).

## D7: balance past leaf counts

A region's march takes up to about twice the mean, and which region is slowest
changes with the view. More regions than ranks, scattered over the ranks, would
average a rank's work over the view.

Measured: 8 regions a rank, scattered, did even the ratio (1.20 to 1.28 at 64 ranks,
from 1.72 to 2.35), but the slowest rank took 34 to 42 ms against 12 to 15 ms with
one region, since each fragment is a launch and a picture read back of its own.

**Recommendation:** one region a rank. Not in this plan:

- **Several regions in one launch:** a march over a rank's regions at once would
  remove the per-fragment cost that made more regions slower. A change to the
  march, worth it only if over-decomposition then wins.
- **Cuts moved by measured times:** the AMR renderer's `measured_weights` cut again
  from the last frames' times; for an octree each new cut moves leaves, so only for
  a session that keeps one view long enough to pay it back.

## D8: the API

**Recommendation:** the meshes' names (#517's D3: the `td` name where the meaning is
the same).

- `td.kd_cuts(octree, parts=None, level=None)`: the `Cuts` of D2, collective.
- `td.redistribute(octree, cuts=None)`: the rank's region as a local forest with
  its ring (D3, D4), carrying its `Cuts` and region (D6); cut with `kd_cuts` when
  `cuts` is not given.
- Mesh pieces and octrees go through the same two calls; each dispatches on what it
  is given.

## Validation

- **Every leaf owned once:** over 2 and 3 MPI ranks and threads, every leaf of the
  whole forest owned by exactly one region, the region its centre lies in;
  duplicates marked; fields unchanged.
- **The picture is one process's,** up to where steps fall, for every
  reconstruction, as #698's tests check the in-place renderer.
- **The same as in place:** a forest rendered in place and redistributed gives the
  same picture.
- **Cuts the same on every rank,** and the same however the input is partitioned.
- **Deep Water Impact, over MPI on one machine (8 ranks):** the move's time and
  bytes, the regions' balance, and the frame time against in place.

## Order

Depends on [#698](https://github.com/Kitware/tack/pull/698) and on #701's `Cuts`
(its D7, on main).

1. `kd_cuts` of an octree (D2).
2. `redistribute` of an octree (D3, D4).
3. `OctreeRenderer` over a redistributed octree (D6), with geometry by the same
   cuts.
4. Kept cuts across steps (D5), and a reader dealing into regions where its format
   allows.
5. Deep Water Impact over MPI, and HIP, CUDA and Level Zero runs.
