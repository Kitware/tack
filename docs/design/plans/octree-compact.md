# Octrees in a compact layout

**Status: proposed.** Issue [#498](https://github.com/Kitware/tack/issues/498),
2026-12-17. It amends the octree plan ([octrees.md](octrees.md), #517): its D1
(storage) and D2 (cached topology) are replaced, and the open pull requests that
carry it out (#685 to #713) are rebuilt on the new storage before they merge. The
other decisions of #517, #705 (kd redistribution) and #712 (moving frames) stand.

## Summary

An octree in Tack today takes 46 bytes a node before any filter runs, and its
renderer another 38 to 75. VTK's `vtkHyperTreeGrid` holds the same tree in under
3. On Deep Water Impact (93.6M nodes, one `f32` field), rendering it takes 8.2 GB
with leaf values and 11.6 GB with corners; the field is 0.37 GB of that.

A study (`study/octree-compact`) stored the forest the way VTK does, but laid out
for kernels: the nodes level by level, one bit a node for "refined", and a count of
refined nodes every 32 nodes, so a node's first child is one read and a popcount.
The tree costs 0.7 bytes a node. On Deep Water Impact it:

- **finds leaves** 2.7 times faster on the CPU and 12 times faster on Metal (20M
  random points);
- **sweeps levels** (`average_up`) 5 times faster;
- **finds neighbours** within 8% of today on Metal, once node numbers are 32-bit;
- **renders** the same pictures, bit for bit, faster, in a third to a sixteenth of
  the memory.

Filters today also allocate for the worst case and cache what they derive: one
contour of Deep Water Impact allocates 23 GB for a 30 MB surface and leaves 6.5 GB
on the octree.

This plan makes that layout `OctreeDataSet`'s storage, holds filters to four
rules for their working memory (D5), rebuilds the octree stack on it, and renders with a combination that needs no more memory than the octree:
a direct march of the leaves while the camera moves, tents when it stops.

## What the study measured

Deep Water Impact, step 15159: 93,582,608 nodes, 82,367,782 leaves, 3,864,000 root
cells, levels 0 to 8, one `f32` field. An Apple M1 Max: the CPU on 8 threads, and
Metal. Frames 1920x1080. The scripts and their JSON are in
`studies/octree_compact/` on the study branch.

### Memory, bytes a node

| | Today | Compact |
|---|---:|---:|
| Node addresses on the device (`tree`, `level`, `key`, `marks`) | 21 | — |
| The same, again on the host (`_tree`, `_level`, `_key`) | 24 | — |
| Topology cached by filters and the renderer (`subtree_ends`, `root_rows`, children) | 20 | — |
| Refined and hidden bits, counts, root table | — | 0.7 |
| The field | 4 | 4 |
| VTK's `vtkHyperTreeGrid`, for comparison | 2.9 + 4 | |

### Kernels

| | CPU: today | CPU: compact | Metal: today | Metal: compact |
|---|---:|---:|---:|---:|
| Leaf at 20M random points | 154 ms | 56 ms | 58 ms | 4.8 ms |
| Leaf at 20M points on a lattice | 22 ms | 10 ms | 4.0 ms | 1.9 ms |
| `average_up` (today's filter; a compact sweep) | 148 ms | 24 ms | 35 ms | 7.5 ms |
| Six face-neighbour lookups a leaf | — | — | 44 ms | 47 ms |

The lookups are faster because the bits and counts stay in cache: today's walk
down reads three large arrays a level. Neighbour lookups land among the finest
leaves, so they walk eight or nine levels; with 64-bit node numbers they were 1.8
times slower on Metal, which emulates 64-bit integer arithmetic, and with 32-bit
ones 8% slower. Finding where a leaf is by walking up through its parents was 4.3
times slower on the CPU; positions built top down for the length of a filter (16
bytes a node, dropped after) are what neighbour-heavy filters will use (D3).

### Rendering

Memory is everything a frame needs, the octree and the field included. All
compact pictures are today's bit for bit (the CPU; on Metal within 4e-7 with
corners), except where noted.

| Reconstruction | Today: memory | Today: Metal / CPU | Compact: memory | Compact: Metal / CPU |
|---|---:|---:|---:|---:|
| Leaf values | 8,152 MB | 153 / 748 ms | 518 MB | 91 / 670 ms |
| Leaf values, marched directly | — | — | 448 MB | 61 / 794 ms |
| Corners, `f32` | 11,597 MB | 219 / 987 ms | 3,512 MB | 123 / 904 ms |
| Corners, 16-bit codes | — | — | 2,015 MB | 114 / 984 ms |
| Tents | 8,152 MB | 1,953 / 2,210 ms | 518 MB | 971 / 3,158 ms |

- **Leaf values** take each leaf's own value: exact, and blocky.
- **Tents** treat each value as sitting at its leaf's centre under a hat function
  one leaf wide on each side, and average the hats reaching a point: trilinear
  interpolation between centres, continuous across levels, the AMR renderer's
  reconstruction. A sample walks to the eight cells around the point at every level
  that reaches it, which is why it is slow.
- **Corners** evaluate the tents once at each leaf's eight corners and interpolate
  those within the leaf: as cheap as leaf values, for 8 values a node. As 16-bit
  codes over the value range (65,536 steps) the picture moved by at most 0.0019
  (mean 6e-6).
- **The direct march** goes leaf to leaf along each ray: the leaf at the ray's
  point, to the face it leaves by, and on, with no structure for skipping empty
  space. Leaf values are integrated exactly over each segment, no samples, so it
  differs from today's sampled march by at most 0.019 (mean 1.2e-4), today's being
  the approximation. With corners it is slower than the sampled march (136 against
  114 ms on Metal), since it walks every leaf of a region the table hides, which a
  macrocell skips at once.

## Decisions

### Storage

#### D1. The forest level by level, refined and hidden as bits

`OctreeDataSet` holds, per rank:

- the nodes in level order: every tree's root, then every node of level 1, and so
  on; within a level by tree, then by key. The eight children of a refined node are
  then consecutive and in their parents' order, and a node is its index alone;
- `refined` and `hidden`, one bit a node (`u32` words);
- `rank`, per word the refined nodes before it (`u32`);
- per level its first node and the refined nodes before it;
- the root grid, and per root cell its node (-1 for none);
- fields in the nodes' order, one value a node.

A refined node `n` of level `L` has its first child at
`level_start[L + 1] + 8 * (rank(n) - level_rank[L])`, where `rank(n)` is a read
and a popcount. A subtree is one run of nodes at each level below its root, so
what filters did with pre-order's one run (#517's D1) they do a level at a time.

The other marks (`DUPLICATECELL`, `REMOTECELL`, and those a filter sets) are a bit
plane each, held only while some node has the mark.

*Recommended.* Pre-order with explicit addresses (today) is the alternative: 46
bytes a node and slower lookups, for nothing a filter cannot rebuild for its own
duration.

#### D2. 32-bit node numbers on the device

Node numbers, counts and level starts are `i32`: up to 2^31 nodes a rank. A
larger forest is refused, with the advice to use more ranks. Apple's GPUs emulate
64-bit integer arithmetic, and on them 64-bit node numbers made a deep lookup 1.8
times slower.

*Recommended.*

#### D3. Positions and topology on demand, never cached

Nothing derived from the tree is kept on the octree (search structures aside, D5):

- **Children** are the formula above.
- **Parents** are the reverse: the `k`-th refined node of the level above, found by
  a binary search of the counts and a select in one word. A sampled index of every
  64th refined node can make it a short scan, if a filter needs parents often.
- **Positions**, each node's tree, level and integer place, are built top down, a
  launch a level (each node gives its children theirs), by a filter that needs
  them, and dropped when it returns: 16 bytes a node while it runs.
- **Neighbourhoods** are built top down from the positions, as #517's D2 already
  builds them, inside the filter.
- **Face neighbours** are walks to the point across each face.

`OctreeDataSet.tree`, `.level`, `.key`, `parents()`, `children()` and
`face_neighbours()` remain, computed when called and not kept, so a kernel of
one's own keeps working.

*Recommended.* #517's D2 cached the topology (20 bytes a node): faster for a second
filter on the same octree, and the largest part of today's memory.

#### D4. Built in level order, on the device

- From `(tree, level, key)`, as today's constructor takes them: one radix sort by
  level, tree and key, packed in one 64-bit key, on the device. The study's host
  `lexsort` took 50 s on Deep Water Impact. Tack's `sort_by_key` of 93.6M random
  `i64` keys with `i32` values takes 0.74 s warm on CUDA and 0.69 s on the CPU (a
  DGX Spark, main at 44297de1; Jeff Lee's measurement on #716).
- From VTK's `vtkHyperTreeGrid`: its trees are breadth-first descriptors, so each
  tree's bits are already in level order and only interleave across trees.
- From a reader that writes level order: as is.

*Recommended.*

#### D5. Filters' working memory: sized by counts, per refined node by rank, nothing cached

Every filter on the octree follows four rules:

- **Arrays are sized by counts, never by bounds.** A filter that keeps some of a
  level's nodes reads the count back (once a level, nine reads on Deep Water
  Impact) and sizes the next level's arrays by it, not by every node of the level.
- **What only refined nodes need is indexed by rank.** A refined node's count of
  refined nodes before it is its index into such an array: a subtree's value range,
  for example, for 11.2M refined nodes instead of 93.6M. A leaf's range is its value.
- **The field's type, not a wider one.** Ranges of an `f32` field are `f32`; node
  numbers are `i32` (D2).
- **Nothing is cached on the octree but search structures.** Positions travel with
  a descent (each node of a frontier carries its place to its children), so they
  exist only for the nodes a filter keeps. The exception is the one #719's D1 makes
  for hierarchies: a search structure that probes, streamlines or advection use
  again on the same data may be kept, sized by the octree, counted by
  `tack.memory_info`, and freed by one call. The compact layout finds a point by its
  walk from the root and needs none for that; what remains are the structures over
  ranks (each rank's boxes for `Routing`), sized by trees, not nodes.

Today's contour (#688) is why. On Deep Water Impact (the CPU), one `td.contour`
makes 1.6M to 2.2M triangles, 30 to 40 MB, and allocates at its peak:

| Array | MB | Bytes a node | Why |
|---|---:|---:|---|
| The descent's next frontier: 27 neighbours (`i32`) a node | 9,191 | 98 | Sized for every node of the next level |
| The active leaves' rows | 8,896 | 95 | Sized for all 82M leaves; 1M to 2M are active |
| `geometry()`: each node's corner and size, `vec3` `f64` | 4,492 | 48 | Cached by the first call |
| Subtree value ranges | 1,497 | 16 | `f64` on the CPU, for an `f32` field |
| Subtree ends, twice | 1,497 | 16 | `i64`, made twice |
| Topology (`root_rows`, children, levels) | 1,240 | 13 | Cached |
| The next frontier's flags (`i64`) | 681 | 7 | Sized as the frontier |

That is 21 to 23 GB allocated for a 374 MB field. Resident memory rose from 6.4 GB
to 16.0 GB only because the CPU never touches the frontier's unwritten pages; a GPU
commits them, more than a 16 GB card holds. 6.5 GB (69 bytes a node) stays cached
on the octree after the call. Under the four rules the same contour needs the
ranges of the refined nodes (90 MB) and a frontier of the nodes near the surface (a
few hundred MB), and keeps nothing.

*Recommended.* Each step's pull request reports its filters' peak allocation on
Deep Water Impact (Validation).

### Rendering

#### D6. One sampler over the compact forest, three reconstructions

The sampler finds the leaf by the walk down (D1) and gives leaf values, corners or
tents, as `OctreeTents` does today. Macrocells take their value and level ranges
from sweeps of the levels, bottom up, whose per-node ranges are dropped once the
macrocells have them: the renderer keeps nothing a node but the corners, when
corners are asked for. Corners are 16-bit codes over the value range by default,
`f32` on request.

*Recommended.*

#### D7. While the camera moves, the leaves marched directly; when it stops, tents

The default needs nothing beyond the octree:

| | Moving | Still | Memory, Deep Water Impact |
|---|---|---|---|
| **Recommended**: direct leaves, then tents | 61 ms, blocky | about 1 s, smooth | 518 MB |
| Direct leaves, then 16-bit corners | 61 ms, blocky | 114 ms, smooth | 2,015 MB |
| 16-bit corners for both | 114 ms | 114 ms | 2,015 MB |
| Today, corners | 219 ms | 219 ms | 11,597 MB |

A still frame of a second is drawn in rounds, so the picture builds while the user
looks, and a move gives it up (the march's `stop`). Corners are a cache for a fast
smooth still frame, held only where `corners=True` (or a memory budget) asks for
them; as codes they cost more than three times the octree. Over ranks, a moving frame is the direct
march composited as a still one is (#698), or #712's proxy on rank 0 alone, which
sends nothing a frame: which one, open question 1.

*Recommended.*

### The work in flight

#### D8. Rebuild the open pull requests on the new storage before they merge

#685 to #698 (the nine steps), #699 (VTK), #703 (follow-ups), #709 (kd
redistribution) and #713 (moving frames) are open and unreviewed. They are redone
in the same order on a new first step, the storage, and the old ones closed. Their
tests and their comparisons with VTK carry over, and are the check.

*Recommended.* Merging them first and moving later would put the 46 bytes a node
on main, and every filter would be written twice.

## Open questions

1. **Moving over ranks**: the direct march composited every frame, or the proxy on
   rank 0 alone, smooth but coarse (about 128 cells a side)? A side-by-side of
   Deep Water Impact frames is the way to decide.
2. **The jump when the camera stops**: blocky leaves to smooth tents. At Deep Water
   Impact's resolution leaves show mostly where they are coarse; whether it
   distracts is a question for pictures.
3. **Faster tents**: within one leaf every sample walks to the same neighbours. A
   direct march that gathers a leaf's tents once could bring a still frame well
   under a second.
4. **Positions' memory**: a filter that needs every node's position (the dual
   grid of the whole octree, gradients of every leaf) builds them top down at 16
   bytes a node (D3); one that goes a level at a time needs two levels' worth. Which
   filters can do the latter is settled filter by filter.
5. **Codes and outliers**: codes divide the whole value range evenly; a table over
   a narrow band of a field with outliers sees coarse steps. Codes over the table's
   range would need corners again per table.

## Validation

- **Bit for bit with today**: every filter's output, and every picture, on the
  random hyper tree grids of #686 to #688 and on the octrees of the existing tests,
  against the open pull requests' versions (which compute what VTK does).
- **Memory**: bytes a node of the octree and of each renderer, and each filter's
  peak allocation (a hook on Tack's allocator, as the contour's above was measured)
  and what it leaves behind, on Deep Water Impact, in each step's pull request.
- **Speed**: each filter against today's and VTK's, as #686 to #688 reported, on
  the CPU and on Metal, CUDA, HIP and Level Zero.
- **Ranks**: the thread world and `mpiexec -n 2` and `-n 3`, as #691 to #698 do.

## Steps

1. **Storage** (D1 to D4): `OctreeDataSet` in level order, built on the device,
   `tree`/`level`/`key` and the topology computed on demand; VTK's hyper tree grid
   both ways. Every later step follows D5.
2. **Octree to octree** (#686): `average_up`, `limit_depth`, `axis_slice`,
   `extract_box`, `threshold`.
3. **Exact cell data** (#687): slice, connected components, deposit,
   `project_along`, histogram.
4. **Dual grid, contour, gradients** (#688), with positions and neighbourhoods
   carried down the descent, and the contour's frontier sized by its counts (D5).
5. **Local forests and the ring** (#691, #692).
6. **Seams and reductions over ranks** (#694).
7. **Rendering** (#695, D6, D7): the sampler, the direct march, codes.
8. **Over ranks** (#698), **VTK interop** (#699), **follow-ups** (#703).
9. **kd redistribution** (#709) and **moving frames** (#713).

Step 1 comes first; 2 to 4 need it; 5 and 6 need 4; 7 needs 1; 8 needs 6 and 7;
9 needs 8.
