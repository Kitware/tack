# Block-structured AMR, and AMR with many boxes

An `AMRDataSet` holds a block-structured AMR hierarchy: levels of structured
boxes, each level finer than the one before, as AMReX writes them and as VTK's
`vtkOverlappingAMR` holds them. This page records how the hierarchy is
described, how it marks the data a finer level supersedes, how its ghost cells
and averages are filled, and how it stays fast when a simulation writes
thousands of small boxes. It gives the decisions, the measurements behind
them, and what was considered and not done.

The user's view is in [AMR hierarchies and octrees](../../data/amr-and-octrees.md#block-structured-amr)
and [Adaptive data](../../visualization/adaptive-data.md). Running the
ordinary filters over every box at once, through a *box set*, has its own
plan: [Filters over an AMR hierarchy at once](../../design/plans/amr-box-sets.md).
This page summarizes the box set and does not repeat that plan.

## The hierarchy

`AMRDataSet(levels, ratios, domain=None, world=None)` in `dataset/amr.py`
takes this rank's boxes of each level and the refinement ratio between each
pair of levels.

- **A level** is a `PartitionedDataSet` of boxes, `amr.levels[l]`.
- **A box** is an ordinary `DataSet` with a `StructuredTopology` of one, two or
  three dimensions. The topology's `offset` is the index of the box's first
  cell in its level, so the box covers the cell-index box
  `[offset, offset + cells)`.
- **A ratio** `ratios[l]` refines level `l` into level `l + 1`. It is a whole
  number, or one per axis. Level `l + 1`'s indices are level `l`'s times the
  ratio.
- **The domain** is level 0's cell-index box. By default it is the bounding
  box of level 0's boxes. `level_domain(l)` gives it refined to level `l`.
- **The metadata** is every rank's boxes, gathered when the hierarchy is made:
  `boxes(l)` is an `(n, 2, 3)` integer array of `[lo, hi)` boxes in global
  order, rank 0's first.

A box's geometry may be an image (`UniformCoordinates`), a rectilinear grid
(`CartesianProduct`) or a curvilinear grid with a position per point. Boxes of
one hierarchy may mix them. Nothing checks that a fine box's geometry refines
its parent's. The geometry matters only where values are interpolated, in the
ghost cells a coarser level fills.

The constructor refuses, on every rank alike:

- boxes of one level that overlap;
- a box of level `l + 1` that, coarsened by the ratio, is not inside level
  `l`'s boxes (the hierarchy is not *properly nested*);
- image boxes of one level that do not share one spacing and one origin;
- boxes that already have ghost cells (`DUPLICATECELL`);
- ratios below 1, boxes of mixed dimension, and boxes in different units or at
  different times.

### Leaves alone

Codes whose blocks are an octree's (Athena++, codes built on p4est) keep only the
leaves: a refined block is replaced by its children, and nothing coarser lies under
them, as in VTK's `vtkNonOverlappingAMR`. The constructor refuses such boxes, which
are not nested. `AMRDataSet.from_leaves(levels, ratios)` completes them instead
(`dataset/_amr_leaves.py`), so no algorithm learns a second kind of hierarchy.

- **Which boxes.** From the finest level down, each level gets the coarsened boxes
  of the next finer level (its leaves and the boxes already added there) where it
  holds none. Where the leaves are blocks of one size `n` at multiples of `n`, an
  added box is one parent block. Otherwise the coarsened boxes are joined where two
  share a whole face, as AMReX's `BoxList::simplify` joins them; without that, each
  level would keep a shrinking copy of every finer box. A hole in the leaves stays a
  hole. This runs on the host, from the box lists alone, alike on every rank. An added
  box is on the rank and device of its first child, so making it needs no
  communication; averaging fetches the fine cells other ranks hold, as `average_down`
  does.
- **Their values.** An added box's fields are made once, with the hierarchy, finest
  level first, by `average_down`'s rules. An integer cell field that is not
  extensive, such as a label, takes the fine cell's value at the coarse cell's low
  corner. The leaves' values are untouched.
- **Their geometry.** An added image is on its level's lattice, found from the
  leaves of that level or from the finer level's. A rectilinear one takes every
  `ratio`-th coordinate. Curvilinear leaves are refused.
- **What it costs.** An octree gains fewer than 1/7 as many cells as it has leaves in
  3D, and 1/3 in 2D. `amr.added(level)` says which boxes were added.

`AMRDataSet.from_arrays(..., leaves=True)` does the same for boxes given as indices and
one array a field (`dataset/_amr_arrays.py`), which skips making a `DataSet` a leaf.

## The marks

Making the hierarchy computes each box's ghost marks, so that every region of
space and every location belongs to exactly one box, at the finest level that
holds it.

- **`REFINEDCELL`** marks a cell that a coarsened box of the next finer level
  covers.
- **`REFINEDPOINT`**, a bit of Tack's own with value 8, marks a point whose
  location a finer level also has as a point. Point index `p` of level `l` is
  refined when `p * ratio` lies in a level-`l + 1` box's point extent. The edge
  of a refined region is included.
- **`DUPLICATEPOINT`** marks a point that a sibling box with a lower global
  index also holds. Sibling boxes abut, and each has its own points on the
  face they share.

`Ghosts.MASKED_CELLS` is `HIDDENCELL | REFINEDCELL`, what `visible` and the
filters that make new cells drop. `SKIPPED_CELLS` and `SKIPPED_POINTS` include
the refined bits, so reductions such as `statistics` and `entropy` count each
region and each location once. The marks are found from integer boxes alone,
so images, rectilinear and curvilinear boxes are marked alike.

## Ghost cells and averages

`ghost_cells(amr, layers)` grows every box by `layers` cells within its
level's domain (`algorithms/amr_ghosts.py`). Each ghost entry takes the best
source the hierarchy has:

- **A sibling's value.** A box of the same level holds the cell or point, and
  its value is copied, as AMReX's `FillBoundary` copies it. The lowest
  sibling holding it wins.
- **The coarser level's value.** No sibling holds it, but a coarser box does.
  A cell takes the coarse cell's value (injection). A point
  takes the coarse cell's corners by linear weights. AMReX's
  `FillPatchTwoLevels` interpolates coarse data the same way.
- **Nothing.** No box of its level or the coarser one holds the entry, as at
  the edge of a level 0 that does not tile its domain. It is marked
  `HIDDENCELL` or `HIDDENPOINT`, since a structured box cannot grow in part.

Grown cells and points are `DUPLICATECELL` and `DUPLICATEPOINT`, and grown
cells a finer box covers are refined too. Positions are filled the same way,
so rectilinear and curvilinear boxes get their ghost layers' geometry from
their siblings, or interpolated in the coarse cells. An image keeps its
lattice. `update_ghosts(amr, *names)` reruns the fills after a filter changes
the owned values, including the points a box shares with a lower sibling.
`average_down(amr, name)` works the other way, in place and finest level
first. Each refined coarse cell takes the volume-weighted mean of the fine
cells over it, and each refined coarse point the value of the fine point at
its location. An extensive field, such as a mass or a count, is summed onto
the coarse cells instead.

## Many boxes

AMR codes write many small boxes. AMR-Wind's hierarchy used throughout this
page has five levels, 15,598 boxes and 183M cells, about 12K cells a box. An
algorithm that walks the boxes in Python pays a fixed cost per box, whatever
its size: field and device lookups, a few launches, host reads of reductions,
and for a new box a `DataSet`, about 100 µs to make. One box alone, warm, took
0.13 ms for `statistics` and about 0.9 ms for a contour even at 512 cells, and
0.21 and 4.6 ms at 32³. At AMR-Wind's box sizes the fixed cost is as large as
the work or larger.

A synthetic hierarchy shows the same: three levels of 16³-cell images, 2,592
boxes and 10.6M cells, against one grid of the same cells. Warm, on the CPU of
an M1 Max, in seconds, with the algorithms working box by box:

| | 2,592 boxes | one grid |
|---|---:|---:|
| `statistics`, volume weights | 0.67 | 0.02 |
| `threshold`, a loop over the boxes | 2.32 | 0.02 |
| `probe`, 200K points | 11.25 | 0.31 |

A profile of that probe found two costs. `Routing` tested every box's bounds
against every block's points with NumPy, quadratic in the boxes: 11.2 s of
17.4 s under the profiler. And 31,298 warm launches took 4.2 s, about 134 µs
each, half of it computing the call's signature.

So the design for many boxes has three parts: one array for all the boxes'
values, kernels that work on every box at once, and cheap box objects.

### One array per device

The hierarchy keeps its values in one array per device, levels in order and
each level's boxes in order, wherever it can. Each box's field is a view of its
rows, `array[i:j]` (see [Views and reshape](../../design/memory-and-aliasing.md#views-and-reshape)).
A level's boxes are then one stretch of the array, and so are a device's boxes
of any run of levels. `tack.arrays._joined_view(parts)` returns that stretch
without a copy when the parts are abutting views of one buffer, and
`tack.arrays._joined` falls back to a copy otherwise.

- **The marks** are made in this layout by `amr._with_marks`.
- **Fields copied from VTK** go into it as they are converted, each block's array
  copied once. Blocks that are images with the same arrays become a table, whose
  boxes are made when asked for (`interop/vtk/_overlapping.py`). For any others the
  interop's `_Staging` copies each block's array into its box's view.
- **Fields shared with VTK** (`copy=False`, on the CPU) are one array when the
  blocks' VTK arrays lie end to end in memory, in block order. `_SharedSpans`
  finds that from each block's address, about 1 µs a block. A reader that
  reads each field into one buffer and hands each block a view of it produces
  that layout. Any other field is shared box by box.
- **Fields made in Tack** are put in it by `amr.in_device_buffers(levels)`,
  one copy. `amr_gaussian_pulse` and `ghost_cells` use it.

### Kernels over every box

- **The marks.** `_box_pairs.pairs` finds the pairs of boxes that meet on the
  device. Both sets are binned on a lattice of the median box. Each pair is
  kept only in the bin holding the low corner of where the boxes meet, so no
  sort or `unique` of the pairs is needed. Each pair's overlap becomes a row
  of a table (`_part_rows`), and one launch per level and kind of mark sets
  the bit (`_mark_rows`). Only the box lists are on the host.
- **The checks.** `_check_nesting` uses the same pairs. It sums the volume
  each fine box shares with the coarse boxes and compares it with the box's
  own volume.
- **The fills.** A `_Fill` works a group at a time (`_Groups`: a rank's boxes
  on one device), with one `_apply` launch summing each target's sources by
  weight. Integer fields take their heaviest source's value (`_pick`). Where
  a group's values are one stretch with room after it, the fill works in
  place, and `ghost_cells` allocates each group's grown arrays that way
  (`_GroupArrays`).
- **The fill's sources.** Kernels over a level's boxes find them
  (`_ghost_cells_of`, `_ghost_points_of`, `_down_cells_of`, `_down_points_of`).
  They count, then write rows in CSR form, a thread per row of a box's shell,
  and look boxes up through `_LevelBoxes`.
- **Reductions.** `statistics` and `entropy` reduce each level on each device
  as one array (`statistics._level_values`): the owned entries, found from the
  joined marks by `ghosts.owned_ids`, then one reduction. They go box by box
  only where a field is implicit or a box lost its marks.
- **Points.** `probe` of image boxes finds every point's cell in one launch by
  arithmetic on each level's lattice, finest level first
  (`algorithms/_amr_probe.py`, `_HierarchySearch`). Each candidate cell is
  tested by the same code that tests it box by box, so the two agree bit for
  bit. `streamlines` and `advect` use the same search as a mesh of every
  level's cells (`algorithms/_amr_advection.py`), so a particle crosses boxes
  and levels inside one launch. Over MPI ranks each rank's boxes are searched
  so, and `Routing` takes a point to the rank whose boxes rank it highest, as it
  took it to the box. `voxelize` samples through `probe`, the search prepared
  once for its batches (`_amr_probe.prepared`); over ranks that give the same
  image, each rank samples a share of the voxels.

### Cheap boxes

A box made from parts already checked does not need the constructor's checks.
`DataSet._assembled` sets what the constructor sets and checks nothing, of
parts made the same way (`StructuredTopology._assembled`,
`UniformCoordinates._assembled`, `Field._assembled`, `Ghosts._assembled`).
`ghost_cells`' grown boxes and the boxes `vtk_to_dataset` converts by the
thousand are made that way. The interop's image boxes (`_ImageBoxes`) take
about 20 µs a box this way, against 48 µs through the checked path. Tests
hold assembled datasets to constructed ones, attribute for attribute.

### The box set and the box table

The ordinary filters run over a hierarchy through its box set,
`amr.box_set()` in `dataset/box_set.py`. It is one `DataSet` over a
`BoxSetTopology`: every box's cells and points end to end in the joined
layout, one launch group per box shape, positions implicit, the joined fields
and marks as its own. The filters that take an `AMRDataSet` are listed in
`box_set.FILTERS`, each with a test that it gives what it gives box by box,
and any other refuses a hierarchy by name. The plan
[Filters over an AMR hierarchy at once](../../design/plans/amr-box-sets.md)
records why it is a topology, why it covers the whole hierarchy, what a
filter gives back, and the measurements.

AMR's own algorithms read one table of the hierarchy's boxes per device,
`_box_table.box_table(amr, device)`, kept on the hierarchy until
`release_search()`. A `BoxTable` holds every rank's boxes level by level
in global ids, and each level's bins of boxes (`amr._box_bins`, over the
level's boxes' bounding box, at most 16 a box), with searches for the box
holding an index (`find`, `row_boxes`). The ghost fills' `_LevelBoxes` is a
level's view of it.
Projection across box faces (`_amr_faces.py`) and the boundary that
`extract_surface` finds read it too. `probe` and advection still build their
own bins.

## What the design costs on AMR-Wind

AMR-Wind's hierarchy on the CPU of an M1 Max, warm. The first column has
each box's values in arrays of its own, with the work done box by box or by
loops on the host. The second has the joined arrays and the kernels above.

| | separate arrays | joined arrays and kernels | VTK |
|---|---:|---:|---:|
| marks (`AMRDataSet`; VTK's `BlankCells`) | 4.29 s | 0.69 s | 0.29 s |
| `statistics`, volume weights | 11.7 s | 0.80 s | |
| `ghost_cells(amr, 1)` | 28 s | 4.5 s | 38–40 s, levels 0 and 1 only |
| `average_down` | 11 s | 5.9 s | |

Advection gains the most. AMR-Wind's 1000 streamlines of 200 steps took
63.6 s with the boxes as pieces, a particle stopping at every box face and
going on in the next round. Through every level in one launch they take
0.36 s, on 8 CPU threads.

Some parts measured on their own, on AMR-Wind on the CPU:

- **Concatenating and copying back.** Of `ghost_cells`' 28 s box by box, about
  8 s went to concatenating the boxes into their group's buffer and copying
  back box by box; of `average_down`'s 11 s, about 4. In place, neither is
  paid.
- **Finding the fill's sources.** Reading them back and assembling them in
  NumPy took 4.2 s of `ghost_cells`; kernels writing compacted rows take
  0.3 s. Decoding and searching entry by entry took 2.3 s of the source
  kernels; a thread per shell row, finding the siblings that meet the row
  once, takes 0.8 s.
- **Placing values.** Placing each group's own values in its grown arrays by
  one launch, where they are one stretch, takes 0.09 s against 1.3 s box by
  box.
- **`average_down`'s coarse cells.** Searching every coarse cell's children
  cell by cell took 6.6 s. Searching only the cells the hierarchy marks
  `REFINEDCELL`, trying the last fine box found before the bins, takes 0.8 s.
- **Grown boxes' marks.** Made on the host they took 2.2 s; one array per kind
  and group, marked by kernels, takes 0.5 s.

What a box still costs is mostly Python's garbage collector, whose full
collections walk a heap that grows with every box. On AMR-Wind that is about
a third of `vtk_to_dataset` and an eighth of `ghost_cells`.

## The decisions

**Levels of `PartitionedDataSet`s.** The container is a list of levels, each a
`PartitionedDataSet` of boxes, and the ratios between them. The hierarchy
then reuses what pieces already have: a world of MPI ranks,
`tack.communication`, and the pieces' reductions and probe, which see this
rank's boxes as one `PartitionedDataSet` (`_as_pieces`). A box is an ordinary
dataset, so any filter runs on one box.

**The hierarchy is in index space alone.** This is AMReX's model. Which cells
and points a finer level covers is a matter of integer boxes, not positions.
Tack boxes can therefore be images, rectilinear grids or curvilinear grids.
VTK's `vtkOverlappingAMR` can hold images and rectilinear grids. Tack uses
VTK's `vtkAMRBox` cell-index boxes and `vtkGhostType` bits, and AMReX's
ratios per axis, two named fills and `average_down`.

**Image boxes of a level share one lattice.** A level's image boxes have one
spacing and lie on one lattice from one origin, which is VTK's model.
Rectilinear and curvilinear boxes carry their own coordinates.

**Proper nesting is required, with no buffer.** Each fine box, coarsened, lies
within the union of the coarser level's boxes. Every fine cell then has a
coarse cell under it, for `REFINEDCELL` to mark and for `average_down` to
fill. Unlike AMReX, no buffer of coarse cells around a fine box is required.
A ghost entry that neither a sibling nor a coarser box holds is hidden.

**A point bit, `REFINEDPOINT`.** A fine box's corner points coincide with
coarse points that unrefined coarse cells still use. Without a point bit, a
reduction of a point field counts such a location at both levels. With it,
every location is owned at the finest level holding it, interface points
included, and point reductions need not read the cells' marks. Its value, 8,
mirrors `REFINEDCELL`. VTK's point bits are only `DUPLICATEPOINT` (1) and
`HIDDENPOINT` (2), and VTK ignores bits it does not know, so the mark crosses
the interop unharmed.

**Refined data are superseded, not invalid.** A refined cell's values stay
stored and correct. Filters that make new cells (contour, clip, threshold,
slice, surfaces) leave refined cells out, as they leave hidden cells out.
Algorithms whose output is on the same cells, such as gradients and
projections, compute there and may read refined neighbours. Reductions skip
refined cells and points.

**The marks are made with the hierarchy.** The constructor computes them and
returns copies of the boxes with them, so they cannot go stale. Incoming
`REFINEDCELL`, `REFINEDPOINT` and `DUPLICATEPOINT` bits are cleared first, and
the other bits are kept. VTK's `BlankCells` clears an incoming `REFINEDCELL`
the same way. Boxes with ghost cells are refused, since `ghost_cells` grows a
hierarchy's boxes itself.

**Ghost cells and averages are one mechanism.** Every value a box holds but
does not own is a weighted sum of values its owners hold: weight 1 from a
sibling, injection or linear weights from the coarser level, the fine cells'
measures for `average_down`. So each is a `_Fill`: a `tack.communication.Plan`
that stages the sources other groups hold after each group's own values, and
one kernel. It runs over devices and MPI ranks with no code of its own for
either. The weights are integer numerators
over one denominator per group, divided once into each float type
(`_weights_of`), so no device needs f64 to build them.

**Injection for cells, linear for points.** Coarse-to-fine filling takes the
coarse cell's value for a ghost cell and linear weights for a ghost point and
for a ghost cell's position. Both evaluate the coarse field where the ghost
lies, since cell data is constant in each cell and point data is linear in
each cell.

**The storage is the joined array.** The level's values live in the joined
array, and the boxes are views of it. Importing from VTK costs one copy,
where box by box it cost none, but every algorithm that works a level or a
group at a time then takes its values in place. `copy=False` keeps the
no-copy import where VTK's arrays already abut. One array covers the whole
hierarchy on a device, not one array per level, so a level's boxes and a
device's boxes of several levels are both single stretches.

**Groups, never boxes, in a fill.** A fill makes one plan and one launch per
group of boxes on a device. One block and one plan pair per box made 326,480
launches a fill.

**Box pairs on the device, by bins.** Binning makes the cost grow with the
pairs that meet, not with the boxes squared, and the marks need no host loop.
The nesting check sums volumes with `segment_reduce` over the pairs, so it
needs no 64-bit atomics, which Metal and Level Zero lack.

**The metadata is replicated.** Every rank holds every rank's boxes, as
AMReX's `BoxArray` and VTK's metadata are. The marks, the fills' sources and
the box table then need no communication beyond the gather when the
hierarchy is made.

**Two layers of algorithms.** The box set gives breadth: every filter that
works a cell or a point at a time runs over the whole hierarchy. Algorithms
that need the hierarchy itself, its levels, nesting and coarse-fine
neighbours, are AMR's own: the fills, `average_down`, `probe`, advection,
`statistics` and `entropy` a level at a time. They are written on the box
table and the joined arrays, so on a hierarchy kept as a table they make one
box, for the frame and units, rather than all of them (`_rank_boxes.py`).

**Advection's halo across ranks spans a step.** Advection over MPI ranks reads
the parts of other ranks' boxes that a particle can reach in one step from
this rank's leaves. The halo is that wide, from the longest Runge-Kutta stage
displacement and the fastest velocity component. A halo of whole boxes and
one cell happened to give every path of a 1000-seed run bit for bit with one
process. Parts of boxes one cell deep left 16 of 1000 paths different, since
a step can cross several fine cells. How boxes are dealt to ranks matters as
much: on AMR-Wind over two ranks, boxes dealt in file order gave halos of
108M and 28M cells, and boxes dealt by slabs of space 19M and 21M.

**VTK is the reference.** `vtkOverlappingAMR` is the interop format and the
reference for images: the marks are tested against
`vtkAMRUtilities::BlankCells`, and a probe onto an image against
`vtkAMRResampleFilter`. The same hierarchy as images, as rectilinear grids and
as curvilinear grids must give identical marks, ghost cells and values.
On export, VTK takes one refinement ratio per level. A 2D hierarchy of
images refined by `(2, 2)` can export as `vtkOverlappingAMR`. Refining by
`(2, 1)` gives a `vtkPartitionedDataSetCollection` with one partitioned
dataset per level. A hierarchy with curvilinear boxes uses the same fallback.

**Cell-field contours join across levels.** On a 3D hierarchy of axis-aligned
image boxes in one process on one device, `td.contour` joins the centres of
leaf cells into a dual mesh. A floating-point scalar cell field on that mesh
gives a surface without cracks at coarse–fine boundaries. See the
[crack-free AMR isosurfaces plan](../../design/plans/amr-crack-free-isosurfaces.md).

## Considered and not done

- **A flat list of boxes tagged by level.** Levels of `PartitionedDataSet`s
  reuse the pieces machinery; a flat list would not.
- **Points left unmarked, reductions reading the cells' marks.** A level
  boundary would still be counted twice.
- **`HIDDENPOINT` for refined points.** It says the data is invalid, when it
  is only superseded.
- **Conservative or higher-order coarse-to-fine interpolation.** Left for
  later.
- **A level's array built on first use and cached, the boxes keeping their own
  arrays.** No copy on import, but a second copy of every field, and rules
  for when the cached copy is stale. The joined array as the storage avoids
  both. Where boxes are not views of one buffer, the algorithms join them with
  a copy (`tack.arrays._joined`).
- **Turning the garbage collector off while boxes are made.** Its
  collections are much of what a box still costs, but only a process-wide
  switch avoids them.
- **A probe box by box, through `Routing`.** Each box paid an empty probe, a
  locator search and a probe of its points, and `Routing` asked each box
  about the points near it on the host. The levels' lattices replace that.
  `Routing` bins boxes when there are more than a few, for every caller.
- **Per-box storage read in place, and box datasets made lazily.** In situ
  codes keep one allocation per box, and a hierarchy could make its box
  datasets on first access. Both are left for later; the plan's "Not in this
  plan" says why.
- **Crack-free point-field contours.** Point fields use the original boxes'
  cells, so their surfaces can crack at level boundaries.
- **Tagging and regridding, time subcycling, periodic domains,
  non-overlapping AMR and embedded boundaries.** Outside this design.
