# Partitioned data and ghosts

Simulations and VTK give data in pieces: one per MPI rank, one per GPU, or
several per rank from a partitioner. Tack takes such data as it is. A
`PartitionedDataSet` holds the pieces, ghost marks say which piece owns each
shared cell and point, and filters carry those marks so that the owned part of
any filter's output, over all pieces, is the whole dataset's output. This page
records how that is built, the decisions behind it, the measurements that
shaped them, and what was considered and not done.

The user's view is [Data in pieces](../../data/pieces.md), for the container,
the marks and global ids, and [Filters over
pieces](../../visualization/over-pieces.md), for the algorithms. Everything
that communicates is written on the [communication
layer](../../design/communication-layer.md).

## The parts

- **`PartitionedDataSet`** (`dataset/partitioned.py`) is an ordered list of
  this rank's `DataSet`s and a `world`, a `tack.communication.World`. Each
  piece keeps its own topology, numbering, geometry, fields, sets and device,
  and may have no cells. The container has no device of its own.
- **`Ghosts`** (`dataset/ghosts.py`) is `data.ghosts`: one `u8` per cell and
  one per point, in VTK's `vtkGhostType` bits. Either array may be absent.
- **`GlobalIds`** (`dataset/global_ids.py`) is `data.global_ids`: one `i64`
  per point and per cell, the same on every piece holding the entity. Either
  array may be absent.
- **Carrying the marks** is `ghosts.carry_marks`, which `carry` calls, so
  every filter that builds its output through `carry` carries them.
  `global_ids.carry_ids` carries the ids the same way. A filter that builds a
  `DataSet` some other way calls `keep_marks` or `drop_marks`.
- **The matching** (`dataset/_matching.py`) finds the copies of points and
  cells across pieces. `match` keys entries by a hash of their exact value and
  groups them with `tack.communication.sort_by_key`. `owners` gives each entry
  an identity, `(owner << 40) | index there`, and `plan` builds the
  `tack.communication.Plan` that brings values from owners.
- **The algorithms over pieces**:
    - `split` cuts a structured grid into structured pieces, with ghost layers
      if asked.
    - `ghost_cells` adds layers of neighbours' cells to unstructured,
      polyhedral or structured pieces, as `vtkGhostCellsGenerator` does.
    - `ghost_points` adds neighbours' points to point-cloud pieces.
    - `update_ghosts` refreshes ghost values from their owners.
    - `generate_global_ids` numbers points and cells across pieces, as
      `vtkGenerateGlobalIds` does.
    - `remove_ghosts` drops a piece's ghost cells, as `vtkRemoveGhosts` does.
    - `merge_pieces` gathers the pieces into one dataset on one rank.
    - `statistics`, `entropy`, `extract_surface`, `probe`, `advect`,
      `streamlines`, `connected_components` and the point-cloud algorithms
      also take the container, since their answers need every piece.

## The decisions

**A list of whole datasets.** A piece is a `DataSet` like any other. Pieces of
different topology kinds can sit side by side, each keeps its own numbering,
and the VTK interop converts each piece as it converts one dataset. Pieces on
different devices need nothing new, since every `DataSet` already has its
device. The cost is that an algorithm runs once per piece, so per-call host
overhead multiplies by the number of pieces. That is nothing for one to a few
pieces per rank or GPU. It is too much for thousands of AMR boxes, which batch
their boxes themselves (see [AMR and octrees](../../data/amr-and-octrees.md)).

**Only algorithms whose answer needs every piece take the container.** Work on
one piece takes the piece, and the caller loops: `for p in pds:
p.fields["grad"] = gradients(p, "T")`. There is no wrapper that maps a filter
over pieces and no "partitioned field". A loop computes nothing a wrapper
would not, and the loop shows what runs where. The algorithms that do take
the container are the reductions, the algorithms that make ghosts, global ids
and merged datasets, and those that follow points or regions across pieces.
The set grows only when an answer needs more than one piece.

**Ghost marks apart from the fields, in VTK's bits.** `data.ghosts` sits beside
the geometry, not among the named fields. Kept as a field named
`vtkGhostType`, every algorithm would have to look it up by name and could
carry it as data by mistake. The bits are VTK's exactly, so `vtkGhostType`
maps in and out with no translation: `DUPLICATECELL` 1, `REFINEDCELL` 8,
`HIDDENCELL` 32, `DUPLICATEPOINT` 1, `HIDDENPOINT` 2. Tack adds one point bit,
`REFINEDPOINT` 8, which VTK lacks, for AMR. VTK's other cell bits are carried
and not read.

**One owner per entity.** Every cell and point that several pieces hold has
exactly one owner. In every other piece its copy is a ghost, marked
`DUPLICATECELL` or `DUPLICATEPOINT`. Reductions count only owned values
(`owned_values`), so each value counts once across all pieces. The input's
owners come from VTK, from `split`, or from `ghost_cells`. A point several
pieces share belongs to the lowest of them, which is also VTK's rule.

**Filters process the ghosts and carry the marks.** Output made from ghost
cells is what the next step near a piece's edge needs: point normals,
smoothing, a second gradient. So filters process ghost cells, as VTK's do, and
what a filter makes takes the owner of what it came from:

| Output | Owner |
|---|---|
| a cell made from an input cell | its source cell's |
| a point a filter keeps | its own |
| a point on an input edge | the owner of the edge's smallest point |
| a point inside a cell, such as a clip's centroid | the cell's |
| a face that is a side of one cell | that cell's |
| a face two cells share, an edge, a cell with no source cell | the owner of its smallest point |

"Smallest" goes by position, x first, then y, then z (`ghosts._before`). Every
copy of a point has the same position, so every piece holding a shared edge
decides alike with no communication, and the rule needs no global ids. `contour`, `slice` and `clip` also interpolate a crossing from
that same end (`_common._first_end`), so pieces sharing an edge compute its
point, and the values carried there, to the same bits.

**Why a ghost layer is required.** The rule gives each output entity one owner
only if the piece that owns a point holds every cell around it. One ghost
layer guarantees that. With it, the owned output of every filter over all
pieces equals the whole's, cell for cell and point for point
(`test_filters_give_each_piece_its_share_of_the_wholes_output`). Without ghost
cells the rule fails in two ways. A contour point on an edge in the cut is
owned where the edge's smallest point is, and that piece may hold no cell
containing the edge. And `threshold` keeps the points its kept cells use,
while a shared point's owner may keep none of the cells using it.

**Outputs that cannot be placed say so.** A piece with duplicate points and no
duplicate cells is taken to have no ghost layer (`ghosts._unplaceable`). A
filter on such pieces that makes points on edges, faces or edges, or keeps
points for kept cells, records what it lost in `_ghosts_lost`, a `_Lost` with
a reason for cells and one for points. Reductions refuse such outputs and name
the reason, rather than count shared values wrongly. A filter whose cells came
one each from input cells keeps their marks and loses only its points', so
cell reductions still work on it. `generate_global_ids` of a lost output
matches every point by position and marks it again, which is the remedy the
refusal names.

**Hidden and refined cells are never processed.** `HIDDENCELL` marks data that
is not valid at that place, such as a blanked cell. `REFINEDCELL` marks an AMR
cell that a finer level covers. Output from either would overlap the real
output and feed neighbour computations before anything removed it. VTK carries
hidden cells through its filters, and Tack does not. Filters that make cells start
from `visible(data)`, which extracts the other cells: one place for every
filter, instead of a test in every kernel. The cell locator is the exception.
`CellLocator.find` takes the marks (`hidden`) and leaves masked cells out
itself, so `probe`, `advect` and `streamlines` keep the dataset and its cached
locator. Ids the caller chose, such as faces or edges, and a reused locator
refer to the whole dataset, so they are refused on data with hidden cells
(`refuse_hidden`).

**`remove_ghosts` keeps the points a piece owns.** It drops the cells
reductions skip and the points no remaining cell uses, except points the piece
owns. A contour point on an edge belongs to the piece owning the edge's
smallest point, and that piece's cells around the edge can all be ghosts.
Keeping every owned point keeps each point's one owner, so reductions over the
result are unchanged. A structured piece whose remaining cells form a block
stays structured. `dataset_to_vtk` keeps the marks, so pieces with ghosts can
go to VTK as they are.

**Global ids are optional, and carried where an entity is kept.** Nothing in
the marks' rules needs global ids. They serve exact matching across pieces,
merging, and rules that break ties by id. `carry_ids` gives them to points and
cells that a filter keeps (`Same` and `Take` maps). What a filter makes, such
as a contour's points or a surface's faces, has none, as in VTK.
`generate_global_ids` numbers each piece's owned entities by
`exclusive_scan`, piece 0's first, and brings copies their owner's ids through
a `Plan`. On pieces from `ghost_cells` it reuses the plans `ghost_cells` kept.
It equals `vtkGenerateGlobalIds` on pieces without ghost cells.

**Rules that break ties by index need global ones.** A rule that decides by a
local index can decide differently on two pieces that share an entity.
`tetrahedralize` alternates its split of a shared quad by the parity of the
whole grid's index, which `StructuredTopology(offset=)` gives, and ranks other
cells' corners by global id where there are global ids. Neighbouring pieces
then split a shared face alike (`test_conforming_pieces.py`). The owner rule
orders by position, which is global already.

**Ghost generation is matching on the host and exchanges on the devices.**
`ghost_cells` of unstructured pieces works in four steps:

1. Each piece keys its boundary points by a hash of their exact coordinates
   (`_matching.position_bits`, -0 taken as 0), or by their global ids when
   every piece has them, and `sort_by_key` brings every copy of a point to one
   block.
2. There, copies on different pieces are matched (`_matching._pairs`), and
   each piece hears which other pieces hold each of its boundary points. The
   point's owner is the lowest piece holding it, and its identity everywhere
   is `(owner << 40) | index there`.
3. Each piece sends each neighbour the cells that use a point they share,
   with those cells' points (identities, positions, point fields) and cell
   fields.
4. Each piece appends what it received: the cells marked `DUPLICATECELL`, and
   points it lacks, one per identity, marked `DUPLICATEPOINT`.

More layers (`layers=n`) are worked out first in `n` rounds of identities only
(`_needed`): each piece asks for the cells around its frontier, every piece
offers its cells within `n` steps of its boundary, and requests and offers meet
in a sort. The cells then go in one exchange. Ghost generation is set-up work,
done once per decomposition, so the host is fast enough for the matching.
Polyhedra travel with their faces wound outward, and the receiving piece
matches faces again, so a face a ghost shares with an own cell is one face.

**Structured pieces stay structured.** Pieces that tile a box of cells, each
placed by its `topology.offset`, take `_structured_ghosts.py`. Each grows to
its block plus `n` cells, as far as the box goes. Owners follow by arithmetic
on global indices: a cell belongs to the piece whose block holds it, and a
point to the lowest such piece, as `split` decides. The two plans that fill
the ghosts are built by the same arithmetic, with no matching.

**`ghost_cells` keeps its exchanges, and `update_ghosts` runs them.** A filter
that needs each entity's neighbours is right on what a piece owns and wrong
on the rim of the ghost layer. Refreshing the ghosts makes a second such
filter right too. `ghost_cells` keeps two plans in the result's
`_ghost_plans`: points from their owners, cells from the pieces that sent
them. `update_ghosts(pds, *fields)` runs one exchange for every point field
and one for every cell field. For fields of higher order it makes a plan per
space on first use (`_node_plans`). A node's owner is the lowest piece with a
cell of its own that has the node, so a node on a shared edge or face is
owned with that entity's points.

**Matching within a tolerance.** Pieces from some codes hold copies of a
shared point that differ in their last bits. `tolerance=` on `ghost_cells`,
`generate_global_ids` and `merge_pieces` matches points at most that far
apart (`match_positions`). Points are binned into lattice cells a little over
two tolerances wide, and two near points meet in each one's home cell.
`settled` then swaps identities between partners until chains of near copies
agree on one owner.

**Every rank agrees before the first collective.** An algorithm over pieces
checks its arguments against the pieces it holds: a field's presence, kind,
width and units, the cells' kinds. A rank with no pieces, or with pieces that
pass, cannot know that another rank's failed, and would wait forever in the
next collective. `partitioned.agree` runs the checks and gathers their
outcomes, so a refusal raises the same error on every rank. `common_origin`
makes the same gather refuse pieces on two origins, in two spatial units or at
two times, before positions are compared.

**Moving pieces to a device keeps them in one allocation.**
`PartitionedDataSet.to_device` puts the positions, and each field the pieces
hold alike, in one array on the device, each piece's values a view of it. So
`advect` and `streamlines`, which read a rank's pieces as one mesh, read them
in place there, with one copy on the device.

**Merging is an explicit last step.** One owner per entity and marks make
reductions right without merging anything. A merged dataset is wanted only to
write one file or to hand the data to code that knows no pieces.
`merge_pieces` gives it on one rank. Structured pieces that tile a box give the
box's `StructuredTopology`. Anything else goes through `generate_global_ids`
and gives an `UnstructuredTopology` ordered by cell id.

## The measurements

- **Lost points without ghost cells.** On a two-piece wavelet without ghost
  cells, `threshold` lost 36 of 1028 points: their owners kept none of the
  cells using them. This is why such outputs record that they lost their
  marks.
- **Lost points in `remove_ghosts`.** Dropping the points only ghost cells
  used lost 29 of 847 owned contour points, on edges whose owner's cells
  around them were all ghosts. This is why `remove_ghosts` keeps owned
  points.
- **Hidden cells in the locator.** A repeated probe of a 128³ box with a
  tenth of its cells refined took 190 ms when it extracted the visible cells,
  since each call's new topology built a new locator, and 31 ms with the marks
  given to the cell search.
- **Grouping copies.** Sorting the matched rows as `np.unique(axis=0)` did was
  7 of `ghost_cells`' 18 seconds over 128 pieces. `_matching._pairs` takes
  the runs of sorted keys as the groups and sorts by value only where two
  values hash alike.
- **Ghost cells against VTK.** `ghost_cells` gives the cells, points, marks
  and values `vtkGhostCellsGenerator` gives on the same pieces
  (`test_ghost_cells_are_vtks`), and the same as `split`'s ghost layer, in one
  process, on two devices and on two and three MPI ranks.

## Considered and not done

- **One dataset with a piece id per cell**, the pieces as `Set`s. Every
  algorithm would then run in one launch over all pieces. But pieces of
  different topology kinds could not share it, every piece would renumber
  into one index space, and interop would always copy.
- **A wrapper that maps filters over pieces, and a partitioned field.** VTK's
  Python wrappers have parallel arrays for NumPy-style convenience. A loop
  over pieces computes the same and shows what runs where.
- **A reserved field named `vtkGhostType`.** Algorithms would look it up by
  name and could carry it as data by mistake.
- **A `Set` of owned cells as the iteration domain.** It serves cell loops,
  but gathers ids on every launch and has no place for point marks or the
  other bits.
- **Carrying hidden cells through filters, as VTK does.** Their output would
  overlap the real output and feed neighbour computations.
- **An `is_hidden(c)` test in every cell view,** compiled away without marks.
  Extraction in one place serves every filter. The cell search, where
  extraction cost the most, takes the marks instead.
- **One-pass mergeable moments for every `statistics` call.** Each piece's
  moments are two-pass, and the pieces' are combined pairwise, in global piece
  order. The single-dataset path keeps its more accurate two passes.
- **VTK's owners for global ids on ghosted pieces.** `vtkGenerateGlobalIds`
  makes the lowest piece holding any copy, ghosts included, the owner, and
  remarks the copies. Tack keeps the marks' owners, so ids never contradict
  marks the data came with.
- **Unstructured partitioning, load balancing and redistribution in Tack.**
  `split` cuts structured grids only, for tests, examples and simple runs.
  Unstructured partitioning stays with VTK's `vtkRedistributeDataSetFilter`
  or the application. Rebalancing pieces is not planned for now.
- **Communication helpers per algorithm**, each calling mpi4py. Every
  algorithm here is written on `tack.communication` instead, which also runs
  pieces on several devices in one process.
