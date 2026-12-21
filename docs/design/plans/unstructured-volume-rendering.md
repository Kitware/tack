# Volume rendering of unstructured meshes

**Status: proposed.** Issue [#700](https://github.com/Kitware/tack/issues/700), 2026-12-16.
Steps 1 and 2, rounds (D9), pieces in one process (D6), `redistribute` and ranks
(D7) are implemented on the branch `vis/mesh-volume-700` (results below).

## Summary

`tack.rendering` renders AMR hierarchies (`AMRRenderer`), and octrees once
[#695](https://github.com/Kitware/tack/pull/695) merges. It has no renderer for
meshes of cells: unstructured meshes of any shape and polyhedra, curvilinear grids,
and curved cells. A prototype exists outside Tack (`tack_mesh_volume.MeshRenderer`,
on a local study branch). It was measured on the blunt fin,
on the blunt fin and its mirror over two MPI ranks, and on a curved disk (order-2
geometry, order-4 field). This plan brings that renderer into `tack.rendering` as
`MeshRenderer`. It is built on what main already has: the shared march, the
dataset's cell search, its fields by cell id, and the ranks' compositor.

The prototype predates all four, so it has its own copy of each: a march, a walk
from cell to cell, a search kernel, and a compositor. The port keeps its measured
lessons, not its code:

- a hint per ray;
- a walk from the last cell across the face a point lies beyond;
- empty space skipped by the cells' boxes;
- the opacity unit taken from the median cell;
- pieces handed rays across the faces they share;
- launches bounded, and a still given up between them.

The decisions:

- **D1:** a sampler for the shared march, rather than the prototype's march.
- **D2:** a hint per ray, carried by the march, and a walk from it.
- **D3:** the search inline in the march, rather than a kernel of its own.
- **D4:** step size, opacity unit, and empty space.
- **D5:** which meshes and fields it takes.
- **D6:** pieces in one process.
- **D7:** pieces over MPI ranks, redistributed into kd regions.
- **D8:** the API.
- **D9:** rounds of bounded launches, and interrupts, for every renderer.
- **D10:** two compositors for every renderer over ranks, ordered (convex) and
  re-entrant, made as fast as IceT's or faster; fragments without redistribution;
  opaque geometry composited first; interrupts, deadlines and progressive pictures
  over ranks.
- **D11:** what `tack.communication` needs for compositing: exchanges between known
  partners, messages as they arrive, and a flag one rank raises for all.
- **D12:** the compositors in VTK's WebGPU renderer over ranks: every rank renders
  its own geometry, and the compositor runs in the external volume mapper's
  post-rasterization step, called on every rank. On WebGPU it is the only
  compositor, for geometry as well as volume.
- **D13:** what rendering adds to each rank's memory, kept small for in situ: the
  fragment record from a pool sized by the frame's demand, AMR's copies let go or
  made smaller, the frame marched by tiles, and AMR sampled in place without bricks.

## Where things stand

- **The shared march** (`tack.rendering._march.march`) takes any *sampler*: a device
  class whose `sample(p, first, stop)` gives `(value, size, valid)`.
  - It steps `sample_distance` times `size`, and composites front to back.
  - It skips empty space by macrocells and divided macrocells, from the per-cell
    value ranges the renderer's builder gives `VolumeRenderer`.
  - It is one launch a picture, with the steps a ray takes bounded (`most`).
  - The sampler is stateless: nothing is carried from one sample of a ray to the
    next.
- **`AMRRenderer`** samples tents across levels. Over ranks, each rank renders its
  kd region (`region=`), and `_ranks.composite` composites the pictures front to
  back (`front_to_back` over the kd tree). #698 does the same for octrees.
- **The dataset's cell search** (`tack.dataset.by_id`, advection's):
  - `mesh_search(data, locator, neighbors=True)` gives `find(p)` (the bins) and
    `find_from(p, hint)`. The second tries the hint cell, then the hint's face
    neighbours, then the bins.
  - It takes tetrahedra, hexahedra, wedges, voxels, polyhedra (by their fans),
    curvilinear grids (`_GridSearch`) and curved cells (`curved_cells`). Pyramids
    always go to the bins.
  - `with_masks(marks)` leaves hidden and duplicate cells out.
  - `field_by_id(data, field)` gives a field's value from `(e, kind, pc, tet)`, for
    point fields, cell fields and higher orders.
- **Pieces as one mesh** (`algorithms/_piece_set.piece_set`, #559): a rank's pieces
  of unstructured cells as one mesh, so particles cross pieces inside one launch.
  - It applies only to unstructured shaped cells with straight geometry, on one
    device. Polyhedra, structured grids and curved pieces go piece by piece.
- **The prototype** (`tack_mesh_volume.py`, 1,660 lines), measured on Metal:
  - It has its own march, in rounds: a march launch, a search kernel for the rays
    that lost their cell, and a compaction, repeated until no ray waits.
  - Its own walk crosses faces from the last sample's cell, at most 32 cells.
  - Blunt fin, one half (1.01M cells): 186 ms.
    - 23M samples, at 120M samples a second.
    - About 50 ms of 265k searches: 154k rays entering, and 111k misses through
      empty space inside the cells' boxes.
  - The rounds have a long tail: about 54 rounds of about 6 ms on the disk, the last
    30 carrying 1 to 5 rays. That puts a floor of 200 to 300 ms under any picture
    size.
  - Still frames go in rounds of about 15 ms, which a press gives up; moving frames
    come from the field resampled onto an image.
  - Disk in 4 pieces, one process: within 1/255 of the single mesh, but 3.1 against
    1.46 s, because each round runs the pieces' launches one after another.
  - Blunt fin and its mirror on 2 ranks (2.02M cells): 164 to 170 ms, against 204
    to 207 ms on one rank. The partition was orderable by a plane.

## D1: a sampler for the shared march

**Recommendation:** `MeshRenderer` is a `VolumeRenderer` whose sampler is the
dataset's search and field, marched by the shared `march`. The prototype's march,
walk and search kernel are not ported.

- One march means one set of fixes: a fix to stepping, opacity or skipping reaches
  every renderer. The prototype's march and main's have already diverged (for
  example, main's stretches add up to a ray's length exactly in f32).
- The dataset's search already handles every shape, the fans, curved cells and
  masks. The prototype's walk duplicates it for hexahedra, wedges and polyhedra
  only.
- **Against:** the prototype is measured and the port is not. Validation measures
  the port against it on the same data (the blunt fin, the disk, the mirror).

**Outcome:** as recommended. On the blunt fin the port is twice the prototype's
speed; on the disk, the same, once the search walks (D2).

## D2: a hint per ray, and a walk from it

A sample's cell is mostly the last sample's cell or a face neighbour of it.
`find_from` tests a few cells there, where the bins test 50 to 100. That needs the
last cell, which a stateless sampler does not have.

**Recommendation:** the sampler protocol gains the hint. `sample(p, first, stop,
hint)` returns `(value, size, valid, hint)`. The march keeps `hint` per ray, starting
from -1 ("none").

- The AMR and octree samplers return the hint unchanged, and their pictures stay
  the same bit for bit. The octree sampler could later keep its leaf there.
- **The protocol is not released.** tack-rendering is new since 0.8
  (`changelog.d/tack-rendering.md`), so it can change without a deprecation.
- **Alternative:** a second method, `sample_from`, which the march calls when the
  sampler sets a constant. It keeps the old signature, but it adds a second
  protocol to document and test, for a package nobody has used yet.
- #695 adds `OctreeTents.sample`. Whichever lands second takes the new signature.

**Outcome:** as recommended (AMR's pictures bit for bit), and one change found by
measuring. `find_from` tried the hint's six face neighbours in turn, then the bins.
In a curved cell each try is a Newton solve on the cell's own map, and a point
across an edge or a corner, or several cells on after a skip, missed all seven: on
the disk, 32% of the samples went to the bins, and the port took twice the
prototype's time. `find_from` now walks, as the prototype did: from a cell that
does not hold the point, across the face the point's coordinates there lie farthest
beyond, up to 8 cells. A cell is still taken only where it holds the point well
inside, so the answers are the bins', bit for bit (advection's tests, on every
shape), and advection's `neighbors=True` walks too. On the disk the samples going to
the bins fell to 14%, nearly all of them points no cell holds.

## D3: the search inline in the march

**Recommendation:** each sample's search runs inside the march kernel, as AMR's
samples do. A sample whose hint misses calls `find` (the bins) there, rather than
pausing for a search kernel of its own.

- **For:**
  - No round waits on searches, so there is no tail: the 200 to 300 ms floor goes.
  - No rays are compacted for a search.
- **Against:** the prototype moved its search into a kernel of its own because it
  "made every ray pay for its registers" in the march kernel. That measurement was
  not recorded.
- **Measure it,** against the prototype on the blunt fin and the disk; if the
  inline search costs more than 20%, rays that miss their hint pause for a search
  kernel instead.

**Outcome:** kept. The inline search is not what cost the disk: the port was as slow
on the CPU, which has no register pressure, and the walk (D2) closed the gap.
Bounded launches came back for another reason (D9), with the search still inline.

## D4: step size, opacity unit, and empty space

**Recommendation:**

- **Step:** `size` is the sample's cell size, its box's diagonal over √3, as in the
  prototype. A ray steps `sample_distance` of the local cell, as AMR's rays do.
- **Opacity unit:** the median cell size, as in the prototype. `unit_distance`
  counts median cells.
  - `VolumeRenderer` uses `cell` both as the unit and as the smallest step in
    `_most_steps`.
  - A mesh's smallest cell can be orders of magnitude below its median (boundary
    layers), so the two are split: `cell` stays the unit, and a new `finest`
    (default `cell`) bounds the steps.
- **Macrocells:** 128 along the longest axis. Each one's range is the union of the
  ranges of the cells whose boxes meet it.
  - A cell's range is the range of its point values (or its cell value). That is a
    bound for linear cells and constants. A vector field's magnitude is bounded by
    the distance from zero to the box of its points' components, and its greatest
    point's.
  - For a field of higher order the nodal range is not a bound. Overshoot could hide
    a visible value. So a macrocell any such cell meets is never skipped by value,
    only by coverage, until fields can give bounds.
- **Holes:** a divided macrocell that no cell's box meets has an empty range, so it
  is skipped as AMR's empty space is. This is the prototype's `covered` grid, in the
  form main already has (`divided`). Macrocells are divided where their smallest
  cell is at most half a divided cell, as AMR's are.
- **Misses inside boxes:** a sample no cell holds returns `valid` 0. Its step is the
  smallest cell meeting its macrocell, doubled for each miss in a row (the hint
  counts them, negative), up to the median cell. A ray then comes back into the mesh
  within one step of the boundary, as at any boundary, with no bisecting back.

**Outcome:** as recommended.
- The prototype's padded nodal ranges (a quarter of the spread past the nodes, a
  guess rather than a bound) made no measurable difference on the disk, so none is
  taken.
- Dividing every macrocell a cell meets cut the disk's searches that find nothing
  from 688k to 251k but took no less time, so the rule stays AMR's.
- Doubling through misses took about 5% off the disk.
- **A difference that remains:** the prototype stepped by the cell's box along the
  ray (the least of each axis' extent over the ray's travel along it), up to 1.7
  times the port's step in a cube seen at an angle; thin cells crossed across their
  thickness took short steps. The port takes more samples at one `sample_distance`
  and is more accurate for it (below). A step along the ray needs the ray's
  direction in the sampler: a follow-up, for boundary layers.

## D5: which meshes and fields

**Recommendation:** whatever `mesh_search` and `field_by_id` take, with nothing
specific to the renderer.

- **Meshes:** unstructured meshes of any 3D shape, polyhedra, curvilinear and image
  grids, and curved geometry, each sampled in its own cells (a polyhedron in its
  fan's tetrahedra, as the dataset interpolates it). Pyramids work but always search
  the bins, which is a known cost to note, not a refusal.
- **Fields:**
  - Point fields are interpolated in the cell; cell fields are constant in it.
  - Higher orders go through `field_by_id`'s views (the disk's order-4 L2 field).
  - A vector field is rendered by its magnitude, as in the prototype.
- **Refused:** 2D cells, polylines and points (no volume), with an error naming the
  shapes.
- **Masks:** hidden and duplicate cells are left out (`with_masks`), so a ghost
  layer is not counted twice.

**Outcome:** as recommended.

## D6: pieces in one process

**Recommendation:**

- **One mesh where `piece_set` takes them** (unstructured shaped cells with straight
  geometry, on one device). One search, so a ray crosses pieces inside one launch.
  This replaces the prototype's links between pieces.
- **Otherwise, each piece on its own:** polyhedra, structured grids and curved
  pieces each render their own region and are composited in order, as ranks are
  (D7). This works where the pieces' boxes are orderable, and is refused otherwise.
- **Follow-up issues:** extending `piece_set` to polyhedra, structured grids and
  curved geometry. Advection gains the same from that.
- Over ranks, D7 redistributes the pieces first; on each rank the cells received are
  pieces in one process.
- **Not:** merging the pieces (`merge_pieces`). It costs 0.94 s on the blunt fin's
  six pieces, and it doesn't take curved cells.

**Outcome:** one change. A curvilinear grid cut by index ranges (`split`) has pieces
whose boxes overlap in space, since the cuts follow the curved grid lines: the blunt
fin in four pieces had no planes, and was refused. Structured grids of straight
geometry are now listed as unstructured hexahedra first (`extract_cells`, a copy of
their cells and points) and joined by `piece_set` as one mesh. Rendering by regions
is left to polyhedra and curved cells.
- The blunt fin in four pieces with a ghost layer, curvilinear and tetrahedralized,
  renders the whole grid's picture exactly, in 15 to 30% more time on Metal at
  1280×800 (73-80 against 63-76 ms; 129-136 against 100-108 ms): a ray crossing
  from piece to piece searches the bins, as the pieces' faces are not linked. The
  prototype's four pieces took twice the single mesh's time.
- The unit of opacity, the finest cell and the default range are those of the cells
  a sample can reach: the joined mesh's hidden ghost copies had moved a curvilinear
  grid's median cell by 2%.
- Polyhedral pieces render by regions within a step of the whole mesh where the
  regions meet, and exactly for a constant field; overlapping ones are refused.
- **Follow-ups:** `piece_set` taking structured pieces without the copy (advection
  gains too), and linking the faces pieces share, so a crossing walks rather than
  searching the bins.

## D7: pieces over MPI ranks

A solver's partition is generally not orderable: its pieces interleave, and a
curvilinear grid's pieces, cut by index ranges, overlap in space (the blunt fin's
four did, D6). So the partition the data arrives in is not the one it is rendered
in.

**Recommendation:** redistribute the mesh into kd regions, one a rank, and render
each region where it lands, as ParaView does.

- **Cuts.** A kd tree over the cells' centres, balanced by cell count, one leaf a
  rank, every rank holding the same tree, so the cuts and their order need no
  further agreement. Gathering every centre on every rank is too much for a large
  mesh: each split is found from what is gathered small (a sample of centres, or a
  histogram along the split's axis), as VTK's `vtkDIYKdTreeUtilities::GenerateCuts`
  finds its cuts. `tack.dataset._kd.kd_regions`, which cuts AMR's boxes, is the
  model; whether it serves cells as they are is for the step to find. Where the partition is already orderable (`orderable` over the
  ranks' own-cell boxes: the blunt fin and its mirror), its planes are the cuts and
  nothing moves.
- **Cells move once,** a dataset or a time step, not a frame: each cell to every
  region its box meets (`tack.communication`'s `Routing` and `exchange`), with its
  points and the field. A cell that crosses a cut lands on both sides
  (`ASSIGN_TO_ALL_INTERSECTING_REGIONS`, in VTK's terms), and needs no splitting:
  each rank clips its rays to its region (`region=`), so a copy is sampled only on
  its own side, and each stretch of a ray is counted once. Curved and higher-order
  cells stay whole. The copies cost a surface's worth of cells. On a rank the cells
  it receives from several ranks are pieces, joined as one mesh as in D6.
- **A filter of its own,** in `tack.dataset`: `redistribute(partitioned, cuts,
  boundary="duplicate")`, the cells to every region they meet, marked
  `DUPLICATECELL` where the region does not own their centre; `boundary="split"`
  clips them at the cut planes instead (new cells, polyhedra or simplices, where
  they cross), for what is drawn rather than marched (below). Other algorithms over
  ranks can take it too; Tack has the parts (`Routing`, `exchange`, `kd_regions`, the
  plane clip) and no such filter yet.
- **Rendering.** Each rank renders its region alone, rounds and `stop` included,
  and the ranks composite their pictures in the tree's order for the view
  (`_ranks.composite`, direct send). Nothing crosses ranks during a frame but the
  pictures.
- **Opaque geometry with the same cuts.** A surface drawn with the volume (a body, a
  contour, an outline) is distributed with the same kd tree, split at the cut planes
  (`redistribute(..., boundary="split")`, or VTK's `vtkRedistributeDataSetFilter`
  with the renderer's cuts). Each rank then draws its own geometry, ends its rays at
  that geometry's depth, and composites geometry and volume as one picture in kd
  order: no depth image is gathered or broadcast. This is ParaView's ordered
  compositing (`vtkPVRenderViewDataDeliveryManager` redistributes the other
  representations to the volume's cuts). The renderer exposes the cuts
  (`MeshRenderer.cuts`) for the geometry's side.
- **The prototype's way, kept as a special case:** an orderable partition renders
  where it is, as above.
- **Not done:** rays migrating between ranks through `Routing`. It moves no data, but
  exchanges rays every round of every frame (dozens a frame): latency bound for
  interactive frames, where redistribution moves data once. Worth it only for data
  too large to move that changes every frame.

**Outcome:** as recommended, but for the split boundary.
- `tack.dataset.redistribute(partitioned, cuts=None, fields=None)` and
  `kd_cuts(partitioned, parts=None)`, with `Cuts(tree, regions)` and its
  `region_of`. Each split is found from at most 4096 sampled centres a rank, and
  cuts halfway between two centres rather than through a layer of them (a cut on a
  centre sent a whole layer of a structured mesh's cells to one side: 180, 300 and
  600 cells in three regions where 360 each were asked). Input ghost cells stay
  behind; each cell is sent by its owner.
- Unstructured shaped cells of any dimension and structured grids (as hexahedra),
  point and cell fields; a curved geometry and fields of higher orders (`H1`, `L2`
  of one order) travel cell by cell with their nodes, numbered again by each region
  (`_cell_nodes`, as `ghost_cells` moves them), a curved cell counted by the box of
  its nodes widened by a quarter for its bulge. Polyhedra, `L2` fields whose order
  varies by cell, and a split of curved cells are refused, naming #700.
- In one process, pieces `piece_set` cannot join (curved cells, higher orders) are
  redistributed into one region: one mesh. Rendering by regions is left to
  polyhedra.
- `MeshRenderer` over ranks: the ranks' own planes where they have them, else
  `kd_cuts`; each rank renders its region, rays clipped to it, and
  `VolumeRenderer`'s ranks path composites on rank 0. The unit of opacity is the
  median of every rank's own cells, exact while each rank's cells fit a 4096 sample:
  the median of the ranks' medians put a constant field's opacity 0.003 off on a
  curvilinear grid. `renderer.cuts` holds the regions, for geometry.
- On 2 and 3 MPI ranks, interleaved tetrahedra and a curvilinear grid's pieces give
  one process's picture of the whole mesh within 1e-7 for a constant field and
  7e-4 for a varying one, where regions restart their steps.
- **Geometry: clipping planes** (berk, 2026-12-16). Geometry drawn with the volume
  is redistributed with duplicates, as the volume is, and each rank draws it with
  its region's planes between regions as the mapper's clipping planes
  (`Cuts.clipping_planes`, normals into the region): no new cells, the GPU
  discarding what lies outside the region.
- `boundary="split"` is there too, for geometry going where nothing clips: each
  region clipped by its interior planes in turn. A clip by the region's box placed
  crossings wrongly near the box's edges (the box's function is not linear there):
  a surface lost a quad's area at each corner of a region. Split solids and
  surfaces measure the whole's, on one process and over 3 ranks.

## D8: the API

**Recommendation:** `tack.rendering.MeshRenderer(data, field, macrocells=128)`.

- `data` is a `DataSet` or a `PartitionedDataSet`. The partitioned dataset's `world`
  says whether the pieces span ranks.
- `render` and `render_over` are `VolumeRenderer`'s: the view, size, table, `lo` and
  `hi`, depth, `sample_distance`, `unit_distance`, `jitter`, `divide`, `region`, and
  D9's `round_ms`, `budget` and `stop`.
- **Name:** "mesh" for any mesh of cells, beside `AMRRenderer` and
  `OctreeRenderer`.
- **Docs:** `docs/reference/rendering.md`, the README's "What's here", and a
  changelog entry.

**Outcome:** as recommended. A count of the samples that went to the bins
(`searches`, as the prototype reported) was dropped (berk, 2026-12-16): it changes
no picture, and would cost every sample an atomic and `find_from` a report of its
path. For a performance investigation, count as the disk's was counted: a copy of
the search class whose `find` adds to a counter (`tack.atomic_add`) before searching,
and a sampler whose `sample` counts the samples, swapped into the renderer
(`renderer._marched`).

## D9: rounds of bounded launches, and interrupts, for every renderer

The march was one launch a picture. A GPU that drives a display gives up a launch
that holds it for seconds: on macOS, the disk at steps of 0.05 in one launch failed
with "Impacting Interactivity". And a still frame could not be given up for a press,
as the prototype's could.

**Recommendation:** the shared march goes in rounds, for every renderer (AMR, mesh,
and octree once it is on the new protocol).

- **Each ray's state lives in arrays** (where it is, its colour so far, its hint, its
  steps, whether its next step is a first), read at a launch's start and written at
  its end. A launch marches a list of rays, each at most a budget of steps; the rays
  still going are counted and gathered between launches (about 1 ms on Metal). A ray
  goes on from where the last launch left it, so the picture is one launch's, bit for
  bit.
- **`round_ms`, 50 by default:** the budget follows the rounds' times toward that
  many milliseconds a launch, at most doubling or halving a round, with no cap: the
  prototype's capped budget made its tail. `round_ms=None` (with no `budget`) is one
  launch, as before.
- **The first round's budget** comes from the rate the renderer's last first round
  managed (ray-steps a millisecond), so a fast picture is one round; the first render
  starts from 8 steps a ray.
- **`budget`** sets the steps a ray takes a launch: the first round's with
  `round_ms`, every round's without.
- **`stop`** is asked before each round (before the one launch, without rounds):
  true gives the rest up, the rays keeping what they gathered, and `interrupted`
  says so. Over ranks, each rank asks its own, and a press reaches only the rank
  that hears it; D10's interrupts over ranks carry it to the others.
- **Out of scope:** proxies for moving frames (the prototype's resampled image), the
  same for every renderer and their own change.

**Outcome:** as recommended.

| Metal | One launch | Default rounds |
|---|---|---|
| AMR test hierarchy, 640×400 | 2.1–2.8 ms | 2.7–3.4 ms, 1 round |
| AMR test hierarchy, 1280×800 | 3.4–3.5 ms | 3.9–4.0 ms, 1 round |
| Blunt fin, 640×400 | 19.5–22.6 ms | 19.9–23.3 ms, 1 round |
| Blunt fin, 1280×800 | 59–96 ms | 57–71 ms, 1 round |
| p4 disk, 1280×800 | 1.67–1.77 s | 1.48–1.55 s, about 35 rounds |
| p4 disk at steps of 0.05, 1280×800 | killed by the driver | 11.7 s, 127 rounds of at most 141 ms |

Starting every render from 8 steps a ray cost a fast picture three or four rounds
(the blunt fin at 640×400 took 28 ms against 20), which the rate from the last
render removed.

## D10: two compositors, and fragments without redistribution

Redistribution (D7) moves the cells once a dataset or time step. Data too large to
move, or that changes every frame, wants the cells left where the solver put them.
And every renderer over ranks composites: AMR and octrees their kd regions (an
octree rank several boxes, #698), meshes their regions or, left in place, the
stretches of each ray a rank's cells hold. So `tack.rendering` gets two
compositors, shared by every renderer, each made as fast as IceT's
(`ThirdParty/IceT` in ParaView, read for this) or faster.

**Recommendation:**

- **The ordered compositor** (convex): one premultiplied RGBA a pixel a piece, the
  pieces in one visibility order (a convex region each), or one depth a pixel
  (z-buffer, for geometry, where order does not matter). AMR's and the octree's
  regions, redistributed meshes, and geometry composited first.
- **The re-entrant compositor**: a list of fragments a pixel, each `(near, far,
  RGBA)` along the ray's line, a rank's sorted by depth; ranks' fragments interleave
  along a ray but never overlap. Meshes left where they are
  (`MeshRenderer(..., mode="fragments")`).
- `mode="redistribute"` (D7) stays the default.

### What both take from IceT

- **Sparse images.** Pixels nothing reached (alpha 0, or depth at the far plane)
  are runs, not pixels: an image is runs of inactive and active pixels, the active
  ones packed. Images are made sparse straight from the render, which already
  covers only its region's screen rectangle (`screen_rect`; IceT's floating
  viewport), and stay sparse until the end.
- **Sparse composited with sparse.** Two sparse images composite without unpacking:
  where both are inactive the result is one run, where one is, the other's span is
  copied, and only pixels active in both are blended (IceT's
  `icetCompressedCompressedComposite`: O(runs + active pixels)). On a GPU a run
  stream is cut into chunks of pixels, each chunk's runs indexed, so a thread a
  chunk walks both streams.
- **Radix-kr** (IceT's default): ranks in groups of k (8), each group splitting its
  share of the image k ways and each member compositing one part from the others',
  round after round; ranks left over when k does not divide join the last group as
  senders only, so a prime count is not direct send among all of them. Partition
  sizes do not depend on the factors' order. Every receive is posted before the
  sends, sends go out in a pivot order so no rank is everyone's first, and each
  part is composited as it arrives (D11's arrivals) up a binary tree of the
  group's partners, the last composite writing the result in place.
- **Order kept by adjacency.** Over is associative, not commutative: each round
  combines adjacent ranges of the visibility order only, the lower in front, so
  the tree's shape is free and the result exact.
- **Interlacing.** The image is cut into as many blocks as final parts, block `p`
  moved to `bit_reverse(p)` before the first round, so every part at every round
  samples the whole screen and a volume in the middle of it does not load a few
  ranks; it is never undone, each final part's offset being its block's.
- **Background (0, 0, 0, 0)** while compositing; a coloured background blended once
  under the final picture.
- **Buffers kept** a renderer from frame to frame, packaged without copies (a sparse
  image is sent as it is stored), and the phases timed (compress, interlace,
  composite, communicate, collect) with the bytes sent.

### Beyond IceT

- **On the device.** Making images sparse, compositing and interlacing are Tack
  kernels on the renderer's device, and messages go GPU to GPU where MPI is
  GPU-aware (`tack.communication`); IceT works on the host.
- **Compressed collection.** IceT gathers the final parts to the display rank
  uncompressed; here they are gathered sparse and unpacked there once.
- **Several pieces a rank** (an octree rank's boxes, #698): pieces adjacent in the
  order composite into one image on their rank first; where a rank's pieces are not
  adjacent, the ordered compositor sends each piece direct to the parts' owners
  (#698's `composite_fragments`, made sparse), as radix-k cannot keep order then.
- **Direct send** stays for small rank counts, chosen by a measured crossover.

### The ordered compositor's modes

- **Blend:** premultiplied over in visibility order, `front + back (1 - front.a)`.
- **Z-buffer:** per pixel the nearest depth and its colour, the lowest rank on a
  tie; commutative, so any pairing. Geometry first: the composited depth then goes
  to every rank (its parts gathered sparse to all), for every ray to end there.
  It is needed only where the geometry is not cut by the volume's regions: geometry
  redistributed by the same cuts and clipped to them needs none, and the re-entrant
  compositor takes geometry as opaque fragments, so there it is a choice for speed
  (D12). It also composites frames of geometry alone.

### The re-entrant compositor

- **Fragments.** Each rank renders its own cells where they are (its pieces' own
  cells, ghosts left out, joined as one mesh), over the whole view. Each stretch a
  ray spends in them is a fragment, its depths along the ray's line (the same on
  every rank) and its colour and opacity over the stretch. A stretch ends where a
  sample finds no cell of the rank's, or where the ray skips space the rank's
  macrocells show empty, since another rank's cells may be there. At most a fixed
  number a ray (8); past it, stretches merge into the last, counted and warned of.
  A fragment's ends are as exact as a step, as region boundaries are.
- **Format:** sparse as above, each active run carrying a count a pixel (CSR), so a
  walk skips runs without reading their fragments.
- **Local reduction first:** a rank's fragments that touch (one's far is the next's
  near) are one, since no other rank's can lie between; early termination stays a
  rank's own.
- **Radix-kr, merging.** Each round merges each pixel's sorted lists (two pointers);
  merging is commutative, so any pairing. Lists stay lists until the last round,
  where each pixel's are blended front to back, but two reductions hold at every
  round: fragments that touch after merging are one, and fragments behind an opaque
  front are dropped (a prefix only grows more opaque as fragments join).
- **Sizes vary,** so each message's size goes first (D11's headers).
- **Balance.** Interlacing as above; fragment counts are more uneven than active
  pixels, so parts may instead be cut at equal fragment counts (a prefix sum of
  counts by block, gathered small), if measurement says so.

### Interrupts over ranks

Each rank already renders in rounds and asks its own `stop` (D9), but a press is
heard on one rank (rank 0, which drives the display), and broadcasting its answer
every round would put a collective in every round. The compositing itself is a
collective, a few milliseconds against a render of tens to hundreds, so it is never
given up part way: a stop is asked only at round boundaries.

- **A stop heard on rank 0 reaches every rank** through D11's flag: rank 0 raises it
  when its `stop()` says so; every rank tests it before each round (one `Test`,
  about a microsecond) and stops at its next round boundary, so within one
  `round_ms`. A rank that finishes first, rank 0 included, waits for the others
  without blocking (D11's `until_all`), asking `stop` (rank 0) or testing the flag
  (the rest) as it waits, so a press while rank 0 waits still stops the slow ranks.
  The gather before compositing carries each rank's `interrupted`, and every rank's
  `interrupted` is then the same: any rank's.
- **A deadline,** `deadline_ms`, for interactive frame rates over ranks: the ranks
  leave the agreement before the render together, and each stops its rounds so as
  to enter the compositor by then, sizing its last round from its rate to the time
  left (a caller's own `stop` would overrun by up to a round), less the last
  compositing's time. No message is sent: a slow rank's region comes out unfinished
  instead of holding the frame, which shows the imbalance rather than hiding it in
  the frame rate. In one process the same, without the compositing.
- **Progressive pictures,** `progress=callback` with `progress_ms`: every so often the
  ranks composite what their rays have gathered so far, rank 0 hands the picture to
  the callback, and the rays go on from where they were. A partial picture
  composites as a whole one does: each ray just lacks what lies past where it has
  reached. The compositor is collective, so the ranks enter it together: at each
  agreed time each rank ends its round and joins; a rank already done joins with
  its finished picture until every rank says it is done (the flags ride on the
  composite's first message). Each refresh costs a composite and up to a round's
  wait for the slowest rank; sparse images make a partial composite cheap where
  pixels are done or empty. Off by default.
- **The re-entrant compositor:** an interrupted ray closes its open fragment where it
  stopped, so the lists stay valid, partial or final.

### Validation of the compositors

- Against a serial reference (NumPy, every piece blended in order) within 1e-6, on
  threads and on 2 to 16 MPI ranks, powers of two and not (3, 5, 6, 7, 12, 13):
  blend, z-buffer, several pieces a rank, empty ranks, and re-entrant lists with
  interleaving and touching fragments.
- Sparse against dense, interlaced against not: the same pictures.
- Timings and bytes sent against today's direct send at 4, 8 and 16 ranks (one
  machine's CPU first, then a node a rank), and the crossover direct send keeps.
- Interrupts on 2 and 3 MPI ranks, CPU: rank 0's stop after a round stops every
  rank within a round, and so does a press while rank 0 waits for the others; no
  request outlives the frame (the next frame's messages are untouched); a deadline
  is met within a round's error; progressive pictures end in the uninterrupted
  picture bit for bit, and each partial one matches the serial reference of the
  ranks' partial pictures.

### Outcome: the ordered compositor (step 8)

`tack.rendering._compositor.composite_ordered(world, pieces, size, device,
mode="blend"|"zbuffer", to=0|"all")`, pieces `(place, picture, rect[, depth])`; AMR
and redistributed meshes reach it through `_ranks.composite`. As recommended, with
these differences:

- **Sparse by tiles, not runs.** A picture travels as the tiles of 64 pixels along
  the rows that hold anything (their positions, then their pixels); two sparse
  pictures composite on the union of their tiles, a thread a pixel. It is what a GPU
  wants (no run streams to walk), at the cost of up to a tile's empty pixels where
  a picture's edge cuts one. The collection places the tiles on the host, so a GPU
  reads back what holds anything, not the whole view.
- **Remainders fold into pairs.** A count with a prime factor above 7 takes the
  largest count of factors 2, 3, 5 and 7 below it; each of the first `r` pairs of
  neighbours in the order sends its back member's picture to the front one before
  the rounds. IceT's remainder ranks join a group as senders instead; this is one
  more hop for `r` pictures, simpler, and kept until a network says otherwise.
- **Joined by a fixed tree.** A group's parts are joined as they arrive, but only as
  the halves of a fixed binary tree's nodes: in arrival order the bits changed with
  the arrivals (one pixel by one ulp on 3 ranks), and a picture should be the same
  every frame.
- **No fallback for pieces apart.** At the octree session's asking, a rank's pieces
  at consecutive places merge on the rank, and pieces apart are participants of
  their own, so an octree's boxes interleaved with other ranks' (the common case in
  situ) stay on radix-k; a rank with no pieces takes part with an empty picture at
  the back of the order, sharing the work.
- **No separate direct send.** Eight or fewer participants are one round of radix-k,
  which is direct send, sparse and interlaced; no crossover is needed.
- **Not done:** IceT's pivot order of sends (every send is posted at once, D11's
  arrivals), and GPU-to-GPU messages measured (the path is `tack.communication`'s).

Checked against a NumPy serial composite within 1e-6: 1 to 17 participants in one
process (blend and z-buffer, interlaced or not, sparse against dense, bit for bit),
and over 2, 3, 4, 5, 7 and 8 MPI ranks with pieces dealt round-robin (several
participants a rank, the last rank none), merged runs, and z-buffer to every rank.
AMR's and meshes' pictures over ranks are as before (`test_amr_volume`,
`test_mesh_volume`).

| CPU, 1280×800, one Mac (16 ranks oversubscribed) | Direct send by row bands | Ordered | MB sent, direct / ordered |
|---|---|---|---|
| 2 ranks | 4.4 ms | 3.8 ms | 10.7 / 5.4 |
| 4 ranks | 4.7 ms | 5.3 ms | 15.3 / 9.0 |
| 8 ranks | 6.0 ms | 5.6 ms | 18.7 / 10.1 |
| 12 ranks (2 rounds) | 10.6 ms | 12.1 ms | 20.6 / 15.2 |
| 16 ranks (2 rounds) | 12.5 ms | 13.3 ms | 21.6 / 16.2 |

On one machine, where bytes cost little, it takes about what direct send took and
sends 25 to 50% fewer bytes; between nodes, and at counts where direct send's
messages multiply, the rounds and the sparse pictures are what count, still to be
measured on a cluster. The first version took 13.6 ms on 2 ranks: polling for
arrivals slept 0.2 ms a poll, a millisecond or more on macOS (it now spins 5 ms
first), and the collection filled and read back a dense picture.

The octree session's measurements on Deep Water Impact (LANL's xRAGE data, step
15159, 93.6M nodes, a 1920×1080 oblique view; one M1 Max GPU, each rank timed alone
with the whole octree loaded; compositing MPI on one Mac, 8 ranks, CPU; geometry a
stand-in rectangle a rank, no rasterizer timed) are why the kd default and the
in-situ case both matter:

- #698's fixed bisection into fragments shattered xRAGE's partition: 300K
  fragments at 8 ranks, 2.1M at 512; a march of 27 to 67 s a rank, compositing
  8.5 s at 8 ranks.
- Fragments that follow the partition (xRAGE's runs, at most 5 boxes a rank, or
  Morton cubes, about 30 a rank): marches of 5.9-25 ms and 29-83 ms on average,
  compositing 24-30 ms at 8 ranks.
- kd redistribution, one convex box a rank: marches of 1.6-22 ms, compositing
  11 ms; 33-120 MB a frame with geometry folded in, against 102-4190 MB without;
  reaching it moves 54-86% of the nodes.

### Outcome: the re-entrant compositor and fragments (step 9)

As recommended, with these choices and one addition:

- **Recording.** The shared march takes a `FragmentRecord` (a device-class template
  whose `ON` constant compiles the recording away for every other renderer; `march`
  stays public, with `record=`). A ray's open fragment lives in registers and is
  written when it closes or the launch ends, so rounds and interrupts work as
  before. Depths are along the ray's line in world units, from the origin's
  projection, so every rank gives the same depth to the same point.
- **Ends found between samples (the addition).** A rank's ray crosses other ranks'
  cells as misses, whose steps grow to a cell, so it entered its own cells up to a
  cell late while the rank it left ran up to a step past: on the blunt fin the
  total opacity came out low and 800 pixels were off by 0.05. Now the march halves
  the gap five times where a fragment begins after a miss, and where one ends at a
  miss it blends the last sample again over the stretch up to the end found. One
  process keeps its march as it was.
- **Each piece a participant**, as in the ordered compositor, for pieces of a rank
  that cannot be one mesh. Octrees do not need this path: an octree rank's boxes
  are disjoint and axis-aligned, so they are always orderable once a box is cut
  where planes interlock (#698's `_visibility_tree`; none of xRAGE's boxes on Deep
  Water Impact needed a cut), and in situ they composite in the ordered compositor,
  several participants a rank. `_radix_kr` is shared by both compositors: they
  differ in what a picture is and how two join.
- **Sparse by tiles with CSR counts**, as recommended; merging writes into the most
  room two lists can need and compacts when joins or drops left it short.

Checked: in one process, 1 to 13 pieces' interleaved lists against a NumPy
merge-and-blend within 1e-6, interlaced or not; over 2 and 3 MPI ranks,
`MeshRenderer(mode="fragments")` of tetrahedra split by wavy surfaces (rays in and
out of each rank's cells) and of curvilinear pieces with ghost layers, against one
process within a step at each crossing (mean 4e-4 to 1.3e-3), no ray past the cap,
and progressive pictures (which composite the records untidied, the open
fragments being their last) ending in the whole picture bit for bit. All pieces on
one rank give one process's picture within 1e-4.

| Blunt fin, 8 pieces, CPU, 640×400 | Pixels off by 0.05 from steps of 0.1 | Mean | A picture |
|---|---|---|---|
| One process | 1292 | 0.00134 | 72-82 ms |
| Redistributed, 2 / 4 ranks | 1284 / 1295 | 0.00137 / 0.00137 | 54-70 / 87-137 ms |
| Fragments, 2 / 4 ranks | 168 / 383 | 0.00113 / 0.00135 | 119-180 / 131-167 ms |

Against one process the fragments differed by more (800 pixels off by 0.05), all
on rays grazing the grid's outside, where a sliver shorter than a step is caught
or missed by where the samples fall; the halvings find where such a ray meets the
grid, which is why the fragments are the closest to the finer march. They cost
more: each rank marches the whole view, and five samples find each end.

### Which compositor, measured

Measured on AMR-Wind (`plt255900`, 4 ranks, 1280×800; plan #708's outcome) and the
blunt fin (step 9's outcome).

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

### Outcome: interrupts over ranks (step 8)

As recommended. Rank 0's `stop` raises the flag; every rank tests it before each
round and, done, waits in `until_all` asking (rank 0) or testing (the rest);
`interrupted` is gathered with the errors before compositing, any rank's. A
progress point is a gather of who is done, then a composite if anyone is not; a
rank done passes the points with its finished picture. Checked on 2 to 5 MPI ranks
(CPU, AMR): a press on rank 0 while it waits for ranks taking two steps a round
stops all of them, the next frame is the whole picture bit for bit, a deadline
gives a frame up on every rank, and progressive pictures refine (never more opaque
than the whole) to the whole picture bit for bit; each partial one is not compared
with a serial reference of the ranks' partial pictures, which the ranks do not
keep. In one process, `deadline_ms` and `progress` work the same (`test_march`).
`render_over(..., geometry_first=True)` composites each rank's own frame and depth
to every rank before the march: one process's picture of the whole scene, exactly,
on 2 and 3 ranks.

## D11: exchanges between known partners, and messages as they arrive

Every `Blocks.exchange` today starts with an `alltoall` of the messages' headers
(names, element types, shapes) over every rank, then posts the sends and receives
and waits for all of them before it returns anything. One exchange a frame (direct
send, D7's compositing) pays that once. A compositor in rounds (binary swap,
radix-k) would pay a collective over every rank in every round, though each rank
talks to a few partners, and could not composite one partner's image while the
others are still arriving, which is how radix-k hides communication behind
compositing.

**Recommendation:** two additions to `tack.communication`, used by the compositors
(D10) and open to any algorithm with a fixed pattern of partners.

- **Exchanges between known partners.** `Blocks.exchange(outgoing, sources=)`: the
  caller names the blocks each of its blocks receives from, as a compositing
  schedule knows them, and no `alltoall` runs. Each sender sends its header to its
  partner alone (a small message ahead of the payload, on its own tag), or, where
  the receiver already knows the sizes (`expect={source: {name: (dtype, shape)}}`:
  a fixed image band), no header at all. Every rank still gets back what was
  addressed to its blocks, as now.
- **Messages as they arrive.** `Blocks.arrivals(outgoing, sources=)`: an iterator
  that posts every send and receive at once and yields `(destination, source,
  message)` as each receive completes (MPI's `Waitany`/`Testsome`), so the caller
  composites one partner's image while the rest are in flight; sends are waited for
  when the iterator is done or closed. In one process it yields what was sent to
  this rank's blocks at once.
- **A flag one rank raises for all,** for interrupts over ranks (D10).
  `flag = blocks.flag(root=0)` posts on every other rank a receive from the root, on
  a tag of its own; `flag.raise_()` on the root sends it; `flag.raised()` tests it
  (one `Test`); `flag.close()` ends the frame, the root sending "lowered" to every
  rank it has not raised it on, so every receive completes and no request outlives
  the frame. `blocks.until_all(poll)` enters a non-blocking barrier (`Ibarrier`) and
  tests it, calling `poll` between tests, so a rank done early keeps hearing a
  press. In one process, a flag is a bool and the barrier returns at once.
- **Kept:** the GPU-aware path (each array through DLPack) and the staged path (one
  host buffer a partner). The staged path's buffers are kept a partner and reused
  from frame to frame, where today each exchange allocates its own.
- **Later, measured first:** persistent requests (`Send_init`/`Recv_init`) for a
  schedule that repeats every frame with the same partners and sizes.
- **Tests:** the transport cases (`tests/_communication_cases.py`) run through both
  additions, on threads (`_ThreadWorld`) and on 2 and 3 MPI ranks, staged and
  GPU-aware; a case where partners' messages arrive out of order, and one where a
  rank receives nothing; a flag raised, and one never raised, closed without a
  request left over; `until_all` polling while a rank is slow.

**Outcome (step 7):** as recommended, but for `expect=`: every partner's header is
sent, one small eager message ahead of its payload, and a receive is posted once
its header is in. Leaving the header out saves that latency alone, under the
payload's; it waits for a measurement that shows it. `Blocks.exchange(outgoing,
sources=)`, `Blocks.arrivals`, `Blocks.flag` (a `Flag`: `raise_`, `raised`,
`close`) and `Blocks.until_all`; closing `arrivals` early still takes what is
coming. Polling spins for 5 ms before it sleeps between polls. The cases above pass
on threads and on 3 MPI ranks, staged, GPU-aware, and GPU-aware through copies.

## D12: the compositors in VTK's WebGPU renderer, over ranks

Tack's pictures reach a VTK scene through `vtkWebGPUExternalVolumeMapper`
(`TackVolumeMapper` in the interop,
[#699](https://github.com/Kitware/tack/pull/699)). After the renderer's
rasterization pass, it reads the depth the opaque geometry left, calls
`RenderImage`, and blends the picture it is handed over the viewport. Over ranks
([#703](https://github.com/Kitware/tack/pull/703)), only rank 0 has a window
today. It draws all the geometry and sends its view and depth to the other ranks
through `Frames`, and the other ranks run Tack alone. That breaks once the geometry
is distributed too, since a surface on rank 3 must hide rank 1's volume behind it.
VTK's own parallel compositing (`RenderingParallel`'s `vtkSynchronizedRenderers`,
ParaView's IceT passes) is OpenGL's alone: it reads and writes the frame through
`vtkOpenGLRenderWindow` and refuses any other renderer. So on WebGPU, D10's
compositors are the only ones, for volume and geometry alike, and none is needed
beside them.

**Recommendation:** every rank renders its own geometry in a VTK window of its own,
and the compositor runs inside the external mapper's post-rasterization step, called
on every rank.

- **Every rank renders.** Rank 0's window drives. Before each frame it sends its
  camera, its window size and the request to render (`Frames` carries this), and
  each other rank renders an offscreen WebGPU window of its own geometry and
  volume.
  - Every rank uses rank 0's clipping range, found from the bounds of the visible
    props over all ranks. Each rank must not reset its own, because a depth in
    [0, 1] means nothing unless the near and far planes are the same everywhere.
    ParaView does the same.
- **Where the compositor runs:** in `RenderImage`, on every rank. Each rank has
  rasterized its own opaque geometry, and nothing has drawn on top of it yet. Higher
  layers, 2D actors and annotations draw after it, on rank 0 alone, as ParaView
  draws them after IceT.
- **Ordered (D7, D10).** Each rank's geometry is redistributed by the renderer's
  cuts and clipped to its region (`Cuts.clipping_planes` as the mapper's clipping
  planes, which `vtkWebGPUPolyDataMapper` supports). Within its region, a rank's
  local depth is then the whole scene's depth.
  - Each rank marches its region up to that depth, puts the volume over its own
    geometry's colour (premultiplied; alpha 1 where a surface is), and the pieces
    blend in kd order.
  - Nothing is composited before the march.
  - VTK's `vtkRedistributeDataSetFilter` takes the regions as explicit cuts
    (`SetExplicitCuts`), for geometry that goes through VTK's own pipeline.
- **Re-entrant (D10, `mode="fragments"`).** Geometry stays where it is. Each rank's
  geometry is one opaque fragment a pixel, `(z, z, colour)` with alpha 1, added to
  that pixel's list.
  - The merge already drops what lies behind an opaque fragment, so a surface on
    one rank hides another rank's volume behind it when their lists meet.
  - Correctness needs no composite first. A rank's rays then run past surfaces
    other ranks hold, and each list carries one fragment more.
  - **Geometry first** (D10's z-buffer mode, its depth to every rank) is then a
    choice for speed, not correctness: every ray ends at the nearest surface over
    all ranks. It is worth it where surfaces hide much of the volume, and the
    renderer decides from the last frame's measured times.
- **Frames with geometry and no volume** have no mapper to run the compositor. An
  observer of the render window's `EndEvent` reads the frame and its depth
  (`vtkWebGPURenderWindow`'s `GetPixelData`, `GetZbufferData`), runs the z-buffer
  mode, and writes the result on rank 0 (`SetPixelData`). The geometry of every view
  goes through one compositor this way, volume or not.
- **Collective, so never skipped.** `RenderImage` must run on every rank every
  frame, so that every rank enters the compositor, a rank with no pieces this frame
  included.
  - The mapper's bounds are those over all ranks (`SetBounds`). Frustum culling
    and an empty local part then never skip it.
  - A rank's error is agreed before the compositor (`_attempt`, `_agreed`), as
    `render` does now.
- **What `vtkWebGPUExternalVolumeMapper` gains**, a small VTK change:
  - The viewport's colour after rasterization (`GetColor()` beside `GetDepth()`,
    with `NeedsColor` beside `NeedsDepth`).
  - A mode in which `SetImage` replaces the viewport rather than blending over it.
    Rank 0's picture already holds its own geometry. Opaque surfaces composite to
    alpha 1, so blending gives the same answer today, but replacing does not depend
    on it.
- **The picture's size.** The mapper stretches a picture smaller than the viewport
  over it, which is how moving frames keep up (D9). The compositor then moves that
  smaller picture, so a moving frame's composite shrinks with its march.
- **Interrupts (D10).** Rank 0's `stop` is the interactor's: a press during
  `RenderImage` raises the flag, and the frame composites what the rounds have
  reached. `deadline_ms` is the window's desired update rate.

**Limits.**
- **Translucent geometry** is rasterized before the mapper runs, so it would be
  taken as opaque. Depth peeling or fragments of its own would be needed. This is
  not in this plan, and IceT does not do it over ranks either.
- **Readback.** The colour and depth cross to the host and on to the renderer's
  device: at 1920×1080, 8 MB of f32 depth and 8 MB of u8 RGBA a rank a frame, against
  marches of milliseconds to tens of milliseconds. Sharing WebGPU's textures with
  Tack's device (Metal, CUDA, Vulkan interop) is for later, measured first.

**Validation.**
- On 2 and 3 MPI ranks (CPU), a scene of a volume and a surface spread over every
  rank, in each mode, against the same scene in one process, within the steps'
  restart.
- A surface on one rank in front of another rank's volume hides it.
- A frame with no volume composites the geometry alone.
- A rank with nothing visible still takes part, and the frame does not deadlock.
- Re-entrant with geometry first against without: the same picture.

## D13: rendering's memory, for in situ

**Why:** in situ the simulation holds most of each rank's memory, and what rendering
adds matters more than how fast it is (berk, 2026-12-17). Measured per rank on the CPU
at 1280×800 (`tack.memory_info`, by attribute), 4 ranks:

| | AMR-Wind by space (97 MB of data) | Blunt fin, 8 pieces (2 MB) |
|---|---|---|
| Renderer kept, sorted | 478-512 MB | 52-81 MB (cells moved in) |
| Renderer kept, fragments | 561-598 MB | 32-61 MB |
| Fragment record, held between frames | 205 MB holding 1.8-8 MB | 205 MB holding 0.2-4 MB |
| A frame's extra peak, sorted / fragments | 75 / 270 MB | 74 / 270 MB |

So a fragments frame on AMR-Wind peaks near 1.16 GB a rank, 12 times the data. Where
it goes:

- **The fragment record:** `CAP` (8) slots of 24 bytes and 8 bytes of state for every
  ray of the view, 200 bytes a ray, whatever the rank's data covers; and the next
  frame's is made before the last is let go.
- **AMR's bricks** (`Tents.values`, 292 MB): every cell again in 8³ bricks padded to
  9³, partly empty where boxes do not fill them: three times the data. What the march
  samples.
- **AMR's flat copy** (`_Hierarchy.values`, 199 MB): every cell in f32, used to fill
  the bricks and kept only for queries; the march never reads it.
- **AMR's brick tables** (`brick_box`, 24 MB; 201 MB by file order, where the ring's
  odd-cornered windows shrink the bins toward a cell).
- **AMR's owned flags** (`owned`, 73 MB): a byte a brick cell, fragments mode.
- **The ray state:** positions, directions, lengths, hints and colours, about 60 MB
  per million pixels, and the picture, in both modes.

Meshes are sampled in place, so for them the record is nearly all of it.

**Recommendation:** in order of size, each measured as it lands.

1. **The record from a pool.** Rays take slots as they open fragments, by an atomic
   counter, each ray chaining its own (16 bytes a ray: count, head, last, state). The
   counter goes on counting past the pool's end, so a frame knows its exact demand:
   one that ran out is marched again with exactly that many slots (the first frame,
   from an empty pool, is so a counting march and a recording one), and the next
   frame takes the demand and a quarter more. An interrupted or progressive frame
   that runs out is not marched again: its stretches past the pool join the ray's
   last fragment, as past `CAP` today, with the warning. A fragment let go because it
   shows nothing leaves its slot for the ray's next. The record is let go after the
   final composite, and before the next is made. (A counting march before every
   recording one was the first idea; it would leave a frame stopped during the count
   with nothing to show, and interrupts and progress pictures composite records
   between rounds.)
2. **AMR's flat copy let go** once the bricks are filled, remade from the data if
   `hierarchy` is asked for. Both modes.
3. **AMR's owned flags as bits:** 73 MB to 9.
4. **16-bit bricks** (`bits=16`, within half a step of each value) named as the
   memory-tight choice: the bricks halve.
5. **A frame marched by tiles of rays,** so the ray state is a tile's (about 10 MB),
   not the frame's: a little slower.
6. **AMR sampled in place, without bricks** (berk asked for it planned, 2026-12-17):
   the march's sampler reads the boxes' own arrays through an array table (#480's),
   finding a point's box by a coarse table of bins, each with its few candidate boxes
   (the dense `brick_box` cannot stay dense where boxes have odd corners). The tents
   at a box's faces read the neighbouring boxes there, the ring's in fragments mode.
   The rendering then adds the ring, the tables and the macrocells to the data:
   tens of MB, against the bricks' three times the data. Slower: a box found a
   sample, not a brick. Offered beside the bricks (`layout="boxes"`), the bricks
   staying the default for post hoc.

**Outcome (steps 1 to 5, 2026-12-17, branch `vis/render-memory-700`):** per rank on
AMR-Wind by space over 4 ranks (CPU, 1280×800). The data a rank holds, two ways:

- **97 MB, counted by `tack.memory_info`:** the Tack arrays, mostly the ghost marks
  (a byte a cell and a point). This is the baseline of the table below, whose
  figures are Tack's count too.
- **About 280 MB, the data itself:** velocity, 183 MB of f32 the reader holds in
  NumPy arrays Tack does not count, and the marks, 98 MB. As the process's RSS
  grows over reading, 373-382 MB a rank, which adds the reader's own and Python's.

| | Renderer kept | A frame adds at its peak |
|---|---|---|
| Fragments, before | 561-598 MB, and the 205 MB record | 270 MB, beside the last record |
| Fragments, the pool (1) | 561-598 MB | 105-116 MB |
| ... the flat copy let go, owned bits (2, 3) | 288-305 MB | 105-116 MB |
| ... 16-bit bricks (4) | 151-159 MB | 105-116 MB |
| ... tiles of 2^17 rays (5) | 151-159 MB | 68-94 MB |
| Regions, all of them | 135-146 MB (was 478-512) | 26-35 MB (was 75) |

A rank's peak in fragments mode, data included: 1.16 GB to about 350 MB.

**The first frame, from before the renderer is made** (2026-12-21, at #717's
`fbbc4190`, on mustafar's CPU, 8 threads a rank, 32-bit bricks, whole frames): the
renderer's construction and its first frame, a second march where the pool runs out
included, in Tack's count and in the process's RSS, per rank:

| | High water, Tack | High water, RSS | Kept after it, Tack | A warm frame adds | RSS at the high water, data included |
|---|---|---|---|---|---|
| Regions | 479-514 MB | 964-1,015 MB | 280-301 MB | 74-75 MB | 1,491-1,546 MB |
| Fragments | 502-535 MB | 1,008-1,065 MB | 296-316 MB | 105-116 MB | 1,543-1,593 MB |

So an in-situ caller needs about 1.6 GB a rank free for the first frame here, on top
of the process as it was before reading. The RSS high water is about twice Tack's: it
adds what the first frame compiles (each kernel's LLVM module and machine code) and
NumPy's transients, which a warm frame does not repeat. On a GPU the device's share
is Tack's count; the compiled code stays on the host. The pool's
re-march showed that a fragment's ends depended on where launches split a ray (the
last sample without data, and the last with, were local to a launch); the record
keeps both across launches (12 bytes a ray), and rounds now give one launch's
fragments bit for bit. Steps 1 to 3 and 5 leave the pictures as they were; tiles are
opt-in (`rays_at_once`), since a progressive frame then fills tile by tile.

**Not changed:** the pictures. Steps 1 to 3 and 5 give the same pictures bit for bit;
4 is the existing 16-bit sampling; 6 samples the same tents.

**Tests:** fragments pictures bit for bit as before, where no ray had more than
`CAP` fragments (and a ray with more keeps them all now); a pool that runs out
marches again and gives the same picture as one that did not; an interrupted frame
that runs out warns; `hierarchy` remade on demand samples as before; owned bits
against the bytes; tiles against a whole frame; the in-place sampler against the
bricks' samples, then pictures. Each step's per-rank peaks in its PR.

## Not in this plan

- Proxies for moving frames (D9).
- Rays migrating between ranks (D7).
- Extending `piece_set` to structured pieces without a copy, polyhedra and curved
  cells, and linking pieces' shared faces (D6).
- A step along the ray, by the cell's thickness there (D4).
- A VTK volume mapper calling `MeshRenderer`. `tack.rendering` imports no VTK; a
  mapper belongs in the interop and is its own change (`TackVolumeMapper`, #699,
  taking `MeshRenderer` beside `OctreeRenderer` and `AMRRenderer`). D12 says what
  the compositors owe it.

## Validation

- **Against AMR:** the cell field of an image of 16³ cells, rendered by
  `AMRRenderer` (one level, tents), and the hexahedra of its dual grid (the cell
  centres as points), rendered by `MeshRenderer`. These are the same trilinear
  function sampled at the same steps. **Done:** within 1.8e-7, with and without
  jitter.
- **An exact integral:** a constant transfer function, against the closed form of
  the absorption along each ray. **Done** on an image, a curvilinear grid,
  tetrahedra, polyhedra, and a three-level hierarchy's dual mesh (hexahedra, wedges,
  pyramids and tetrahedra where levels meet): within 2e-4 everywhere.
- **Shapes and fields:** vector fields by their magnitude, cell fields constant in
  their cells, skipping against no skipping. **Done.**
- **Holes and hidden cells:** a mesh with a slab removed, and one with half its cells
  hidden, against the lengths in what is left, within a step at each boundary inside
  the volume. **Done.**
- **Rounds (D9):** the one launch's picture bit for bit, on AMR and a mesh, at
  budgets of 1 and 5 steps and following 1 ms a launch; `stop` before the first
  round, after two, and never. **Done.**
- **Pieces:** pieces with a ghost layer, as one set, against the whole mesh, the ghost
  cells counted once. **Done:** tetrahedral and curvilinear pieces exactly the whole
  mesh's picture (the blunt fin in four, and the tests'); polyhedral pieces by
  regions within a step where regions meet.
- **Not orderable:** overlapping polyhedral pieces are refused in one process
  (**done**).
- **Redistribution:** a mesh dealt to 2 and 3 ranks in pieces that interleave (cells
  dealt round robin, and the blunt fin's curvilinear pieces), redistributed into kd
  regions: every cell in each region it meets, each region's own cells once; the
  pictures composited against one process within 1/255 at a sample distance of 0.1,
  a constant field exactly. **Done** on test meshes (interleaved tetrahedra, a
  curvilinear grid's pieces): within 7e-4 at 0.25, and 1e-7 for a constant field.
  **Done** on the blunt fin, MPI on one Mac's CPU (8 threads shared among the
  ranks), 640×400, against the same pieces on one rank:

  | Case | Ranks | Cells a rank | Still | Against 1 rank |
  |---|---|---|---|---|
  | 37k cells, 6 pieces with a ghost layer | 1 | 43,989 (one mesh) | 64-75 ms | |
  | | 2 | 19,282-19,406 | 59-109 ms | mean 2.3e-4, max 0.11 |
  | | 4 | 8,649-11,718 | 84-93 ms | mean 3.3e-4, max 0.13 |
  | the same at steps of 0.05 | 4 | | 379-384 ms | mean 4e-5, max 0.012 |
  | 1.0M cells (refined 3x), 8 pieces | 1 | 1,073,975 | 160-422 ms | |
  | | 2 | 510,942-511,872 | 135-260 ms | mean 1.8e-4, max 0.05 |
  | | 4 | 259,470-268,770 | 213-270 ms | mean 2.5e-4, max 0.06 |
  | 300k cells and its mirror (orderable) | 1 | 599,664 | 167-171 ms | |
  | | 2 | 303,676 each | 161-243 ms | mean 9e-5, max 0.13 |

  - The differences are where each region's steps start: at steps of 0.05 they fall
    to a mean of 4e-5 and 0.04% of pixels over 1/255.
  - The mirror's planes order it, so each rank keeps its half and 3,844 cells copied
    across the plane; the interleaved pieces move.
  - No speedup is to be had here: the ranks share the one machine's 8 threads, so
    they add no compute, only compositing. Scaling needs a node a rank.
  - The p4 disk (order-2 geometry, order-4 field) in four runs of cells, at 640×400
    with the prototype's view and table: 1, 2 and 4 ranks (241,521 cells; 122,729
    to 125,426; 62,641 to 65,194 a rank) are each as close to steps of 0.05 as the
    others (mean 0.0091, total opacity within 0.1%), 1.0 to 1.3 s a still. They
    differ from each other where steps fall on the table's narrow shells.
- **Ranks:** the blunt fin and its mirror on 2 MPI ranks (orderable: nothing moves)
  against one process within 1/255, at a sample distance of 0.1.
- **Geometry with the cuts:** a surface split at the cuts and drawn on each rank,
  composited with the volume in kd order, against one process's picture.
- **Every backend:** CPU, Metal, CUDA, HIP and Level Zero (f32). **CPU and Metal
  done;** CUDA, HIP and Level Zero not yet run.
- **The hint (D2):** AMR's existing pictures are unchanged bit for bit. **Done.**
- **Against the prototype,** on Metal, the same view, transfer function and step
  (0.5), no jitter, the prototype's and the port's runs interleaved. **Done:**

  | | Prototype | Port |
  |---|---|---|
  | Blunt fin, curvilinear, 1280×800 | 229–287 ms | 111–134 ms |
  | p4 disk (order-2 geometry, order-4 field), 1280×800 | 1.73–1.99 s | 1.58–1.86 s |
  | p4 disk, against steps of 0.05 (mean error) | 0.0128 | 0.0091 |

  The disk's error is mostly where its steps fall on the transfer function's narrow
  shells; the port's steps are shorter (D4). Before the walk (D2) the port took
  3.8 to 4.2 s on the disk.

## Order

1. **Done:** the hint in the march's protocol (D2). AMR's sampler passes it through,
   and its pictures don't change.
2. **Done:** `MeshRenderer` over one piece (D1, D3 to D5, D8), with the walk in
   `find_from` (D2) and the doubling through misses (D4).
3. **Done:** rounds and interrupts (D9).
4. **Done:** pieces in one process (D6).
5. **Done:** `redistribute` and `kd_cuts` in `tack.dataset` (D7), cells to every
   region they meet or split at the planes, over MPI ranks; `Cuts.clipping_planes`.
6. **Done:** ranks (D7): each region rendered where it lands and composited in kd
   order; an orderable partition's own planes; the cuts exposed for geometry.
7. **Done:** `tack.communication`'s exchanges between known partners, arrivals, and
   the flag and non-blocking barrier (D11).
8. **Done:** the ordered compositor (D10): sparse images, radix-kr, interlacing,
   blend and z-buffer; AMR and redistributed meshes on it (octrees once #698 lands,
   by the octree session); geometry first in `render_over`; interrupts, deadlines
   and progressive pictures over ranks.
9. **Done:** the re-entrant compositor and fragments (D10): the march records them,
   `mode="fragments"`.
10. **Done:** CUDA, HIP, Level Zero and Metal runs (2026-12-17, at `3aae842f`): the
    compositors within 1.5e-7 of NumPy's on every GPU, fragments recorded by the march
    as on the CPU, rounds, deadlines and progress, and the rendering tests with each
    GPU the default device (153 to 156 passed); a 164k-tetrahedron mesh at 1280×800 in
    29 to 51 ms on the discrete GPUs, 236 on Metal, 826 on the CPU (PR #704).
11. VTK over ranks (D12), in the interop: every rank's window rendered from rank
    0's camera and clipping range, the compositors in `TackVolumeMapper.RenderImage`
    and in a render-window observer for frames without a volume, and VTK's external
    mapper handing over its colour and replacing on rank 0.
12. **Measured:** rendering's memory per rank by part (D13), 2026-12-17.
13. **Done:** the record from a pool; AMR's flat copy let go; owned flags as bits;
    16-bit bricks for tight memory; tiles of rays (D13, 1 to 5), each measured.
14. AMR sampled in place without bricks (D13, 6).
