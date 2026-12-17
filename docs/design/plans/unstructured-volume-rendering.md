# Volume rendering of unstructured meshes

**Status: proposed.** Issue [#700](https://github.com/Kitware/tack/issues/700), 2026-12-16.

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
- empty space skipped by the cells' boxes;
- the opacity unit taken from the median cell;
- pieces handed rays across the faces they share.

The decisions:

- **D1:** a sampler for the shared march, rather than the prototype's march.
- **D2:** a hint per ray, carried by the march.
- **D3:** one launch, with the search inline, rather than rounds.
- **D4:** step size, opacity unit, and empty space.
- **D5:** which meshes and fields it takes.
- **D6:** pieces in one process.
- **D7:** pieces over MPI ranks.
- **D8:** the API.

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

## D2: a hint per ray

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

## D3: one launch, with the search inline

**Recommendation:** each ray marches in one launch, as AMR's rays do. A sample whose
hint misses calls `find` (the bins) inside the march kernel.

- **For:**
  - There are no rounds, so there is no tail: the 200 to 300 ms floor goes.
  - The host does not wait between rounds, and no rays are compacted.
- **Against:** the prototype moved its search into a kernel of its own because it
  "made every ray pay for its registers" in the march kernel. That measurement was
  not recorded.
- **Measure it.** Step 2 times the one launch against the prototype on the blunt
  fin and the disk, on Metal and CUDA:
  - If the one launch is within 20% of the prototype's march time without the
    tail, keep it.
  - If not, the fallback is rounds inside `MeshRenderer`: a ray that misses its
    hint pauses, a search kernel finds the cells, and the march goes on.
    Recommendation for that case: check how many rays are paused every few rounds,
    not every round, which is the follow-up the demo notes asked for.
- **Out of scope:** interrupting a still and resampled proxies for moving frames,
  which the prototype has for the trame app. They are the same for every renderer,
  so they belong in their own change.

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
    bound for linear cells and constants.
  - For a field of higher order the nodal range is not a bound. Overshoot could hide
    a visible value. So a macrocell any such cell meets is never skipped by value,
    only by coverage, until fields can give bounds.
- **Holes:** a divided macrocell that no cell's box meets has an empty range, so it
  is skipped as AMR's empty space is. This is the prototype's `covered` grid, in the
  form main already has (`divided`).
- **Misses inside boxes:** a sample no cell holds returns `valid` 0 and keeps the
  normal step. Each such step is a bin search.
  - The prototype doubled the step through misses and bisected back to the mesh's
    edge. Bisecting needs the march to step back, which it doesn't do.
  - Left for later. Validation counts the misses, as the prototype did (111k of
    265k searches).

## D5: which meshes and fields

**Recommendation:** whatever `mesh_search` and `field_by_id` take, with nothing
specific to the renderer.

- **Meshes:** unstructured meshes of any 3D shape, polyhedra, curvilinear and image
  grids, and curved geometry. Pyramids work but always search the bins, which is a
  known cost to note, not a refusal.
- **Fields:**
  - Point fields are interpolated in the cell; cell fields are constant in it.
  - Higher orders go through `field_by_id`'s views (the disk's order-4 L2 field).
  - A vector field is rendered by its magnitude, as in the prototype.
- **Refused:** 2D cells, polylines and points (no volume), with an error naming the
  shapes.
- **Masks:** hidden and duplicate cells are left out (`with_masks`), so a ghost
  layer is not counted twice.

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
- **Not:** merging the pieces (`merge_pieces`). It costs 0.94 s on the blunt fin's
  six pieces, and it doesn't take curved cells.

## D7: pieces over MPI ranks

**Recommendation:**

- **Orderable partitions only.** Every rank gathers every rank's box (the union of
  its pieces' cell boxes) and looks for an axis-aligned BSP: a plane that no box
  crosses (touching allowed), with boxes on both sides, recursively.
  - If one exists, each rank renders its BSP leaf's region (`region=`), and
    `_ranks.composite` composites the pictures in the tree's order.
  - This is the prototype's measured path (the blunt fin and its mirror on 2 ranks).
  - Every rank's macrocells span the whole domain, so rays start and step alike.
- **Otherwise, refused,** naming the cause: solver partitions of unstructured
  meshes, interleaved pieces, or pieces made by cell centres (the disk in 4 pieces).
- **Follow-up issues, not in this plan:**
  - Rays migrating between ranks through `Routing`. This is exact for any partition
    and moves no data, at the cost of an exchange a round.
  - Redistributing cells into kd regions, duplicating cells across cuts, which keeps
    curved cells whole.
  - Tack has neither yet. Both are more work than the renderer itself, and both
    should be measured against each other.

## D8: the API

**Recommendation:** `tack.rendering.MeshRenderer(data, field, macrocells=128)`.

- `data` is a `DataSet` or a `PartitionedDataSet`. The partitioned dataset's `world`
  says whether the pieces span ranks.
- `render` and `render_over` are `VolumeRenderer`'s: the view, size, table, `lo` and
  `hi`, depth, `sample_distance`, `unit_distance`, `jitter`, `divide` and `region`.
- `MeshRenderer.searches` reports how many samples the last render searched by the
  bins and how many found nothing, as the prototype reported. Validation compares
  them.
- **Name:** "mesh" for any mesh of cells, beside `AMRRenderer` and
  `OctreeRenderer`.
- **Docs:** `docs/reference/rendering.md`, the README's "What's here", and a
  changelog entry.

## Not in this plan

- Interrupting a render, and proxies for moving frames (D3).
- Ray migration and redistribution over ranks (D7).
- Extending `piece_set` (D6).
- A VTK volume mapper calling `MeshRenderer`. `tack.rendering` imports no VTK; a
  mapper belongs in the interop and is its own change.
- Doubling the step through misses (D4).

## Validation

- **Against AMR:** the cell field of an image of 32³ cells, rendered by
  `AMRRenderer` (one level, tents), and the hexahedra of its dual grid (the cell
  centres as points), rendered by `MeshRenderer`. These are the same trilinear
  function sampled at the same steps, so the pictures should agree within 1/255.
- **An exact integral:** a constant transfer function over a tetrahedralized box,
  against the closed form of the absorption along each ray.
- **Shapes:** tetrahedra, hexahedra, wedges, pyramids, polyhedra, a curvilinear
  grid, and the curved disk. Each against a sample distance of 0.02 (convergence),
  and the blunt fin and the disk against the prototype at the same step with no
  jitter.
- **Holes:** the blunt fin's body stays empty, and the misses and searches are
  counted against the prototype's.
- **Pieces:** the blunt fin's six processor pieces, as one set, against the merged
  mesh within 1/255, with the ghost cells counted once.
- **Not orderable:** the disk in 4 pieces made by cell centres is refused, in one
  process and over ranks.
- **Ranks:** the blunt fin and its mirror on 2 MPI ranks against one process within
  1/255, at a sample distance of 0.1.
- **Every backend:** CPU, Metal, CUDA, HIP and Level Zero (f32).
- **The hint (D2):** AMR's and the octree's existing pictures are unchanged bit for
  bit.
- **Timings,** against the prototype on Metal and CUDA: the blunt fin half (186 ms),
  the disk (1.46 s), and the mirror on 2 ranks (164 to 170 ms). Each reports samples,
  searches and march time, and this decides D3.

## Order

1. The hint in the march's protocol (D2). AMR's and the octree's samplers pass it
   through, and their pictures don't change.
2. `MeshRenderer` over one piece (D1, D3 to D5, D8), with the timings that decide
   D3.
3. Pieces in one process (D6).
4. Ranks, orderable partitions (D7).
