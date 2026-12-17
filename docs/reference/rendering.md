# Volume rendering

`tack.rendering`, in the tack-rendering package (`pip install tack-rendering`),
draws volumes with rays marched by a Tack kernel on Tack's device: the CPU or
any GPU backend, whichever holds the data.

| Task | Call | Result |
|---|---|---|
| Render an AMR hierarchy's cell field | `tr.AMRRenderer(amr, "density").render(view, (w, h), table)` | `(h, w, 4)` f32 RGBA, premultiplied, row 0 at the top |
| Render a mesh's field | `tr.MeshRenderer(mesh, "pressure").render(view, (w, h), table)` | As for a hierarchy; unstructured cells, polyhedra, structured or curved grids |
| Render a mesh's pieces | `tr.MeshRenderer(partitioned, "pressure")` | One mesh where they can be, else each piece over its region, composited |
| Make a view | `tr.perspective(position, focal_point, view_up, angle, aspect, near, far)` | A world-to-clip matrix, depth 0 at `near` and 1 at `far` |
| Use a VTK camera | `tr.vtk_view(camera, aspect)` | The camera's world-to-clip matrix |
| Use VTK's transfer functions | `tr.vtk_table(color, opacity, lo, hi)` | The `(n, 4)` RGBA table `render` takes |
| End rays at a frame's surfaces | `render(..., depth=frame_depth)` | Rays stop at the depth buffer's surface |
| Put the picture over a frame | `tr.blend(frame, picture)`, `render_over(frame, ...)` | u8 RGBA; `render_over` blends on the device |
| Render one box of the volume | `render(..., region=(x0, x1, y0, y1, z0, z1))` | A fragment, to composite with others in depth order |
| Give a render up | `render(..., stop=pressed)` | `stop()` is asked between launches; true gives the rest up (`interrupted`); over ranks, rank 0's stops every rank |
| Keep to a frame time | `render(..., deadline_ms=100)` | The rays give up by then (`interrupted`), the last round sized to end on time |
| Draw a moving frame | `render(..., moving=True)` | The proxy's picture: a coarse image of the field, made once, in one short launch |
| Watch a picture refine | `render(..., progress=show, progress_ms=250)` | `show(picture)` with the picture so far, every `progress_ms` |
| Composite each rank's own geometry first | `render_over(frame, ..., depth=depth, geometry_first=True)` over ranks | The nearest surface over every rank ends every rank's rays |
| March in one launch | `render(..., round_ms=None)` | The same picture, with no wait between launches |
| Render a hierarchy over MPI ranks | `tr.AMRRenderer(amr, "density")` on every rank, then `render(...)` on every rank | The picture on rank 0, `None` on the others |
| Balance the ranks for a transfer function | `tr.AMRRenderer(amr, "density", balance=(table, lo, hi))`, or `rebalance(table, lo, hi)` | Regions cut by the cells the table shows |
| Balance the ranks for a view | `renderer.rebalance(measured=True)` after a frame | Regions cut again by each rank's last march |
| Render an octree's cell field | `tr.OctreeRenderer(octree, "density").render(view, (w, h), table)` | As for AMR; `reconstruction="tents"` or `"leaf"` for the exact tents or each leaf's value |
| Render an octree over MPI ranks | each rank's part grown by `td.ghost_cells`, then `tr.OctreeRenderer(part, "density")` and `render(...)` on every rank | The picture on rank 0, `None` on the others |
| Make an octree's corner values once | `tr.corner_values(octree, "density", "pressure")` | Per field 8 values a node, to pass as `corners=` |
| Render your own field | `tr.VolumeRenderer(sampler, bounds, cell, grid, lows, highs)` | A renderer of any device class with `sample(p, first, stop, hint)` |

**AMR hierarchies.** Every active cell (one no finer box covers) is a tent
basis function about its centre, its level's cell wide; the value at a point is
the tents' weighted mean. Within a level that is trilinear interpolation of the
cell centres, and across levels it is continuous, with no seams where boxes or
levels meet. The march stores the values again as bricks of 8 cells a side with
one more layer on their far sides, so a sample reads one table entry and eight
neighbouring values; `bits=16` halves that memory.

**Over MPI ranks.** When the hierarchy's `world` has more than one rank, the
domain is cut into one region a rank by a kd-tree, balanced by the boxes' cells,
each box whole on the side of its centre (`tack.dataset.kd_cuts`): the regions
`tack.io`'s readers deal the boxes by, so a hierarchy they read already has each
region's boxes on its rank. A hierarchy that carries its regions (`amr.cuts`, read
or `redistribute`d into them) is rendered in those; `renderer.cuts` holds them, so
geometry redistributed into the same cuts and clipped by
`renderer.cuts.clipping_planes(rank)` is drawn where its picture composites.
Each rank receives, once, every box that reaches its region (its own and other
ranks'), renders that region, and the ranks composite in the tree's order for the
view (the ordered compositor, below). The value range (of the
cells a sample reaches: neither refined nor hidden) and the unit of opacity are the
whole hierarchy's, so the picture is one process's up to where the samples fall
along each ray (within 0.01 in the tests). A ray on an internal split plane belongs
to one region. Each box carries the cells masked by refinement across the whole
hierarchy, including children outside the receiving rank's region. Every rank
calls `render` with the same view and picture size. A rank with no input boxes
uses its configured default device.

**AMR in place.** `AMRRenderer(amr, field, mode="fragments")` cuts no region: each
rank renders its own boxes where they are, from them and a ring of the parts of other
ranks' boxes within a tent's reach of them (two cells of each box's level), sent
once; level 0's boxes come whole. The ring's cells take part in the tents, but a
sample is data only where the finest active cell holding it is in one of the rank's
own boxes, so the ranks' samples partition the hierarchy; the march records each
stretch as a fragment and every rank's are merged by depth, as for meshes (below).
For a hierarchy a simulation spread along its own curve, which redistributing would
move nearly whole every step. On the tests' hierarchy dealt box by box over 3 ranks,
it is one process's picture within 0.025 (a step at each crossing), against 0.002
for the regions.

By default the regions balance the boxes' cells, but what a rank marches depends on
what the transfer function shows: a region whose values the table hides costs little.
`balance=(table, lo, hi)` weighs instead each active cell the table can show, by its
size squared (the rays that cross it), and `rebalance(table, lo, hi)` cuts the regions
again for another table. A view adds what the table cannot tell, so
`rebalance(measured=True)`, after a frame, scales each region's weight by what its
rank's march took. Each rebalance moves boxes between ranks, once.

**Rounds and interrupts.** A picture is marched in rounds: each launch takes the
rays still going at most a budget of steps each, the budget following the rounds'
times toward `round_ms` milliseconds a launch (50 by default), and the rays left
are gathered between launches (about 1 ms on Metal). The first round's budget
comes from the rate the renderer's last render managed, so a fast picture is a
round or two. A ray goes on from where the last launch left it, so the picture is
one launch's, bit for bit; `round_ms=None` marches every ray to its end in one
launch. A GPU that drives a display gives up a launch that holds it for seconds
(on macOS, "Impacting Interactivity"); rounds keep every launch to a fraction of a
second. `stop()` is asked before each round, so a still frame can be given up for
a press: the rays keep what they gathered, and `interrupted` says so. On the p4
disk at 1280x800 on Metal, 50 ms rounds took 1.5 s where one launch took 1.7.
`deadline_ms` gives the rest up that many milliseconds after the render starts,
sizing the last round to end by then at the last round's rate, and `progress` is
handed the picture so far every `progress_ms`, the rays going on from where they
were.

Over ranks, a press is heard on rank 0, so rank 0's `stop` raises a flag
(`tack.communication.Blocks.flag`) that every rank tests before each round, at the
cost of one test of a posted receive: every rank stops within a round, and a rank
done first keeps asking while it waits for the others. `interrupted` is then every
rank's, the same on all. A deadline is less the last frame's compositing, so the
frame is composited by then; a region that took too long comes out unfinished
rather than holding the frame. Progressive pictures are composited at agreed times,
the ranks still marching ending a round to join and the ones done joining with
their finished pictures. Compositing itself is never given up part way.

**Moving frames.** A camera that moves wants a picture in a few milliseconds, and
a still one once it stops. `render(..., moving=True)` draws the renderer's *proxy*:
the field resampled once at the cell centres of an image of at most `proxy_cells`
cubic cells over the bounds (2^21 by default, about 128^3), by the renderer's own
sampler, so it reconstructs the field as a still frame does (tents, corners, a
mesh's basis), cells no data holds hidden, rendered as a hierarchy of one box with the renderer's unit of
opacity and value range, so a stretch of it is as opaque as the same stretch of the
data. Its steps are `sample_distance` proxy cells (1 by default), in one launch. It
is made on the first moving frame (`prepare_proxy()`, `proxy`; `drop_proxy()` lets
it go). Over ranks it is rank 0's: its centres are probed over every rank's data at
once, each rank sampling the centres in its own part and rank 0 taking the first
valid value of each, so it is one process's proxy whatever the ranks or the mode,
with no seam where ranks meet, and a moving frame is drawn on rank 0 alone, every other rank
given `None` without a message. On AMR-Wind at 1280x800 in one process on the
CPU, a moving frame took 39-42 ms against 111-123 ms still, the proxy 0.3 s to
make; within a mean of 0.003 of the still picture, thin features less.

**The ordered compositor.** Every renderer over ranks composites through
`tack.rendering._compositor.composite_ordered`, after IceT's: pictures travel
sparse, as the tiles of 64 pixels that hold anything, and two sparse pictures
composite without being made dense; the participants, in visibility order, go in
radix-k groups of at most 8 a round (eight or fewer are one round, which is direct
send), a count with a prime factor above 7 folding its remainder into its
neighbours first; each part composites front to back as its members' parts arrive,
joined by a fixed tree so the picture has the same bits every frame; the tiles are
dealt to the parts in bit-reversed order, so every part samples the whole view; and
rank 0 (or every rank) collects only the tiles that hold anything. Every step is a
Tack kernel on the renderer's device. A rank's pieces at consecutive places are
merged on the rank first, and pieces apart are participants of their own; a rank
with none takes part with an empty picture. In z-buffer mode the nearest surface
wins, which `render_over(..., geometry_first=True)` uses to composite every rank's
own geometry, to every rank, before the march. On one machine's CPU (1280x800,
2 to 16 ranks) it takes about what direct send by row bands took, 4 to 13 ms, and
sends 25 to 50% fewer bytes.

**Meshes.** `MeshRenderer` finds each sample in the mesh's cells with the
dataset's own cell search, the one advection uses: from the cell the ray's last
sample was in, then that cell's face neighbours, then the locator's bins. The field
is read there as `probe` reads it: a point field through the cell's shape functions
(in a polyhedron, its fan's tetrahedron), a cell field as a constant, a higher order
through its views; a vector field by its magnitude. A ray steps a part of the cell
it is in (its box's diagonal over the square root of 3), and opacity is given per
median cell. A sample no cell holds, outside the mesh or in a hole, shows nothing,
and hidden cells hold no samples, so a ghost layer is drawn once. A boundary inside
the volume (a hole, hidden cells) is drawn within a step of where it is: each step
is counted by its first sample.

**Pieces.** A `PartitionedDataSet` in one process is rendered as one mesh where
advection takes its pieces as one (unstructured cells of straight geometry on one
device), so a ray crosses from piece to piece within a launch and each ghost cell
is drawn once, by the piece that owns it; structured grids of straight geometry
are first listed as hexahedra (a copy of their cells), since a curvilinear grid's
pieces, cut by index ranges, overlap in space; curved cells and fields of higher
orders are joined by `redistribute` into one region. On the blunt fin in four
pieces the picture is the whole grid's, exactly, in 15 to 30% more time. Polyhedra
are each rendered over a region of their own, the leaves of planes that cut
no piece's own cells' box (`orderable`), and composited front to back; pieces no
such planes separate are refused.

**Over MPI ranks.** A mesh's pieces arrive as the solver partitioned them, which no
planes order in general: interleaved, or a curvilinear grid's pieces overlapping
in space. Every rank makes the renderer together, and the cells are redistributed
into a region a rank (`tack.dataset.redistribute`), each cell to every region its
box meets: the planes of the ranks' own cells where there are such (`orderable`;
the cells then stay where they are but for copies across a plane), else a kd tree
of the cells' centres (`kd_cuts`). Nothing is split: each rank clips its rays to its
region, so a cell copied to two regions is drawn by each only on its side. Each
rank renders its region and the pictures composite in the tree's order on rank 0,
as for a hierarchy; the unit of opacity (the median of every rank's own cells) and
the value range are every rank's. `renderer.cuts` holds the regions and planes, so
that opaque geometry drawn with the volume can be distributed with the same cuts,
each rank drawing its own and the pictures composited together, as ParaView's
ordered compositing does: redistribute the geometry with the renderer's cuts and
draw it with `renderer.cuts.clipping_planes(rank)` on its mapper (VTK's
`AddClippingPlane`), which keeps each rank's drawing to its region with no new
cells; or `boundary="split"`, which clips the cells at the planes. Curved cells and fields of higher orders travel with
their nodes; polyhedra are not redistributed yet (issue #700).

**Fragments over MPI ranks.** Data too large to move, or that changes every frame,
renders where it is: `MeshRenderer(pieces, field, mode="fragments")`. Each rank
renders its own cells (its pieces joined as one mesh, its ghost copies left to the
ranks that own them) over the whole view, and the march records each stretch a ray
spends in them as a fragment (`FragmentRecord`): its near and far depths along the
ray's line, the same on every rank, and its colour over it. A stretch ends where a
sample finds no cell of the rank's, or where the ray skips space its macrocells
show empty, since another rank's cells may be there; where it begins or ends
between two samples, five halvings find the place, and its colour is counted up to
it. At most 8 a ray; more join the last and are counted (`overflow`, with a
warning). The re-entrant compositor (`_compositor.composite_reentrant`) merges
each pixel's lists by depth over the same radix-k rounds, joining fragments that
touch and dropping those behind an opaque front at every round, and blends each
list front to back. On the blunt fin in eight pieces over 2 and 4 ranks it is
closer to a march of steps a fifth as long than one process's picture is (168 and
383 pixels off by 0.05, against 1292), since the halvings find where a grazing ray
meets the grid; it takes 120 to 180 ms a picture against 55 to 140 redistributed
(CPU, 640x400), each rank marching the whole view.

**Octrees.** `OctreeRenderer` samples an `OctreeDataSet`'s leaves, found by a
descent from the root cell holding the point. Its default reconstruction,
`"corners"`, evaluates the leaves' tents (as AMR's: each visible leaf a tent about
its centre twice its size wide, the value their weighted mean) once at each leaf's
eight corners (`corner_values`), and a sample is trilinear in its leaf: equal to
the tents at the corners, continuous across faces of equal leaves, and one
descent and eight values a sample. `"tents"` evaluates the tents at every sample
(a descent per level and per cell around the point, so several times slower, up
to 15 levels), and `"leaf"` takes each leaf's own value. In a 2:1 balanced octree
(no leaf touching one more than a level coarser across a face, edge or corner, as
xRAGE's and RAMSES's) the corner values are made in one pass from each leaf's 26
neighbours, two fields at once; in any other the tents of every level are
evaluated at each corner. `chunk=` makes them in launches of that many nodes, so a
viewer keeps drawing meanwhile. Hidden leaves show nothing with corners and leaf
values; with tents, a visible neighbour's tent reaches half its size into one.

**An octree over MPI ranks.** Each rank holds its part of the forest, grown by its
ghost ring (`td.ghost_cells`), and every rank makes the renderer and calls `render`
together. No data moves: a rank renders a fragment for each of its boxes, the
largest nodes of the domain's hierarchy (the root grid bisected, then each tree's
nodes) whose leaves are all its own, marched over the box's pixels alone. The boxes
of all ranks tile the domain, and the hierarchy orders them front to back for any
view, so the fragments composite in that order by the ordered compositor.
The opacity unit (the finest leaf of any rank) and the value range are the whole
forest's, and the picture agrees with one process's up to where the steps fall.

**Empty space.** The march leaves what the transfer function cannot show in
blocks: by macrocells (at most `macrocells` along the longest axis), each
knowing the values its samples can take, and within the macrocells fine levels
reach (or a mesh's small cells meet) by cells `1 << divide` to a side. A mesh's
macrocell knows the range of its cells' points; a field of a higher order can
overshoot its points, so its macrocells are skipped only where no cell meets them.

::: tack.rendering
    options:
      show_root_heading: false
      members:
        - AMRRenderer
        - MeshRenderer
        - VolumeRenderer
        - OctreeRenderer
        - OctreeTents
        - corner_values
        - perspective
        - vtk_view
        - vtk_table
        - blend
        - Tents
        - CodedTents
        - MeshSampler
        - orderable
        - march
        - FragmentRecord
