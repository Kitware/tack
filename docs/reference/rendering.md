# Volume rendering

`tack.rendering`, in the tack-rendering package (`pip install tack-rendering`),
draws volumes with rays marched by a Tack kernel on Tack's device: the CPU or
any GPU backend, whichever holds the data.

| Task | Call | Result |
|---|---|---|
| Render an AMR hierarchy's cell field | `tr.AMRRenderer(amr, "density").render(view, (w, h), table)` | `(h, w, 4)` f32 RGBA, premultiplied, row 0 at the top |
| Make a view | `tr.perspective(position, focal_point, view_up, angle, aspect, near, far)` | A world-to-clip matrix, depth 0 at `near` and 1 at `far` |
| Use a VTK camera | `tr.vtk_view(camera, aspect)` | The camera's world-to-clip matrix |
| Use VTK's transfer functions | `tr.vtk_table(color, opacity, lo, hi)` | The `(n, 4)` RGBA table `render` takes |
| End rays at a frame's surfaces | `render(..., depth=frame_depth)` | Rays stop at the depth buffer's surface |
| Put the picture over a frame | `tr.blend(frame, picture)`, `render_over(frame, ...)` | u8 RGBA; `render_over` blends on the device |
| Render one box of the volume | `render(..., region=(x0, x1, y0, y1, z0, z1))` | A fragment, to composite with others in depth order |
| Render a hierarchy over MPI ranks | `tr.AMRRenderer(amr, "density")` on every rank, then `render(...)` on every rank | The picture on rank 0, `None` on the others |
| Balance the ranks for a transfer function | `tr.AMRRenderer(amr, "density", balance=(table, lo, hi))`, or `rebalance(table, lo, hi)` | Regions cut by the cells the table shows |
| Balance the ranks for a view | `renderer.rebalance(measured=True)` after a frame | Regions cut again by each rank's last march |
| Render an octree's cell field | `tr.OctreeRenderer(octree, "density").render(view, (w, h), table)` | As for AMR; `reconstruction="tents"` or `"leaf"` for the exact tents or each leaf's value |
| Render an octree over MPI ranks | each rank's part grown by `td.ghost_cells`, then `tr.OctreeRenderer(part, "density")` and `render(...)` on every rank | The picture on rank 0, `None` on the others |
| Make an octree's corner values once | `tr.corner_values(octree, "density", "pressure")` | Per field 8 values a node, to pass as `corners=` |
| Draw a volume in a VTK scene (WebGPU) | `TackVolumeMapper(field="density")` from `tack.interop.vtk.volume`, its input a `vtkTackOctreeGrid`, `vtkHyperTreeGrid`, `vtkTackAMRDataSet` or `vtkOverlappingAMR` | A `vtkVolume` VTK draws with its geometry, Tack marching the rays |
| Render over ranks for rank 0's window | `frames = tr.Frames(world, make)`: `frames.render(...)` on rank 0, `frames.serve()` on the others, `frames.stop()` to end | The picture on rank 0, each frame rendered by every rank |
| Render your own field | `tr.VolumeRenderer(sampler, bounds, cell, grid, lows, highs)` | A renderer of any device class with `sample(p, first, stop)` |

**AMR hierarchies.** Every active cell (one no finer box covers) is a tent
basis function about its centre, its level's cell wide; the value at a point is
the tents' weighted mean. Within a level that is trilinear interpolation of the
cell centres, and across levels it is continuous, with no seams where boxes or
levels meet. The march stores the values again as bricks of 8 cells a side with
one more layer on their far sides, so a sample reads one table entry and eight
neighbouring values; `bits=16` halves that memory.

**Over MPI ranks.** When the hierarchy's `world` has more than one rank, the
domain is cut into one region a rank by a kd-tree, balanced by the boxes' cells,
each box whole on the side of its centre: the regions `tack.io`'s readers deal the
boxes by, so a hierarchy they read already has each region's boxes on its rank.
Each rank receives, once, every box that reaches its region (its own and other
ranks'), renders that region, and the ranks composite by direct send: each owns a
band of the image's rows, composites what the others send it front to back in the
tree's order for the view, and rank 0 gathers the bands. The value range (of the
cells a sample reaches: neither refined nor hidden) and the unit of opacity are the
whole hierarchy's, so the picture is one process's up to where the samples fall
along each ray (within 0.01 in the tests). A ray on an internal split plane belongs
to one region. Each box carries the cells masked by refinement across the whole
hierarchy, including children outside the receiving rank's region. Every rank
calls `render` with the same view and picture size. A rank with no input boxes
uses its configured default device.

By default the regions balance the boxes' cells, but what a rank marches depends on
what the transfer function shows: a region whose values the table hides costs little.
`balance=(table, lo, hi)` weighs instead each active cell the table can show, by its
size squared (the rays that cross it), and `rebalance(table, lo, hi)` cuts the regions
again for another table. A view adds what the table cannot tell, so
`rebalance(measured=True)`, after a frame, scales each region's weight by what its
rank's march took. Each rebalance moves boxes between ranks, once.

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
view, so the fragments composite by direct send as the AMR renderer's regions do.
The opacity unit (the finest leaf of any rank) and the value range are the whole
forest's, and the picture agrees with one process's up to where the steps fall.

**In a VTK scene.** `tack.interop.vtk.volume.TackVolumeMapper` is a VTK volume
mapper for VTK's WebGPU renderer (VTK master's `vtkWebGPUExternalVolumeMapper`): VTK
draws the opaque geometry, the mapper reads the depth it left, `OctreeRenderer` or
`AMRRenderer` marches the rays to it on Tack's device, and VTK blends the picture
over the frame. The volume property's color and scalar opacity functions are the
transfer function (over the color function's range), and its scalar opacity unit
distance, in world units, the opacity's unit. The renderer, with its corner values,
is kept between frames until the input, its modification time, the field or the
reconstruction changes.

**Frames for rank 0's window.** A renderer over ranks renders when every rank calls
`render` together. When only rank 0 has the window, camera and transfer function,
`tr.Frames(world, make)` carries each frame there: rank 0's `render` sends the view,
size, table, range, depth and options to every rank, the others `serve()` (render
each frame they are sent) until rank 0 calls `stop()`, and rank 0 gets the
composited picture. A frame's `token` names what it is rendered with; when it
changes, every rank makes its renderer again (`make(token)`, together). The VTK
mapper works this way over ranks: rank 0 draws it in its window, and the other
ranks give their mappers their parts and call `mapper.serve()`.

**Empty space.** The march leaves what the transfer function cannot show in
blocks: by macrocells (at most `macrocells` along the longest axis), each
knowing the values its samples can take, and within the macrocells fine levels
reach by cells `1 << divide` to a side.

::: tack.rendering
    options:
      show_root_heading: false
      members:
        - AMRRenderer
        - VolumeRenderer
        - Frames
        - OctreeRenderer
        - OctreeTents
        - corner_values
        - perspective
        - vtk_view
        - vtk_table
        - blend
        - Tents
        - CodedTents
        - march
