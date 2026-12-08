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
| Render your own field | `tr.VolumeRenderer(sampler, bounds, cell, grid, lows, highs)` | A renderer of any device class with `sample(p, first, stop)` |

**AMR hierarchies.** Every active cell (one no finer box covers) is a tent
basis function about its centre, its level's cell wide; the value at a point is
the tents' weighted mean. Within a level that is trilinear interpolation of the
cell centres, and across levels it is continuous, with no seams where boxes or
levels meet. The march stores the values again as bricks of 8 cells a side with
one more layer on their far sides, so a sample reads one table entry and eight
neighbouring values; `bits=16` halves that memory.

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
        - perspective
        - vtk_view
        - vtk_table
        - blend
        - Tents
        - CodedTents
        - march
