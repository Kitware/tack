# tack-rendering

Volume rendering for [Tack](https://github.com/Kitware/tack): `tack.rendering`.

Rays are marched by a Tack kernel on Tack's device, so the renderer runs on
every backend `tack-core` supports -- CPU, Metal, CUDA, HIP and Level Zero --
from one source. A sampler implements `sample(p, first, stop, hint)` and returns
`(value, size, valid, hint)`. Set `valid` to 1 when data contributes at `p` and 0
in empty space. The march uses `size` to set the sampling step and skips empty
space using macrocells and divided macrocells. It hands each sample the hint the
ray's last sample returned (-1 at its first), so a mesh's sampler can start
looking for a point's cell where the last point's was.

```python
import numpy as np
import tack.rendering as tr

renderer = tr.AMRRenderer(amr, "density")        # a tack.dataset.AMRDataSet
view = tr.perspective((3, 2, 4), (0.5, 0.5, 0.5), (0, 1, 0), 30, 4 / 3, 0.1, 20)
x = np.linspace(0, 1, 256)
table = np.stack([x, 0.5 + 0 * x, 1 - x, 0.05 * x], axis=1).astype(np.float32)
picture = renderer.render(view, (640, 480), table)  # (480, 640, 4) premultiplied RGBA
```

## What's here

- **AMR hierarchies** -- `AMRRenderer`: tent basis functions of every active
  cell across levels, continuous where levels meet, stored as bricks with a
  border so a sample is one table load and eight neighbouring reads
  (`Tents`; `CodedTents` keeps 16-bit codes)
- **Meshes** -- `MeshRenderer`: unstructured cells of any 3D shape,
  polyhedra, structured and curved grids, whole or in pieces; each sample
  found in the cells by the dataset's cell search from the ray's last cell
  (`MeshSampler`)
- **Any sampler** -- `VolumeRenderer` and `march`
- **Rounds** -- a picture in launches of about `round_ms` (50) each, each ray
  going on from where the last left it (the same picture, bit for bit), given
  up between launches when `stop()` says so; `round_ms=None` for one launch
- **Frames** -- a view is a world-to-clip matrix (`perspective`, or `vtk_view`
  of a VTK camera); given a frame's depth buffer the rays end at its surfaces;
  `blend` and `render_over` put the picture over the frame; `region` renders
  one box of the volume, a fragment to composite

tack-rendering depends on tack-dataset; nothing in it imports VTK.

## License

BSD-3-Clause; see `LICENSE`.
