# Moving frames: a proxy for every volume renderer

**Status:** Proposed; steps 1 and 2 done. **Issue:** [#711](https://github.com/Kitware/tack/issues/711).
**Date:** 2026-12-17.

## Summary

Interactive volume rendering shows a quick, coarser picture while the camera moves
and the full picture once it stops. The prototype viewers did this with a *proxy*, a
resampled image of the data: moving frames of 4 to 8 ms on AMR-Wind and the blunt
fin, against 30 to 200 ms for still frames. `tack.rendering` has the still frames'
half (rounds, interrupts, `deadline_ms`, progressive pictures; plan #701, D9 and
D10) but no proxy, so every frame is a still frame. This plan gives `MeshRenderer`,
`AMRRenderer` and `OctreeRenderer` one proxy, in one process and over MPI ranks:

- **D1:** the proxy: an image of the field, resampled once by `probe`.
- **D2:** how it renders: as a one-box hierarchy, by `AMRRenderer`'s march, with the
  renderer's unit of opacity and value range.
- **D3:** the API: `render(..., moving=True)`.
- **D4:** over ranks: one proxy on rank 0, made from every rank's data; moving frames
  on rank 0 alone.
- **D5:** what each renderer supplies.
- **D6:** what a moving frame gives up.

## Where things stand

- **The prototype** (`tack_mesh_volume`, the `parallel_*_view.py` viewers, the vault's
  "Parallel volume rendering" plan): moving frames from `resampled`, the data on a
  uniform grid. Over ranks it tried two ways: each rank's proxy of its own region,
  composited as still frames are (a faint seam at the ranks' planes, where each
  proxy blends with nothing: about 9,500 pixels over 8/255 on the blunt fin), and
  one proxy on rank 0 combined from every rank's resampling (no seam, no messages a
  frame).
- **`probe`** (`tack.dataset.probe`) resamples any of the three: a mesh, or its pieces
  over ranks (each point to the piece one of whose own cells holds it, ghosts left
  out); an AMR hierarchy (the finest level holding a point; over ranks through its
  boxes as pieces); an octree (the leaf holding a point; over ranks, the rank whose
  trees hold it). Each point comes back with `valid`.
- **`AMRRenderer`** marches an image box well: tents, macrocells, divided macrocells,
  rounds.

## D1: the proxy

**Recommendation:** an image of the field over the renderer's bounds, cell-centred,
resampled once.

- **Its size:** at most `proxy_cells` cells (default `2**21`, about 128³), cubic cells
  on the bounds' longest axis, as `macrocells` lays out its grid.
- **Its values:** the renderer's own sampler at the cells' centres (the march's
  `sample`, every level from no hint), so the proxy reconstructs the field as a still
  frame reads it: tents for a hierarchy, corners for an octree, a mesh's basis, a
  vector's magnitude. A cell whose centre no data holds (`valid` 0) is hidden
  (`HIDDENCELL`), so it is transparent, as empty space is in a still frame. (First
  done with `probe`, which gives a hierarchy's and an octree's finest cell's value:
  a piecewise-constant image of a smoother field; on the octree session's coarse
  octree the moving frame's opacity was twice the still one's. A renderer with no
  sampler of its own, polyhedra rendered by regions, is still probed.)
- **When:** on the first moving frame, kept by the renderer. A renderer is made for a
  dataset and field, so a new time step's renderer makes a new proxy;
  `renderer.drop_proxy()` frees it.
- **Point samples, not averages.** A cell's value is the field at its centre. Coarse
  point samples can flicker over fine features as the camera moves; averaging
  `k³` samples a cell (`proxy_samples=k`) is the remedy if that shows, at `k³` the
  probes, measured first.
- **One way for all three.** AMR's coarser levels are a natural proxy of their own,
  but meshes and octrees have none, and a resampling bounds the proxy's cost
  whatever the data; a hierarchy could take its levels up to one instead, later,
  if measured faster to make.

## D2: how it renders

**Recommendation:** the proxy is a hierarchy of one image box, marched by
`AMRRenderer` (tents, macrocells), with:

- **the renderer's unit of opacity** (`cell`, the finest or median cell of the data),
  so a stretch of the proxy is as opaque as the same stretch of the data;
- **the renderer's value range**, so the transfer function maps the same values;
- **steps of `sample_distance` proxy cells** (1 by default for moving frames), and one
  launch (`round_ms=None`): a moving frame is short.

A depth buffer ends its rays as it ends a still frame's; the picture is premultiplied
RGBA as `render` gives one.

## D3: the API

**Recommendation:** one keyword on every renderer.

- `render(view, size, table, lo, hi, depth, moving=True, **options)` and
  `render_over(..., moving=True)`: the proxy's picture. `sample_distance` is in proxy
  cells; `stop`, `deadline_ms` and `progress` do not apply.
- `MeshRenderer(..., proxy_cells=2**21)`, the same on `AMRRenderer` and
  `OctreeRenderer`; `renderer.proxy` is the proxy's renderer, made on first use.
- The size of a moving picture is the caller's: a smaller one, stretched over the
  view (as `TackVolumeMapper` stretches one, #701 D12), costs less still.

## D4: over ranks

**Recommendation:** one proxy on rank 0, made once from every rank's data; moving
frames rendered on rank 0 alone.

- **Made by one collective probe:** rank 0 holds the image's centres, the other ranks
  none, and `probe` of the renderer's data over the world brings every centre's value
  from the rank whose data holds it. The same values whatever the ranks or the mode,
  so the proxy is one process's, bit for bit, and has no seams.
- **No message a frame.** `render(..., moving=True)` is called by every rank, as every
  `render` over ranks is, but the other ranks return `None` at once and rank 0
  renders alone; only the first moving frame (or `prepare_proxy()`) is collective.
- **Either compositing mode.** The proxy does not depend on how still frames
  composite (regions or fragments), nor on how the data is spread.
- **Its cost:** `proxy_cells` values on rank 0 (8 MB at the default in f32), and one
  probe of them over the ranks when made.
- **Geometry spread over ranks** (#701 D12): a moving frame's rays end at the depth
  rank 0 is given. With each rank's own geometry, that is the depth composited to
  rank 0 first (`composite_ordered(mode="zbuffer", to=0)`, a few milliseconds).

## D5: what each renderer supplies

**Recommendation:** the proxy's machinery is `VolumeRenderer`'s, and every renderer
already has what it samples by: its march's sampler (`_marched`), sample origin,
bounds, unit and range. Over ranks each rank samples the centres in its own part
(its region, or around its own data) and rank 0 takes the first valid value of
each. Only a renderer with no sampler of its own is probed, from the data and field
it supplies (`_proxy_source()`):

- `MeshRenderer`: its mesh, its pieces, or over ranks its pieces as given (not the
  redistributed region, whose duplicates `probe` would count once anyway), with the
  field it renders.
- `AMRRenderer`: its hierarchy, over ranks as given.
- `OctreeRenderer` (#698): its octree, over ranks as given. The octree session wires
  it once #698 lands. `probe` of an octree over ranks routes each point to a rank
  whose leaf holds it (hidden and duplicate leaves skipped), so rank 0's centres
  alone work, and a hidden leaf answers `valid` 0. A redistributed octree (#709)
  copies a crossing leaf to two regions unmarked; two ranks may answer a point,
  the lowest wins, and both copies are the same leaf, so the values agree. At 512
  ranks, routing 2²¹ points from rank 0 is a one-off cost a data change.

## D6: what a moving frame gives up

- **Detail finer than a proxy cell:** a fine cell's feature is blurred or, with point
  samples, missed. At the default over AMR-Wind's domain (256×208×128 level-0 cells)
  a proxy cell is about one and a half level-0 cells, 24 of its finest.
- **Exactness at surfaces and holes:** a hidden proxy cell is transparent as a whole.
- **What the still frame's options set:** `region`, `jitter`, `divide`, interrupts and
  progressive pictures; a moving frame is one short launch.

## Validation

- **One process, each renderer** (a tetrahedral mesh, the test hierarchy, an
  octree): the proxy's values equal `probe`'s at its centres; the moving picture is
  close to the still one (measured, recorded), and opaque where it is.
- **Over 2 and 3 MPI ranks:** the proxy on rank 0 equals one process's bit for bit,
  in regions and in fragments mode; the other ranks return `None` and send nothing
  for a moving frame.
- **Measurements, at 1280×800:** AMR-Wind, the blunt fin, the p4 disk and an octree
  (Deep Water Impact, by the octree session): the proxy's making, a moving frame, a
  still frame, and how far apart they are; on one machine's CPU and on a GPU.
- **GPUs:** CUDA, HIP, Level Zero and Metal.

## Outcome so far (steps 1 and 2)

On `vis/moving-frames-711` (`fa41629f`, stacked on #710), as recommended:
`VolumeRenderer` holds the machinery and `MeshRenderer` and `AMRRenderer` supply their
data and field as given.

- **One process:** the proxy's values are `probe`'s at its centres; a moving frame is
  within a mean of 2e-4 of the still one on the tests' hierarchy and mesh. AMR-Wind
  (`velocityx`, 1280×800, the CPU): a moving frame 36-40 ms against 112-318 ms
  still, the proxy made in 0.7 s, within a mean of 0.003 of the still picture (thin
  features up to 0.82 at a pixel).
- **Over ranks:** on 2 and 3 MPI ranks, AMR and meshes, regions and fragments alike,
  rank 0's moving picture is one process's bit for bit, and the other ranks get
  `None` without a message.

## Not in this plan

- **Averaged proxies** (`proxy_samples`): measured first (D1).
- **A hierarchy's own levels as its proxy:** later, if measured faster to make (D1).
- **Several proxies by distance** (finer near the camera).
- **The proxy of a time series:** a new step's renderer makes its own.

## Order

1. `VolumeRenderer`'s proxy (D1 to D3) and `MeshRenderer`'s and `AMRRenderer`'s
   sources (D5), in one process.
2. Over ranks (D4).
3. `OctreeRenderer`'s source, by the octree session, once #698 lands.
4. Measurements and the GPU runs.
