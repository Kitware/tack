### Added

- `OctreeRenderer` draws moving frames (`render(..., moving=True)`), in one process
  and over MPI ranks: its proxy is sampled by the renderer's own `OctreeTents`
  (corners, tents or leaf values, as a still frame reads them), over ranks each
  rank's own boxes alone, so rank 0's proxy is one process's bit for bit (#711).

### Changed

- `OctreeRenderer` over MPI ranks composites its fragments with the ordered
  compositor (`composite_ordered`), each fragment's picture its screen rectangle's
  alone, and its sampler takes and gives the march's hint
  (`OctreeTents.sample(p, first, stop, hint)`; `nlevels`, the octree's levels).
