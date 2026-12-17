### Added

- `OctreeRenderer` draws moving frames (`render(..., moving=True)`), in one process
  and over MPI ranks, its proxy probed from the octree as given (#711).

### Changed

- `OctreeRenderer` over MPI ranks composites its fragments with the ordered
  compositor (`composite_ordered`), and its sampler takes and gives the march's
  hint (`OctreeTents.sample(p, first, stop, hint)`).
