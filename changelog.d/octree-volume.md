### Added

- `tack.rendering.OctreeRenderer` renders an `OctreeDataSet`'s cell field as a
  volume (#498, step 8 of the octree plan): rays marched through its leaves,
  found by a descent a sample, empty space skipped by macrocells and divided
  macrocells. By default trilinear in each leaf's corner values, which are the
  leaves' tents (as AMR's) evaluated once there (`tack.rendering.corner_values`,
  two fields in one pass, in chunks if asked); `reconstruction="tents"` for the
  tents at every sample, `"leaf"` for each leaf's value. `tack.rendering.OctreeTents`
  is the sampler, for a march or a kernel of one's own.
