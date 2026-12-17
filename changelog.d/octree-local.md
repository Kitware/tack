### Added

- A rank's part of an octree (#498, step 5 of the octree plan):
  `OctreeDataSet(..., partial=True)` and `OctreeDataSet.from_cells(...,
  partial=True)` take the leaves a rank holds, cut by trees, along a curve or
  any way, add their missing ancestors, and make a refined node's children that
  other ranks hold placeholder leaves marked `Ghosts.REMOTECELL` (always with
  `HIDDENCELL`). Every filter runs on the part as on a whole octree and never
  reads a placeholder; reductions over `world` are the whole forest's.
  `limit_depth`, `extract_box` and `axis_slice` keep placeholders as placeholders.
