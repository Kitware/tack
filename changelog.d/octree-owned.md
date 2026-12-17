### Changed

- Octree filters over ranks emit by ownership (#498, step 7 of the octree plan):
  on a rank's part with its ghost ring (`ghost_cells`), `dual_grid`, `contour`,
  `slice_plane` and `gradients` make a cell, triangle, polygon or gradient only
  where its owner leaf (the finest around a corner, the lowest place on a tie; the
  leaf itself) is the rank's, so the ranks' outputs together are the whole
  forest's, bit for bit, however the ranks are cut.
- `average_up` and `limit_depth` over a tree several ranks share give the whole
  forest's averages, bit for bit: each rank sums the subtrees it holds whole, and
  every split node adds every rank's children in child order. A node
  `limit_depth` makes a leaf belongs to the rank holding its first leaf.
- `histogram` and `project_along` of an octree over ranks add every rank's sums
  in rank order (agreeing with one rank's to rounding; counts exactly), and
  `project_along` gives every rank the whole projection.
- `connected_components` and `deposit` of an octree over several ranks raise
  `NotImplementedError` rather than answer for one rank's part.
