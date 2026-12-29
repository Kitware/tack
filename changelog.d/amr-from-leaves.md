### Added

- `AMRDataSet.from_leaves(levels, ratios)` makes a hierarchy from its leaves alone,
  as Athena++ and other octree-of-blocks codes keep them: it adds the coarser boxes
  under them, marked refined, their fields the finer data averaged down (extensive
  cell fields summed, integer labels copied). Image and rectilinear boxes, in one
  process or over MPI ranks. `amr.added(level)` says which boxes it added (#640).
