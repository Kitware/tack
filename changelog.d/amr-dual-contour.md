### Added

- `contour` of an `AMRDataSet`'s cell field no longer cracks between levels (#557):
  it contours the hierarchy's dual mesh (Wald 2020), whose points are the cells'
  centres with their values, joined across boxes and levels, making only the dual
  cells its values cross. The surface is a manifold: a crossing is made a point only
  where its value equals the level, so no triangle lands in a face two dual cells
  share (#560). It gave an empty surface before. `dual_grid(amr)` gives the whole
  dual mesh. One process, image boxes in 3D, every device.
