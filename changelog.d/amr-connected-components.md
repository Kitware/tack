### Added

- `connected_components` of an `AMRDataSet` (#580, step 1, one rank): two visible
  cells are connected where they touch, at a face, an edge or a corner, within a level
  or between levels, at any refinement ratio (a fine cell against a coarse face shares
  no point with it at a ratio of 4, which joining boxes at shared points missed). It
  gives the hierarchy's box set with `region` on its cells and points, regions
  numbered by their lowest cell in the hierarchy's order; `min_size` counts a region's
  finest-level cells, so a region's size is its volume; `within=(field, lower, upper)`
  labels only the cells in a range, a threshold's regions in one call. AMR-Wind's
  vortex cores (`mag_vorticity` >= 0.5, 11M of 183M cells): 7,631 regions in 0.86 s
  on an RTX 4060 Ti.
