### Added

- `connected_components(surface, feature_angle=)` splits a surface at its sharp
  edges, as CMB's "split face" split a model's faces: cells join only through
  shared edges where their normals are less than the angle apart, whatever the
  cells' winding. `min_size` counts the points each region's cells use, so a
  point on a split edge counts toward every region there. The VTK wrapper
  takes `feature_angle` too.
