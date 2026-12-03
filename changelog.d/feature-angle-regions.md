### Added

- `connected_components(surface, feature_angle=)` splits a surface at its sharp
  edges, as CMB's "split face" split a model's faces: cells join only through
  shared edges where their normals are less than the angle apart, whatever the
  cells' winding. The VTK wrapper takes `feature_angle` too.
