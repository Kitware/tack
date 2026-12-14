### Added

- `tack.dataset.Transformed`, an implicit function evaluated at positions moved
  by an affine map, and `tack.dataset.SelectionLoop`, the prism over a closed
  loop of points (VTK's `vtkImplicitSelectionLoop`). The VTK algorithms take
  VTK's implicit functions with a linear transform (`SetTransform`) and
  `vtkImplicitSelectionLoop` (#347).
