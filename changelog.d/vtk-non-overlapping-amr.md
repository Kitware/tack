### Added

- `vtk_to_dataset` reads a `vtkNonOverlappingAMR` of axis-aligned images, the leaves of a
  hierarchy, as an `AMRDataSet` with the coarser boxes under them added, and
  `dataset_to_vtk(amr, leaves=True)` writes the leaves back (#640).
- Tack's VTK algorithms take a `vtkNonOverlappingAMR` where they take a
  `vtkOverlappingAMR`; those that give a hierarchy give its leaves (#640).

### Fixed

- `dataset_to_vtk` of a dataset without cells or points, such as an empty contour, no
  longer raises `AttributeError` with VTK 9.7.1 when a field has a unit.
