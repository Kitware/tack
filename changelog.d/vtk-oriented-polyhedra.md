### Changed

- `vtk_to_dataset` reads polyhedra through VTK's oriented face arrays
  (`GetOrientedPolyhedronFaces`, VTK 9.8) where VTK has them, on the host and
  on a device: a face two polyhedra share may be stored once, the second cell
  listing it as `-(n+1)`, face `n` reversed. VTK master's deprecated getters
  are no longer called, so reading polyhedra raises no `DeprecationWarning`.
  VTK 9.7's per-cell copies are read as before; `dataset_to_vtk` still writes a
  copy a cell, which every VTK reads (#523).
