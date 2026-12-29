### Changed

- `vtk_to_dataset` of a `vtkOverlappingAMR` whose blocks are images with the same
  arrays keeps the hierarchy as a table, and makes a box's `DataSet` only when it is
  asked for. On a CPU, 58,598 blocks take 1.9 s rather than 9.2, and AMR-Wind's
  15,598 take 0.6 s rather than 2.6 (#821).
