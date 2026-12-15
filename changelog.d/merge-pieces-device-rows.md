### Changed

- `merge_pieces` gathers each piece's owned cells' points, through its global
  point ids, on the piece's device, and joins the pieces' cells as they come
  where they arrive in the merged order, where it gathered and reordered
  them on the host. 16M hexahedra in four pieces: 1.84 to 0.50 s, where VTK's
  `vtkMergeBlocks` takes 0.87 s (#313).
