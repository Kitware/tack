### Fixed

- `ghost_cells` of unstructured pieces sorted the identities of every point
  of a piece several times a round, to drop the points a piece already has.
  It keeps only the other pieces' identities its shared points carry; an
  identity naming the piece itself is always one of its points. It offers
  only the cells near points another piece shares, not those along the whole
  mesh's outer surface, and finds them on the piece's device. 16M hexahedra
  in four pieces: 14.2 to 1.5 s, where VTK's `vtkGhostCellsGenerator` takes
  2.3-2.5 s (#313).
