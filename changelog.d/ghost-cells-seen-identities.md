### Fixed

- `ghost_cells` of unstructured pieces sorted the identities of every point
  of a piece several times a round, to drop the points a piece already has.
  It keeps only the other pieces' identities its shared points carry; an
  identity naming the piece itself is always one of its points. It offers
  only the cells near points another piece shares, not those along the whole
  mesh's outer surface, and finds them, pairs the pieces' copies of a point
  and assembles the grown pieces on the pieces' device, where it copied every
  piece to the host. 16M hexahedra in four pieces: 14.2 to 1.0 s on an M1
  Max's CPU (VTK's `vtkGhostCellsGenerator`: 2.3-2.5 s), 50.4 to 1.8 s on an
  RTX 4060 Ti (#313).
