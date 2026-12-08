### Changed

- `advect` and `streamlines` over a `PartitionedDataSet` advect a rank's pieces of
  unstructured cells as one mesh: particles cross them inside one launch, and rounds
  are left for crossings between ranks. Nothing is merged (a point two pieces share
  stays two points): on the CPU the set reads the pieces' arrays in place, implicit
  over them, and on a GPU it copies them once into one allocation each; the set is
  kept on the dataset until a piece changes. Without
  ghost cells the paths through a rank's pieces are now the whole mesh's, where they
  differed by about a step at each crossing. Each output piece holds the particles
  and stretches that end or start in it, so a stretch may run on through the rank's
  other pieces. The blunt fin in water (1.3M hexahedra in 6 pieces), 1000
  streamlines of 2000 steps on 8 CPU threads: 338 to 130 ms in one process (110 copied), 267 to
  161 ms on 2 ranks.

### Added

- `PartitionedDataSet.to_device(device)`: the pieces on a device, the positions and
  each field they share in one allocation there, each piece's values a view, so
  `advect` and `streamlines` read a rank's pieces in place on it rather than
  copying them again (the blunt fin on Metal: the piece set +46 MiB, against +77
  with the pieces moved one by one).
