### Added

- `streamlines` and `advect` now integrate through an `AMRDataSet` distributed
  across MPI ranks. Each rank receives the parts of neighbouring boxes needed
  by its integration stages and hands particles to the owner of the finest
  leaf. On shared faces, lattice cell order breaks ties independently of the
  rank distribution. Distributed `advect` can resume its returned particles.
