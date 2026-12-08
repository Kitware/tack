### Changed

- Under MPI, the kernel cache's default is `write` for a launch of at most 64 ranks
  (`SMALL_MPI_JOB`) when there is no bundle: rank 0 stores the kernels it
  compiles and the other ranks look them up, so a small job's second run starts
  warm. Before, every MPI run without a bundle compiled every kernel (AMR-Wind's
  streamlines on 2 ranks: a first call of 2.2 s against 0.69 s warm). A bundle,
  when there is one, is still read, and a larger launch, or one whose launcher does
  not tell its size, still compiles in memory without one. `TACK_CACHE` keeps a
  mode given.
