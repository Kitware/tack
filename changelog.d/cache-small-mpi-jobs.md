### Changed

- Under MPI, the kernel cache's default is `write` for a launch of at most 64 ranks
  (`SMALL_MPI_JOB`) when there is no bundle: rank 0 stores the kernels it
  compiles and the other ranks look them up, so a small job's second run starts
  warm. Before, every MPI run without a bundle compiled every kernel (AMR-Wind's
  streamlines on 2 ranks: a first call of 2.2 s against 0.69 s warm). A bundle,
  when there is one, is still read, and a larger launch, or one whose size no
  launcher tells (PMIx alone; under `srun` Slurm's step tells it), still compiles
  in memory without one, its ranks never looking in the cache directory for its
  mode. `TACK_CACHE` keeps a mode given; `python -m tack.cache --dir DIR info`
  reports the mode for `DIR`.
