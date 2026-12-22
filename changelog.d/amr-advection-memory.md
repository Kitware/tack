### Added

- `AMRDataSet.release_search()` frees the search structures `probe`, `advect`
  and `streamlines` keep on a hierarchy (its levels' lattices; over MPI ranks,
  every rank's boxes and the layout of advection's halo). They are counted by
  `tack.memory_info`, and the next call makes them again.

### Changed

- `advect` and `streamlines` through an AMR hierarchy read its boxes' values
  and marks where they are, through a table of the boxes' arrays where each box
  holds its own, never joined into a copy. Over MPI ranks the halo of other
  ranks' boxes is received in rounds of at most about 64 MiB staged a rank, into
  one array, and let go after the call: the hierarchy keeps only what its
  boxes decide (the halo's layout, a part each, not a row each). The paths are
  the same, bit for bit. AMR-Wind's streamlines on 4 ranks, 1,000 seeds of 200
  steps: the largest rank's peak went from 441 to 323 MB with steps of 0.5 s
  and from 894 to 548 MB with steps of 1 s, and what the hierarchy keeps from
  31 to 6 MB; the halo's rounds make a warm call 14-23% slower (1.20 to 1.37 s,
  1.89 to 2.33 s).
