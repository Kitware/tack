### Added

- `streamlines` and `advect` of an `AMRDataSet` spread over MPI ranks: each rank
  advects through its own boxes and a halo of the other ranks' (every box meeting
  one of its own grown by a cell of that box's level and near one of its leaves,
  received in one exchange),
  searching every rank's boxes by the levels' lattices, and `Routing` sends each
  particle to the rank of the finest leaf holding it. A whole step ending in the
  halo hands the particle on, so a path is one process's wherever a step stays
  within the halo: on 2 and 3 ranks the test hierarchy's paths are one process's
  bit for bit, except cell data with the boxes dealt in turn, where a point on a
  face between sibling boxes takes the lower box, numbered rank by rank. The
  result is each rank's stretches, as over pieces.
