### Changed

- The AMReX reader refuses RZ and spherical plotfiles (the header's coordinate
  system 1 or 2), which it read as Cartesian; and by default reads 16 data files at
  once a node, shared among the node's MPI ranks, where it read 16 a rank (1,024 a
  node at 64 ranks, which a parallel file system's metadata server feels). A given
  `threads` is still each rank's.
