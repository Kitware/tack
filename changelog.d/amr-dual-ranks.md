### Added

- `contour` of an `AMRDataSet`'s cell field and `dual_grid` run over MPI ranks
  (#557, step 2): each rank makes the dual cells of its own cells, through a halo of
  the other ranks' boxes next to its own, received in one exchange, so the ranks'
  surfaces together are one process's, each dual cell on one rank and a crossing on
  a rank boundary on both ranks' surfaces. A rank with no boxes takes part and
  gives an empty surface.
