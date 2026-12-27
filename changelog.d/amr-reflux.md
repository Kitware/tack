### Added

- `upwind_flux`, `net_flux`, `divergence` and `perot` take an AMR hierarchy (#580,
  step 4), over its box set's faces. `upwind_flux` reads each face's cells across
  box faces through the hierarchy's ghost layer, so the two copies of a face sibling
  boxes share agree, over MPI ranks too. `net_flux`, `divergence` and `perot` reflux
  by default (`reflux=False` to turn it off): a coarse face against a finer level
  takes the sum of the fine faces over it (their mean for `perot`), so what leaves
  the fine region enters the coarse cell. The reflux takes properly nested levels,
  as AMReX makes them, without ghost layers, on one rank. `face_geometry` and
  `face_centers` take a hierarchy too. On AMR-Wind (183M cells) on an RTX 4060 Ti
  the reflux costs 84 ms.

### Fixed

- `ghost_cells` of an AMR hierarchy marks hidden (`HIDDENCELL`, `HIDDENPOINT`) a
  ghost whose source is: a sibling's or the coarser level's hidden cell, or for a
  point any hidden point it is interpolated from. Its mark said only that it was a
  ghost, so a filter reading the ghost layer took a hidden cell's value.
