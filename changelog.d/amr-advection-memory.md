### Added

- `AMRDataSet.release_search()` frees the search structures filters keep on a
  hierarchy: the search through its levels' lattices of `probe`, `advect` and
  `streamlines`; over MPI ranks, every rank's boxes, the layout of advection's
  halo and the halo's values received for a velocity Tack wrote; and the table of
  every rank's boxes that `ghost_cells`, `contour`, `average_down`,
  `extract_surface`, `project` and the other box lookups share. They are counted
  by `tack.memory_info`, and the next call makes them again.

### Changed

- `advect` and `streamlines` through an AMR hierarchy read its boxes' values
  and marks where they are, through a table of the boxes' arrays where each box
  holds its own, never joined into a copy. Over MPI ranks the halo of other
  ranks' boxes is exchanged whole where it fits the memory there is (a budget
  less what is live, else three quarters of the free memory), else in rounds
  into one array; the halo's layout is kept a part each, not a row each. The
  paths are the same, bit for bit. AMR-Wind's streamlines on 4 ranks, 1,000
  seeds of 200 steps: what the hierarchy keeps went from 31 to 6 MB a rank
  (52 to 6 with steps of 1 s) and a warm call from 1.20 to 1.06 s; under a
  budget that takes 4 rounds, the largest rank's peak went from 441 to 323 MB
  (1.37 s), and with steps of 1 s in 5 rounds from 894 to 613 MB (2.28 s).
