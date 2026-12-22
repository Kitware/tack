### Changed

- `finite_differences` and `upwind_flux` of an `AMRDataSet` read a stencil's (a
  face's) neighbours outside its box where they are, a sibling's or the coarser
  level's, by the rules `ghost_cells` fills ghosts with, through one neighbour
  reader (`tack.dataset._neighbours`), rather than on a box set grown by ghost
  layers (#718, D5): the same values, bit for bit, without the grown copy of the
  field and its fill's bookkeeping (2.9 GB a rank on AMR-Wind for a 550 MB
  result). Over MPI ranks they read a halo of the one field, received once.
- `ghost_cells` of an `AMRDataSet` keeps its fill's bookkeeping (each ghost's
  target, source and place, and the compaction's flags) in 32-bit integers where
  every place fits, and frees the per-entry arrays once compacted: on 2,240 boxes
  of 16³ cells, its peak went from 917 to 489 MB, and the fills a grown hierarchy
  keeps for `update_ghosts` from 647 to 439 MB with the grown boxes' values.
