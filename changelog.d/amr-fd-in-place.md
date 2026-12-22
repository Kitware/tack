### Changed

- `finite_differences` and `upwind_flux` of an `AMRDataSet` read a stencil's (a
  face's) neighbours outside its box where they are, a sibling's or the coarser
  level's, by the rules `ghost_cells` fills ghosts with, through one neighbour
  reader (`tack.dataset._neighbours`), rather than on a box set grown by ghost
  layers (#718, D5): the same values, bit for bit, without the grown copy of the
  field and its fill's bookkeeping. Over MPI ranks they read a halo of the one
  field, received once. On AMR-Wind over 4 ranks a rank's peak goes from 2.4-2.8
  GB to 0.57-0.62 GB, for a 0.52 GB result; once compiled, `finite_differences`
  (order 2) takes 2.3-2.5 s rather than 6.6 s, `upwind_flux` 2.6-2.8 s rather
  than 5.7-5.8 s.
- `ghost_cells` of an `AMRDataSet` keeps its fill's bookkeeping (each ghost's
  target, source and place, and the compaction's flags) in 32-bit integers where
  every place fits, and frees the per-entry arrays once compacted: on AMR-Wind
  over 4 ranks a rank's peak goes from 2.7-3.0 to 1.9-2.1 GB, and the grown
  hierarchy (with the fills it keeps for `update_ghosts`) from 2.4-2.6 to 1.8-1.9
  GB.
