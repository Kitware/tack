### Added

- `connected_components` of an `AMRDataSet` over MPI ranks (#580, step 2): each rank
  labels its own boxes, a contact with another rank's cell is answered by that rank
  with its region there, and the regions that meet are joined, numbered as one process
  numbers the same boxes in the same order; `min_size` and `within` work as on one
  rank. AMR-Wind's vortex cores (183M cells, 7,631 regions) on two ranks sharing an
  RTX 4060 Ti: 0.60 s, against 0.47 s in one process.
