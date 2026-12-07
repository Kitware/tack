### Changed

- `probe` and `voxelize` of an AMR hierarchy of image boxes in one process find
  each point's cell by arithmetic on the levels' lattices, in one launch, and read
  the fields from the levels' arrays, instead of probing box by box through
  `tack.communication.Routing` (#358). The results are the same, bit for bit.
  200K points over 2,808 boxes: 4.2 s to 19 ms on the CPU (one grid of the same
  cells: 6 ms); 2M points over VTK's Enzo hierarchy (8 levels): 370 to 63 ms (its
  level 0 alone: 48 ms). Ghost layers, other box geometry, boxes on several
  devices and MPI ranks go box by box as before.
