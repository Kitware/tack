### Added

- `tack.rendering.AMRRenderer` renders a hierarchy spread over MPI ranks: each rank
  renders its region of a kd-tree of the domain from the boxes that reach it
  (received once, when the renderer is made), and the ranks composite by direct
  send over `tack.communication` (`tack.rendering._ranks`, written for any
  renderer of regions). `render` gives the picture on rank 0. On 2 and 3 ranks
  the test hierarchy's pictures are within 0.0021 of one process's.
- Over MPI ranks, `AMRRenderer(..., balance=(table, lo, hi))` and
  `rebalance(table, lo, hi)` cut the regions by the cells a transfer function shows,
  each by its size squared, and `rebalance(measured=True)` by each rank's last
  march. AMR-Wind at 1280x800 on 4 ranks: frames 224 ms balanced by cells, 134 ms
  for the table, 110 ms after a measured step (the slowest march 204, 119, 94 ms).
