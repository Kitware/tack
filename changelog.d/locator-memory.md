### Added

- `release_locator()` on a topology frees the cell locator it keeps for `probe`,
  `advect`, `streamlines` and `voxelize` (and the face neighbours kept for
  `neighbors=True`); the next call that needs one builds it again.
  `CellLocator.nbytes` gives what a locator keeps, which `tack.memory_info` counts.

### Changed

- The cell locator keeps half as much and builds in a fifth of the memory (#720, the
  filters' memory plan's D7). Its cell bins are built by counting, each leaf's cells
  in increasing id, with nothing stored per entry but the cell, and nothing per
  cell: a cell's box is read from its points where it is needed rather than kept
  (only a curved geometry's boxes are kept). Results are the same, bit for bit. On
  DLR's M6 wing (46.9M cells, on the CPU), the locator keeps 1,083 MB rather than
  2,156; its build peaks at 1,111 MB rather than 5,590; `streamlines` and `advect`
  peak at 1,111 MB rather than 5,590, `voxelize` at 1,404 rather than 5,783, and a
  first `probe` of 100,000 points at 365 MB rather than 1,437, leaving nothing
  rather than 1,073. Searches run within 2% of the time they took, `voxelize`
  within 5%, and the build takes 4.8 s rather than 4.2.
