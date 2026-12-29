### Changed

- `ghost_cells` and `update_ghosts` read a hierarchy kept as a table (`from_arrays`,
  `from_leaves`), and the grown hierarchy is a table too, so its boxes become `DataSet`s
  only when asked for. On 58,598 boxes on a CPU, `ghost_cells` takes 2.7 s rather than
  5.7, and `update_ghosts` 11 ms rather than 89 (#821).

### Fixed

- A hierarchy made by `ghost_cells` no longer keeps the one it was made from in memory.
