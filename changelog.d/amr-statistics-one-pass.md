### Changed

- `statistics` of an AMR hierarchy reads each level's values once: chunks
  of a level sum the powers of their owned values' differences from a value
  of their own, in f64, skipping the ghost marks in place, and are merged in
  order, where the owned values were copied out and then read about ten
  times. On AMR-Wind's 160M owned cells on an M1 Max's CPU, 371 to 106 ms, and
  555 to 143 ms with `weights="volume"`. Integer fields and devices without
  f64 (Metal) keep the two passes (#487).
