### Changed

- `entropy` of an AMR hierarchy takes each level's extrema and histogram as one
  array per device, as `statistics` takes its moments, instead of a box at a
  time. The counts are the same (the same value without weights, the same to
  rounding with them). AMR-Wind's 15,598 boxes on the CPU: 6.0 s to 0.40 s, and
  7.5 s to 1.5 s with volume weights.
