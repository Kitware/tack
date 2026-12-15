### Added

- `tack.algorithms.histogram(..., weights=)`: each bin's sum of an f32 or f64
  weight per element, made in f64 wherever the device has it (f32 otherwise),
  the same bits on every backend (blocks summed in element order, then pairwise in
  a fixed tree, without atomics) (#582).

### Changed

- Weighted `entropy` bins its values with the weighted histogram on their own
  device; it copied values and weights to the host. A 7.2M-point wavelet on the
  CPU: 72 to 12 ms; AMR-Wind's weighted entropy (183M cells) on an RTX 4060 Ti,
  4.8 to 0.34 s, the same value to nine digits (#582).
