### Added

- `tack.algorithms.histogram(..., weights=)`: each bin's sum of an f32 or f64
  weight per element, in the weights' type, the same bits on every backend
  (blocks summed in element order, then in block order, without atomics) (#582).

### Changed

- Weighted `entropy` bins its values with the weighted histogram on their own
  device; it copied values and weights to the host. A 7.2M-point wavelet on the
  CPU: 72 to 12 ms (#582).
