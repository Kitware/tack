### Fixed

- On Level Zero, a shift or `max` of an `i16` sum, difference or product could
  use the value before it was wrapped to 16 bits: `(x + y) >> 1` of two -32768s
  was -32768, not 0. Intel's compiler gets it wrong on an Arc A770 with compute
  runtime 26.44.
