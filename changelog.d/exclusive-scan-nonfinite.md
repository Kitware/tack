### Fixed

- `exclusive_scan` and an exclusive `segment_scan` of values beginning with an
  infinity or a NaN start at 0: the zero was made of the first value, so every
  result of the scan (the first of a segment) was NaN. `exclusive_scan(..., 0,
  close=True)` writes 0 whatever a floating output held.
