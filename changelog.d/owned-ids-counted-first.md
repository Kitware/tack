### Changed

- `entropy` reads the values a dataset or an AMR level owns where they are, with
  the ghost marks beside them: its extrema are taken by chunks and its histogram
  skips what the marks leave out, with no flag, id or copy an entry (the AMR
  filters' memory plan's D9, #718). Weighted bins go through the owned ids, now
  sized by their count. `owned_ids` and `owned_values` read the marks in place and
  count the owned entries by chunks first, storing only the ids. Image boxes'
  `weights="volume"` (entropy's and `statistics`') are a value a box, not one a
  cell. `extract_points` evaluates its implicit function into a byte a point,
  rather than storing the function's value at every point and then a flag.
  Outputs are the same, bit for bit. On AMR-Wind (4 ranks), a rank's `entropy`
  peaks at 0.4 MB (447 before; 165 ms, 740 before), weighted by volume at 148 MB
  (602), and `extract_points` of a sphere at 58 MB (247).
