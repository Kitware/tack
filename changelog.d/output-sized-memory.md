### Changed

- `subdivide` numbers the lattice points by their keys without sorting them: where
  every cell holding a point gives it the same bits (no `L2` or other evaluated
  field; above level 1, no pyramid and an `H1` geometry), the keys used are flagged,
  a byte a key, and scanned, and nothing is stored per (cell, node) entry. The
  others, and contour's exact crossings, sort every entry's key as before. Outputs
  are the same, bit for bit. On a 320³ image `subdivide` peaks at about its output
  (12.9 GB before, for a 2.0 GB output) and runs several times faster (#720, the
  filters' memory plan's D9).
- `subdivide` of an AMR hierarchy sizes its output first and writes each box's
  result into it as the box is cut, holding one box's beside it (twice the output
  before; #718, the AMR filters' memory plan's D12). `box_set.appended` writes its
  pieces the same way (`box_set.Appending`).
- `tetrahedralize` and `triangulate` count the pieces that repeat a point by batches
  of 256, with nothing stored a piece, and `tetrahedralize` checks none on a
  structured grid or an AMR box set, whose cells' corners are distinct points; the
  counts and starts a cell are freed as soon as they are used.
- `statistics` sums each power of the values without an array of each: on a GPU's
  f32 values as they are computed, elsewhere through one array reused for every
  power (three before, five with weights). The sums are the same bits.
