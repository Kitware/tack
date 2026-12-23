### Changed

- `subdivide` numbers the lattice points by their keys without sorting them: where
  every cell holding a point gives it the same bits (no `L2` or other evaluated
  field; above level 1, no pyramid and an `H1` geometry), the keys used are flagged,
  a byte a key, and scanned, and nothing is stored per (cell, node) entry. The
  others, and contour's exact crossings, sort every entry's key as before. Outputs
  are the same, bit for bit. On a 320³ image `subdivide` peaks at 2.2 GB for its
  2.0 GB output (12.9 GB before) and a call takes 1.0 s (7.3) (#720, the filters'
  memory plan's D9).
- `subdivide` of an AMR hierarchy sizes its output first and writes each box's
  result into it as the box is cut: on AMR-Wind a rank peaks at its 3.1 GB output
  (6.3 GB before), in half the time (#718, the AMR filters' memory plan's D12).
  `box_set.appended` writes its pieces the same way (`box_set.Appending`).
- `tetrahedralize` and `triangulate` count the pieces that repeat a point by batches
  of 256, with nothing stored a piece, and `tetrahedralize` checks none on a
  structured grid or an AMR box set, whose cells' corners are distinct points. The
  pieces' ids are written in the type their topology keeps, not converted into it.
  On a 320³ image the peak is 3.2 GB for 2.5 GB of tetrahedra (5.2 before); on
  AMR-Wind, carrying one field, 7.9 GB a rank for 7.1 (11.3).
- `statistics` sums each power of the values without an array of each: on a GPU's
  f32 values as they are computed, elsewhere through one array reused for every
  power (three before, five with weights). The sums are the same bits.

### Fixed

- `subdivide` no longer refuses outputs of 179 to 268 million hexahedra (to 537
  million tetrahedra): it gave its topology i32 ids, which the topology's 12 ids a
  cell passed.
