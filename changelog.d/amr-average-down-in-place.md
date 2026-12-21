### Changed

- `average_down` finds the coarse cells and points a finer level covers from the
  boxes alone, a pair of a coarse box and a finer box over it at a time, and sums
  each coarse cell's fine values where they are, writing the coarse value at once
  (the AMR filters' memory plan, #718, D6). It makes no table an entry per fine
  cell, and no weighted copies of the values or measures: only the fine values
  another device or rank holds are staged and sent. Boxes whose values are each
  their own array are read through an `ArrayTable` and written a box at a time,
  not copied. Outputs are the same, bit for bit. On a synthetic hierarchy of
  131,072 fine cells its peak goes from 7.7-9.7 MB to under 0.1 MB.
