### Changed

- On a structured grid, `project` of cell values to points and `gradients` at the
  points (straight hexahedra of an image without a direction matrix, or of a
  rectilinear grid) take a point's cells as its neighbours by index, rather than
  through the point links and, for gradients, a gradient at every corner of
  every cell. The results are the same, bit for bit, with none of that memory.
  A 256³ image, warm: `project` 49 to 14 ms, `gradients` at points 437 to 278 ms
  with peak memory 6.3 to 1.2 GiB.
- `extract_surface` of a structured grid with hidden or refined cells finds
  each cell's open faces by index, rather than deriving every face of the grid
  (about three a cell): the same surface, array for array. A 256³ image with a
  tenth of its cells hidden: the first call 824 to 654 ms, peak memory 5.1 to
  2.2 GiB (later calls were already quick, the derived faces kept). Fields on
  faces still take the derived faces.
