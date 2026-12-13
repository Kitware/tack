### Changed

- `clip` on structured grids of quads or hexahedra and on AMR box sets now
  numbers crossing points by grid edge. It preserves the general clipper's
  point and cell order. On a 160³ image clipped by a plane, warm CPU time fell
  from 74 ms to 41 ms. GPUs emit cut hexahedra in groups according to how many
  pieces they produce. `isovolume` uses the same path for its first clip.
