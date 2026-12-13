### Changed

- `clip` of a structured grid of hexahedra or quads (images, rectilinear and
  curvilinear grids, masked grids) and of an AMR hierarchy's box set numbers its new
  points by their edges' index instead of sorting their edges' keys, and its writing
  pass reads no values: the same output in the same order, about twice as fast
  (AMR-Wind's box set on the CPU: 1.45 to 0.81 s; a 384^3 image: 514 to 240 ms).
  `isovolume`'s first clip goes the same way (2.26 to 1.66 s). On GPUs the cut
  cells are written by a launch of their own, by their kind of work (Metal: clip
  1.9 to 0.9 s).
