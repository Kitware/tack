### Changed

- `gradients(data, field, at="points")` no longer stores every cell corner's
  gradient before averaging them at the points: each corner's gradient is
  computed where a point's links read it, and summed in the links' order, so
  the results are the same, bit for bit, on images, rectilinear, curvilinear
  and mixed meshes, and at flat or folded corners. A vector field's gradient at
  the points of a 320³ image peaked at 11.6 GB, now its 1.2 GB output; of
  LANL's fire grid (15.4M points) 5.4 GB, now 0.57 GB; of the M6 wing (46.9M
  cells) 12.8 GB once its links were made, now 0.67 GB (#720). A mesh's
  shapes compile a kernel each, for scalar and vector fields apart, which every
  mix of them shares; a mesh of 4M cell corners or more compiles its mix as one,
  which runs faster (#782).
- `project` onto the points and `surface_normals` no longer store a value a
  cell corner (each cell's value, or its normal, at each of its corners) before
  averaging them at the points: each is read where the point links read it,
  with the same results, bit for bit (#720).
