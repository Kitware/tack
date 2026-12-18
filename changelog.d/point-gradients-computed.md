### Changed

- `gradients(data, field, at="points")` no longer stores every cell corner's
  gradient before averaging them at the points: each corner's gradient is
  computed where a point's links read it, and summed in the links' order, so
  the results are the same, bit for bit, on images, rectilinear, curvilinear
  and mixed meshes, and at flat or folded corners. A vector field's gradient at
  the points of a 320³ image peaked at 11.6 GB, now its 1.2 GB output; of
  LANL's fire grid (15.4M points) 5.4 GB, now 0.57 GB; of the M6 wing (46.9M
  cells) 12.8 GB once its links were made, now 0.67 GB (#720). A first call
  compiles more than before (a mixed mesh's shapes into one kernel, 1-3 s on
  the CPU).
