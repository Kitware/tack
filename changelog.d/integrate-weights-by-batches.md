### Changed

- `integrate` keeps nothing and stores no weight for every cell or corner: the
  cells' measures and the points' weights it sums fields by are computed by
  batches of a million cells or points where the sums read them, and dropped
  (#720's D8, #718's D7). A batch's measures come from `cell_geometry`'s own code,
  the cells of each shape group in the batch found by their ids; a point's weight
  is the sum, in its point links' order, of what its cells' corners give it: on a
  structured grid from the corners of the cells around a batch's points, found by
  index (no point links), on a mesh summed on over stretches of cells. Polyhedra
  and polygons still store their corners. The results are the same, bit for bit.
  On a 320³ image a point vector's integral peaks at 36 MB rather than 3.9 GB and
  leaves nothing (1.6 GB before: the measures and the point links); on AMR-Wind
  every field's integrals peak at 5 MB a rank rather than 920 MB; on the M6 wing a
  point field's peak is the point links its topology derives. Calls after the
  first compute the measures again: 0.13 s more on the image, 0.5 s on the M6.
- `cell_geometry` computes its fields each call and no longer keeps them with the
  mesh (`mesh_kept`), which left every cell's measure and centroid on the
  geometry (495 MB on the 320³ image, 715 MB on the M6).
