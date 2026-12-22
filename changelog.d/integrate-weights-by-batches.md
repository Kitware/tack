### Changed

- `integrate` stores no weight for every corner: the points' weights it sums point
  data by are computed by batches of a million points where the sums read them,
  and dropped (#720's D8). A point's weight is the sum, in its point links' order,
  of what its cells' corners give it: on a structured grid from the corners of the
  cells around a batch's points, found by index (no point links), on a mesh summed
  on over stretches of cells. Polyhedra and polygons still store their corners.
  The cells' measures are `cell_geometry`'s, kept with the mesh as before, and
  read in place, with no masked copy; an `AMRDataSet`'s box set, made for each
  call, computes its measures by batches instead and keeps nothing (#718's D7).
  The results are the same, bit for bit. On a 320³ image a point vector's integral
  peaks at 36 MB rather than 3.9 GB and leaves the cells' geometry, not the point
  links as well; on AMR-Wind every field's integrals peak at 5 MB a rank rather
  than 920 MB.
