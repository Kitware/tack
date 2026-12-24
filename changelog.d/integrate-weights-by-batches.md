### Changed

- `integrate` stores no weight for every corner: the points' weights it sums point
  data by are computed by batches of a million points where the sums read them,
  and dropped (#720's D8). A point's weight is the sum, in its point links' order,
  of what its cells' corners give it: on a structured grid from the corners of the
  cells around a batch's points, found by index, on a mesh summed on over
  stretches of cells. Polyhedra and polygons still store their corners. The cells'
  measures are `cell_geometry`'s, kept with the mesh as before, and read in place
  with no masked copy; an `AMRDataSet`'s box set, made for each call, computes its
  measures by batches instead and keeps nothing (#718's D7). The results are the
  same, bit for bit. A point vector's integral peaks at 531 MB rather than 1.6 GB
  on a 320³ image (the cells' geometry kept, 495 MB, included) and at 0.8 rather
  than 1.8 GB on the M6 wing; cell data integrates in half the time (0.06 to
  0.02 s on both); on AMR-Wind every field's integrals peak at 5 MB a rank rather
  than 920 MB. Point data takes about a tenth longer on the image and a fifth on
  the M6 (0.90 to 1.01 s, 2.80 to 3.36 s).
