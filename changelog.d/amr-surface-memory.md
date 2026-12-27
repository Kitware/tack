### Changed

- `extract_surface` of a 3D AMR hierarchy decides which faces are on the hierarchy's
  boundary from the boxes and the cells' marks before it reads any field, and
  carries the fields once, for the faces and points it keeps: nothing is made for
  the faces between boxes or against another level (#718, the AMR filters' memory
  plan's D13). The output is the same, bit for bit, in one process and over MPI
  ranks. On AMR-Wind over 4 ranks, a rank's call with every field peaks at 4 to 8 MB
  (1,135 to 1,313 before) for an output of 3 to 6 MB, and takes 1.9 to 2.1 s warm
  (2.4 to 3.2); with no fields, at 21 to 24 MB (810 to 937), 18 of them the box
  tables the first call leaves on the hierarchy, as before.
