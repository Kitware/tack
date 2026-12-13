### Changed

- `cell_geometry` and `cell_quality` measure a straight hexahedron that is a box
  along the axes as a box, wherever it is held (an image, a rectilinear grid, an
  AMR box set or unstructured hexahedra): the volume its edges' product and the
  centroid its middle, the scaled Jacobian and Jacobian ratio exactly 1, the
  condition number and edge lengths from its edges, each taken so that it does
  not overflow or underflow where the result fits. The results differ from before
  by rounding alone; on AMR-Wind's 183M cells, 3.0 s to 0.14 s and 2.6 s to 0.12 s.
- `gradients` at the cells of a 3-vector field computes its three components in
  one pass (the same values, half the time).
- An AMR hierarchy keeps its box set's joined fields and marks, so a filter of the
  hierarchy no longer joins them again (0.2 s a call on AMR-Wind) while its boxes
  hold the same fields. A copied join is made again after any write Tack makes
  to the copy or the boxes' values. Sharing either through DLPack or importing
  storage with `vtk_to_dataset(copy=False)` also causes the join to be rebuilt.

### Fixed

- Gradients at points and projections to points of an AMR hierarchy with ghost
  layers (`ghost_cells`) read each box's stored values from its own corner, not
  its grown one, so values across box faces were other points' (in 3D every
  point's gradient was wrong), and over MPI ranks read around each box's own
  extent rather than its grown one: they are now the one grid's.
