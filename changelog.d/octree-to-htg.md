### Fixed

- `dataset_to_vtk` of an `OctreeDataSet` passed over every node once a tree:
  quadratic in the trees, more than ten minutes for 32768 trees of 6M nodes,
  now 1.5 s. Each tree's nodes are found once, as a run of the sorted order.
