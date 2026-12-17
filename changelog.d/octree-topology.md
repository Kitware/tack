### Added

- An octree's topology, derived once from its nodes and kept, so that filters
  never search its keys (#498, step 1 of the octree plan):
  `OctreeDataSet.parents()`, `children()` (each refined node's children in key
  order) and `face_neighbours()` (each node's neighbour across each face, at its
  level or the coarser leaf there). All are carried down the trees a level at a
  time, as VTK's hyper tree grid cursors are: on 2.27 million nodes in 3D, the
  parents, the face neighbours and the 8 million faces between leaves take 33 ms
  together on the CPU.
- `OctreeDataSet.with_fields(names)`: the octree with some of its fields, sharing
  its structure and everything derived from it.
