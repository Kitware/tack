### Fixed

- `connected_components` of pieces with ghost layers and `min_size` counted a
  point at the piece whose ghost-layer copy is lowest, where it may touch none of
  the region's cells, and so lost points of a region beside a ghost layer's
  edge: each copy's duplicate mark now goes to its partners, so a point counts
  where it is held unmarked.
