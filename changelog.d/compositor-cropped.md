### Changed

- `composite_ordered` takes a piece's picture of its rect alone, besides the whole
  view's, so a renderer that marches a piece's screen rect need not place it in a
  full frame first (#711, for the octree renderer).
