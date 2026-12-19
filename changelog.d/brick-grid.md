### Added

- `td.brick_grid`: same-shaped bricks of one lattice of points as one structured
  grid, for a field sampled only near its surface. Fields, point expressions and
  flying edges take it as any image, and `merge_points(contour(...))` of the bricks a
  surface passes through is the whole image's surface.
- `tack.expr.compile_many` takes `outputs`, the names to return: expressions may then
  use the names before them, each computed once in the kernel, and the others are not
  stored.

### Fixed

- `tack.expr`: an expression with more than 256 constants passes them in one array
  (the CPU backend's calls take at most 1024 arguments).
