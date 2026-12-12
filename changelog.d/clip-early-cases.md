### Changed

- `clip` (and `isovolume`, which clips twice) reads each cell's corner values once,
  and a cell whose corners all lie strictly on one side of the value takes its
  case at once, before the test for corners at the value: the same output, 15 to
  25% faster on images, tetrahedra and masked grids.
- Whether a dataset's marks hold a bit (hidden or refined cells, which every
  filter asks) is kept with the marks until they change, rather than asked of
  every mark on every call.
