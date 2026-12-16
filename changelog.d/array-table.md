### Added

- `tack.ArrayTable(arrays)`: many 1-D arrays allocated apart, of one element
  type, passed to a kernel as one argument and read as `table[b, k]`
  (element `k` of array `b`), with no copy and one compiled kernel for any
  number of arrays. Debug mode checks both indices; a write through a table
  is refused; the CPU's alias check counts a table's arrays as read. A table
  also holds windows of larger grids (`tack.arrays.Window`), read as
  `table[b, k]` or `table[b, i, j, k]`, and vectors whose components are stored
  apart (`tack.arrays.Components`), as an AMReX FAB holds them. On the CPU,
  CUDA, HIP, Level Zero and Metal (not Warp); the box-set tables plan (#583).
- `tack.arrays.Window(base, shape, start, size)`: a block of a larger grid's
  values, such as a simulation patch's own cells inside its ghost layers.

### Changed

- A box set of boxes whose values are separate arrays (a simulation's patches,
  arrays shared box by box) reads them through a table of their addresses rather
  than joining them by a copy, whose memory it no longer needs: on AMR-Wind the
  first `box_set` went from 3.1 s and 2.7 GiB to 0.46 s and 10 MiB on CUDA, where
  the copy left `threshold` out of memory. So do boxes whose fields are windows
  of a simulation's grown arrays (FABs), read in place without their ghost
  cells. `tack.arrays.materialize` passes such a table through.
