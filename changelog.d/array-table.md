### Added

- `tack.ArrayTable(arrays)`: many 1-D arrays allocated apart, of one element
  type, passed to a kernel as one argument and read as `table[b, k]`
  (element `k` of array `b`), with no copy and one compiled kernel for any
  number of arrays. Debug mode checks both indices; a write through a table
  is refused; the CPU's alias check counts a table's arrays as read. The CPU
  only so far; step 1 of the box-set tables plan (#583).
