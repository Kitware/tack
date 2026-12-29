### Changed

- `Plane` has its vectors as `Plane.origin` and `Plane.normal`, tuples of three
  numbers, in Python and in kernels (#824). **Breaking** for a kernel that reads
  `plane.ox` ... `plane.nz`.

### Deprecated

- `Plane.ox`, `.oy`, `.oz`, `.nx`, `.ny` and `.nz` in Python: use `Plane.origin` and
  `Plane.normal`. They go in 1.1.
