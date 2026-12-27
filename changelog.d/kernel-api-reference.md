### Added

- Reference: a **Kernel API** section with everything a kernel can call: the
  language's own functions, math, vectors and matrices, atomics and workgroups,
  random numbers, and the methods of the views of cells, faces, edges, fields and
  nodes. `value_range`, which bounds a field over a cell, and a cell's `interpolate`
  and `is_inside` are now public. Each entry has its arguments and, except for
  the elementary math functions, an example that the tests run.
- Examples in the docstrings of the functions kernels call (`tack.atomic_add`,
  `tack.local_array`, `tack.math`, `tack.random` and others), and docstrings for
  `tack.random`'s NumPy mirrors.
