### Fixed

- `td.extract_surface` over pieces of shapes and polyhedra together matches a
  polyhedron's face of more than four points between pieces: such a face has no
  row in `faces()`, and its points were left out (a shape mismatch in NumPy).
