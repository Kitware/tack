### Fixed

- `extract_surface` keeps a 3D mesh's `H1` fields and curved geometry of any
  order at their order and basis on the surface, each face's nodes copied from
  its cell's, as `vtkUnstructuredGridGeometryFilter` keeps a higher-order
  cell's faces. Above order 2 they came out at order 1, with only the corners'
  values (#418), and an order-2 field lost its basis.
- `extract_surface` keeps a higher-order field's kind, and a higher-order field
  whose name another field shares is on the surface once, at its order, not
  also at order 1.
