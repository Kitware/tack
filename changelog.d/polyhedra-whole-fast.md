### Changed

- `vtk_to_dataset(..., polyhedral="all")` reads a grid as the default reading
  does, the shapes beside the polyhedra, and then makes every cell a polyhedron
  (`as_polyhedra`): the shapes' faces come from their tables on the device and
  only the polyhedra's are matched, rather than every cell's faces matched on the
  host. The cells and their faces are the same; a cell type Tack has no shape for
  (VTK's pentagonal and hexagonal prisms) is still read by VTK's face tables.
  `merge_points` of polyhedra matches only the faces one cell holds (and the
  faces with a cell on each side that a copy could land on, which it refuses as a
  third cell), by kernels on the device, and
  each cell's distinct points (`cell_points()`, which `CellLocator` needs) are
  sorted cell by cell. Reading the AhmedML volume whole as polyhedra (21.5M
  cells), merging its points and locating its cells took 65.9 s on a 16-thread
  Xeon and now take 14.2 s (VTK's merge alone, `vtkStaticCleanUnstructuredGrid`,
  26 s); on its RTX 4060 Ti 3.8 s, where the locator ran out of memory before
  (#312).
