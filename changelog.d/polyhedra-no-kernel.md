### Fixed

- A polyhedron with no kernel (tangled, inside out, or with a face whose own fan
  folds over, which no point inside sees whole) held no points: a point inside
  one was found in a neighbour or nowhere, and a particle reaching one stopped,
  with a warning. Such a cell now holds a point by its winding number (the
  solid angles of its face triangles), and point data there is interpolated by
  mean value coordinates, which are exact for a linear field, as VTK's
  `vtkPolyhedron` interpolates. Probes, `CellLocator.find`, `advect` and
  streamlines take it. A polyhedron with no volume still holds no points. On
  AhmedML's volume 12 of 21.5M cells are such (#334).
