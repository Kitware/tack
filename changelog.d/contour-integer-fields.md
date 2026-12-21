### Changed

- `contour` takes an integer field (a mask, labels), contoured as values of the
  geometry's floating type, as VTK's contour filters take one: a mask of zeros
  and ones at 0.5 is the surface between them. It raised `TypeError`. Every
  path takes one: the shape path, flying edges, polyhedra, lines and vertices,
  subdivision, a box set and a hierarchy's point field (by its boxes) and cell
  field (by its dual mesh).
