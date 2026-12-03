### Fixed

- `faces()` reads a cell face that names a corner twice in a row (the collapsed
  quadrilateral of a hexahedron, as `clip` writes it) as the polygon of its distinct
  corners. It is one face with the triangle of the neighbouring cell, so
  `extract_surface` and `boundary()` no longer show it as a boundary face. A face
  collapsed to an edge or a point is degenerate and is never a boundary face
  (#479, #481).
- The side of such a face has 8 added to its `side_orientation`, so the values now
  run from 0 to 15. `face_position` sends each repeated corner of the cell's face to
  the row's one point, so `traces` and the order 1 spaces read a collapsed cell's
  faces as its neighbour's (#479, #481).
- `H1`, `HDiv` and `HCurl` above order 1 refuse a mesh with such a face
  (`NotImplementedError`): the face is a triangle in the face table, whose values
  those layouts place as a quadrilateral's (#479, #481).
