### Changed

- A structured grid's (an image's, a rectilinear or curvilinear grid's) faces,
  edges, point links, cells' points and cell neighbours are computed from indices
  where they are read, as implicit arrays, and none of them is stored or kept on
  the topology. Face and edge ids, rows, sides, slots and orientations are numbered
  as before, so face and edge fields, and every filter's results, are unchanged.
  On a 320³ image, `boundary_faces` peaked at 6.3 GB and left 5.6 GB on the
  dataset, now 3 MB and nothing; `face_centers` 11.5 GB and 8.9 GB, now its 1.1 GB
  output and nothing; `edge_lengths` 4.1 GB and 3.7 GB, now its output and
  nothing; and none is slower.
- `Faces.boundary()` of a structured grid is made on each call rather than kept,
  so `boundary_faces` on one gives the same ids in a new array.
