### Added

- An AMR hierarchy's box set has faces (#580, step 3): each box's own, numbered by
  index (its x faces, then y, then z, x fastest), a face two sibling boxes share in
  both, every normal along +x, +y or +z. Nothing is derived: `face_geometry` and
  `face_centers` of a box set are implicit arrays computed from each box's image, so
  `net_flux`, `divergence` and `perot` of a field on the faces give each box's
  answer over every box at once. AMR-Wind's 183M cells have 570M faces; on an RTX
  4060 Ti `divergence` takes 23 ms. A coarse cell beside a finer level uses its own
  faces (the reflux is step 4). The faces' `rows`, `kinds`, `sides`, `groups()` and
  `boundary()` are computed from a face's number too, so `jump`, `traces`,
  `upwind_flux`, kernels over faces and `extract_surface(faces=...)` take a box set,
  as they did before its faces were numbered by index.
