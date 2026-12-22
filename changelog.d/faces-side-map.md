### Changed

- A mesh's faces are kept as a side map, as VTK's `vtkUnstructuredGridSideMap` keeps
  them (#720, the filters' memory plan's D3b): what is stored is each (cell, local
  face)'s face, `side_face`, and slot and orientation, a byte (`side_info`), each
  face's two half-sides, `half_sides`, a half-side's id `cell * 8 + local face` (a
  mixed mesh's polyhedral faces keep their sides stored too), and each face's
  `kinds`, a byte. `rows`, `sides`, `side_slot` and `side_orientation` are
  implicit arrays (`tack.arrays`)
  computed from them, the cells' points and their shapes' face tables: the same
  values as before, element for element, which filters read as they did, with the
  same outputs. A structured grid's faces are unchanged.

  On the M6 wing (47M cells, 105M faces) the faces keep 2.0 GB (4.7 before) and
  derive in 3.5 s warm, peaking at 4.5 GB (3.5 s, 4.7 GB). Filters that read every
  face's points through its cell take longer: `face_geometry` 0.70 s (0.48),
  `face_centers` 0.83 s (0.48); `boundary_faces`, `jump` and `net_flux` take as long
  as before.
