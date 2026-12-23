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
  derive in 3.5 s warm, peaking at 4.5 GB (3.5 s, 4.7 GB). `face_geometry` and
  `face_centers` of an unstructured mesh read each face's points through the cell
  on its side 0, walking the cells in order (#780), and no longer make the faces'
  groups by shape: warm on 32 CPU threads, `face_geometry` takes 0.41 s (0.48) and
  `face_centers` 0.54 s (0.48), each peaking at its output's size (1.68 GB and
  1.26 GB, from 2.11 GB and 1.69 GB); `boundary_faces`, `jump` and `net_flux` take
  as long as before.
