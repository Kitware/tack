### Changed

- `contour` of an AMR hierarchy's cell field reads the boxes' values and marks
  where they are, with the halo of other ranks' boxes beside them, never joined
  into a copy. Over ranks it fetches the halo of the field it crosses alone,
  and the fields it carries only for the halo cells its surface uses. Its dual
  cells are counted in a byte a cell and placed by chunks of 256 cells, with no
  start or new id stored a cell. The surface is the same, bit for bit. A
  synthetic hierarchy of 37.7M cells with five fields: the peak went from 307 to
  91 MB in one process, and from 768 to 89 MB a rank on 4 ranks.
