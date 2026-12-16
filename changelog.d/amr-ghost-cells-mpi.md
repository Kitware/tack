### Fixed

- `ghost_cells` of an AMR hierarchy over MPI ranks took four times as long as
  in one process: making a fill's plan found the distinct sources other ranks
  hold with NumPy's unique of rows, which sorts rows as opaque values (12 s for
  11.6M sources on one of two ranks). It packs each source into one integer
  first. On AMR-Wind's 15,598 boxes, 14.2 to 3.3 s on 2 ranks and 15.4 to
  4.0 s on 4.
