### Added

- `release_faces()` and `release_edges()` on every topology drop the faces and edges
  it keeps; they are derived again, with the same ids, on the next call that needs
  them (#720, the filters' memory plan's D3).

### Changed

- A mesh's faces, edges and point links are derived in less memory (#720, D3), the
  same ids, rows, sides, orientations and links as before, element for element:
  - the small numbers derived per face and per (cell, local face or edge) --
    `kinds`, `side_slot`, `side_orientation`, `side_sign` -- are `i8`, not `i32`;
  - edges are matched by buckets of their low points, as faces are, in place of a
    sort of every key; where their records would not fit the memory there is (the
    device's budget or free memory), they are made by ranges of points;
  - a face group lists its faces' ids, by chunks, and reads their rows and sides in
    place, made for each call rather than copied and kept;
  - point links are counted from the cells, without a key a corner, and derived for
    each call, not kept.

  On the M6 wing (47M cells), deriving the faces peaks at 4.5 GB and keeps 4.5 (9.3
  and 6.0 before), the edges 5.0 and 2.2 (12.2 and 3.2), the point links 1.0 and
  nothing (1.9 and 0.9); `face_geometry` peaks at 6.5 GB (12.6) and leaves 6.1
  (11.2), `face_centers` 6.1 and 4.5 (12.2 and 9.6), `edge_lengths` 5.0 and 2.2
  (12.2 and 3.2). The edges derive in 1.5-1.9 s (2.0-2.3); a face group takes 0.1 s
  a call, where the copies took 1.1 s once.
