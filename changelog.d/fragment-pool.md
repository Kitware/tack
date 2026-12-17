### Changed

- Volume rendering in fragments mode (`MeshRenderer` and `AMRRenderer` with
  `mode="fragments"`) records fragments in a pool sized by the last frame's
  demand, rather than eight slots for every ray of the view, and lets the record
  go after each frame: on four ranks at 1280×800, what a frame adds fell from
  about 475 MB a rank to 105-115 MB, nothing held between frames. A frame whose
  pool runs out is marched again with what it asked for, so no ray's fragments
  are joined any more; an interrupted frame that runs out keeps what fits and
  warns. `FragmentRecord.made` takes the pool's size, and the record's fields
  changed (#700).

### Fixed

- Fragments over MPI ranks no longer depend on the rounds a frame is marched in:
  a fragment's ends are found across launches as in one, so a progressive or
  deadline frame's fragments are one launch's, bit for bit (#700).
