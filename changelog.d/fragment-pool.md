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

- `AMRRenderer` lets go of its hierarchy's flat copy of every cell once the
  march's bricks are filled, and keeps fragments mode's owned flags as bits:
  on AMR-Wind over four ranks what the renderer keeps fell from 478-598 MB a rank
  to 270-305 MB (97 MB of data). `AMRRenderer.hierarchy` is made again from the
  data when asked for, in one process; over MPI ranks it raises (#700).

- Volume renderers march a frame in tiles of at most `rays_at_once` rays when it
  is set (default `None`, the whole frame), each tile's ray state (72 bytes a ray)
  made and let go in turn: what a frame adds is a tile's and the picture's. With
  tiles of 2^17 rays and `bits=16`, an AMR-Wind rank over four ranks in fragments
  mode peaked near 350 MB against 97 MB of data, from 1.16 GB (#700).

### Fixed

- Fragments over MPI ranks no longer depend on the rounds a frame is marched in:
  a fragment's ends are found across launches as in one, so a progressive or
  deadline frame's fragments are one launch's, bit for bit (#700).
