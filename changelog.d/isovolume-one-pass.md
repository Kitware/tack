### Changed

- `isovolume` of structured grids of hexahedra or quads and of AMR box sets clips
  in one pass rather than twice. Each cell is clipped at the end of the range its
  corners call for, through both ends' tables, and only the cells that cross the
  whole range are clipped again, at the upper end. The output is the two clips'
  cell for cell and bit for bit, in another order. On a 384³ image (warm) it took
  0.83 s against 3.0 s on the CPU and 86 ms against 264 ms on an RTX 4060 Ti, less
  than one clip; where most cells cross the whole range it takes the two clips'
  time. On AMR-Wind's box set, 1.40 s against 1.98 s (#573).
