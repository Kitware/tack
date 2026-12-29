### Added

- `tack.rendering`: renderers over MPI ranks composite through the ordered
  compositor, after IceT's: sparse pictures composited without being made dense,
  radix-k groups of at most 8 with remainders folded, bit-reversed interlacing, a
  sparse collection, all in Tack kernels; a rank's pieces apart in the visibility
  order are participants of their own, and z-buffer mode composites geometry to
  every rank (`render_over(..., geometry_first=True)`) (#700).
- `render(..., deadline_ms=, progress=, progress_ms=)`: a frame given up by a
  deadline, the last round sized to end on time, and progressive pictures; over
  ranks, rank 0's `stop` stops every rank through a flag (#700).
