### Changed

- Both AMReX reader modes honor the per-rank I/O thread limit. Particle chunks
  from a file share one open handle and write directly to their output slices.
  The VTK reader exposes the limit through `SetNumberOfThreads`. Mesh reads
  group adjacent field components and reuse their host storage for CPU fields.
