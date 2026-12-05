### Changed

- `tack.algorithms.histogram` on the CPU counts each block of elements into a
  row of its own and sums the rows, instead of one atomic per element on one
  set of bins, which every worker contended for: about 6x faster on 8 cores of
  an M1 Max (256³ f32 values, 256 bins: 16.5 to 2.5 ms; VTK's
  `vtkImageHistogram` takes 6.9 ms). Counts are unchanged; GPUs still use
  atomics.
