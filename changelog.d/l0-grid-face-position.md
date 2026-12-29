### Fixed

- On Level Zero with recent Intel drivers (compute runtimes 26.40 and 26.44),
  `face_position` in a kernel over a 2D image or structured grid could give wrong
  places, or lose the device: Intel's compiler miscompiled a branch these faces
  never take. Structured grids no longer have it.
