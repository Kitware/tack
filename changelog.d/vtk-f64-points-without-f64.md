### Fixed

- `vtk_to_dataset` reads a grid of f64 points with a device without f64 the
  default (Metal, Intel's Arc A770): `merge_points=True` compares the points by
  their bits there rather than holding them in f64, and on a discrete GPU without
  f64 the conversion runs on the host, as it does for polyhedra, rather than
  copying f64 points to the device. Both raised a `TypeError` (f64 arrays on a
  device without f64).
