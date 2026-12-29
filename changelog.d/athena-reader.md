### Added

- `tack.io.athena.read_athdf` reads Athena++'s HDF5 output (`.athdf`) of uniform Cartesian
  meshes as an `AMRDataSet`, over ranks too, adding the coarser blocks Athena++ leaves out.
  It needs h5py: `tack-dataset[athena]` (#642).
