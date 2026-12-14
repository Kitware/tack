### Added

- `tack.io.openpmd.read_series` reads Cartesian and thetaMode meshes, refinement
  levels and particle species. `TackOpenPMDReader` exposes the native mesh as a
  `vtkTackAMRDataSet`. Both openPMD and AMReX readers accept `mode="particles"`
  to read point clouds by species, with one named entry per species in VTK.
  Native openPMD mesh and particle fields carry their record's SI unit.
