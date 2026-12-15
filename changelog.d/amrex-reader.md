### Added

- `tack.io.amrex.read_plotfile` reads AMReX plotfiles directly into a Tack
  `AMRDataSet`, with field selection, level selection and distributed reads.
  `tack.interop.vtk.amrex.TackAMReXReader` exposes the same reader to VTK
  pipelines as a `vtkTackAMRDataSet` on builds with `vtkPythonDataObject`.
