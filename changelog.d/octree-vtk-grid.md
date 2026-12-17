### Added

- `tack.interop.vtk.octree_data.vtkTackOctreeGrid` carries a Tack
  `OctreeDataSet` through VTK pipelines as it is (on VTK builds with
  `vtkPythonDataObject`), as `vtkTackAMRDataSet` carries a hierarchy: Tack's
  octree filters take it and give it, so a chain of them never converts, and
  `vtkExternalDataToDataObject` makes it a `vtkHyperTreeGrid` for VTK's own.
