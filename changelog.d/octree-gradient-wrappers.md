### Added

- The `Gradients` and `FlowQuantities` VTK wrappers take octrees
  (`vtkHyperTreeGrid`, `vtkTackOctreeGrid`) and give the octree with the new
  fields, of the input's kind, as `td.gradients` and `td.flow_quantities` do.
