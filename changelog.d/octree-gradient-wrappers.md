### Added

- The `Gradients` and `FlowQuantities` VTK wrappers take octrees
  (`vtkHyperTreeGrid`, `vtkTackOctreeGrid`) and give the octree with the new
  fields, of the input's kind, as `td.gradients` and `td.flow_quantities` do.
- `connected_components` and `deposit` of an octree over MPI ranks (each rank's
  part grown by its ghost ring): regions joined across the seams and numbered
  as one process numbers them; points sent to the rank whose leaf holds them,
  the nodes several ranks' leaves fill made whole.
- `tack.rendering.Frames`, the frame protocol for rendering over MPI ranks when
  only rank 0 shows the picture: rank 0 asks for frames, the other ranks serve
  them. `TackVolumeMapper` draws a volume over ranks through it: rank 0 in its
  window, the others `serve()`.
