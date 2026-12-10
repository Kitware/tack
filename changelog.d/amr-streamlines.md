### Added

- `streamlines` and `advect` take an `AMRDataSet` of image boxes in one process:
  the particles go through every level at once, each step's velocity the finest
  box's at that point (as VTK's `vtkAMRInterpolatedVelocityField`), in one launch
  with no handoff from box to box. AMR-Wind's 1000 streamlines of 200 RK4 steps
  over its 15,598 boxes: 0.36 s on 8 CPU threads (VTK's `vtkStreamTracer`, one
  thread, 1.02 s; the boxes as pieces, 63.6 s with #555).
