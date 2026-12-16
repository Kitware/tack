### Added

- Octree in, octree out (#498, step 2 of the octree plan), with nothing
  interpolated:
  - `td.average_up`: each refined node the measure-weighted mean of its visible
    leaves, as VTK's `vtkHyperTreeGridEvaluateCoarse` averages; the same bits
    however the launches run.
  - `td.limit_depth`: the nodes down to a level, those refined below it leaves of
    their leaves' mean, as VTK's depth limiter after the coarse average.
  - `td.axis_slice`: the plane at a coordinate along an axis, as a 2D octree,
    found by descending along the plane.
  - `td.extract_box`: the subtrees that meet a box.

  Floating-point fields, scalar or vector, are averaged; integer fields come
  along as they are. Each takes `fields=`, and lengths may be quantities.

### Changed

- `td.threshold` takes an `OctreeDataSet`: it hides the leaves whose value is
  not in the range, NaN included, and keeps the trees, as VTK's
  `vtkHyperTreeGridThreshold` masks them.
