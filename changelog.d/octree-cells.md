### Added

- Exact cell data of an octree (#498, step 3 of the octree plan):
  - `td.project_along`: a field's integral along an axis of a 3D octree (or its
    weighted mean along the line of sight), as an exact 2D octree of the columns,
    as yt projects RAMSES data.
  - `td.histogram`: the visible leaves binned by one field or two, weighted by
    measure times a weight field, with fields' means per bin: profiles and phase
    plots (`td.Histogram`).
  - VTK algorithms `ProjectAlong` and `Histogram` (a `vtkTable`).

### Changed

- `td.slice_plane` and `td.slice` (with a `td.Plane`) take a 3D octree: a polygon
  for each visible leaf the plane crosses, with the leaf's values, as VTK's
  `vtkHyperTreeGridPlaneCutter` cuts without its dual. `merge_points` joins the
  corners leaves share.
- `td.connected_components` takes an octree: its visible leaves joined through the
  faces between them, `region` on its nodes; of a `threshold`, a clump finder.
- `td.deposit` deposits onto an octree's visible leaves, each point in the leaf
  holding it; a refined node takes its subtree's count, sum, mean or extrema.
- The VTK algorithms `Slice`, `SlicePlane` and `ConnectedComponents` take a
  `vtkHyperTreeGrid`.
