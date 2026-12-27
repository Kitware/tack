### Added

- **Tack's filters in ParaView, at one go.** `tack.interop.paraview` makes a
  ParaView proxy, `Tack<Name>`, of every VTK algorithm wrapper but
  `Interpolate`, `Composite` and `SlicePlane` (82 filters), from the wrapper's
  parameters and a panel of ParaView's names, widgets and defaults: ParaView's
  implicit functions with their widgets for Clip, Slice, Extract Cells By
  Region, Extract Points and Implicit Values, its Transform for Transform,
  Resample To Image's sampling grid for Deposit and Voxelize, Contour's
  several isosurfaces, Threshold's methods, and a Device property. It imports
  no ParaView; `packages/tack-dataset/paraview/Tack.py` is a plugin that loads
  them all, in a ParaView started with an environment holding Tack.
- **`tack.interop.paraview.describe(wrapper)`** gives the same panel facts to
  another application that edits the filters without ParaView: each
  parameter's kind, label, documentation, default, menu, field, range, list,
  whether it is advanced or hidden, the panel's order and the devices found.
- **`Parameter(accepts=, choices=)`**: a VTK algorithm's parameter names the
  VTK class of the objects it takes (the implicit-function parameters take
  `vtkImplicitFunction`) and its few values, for an application that edits it.

### Fixed

- **A `vtkPlane`'s `Offset` and `AxisAligned`** are kept where a VTK wrapper
  takes it as an implicit function (they were ignored), and ParaView's
  `vtkPVBox` and `vtkPVCylinder` convert as the `vtkBox` and `vtkCylinder`
  they are.
- **A VTK wrapper whose new field takes the field's name** (`ValuesAtCenters`,
  `Project`) takes the name of the field `SetInputArrayToProcess` chose,
  instead of asking for one.
