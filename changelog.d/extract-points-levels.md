### Fixed

- `extract_points` of an `AMRDataSet` with `level_field=True` gives each vertex its
  box's level as a cell field `level`, as `mask_points` does; it gave none (#599).
  Both find each kept point's box on the device.
