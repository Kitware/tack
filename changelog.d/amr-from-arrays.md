### Added

- `AMRDataSet.from_arrays(boxes, fields, spacing, origin, ratios)`: a hierarchy of images
  from each level's cell-index boxes and one array a field, every box's values end to
  end, without a `DataSet` a box. The arrays are shared. With `leaves=True` the boxes
  missing under leaves are added, as `from_leaves` adds them (#821).
