### Changed

- A hierarchy `AMRDataSet.from_leaves` makes of image boxes is kept as a table, one array
  a field over every box, and its boxes become `DataSet`s when asked for. `box_set`,
  `average_down` and the crack-free contour read the table, so with tens of thousands
  of boxes their cost is no longer making and walking them. An edited box is kept and
  read as it is (#821).
