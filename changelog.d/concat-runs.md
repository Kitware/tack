### Changed

- `tack.concat` copies neighbouring views of one array with one launch, not one
  each. An AMR hierarchy's boxes are thousands of such views: the constructor with
  its fields put in one array, on 58,598 boxes, 3.9 s to 2.4 s.
