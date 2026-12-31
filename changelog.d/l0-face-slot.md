### Fixed

- On Level Zero in debug mode, `jump` of a point field on a 2D box set was wrong at
  the boxes' boundaries: Intel's compiler miscompiled the choice of a face's side.
  Results without debug mode were right.
