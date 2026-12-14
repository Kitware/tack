### Changed

- AMR `statistics` reduces floating-point fields in chunks on devices with f64.
  It reads ghost marks alongside the values and usually needs one pass.
  Merging chunks retains small differences on top of a large common offset. On
  AMR-Wind’s 160 million owned cells, both unweighted and volume-weighted
  statistics ran about 2.5 times faster on an M1 Max CPU. Integer fields and
  devices without f64 keep the two-pass reduction (#487).
