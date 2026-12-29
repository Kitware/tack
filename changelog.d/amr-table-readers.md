### Changed

- `statistics`, `entropy`, `probe`, `voxelize`, `advect` and `streamlines` of an
  `AMRDataSet` kept as a table read it without making its boxes' `DataSet`s. The
  first call on 58,598 boxes on a CPU takes 10 ms rather than 1,900 for
  `statistics`, 0.12 s rather than 2.3 for a million probes, and about 0.07 s
  rather than 2.1 to advect 2,000 particles 100 steps; later calls are faster too
  (#821).
