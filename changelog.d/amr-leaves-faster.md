### Changed

- `AMRDataSet` marks its boxes' covered cells and shared points, and `average_down` averages
  cells where one fine box holds a coarse cell whole, in less time. On 58,598 boxes and 24.8
  million cells on an M1 Max, `from_arrays` takes 0.09 s, or 0.22 s completing leaves, with
  the same results.
