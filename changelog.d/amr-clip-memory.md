### Changed

- `clip` and `isovolume` of an `AMRDataSet` read its boxes in place and size their
  working memory by their output: a box set's cells are counted by batches of each
  box and written from the batches' starts, nothing stored a cell before the output,
  and the points numbered by sorting the slots the output uses where it is small. An
  isovolume of a hierarchy whose boxes share points leaves the cells above its range
  out of its lower clip. The output is unchanged, bit for bit and in its order. On a
  synthetic hierarchy of 37.7M cells, a ball's isovolume needs 232 MB where it needed
  6.9 GB, and runs in 0.32 s where it took 0.56 s; a half-space's clip 2.05 GB where
  it needed 2.21 GB, for an output of 1.77 GB (the AMR memory plan, D3).
