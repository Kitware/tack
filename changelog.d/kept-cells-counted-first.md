### Changed

- `extract_cells`, `threshold`, `mask`, `extract_geometry` and the other filters that
  keep whole cells count the kept cells first, by chunks of 256 cells, and write them
  by chunk at their offsets: what they hold besides their output is a byte a cell
  and a byte a point, not ids for every cell and point (#720, the filters' memory
  plan's D6). Hidden and refined cells are left out as the flags are read, with no
  copy; `mask`'s flags are computed where they are read, and the others' are stored
  as bytes. Outputs are the same, bit for bit; of an AMR hierarchy whose boxes are
  of several shapes, the kept cells' types and offsets are now implicit, as for one
  shape. On a 320³ image, `extract_cells` of 1,000 cells peaks at 67 MB (783 before),
  `threshold` at 457 (1,172) and `mask` at 620 (1,368); on AMR-Wind, a rank's
  `extract_cells` and `threshold` at 102 MB (1,335 and 1,153).
- `extract_points`, `mask_points` and `threshold_points` gather the kept points the
  same way, with no id per point.
