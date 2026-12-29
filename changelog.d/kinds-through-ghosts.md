### Fixed

- `ghost_cells`, `merge_pieces` and an `AMRDataSet`'s box set (and `with_field`
  of its fields) keep a field's `kind`, which they dropped: `average_down` of a
  hierarchy with ghost cells averaged an extensive field, a mass, where it sums
  one. Pieces whose field is of two known kinds are refused, as two units are.
- `average_down` of a hierarchy with both image and rectilinear boxes on one
  device, a field in f32 and positions in f64, raised a `TypeError`.
