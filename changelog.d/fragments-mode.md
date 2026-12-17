### Added

- `MeshRenderer(..., mode="fragments")` over MPI ranks: the cells stay where they
  are, the march records each ray's stretches in a rank's cells as fragments
  (`tack.rendering.FragmentRecord`, `march(..., record=)`), their ends found
  between samples by halving, and the re-entrant compositor merges every rank's
  fragments by depth over radix-k rounds, joining those that touch and dropping
  those behind an opaque front (#700).
