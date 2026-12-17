### Added

- `tack.rendering.MeshRenderer` renders a mesh's field as a volume: unstructured
  cells of any 3D shape, polyhedra, structured and curved grids, point and cell
  fields of any order the dataset reads by cell id, vector fields by their
  magnitude. Each sample is found by the dataset's cell search from the cell the
  ray's last sample was in; empty space and holes are skipped by macrocells.
  One piece in one process (#700).
