### Added

- `tack.rendering.MeshRenderer` renders a mesh's field as a volume: unstructured
  cells of any 3D shape, polyhedra, structured and curved grids, point and cell
  fields of any order the dataset reads by cell id, vector fields by their
  magnitude. Each sample is found by the dataset's cell search from the cell the
  ray's last sample was in; empty space and holes are skipped by macrocells.
  A `PartitionedDataSet` in one process renders as one mesh where its pieces can
  be one (structured grids listed as hexahedra first), else each piece over its
  region of planes that separate them (`orderable`), composited. Over MPI ranks
  the cells are redistributed into a region a rank (`redistribute`; the ranks' own
  planes where they have them, else `kd_cuts`), each rank renders its region, and
  the pictures composite in order on rank 0; `cuts` holds the regions, for
  geometry drawn with the volume (#700).
