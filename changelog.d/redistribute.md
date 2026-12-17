### Added

- `redistribute(partitioned, cuts=None, fields=None)` moves a partitioned mesh's
  cells into regions, one or more a rank, each cell to every region its box meets,
  `DUPLICATECELL` where the region does not hold its centre: VTK's
  `vtkRedistributeDataSetFilter` with `ASSIGN_TO_ALL_INTERSECTING_REGIONS`, in one
  process and over MPI ranks. `kd_cuts(partitioned, parts=None)` cuts the domain
  into regions of about as many cells by a kd tree, each split found from a sample
  of every rank's cell centres, the same tree on every rank (`Cuts`, with
  `region_of`). Unstructured solid cells of straight geometry and structured grids
  (as hexahedra), with point and cell fields; polyhedra, curved cells and fields of
  a higher order are not carried yet.
