### Added

- `redistribute(partitioned, cuts=None, fields=None, boundary="duplicate")` moves
  a partitioned mesh's cells into regions, one or more a rank, each cell to every
  region its box meets, `DUPLICATECELL` where the region does not hold its centre
  (VTK's `vtkRedistributeDataSetFilter` with `ASSIGN_TO_ALL_INTERSECTING_REGIONS`),
  or with `boundary="split"` clipped at the cut planes, each part in the region
  that holds it (`SPLIT_BOUNDARY_CELLS`); in one process and over MPI ranks. `kd_cuts(partitioned, parts=None)` cuts the domain
  into regions of about as many cells by a kd tree, each split found from a sample
  of every rank's cell centres, the same tree on every rank (`Cuts`, with
  `region_of`, and `clipping_planes`, a region's faces between regions, for a
  mapper to draw duplicated geometry within its region). Unstructured shaped cells
  of straight geometry (solids, surfaces, lines) and structured grids (as
  hexahedra), with point and cell fields; polyhedra, curved cells and fields of a
  higher order are not carried yet.
