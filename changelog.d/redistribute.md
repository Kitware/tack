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
  (solids, surfaces, lines) and structured grids (as hexahedra), with point and
  cell fields; a curved geometry and fields of higher orders (`H1`, `L2` of one
  order) travel cell by cell with their nodes and are numbered again by each
  region, a curved cell sent to every region the box of its nodes reaches,
  widened for its bulge. Polyhedra, `L2` fields whose order varies by cell, and a
  split of curved cells are not carried yet.
