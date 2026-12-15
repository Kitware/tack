### Changed

- `advect` and `streamlines` over a `PartitionedDataSet` advect a rank's pieces of
  unstructured cells as one mesh: particles cross them inside one launch, and rounds
  are left for crossings between ranks. Nothing is merged (a point two pieces share
  stays two points): on the CPU the set reads the pieces' arrays in place, implicit
  over them, and on a GPU it copies them once into one allocation each; the set is
  rebuilt when geometry or ghost marks change, including writes through shared
  memory. Without ghost cells the paths through a rank's pieces are now the whole
  mesh's, where they differed by about a step at each crossing. Each output piece
  holds the particles and stretches that end or start in it, so a stretch may run
  on through the rank's other pieces. Particle positions stay relative to the mesh
  origin across routing rounds, including on meshes with a nonzero origin. The
  blunt fin in water (1.3M hexahedra in 6 pieces), 1000
  streamlines of 2000 steps on 8 CPU threads: 338 to 130 ms in one process (110 copied), 267 to
  161 ms on 2 ranks.

### Added

- `PartitionedDataSet.to_device(device)`: a rank's unstructured pieces as one set on
  the device, each piece made of its views (positions, fields, marks and cell types a
  stretch of the set's; offsets and connectivity the set's less where the piece's
  corners and points start, read in place; types and offsets implicit where the cells
  are of one shape), so the device holds the mesh once and `advect` and `streamlines`
  use the set as it is; a piece's cells read the set's rows with an offset (with
  cells of several shapes, the set's rows by shape, gathered once), so a filter on a
  piece gathers no rows of its own. Other pieces move one by one, as before. The blunt fin on
  Metal: 76 MiB on the device in all, where moving the pieces and building the set
  took 160. A move keeps fields of one name in different spaces, implicit fields,
  each piece's id width and which ghost marks it has; an L2 field takes the layout
  its device chooses.
