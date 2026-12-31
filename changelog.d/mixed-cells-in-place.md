### Added

- `UnstructuredTopology.release_groups()` drops the cell ids by type that `groups()`
  keeps, with the faces, edges and subgroups laid out by them; they are counted again
  when next needed.

### Changed

- An unstructured mesh's cells are read where they are stored, by shape, never sorted
  or copied (#720, the filters' memory plan's D4): `groups()` finds each type's cells
  by counting the types, by chunks, and lists their ids in increasing order; a shape's
  view reads a cell's points through the topology's own offsets and connectivity. Only
  the ids of types whose cells are not in one run are stored (4 bytes a cell); a mesh
  whose cells are grouped by type, or all of one type, stores nothing. Outputs are the
  same, bit for bit. On DLR's M6 wing (46.9M tetrahedra and wedges), the filters that
  left 1,117 MB of gathered rows and ids on the topology leave nothing, and their peaks
  fall by as much and the 750 MB sort: `contour` from 1,689 MB to 208, `slice` 1,751 to
  265, `threshold` 1,689 to 161, `extract_cells` 1,736 to 146, `gradients` 1,689 to 563,
  `cell_quality` 2,627 to 1,125, `clip` 3,605 to 2,488. Grouping takes 17 ms rather
  than 88, and the filters run as fast as before, warm.
