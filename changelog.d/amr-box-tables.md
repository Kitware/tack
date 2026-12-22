### Added

- `AMRDataSet.release_search()` frees the search structures filters keep on a
  hierarchy: the table of every rank's boxes that `ghost_cells`, `contour`,
  `average_down`, `extract_surface`, `project` and the other box lookups share,
  and `probe`'s search through its levels' lattices. They are counted by
  `tack.memory_info`, and the next call makes them again.

### Changed

- The table of boxes a hierarchy keeps for its filters is sized by the boxes:
  each level's bins cover its boxes' bounding box, at most 16 a box, not the
  level's domain. On AMR-Wind (15,598 boxes, 4 ranks) it went from 17.3 to 2.0
  MB a rank, and from 49 to 23 ms to make; the outputs and the searches' cost
  are unchanged.
