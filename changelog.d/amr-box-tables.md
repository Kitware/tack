### Changed

- The table of boxes a hierarchy keeps for its filters is sized by the boxes:
  each level's bins cover its boxes' bounding box, at most 16 a box, not the
  level's domain. On AMR-Wind (15,598 boxes, 4 ranks) it went from 17.3 to 2.0
  MB a rank, and from 49 to 23 ms to make; the outputs and the searches' cost
  are unchanged.
