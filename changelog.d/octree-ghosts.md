### Changed

- `td.ghost_cells` takes a rank's part of an octree (#498, step 6 of the octree
  plan): a ring one leaf deep of the other ranks' leaves that touch the rank's
  own, by faces, edges and corners, with their owners' values and marks, as
  `DUPLICATECELL` leaves, so every dual cell around the rank's leaves (a
  contour's, a gradient's) is whole on it. Leaves at the region's edge probe the
  cells a level finer around them, routed by `tack.communication.Routing` to the
  ranks whose leaves hold them; a cell refined further there is probed again, so
  octrees without 2:1 balance get their ring too.
- An octree's reductions (`statistics`, `entropy`, `histogram`, `project_along`,
  `deposit`, `probe`) skip `DUPLICATECELL` leaves, which their owners count.
