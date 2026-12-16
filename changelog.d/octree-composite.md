### Added

- `tack.rendering.OctreeRenderer` renders an octree over MPI ranks (#498, step 9
  of the octree plan): each rank, from its part grown by its ghost ring, renders
  a fragment for each box whose leaves are all its own, and the fragments
  composite front to back by direct send, with the whole forest's opacity unit
  and value range. No data moves between frames.

### Changed

- `tack.rendering`'s compositor takes any number of fragments a rank
  (`_ranks.composite_fragments`); the AMR renderer's one region a rank goes
  through it.
- `OctreeRenderer`'s default value range is the field's over the visible
  leaves for every reconstruction (it was the corner values' for corners).
