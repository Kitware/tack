### Added

- `tack.dataset.kd_cuts` and `tack.dataset.redistribute` take a rank's part of an
  octree (plan `octree-redistribution.md`, #705). The planes lie on a lattice finer
  than the roots (a quarter root by default; `level=` picks it). Each split shares
  the leaves by count, from histograms every rank adds to, so every rank gets the
  same planes whatever partition it started from.
- Each leaf goes whole to every region it meets and belongs to the region its centre
  lies in; in other regions it is a `DUPLICATECELL` copy. Each rank's regions become
  one local forest, grown by its ghost ring, carrying its `cuts`. Any `Cuts` will
  do, on the lattice or off it.
- `OctreeRenderer` renders a redistributed octree's regions as its fragments, one a
  region, ordered by the cuts' tree.
