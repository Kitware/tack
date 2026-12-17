### Added

- `tack.dataset.kd_cuts` and `redistribute` take an `AMRDataSet`: kd cuts of a
  hierarchy on level 0's lattice, in world coordinates (the regions the readers
  deal by), and its boxes moved whole, each to the rank of the region its centre
  lies in, under any `Cuts` (a mesh's or an octree's too). A redistributed
  hierarchy carries its `cuts` (`AMRDataSet.cuts`), so another dataset is
  redistributed into the same regions: `td.redistribute(surface, amr.cuts)` (#707).
- `tack.io.amrex.read_plotfile(partition=)` and `tack.io.openpmd.read_series(partition=)`
  take a `tack.dataset.Cuts`, reading each box into the region its centre is in; read
  by space, a hierarchy carries its own `kd_cuts` (#707).
- `AMRRenderer` over ranks renders in the regions its hierarchy carries
  (`amr.cuts`), else its `kd_cuts`, and holds them as `renderer.cuts`; the box
  exchange its regions need is unchanged, and so are its pictures (#707).
