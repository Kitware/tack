### Changed

- `probe` of an AMR hierarchy over MPI ranks searches each rank's boxes by their
  levels' lattices, as one process does, rather than probing box by box: the
  same values, bit for bit (AMR-Wind on 4 ranks, 100,000 points a rank: 0.24 s
  against 46 s).
- `voxelize` over ranks that all give the same image samples a share of its
  voxels on each rank and gathers the shares, rather than every rank sampling
  every voxel, and probes a hierarchy through its search prepared once, 2**20
  samples at a time: the same voxels, bit for bit (AMR-Wind on 4 ranks, a
  127x103x63 image: 14 s against 320 s, a peak of 168 MB a rank against 735).
