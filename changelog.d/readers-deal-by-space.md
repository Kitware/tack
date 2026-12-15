### Changed

- The AMReX and openPMD readers deal boxes to MPI ranks by space by default
  (`read_plotfile(partition="space")`): a kd-tree of the domain balanced by cells,
  each rank the boxes of every level whose centres lie in its region, and the
  openPMD reader deals a refined series' chunks of every level together and cuts a
  single level into one block a rank. On AMR-Wind (15,598 boxes), a rank's halo of
  neighbouring boxes at 16 ranks is 104% of its own cells, against 565% dealt in file
  order (`partition="file"`, still available) and 242% by slabs.
- The volume renderer over ranks cuts its regions from whole boxes, the regions the
  readers deal by (`tack.dataset._kd`, shared by both), so a hierarchy they read
  moves 2-4 times less to the renderer: on AMR-Wind 55% of its cells at 16 ranks,
  against 143% dealt in file order. Balanced for a transfer function, the regions
  still spread each box's weight over its volume.
