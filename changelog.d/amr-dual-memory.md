### Changed

- `contour` of an `AMRDataSet`'s cell field makes the centres and values of the
  dual mesh's points the surface's dual cells use, not every cell's, and keeps
  its counts, starts and corners in 32 bits where they fit (#557, step 3): on
  AMR-Wind (183M cells) its peak above the input goes from 7.0 to 4.4 GiB, the dual
  mesh's own from 2.8 to 1.8 GiB, and it takes 0.56 s rather than 0.7 to 1.0 s on
  an RTX 4060 Ti.
