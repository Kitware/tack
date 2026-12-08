### Fixed

- `tack.communication.Routing` (under `probe`, `advect` and `streamlines` over
  pieces, and ghost exchange by positions) bins the blocks' boxes once a call and
  tests every block's points against them at once. It looped in Python over
  every box of every rank for each block that asked: about 0.8 s a block over
  AMR-Wind's 15,598 boxes and 60 ms over 1,000, every round of a particle trace,
  however many ranks shared the blocks. A query of a few points now takes 0.1 ms
  after binning once (60 ms for 15,598 boxes), and a million points 150 ms
  rather than 900.
