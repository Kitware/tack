### Added

- `tack.dataset.Trajectories`: particles a simulation gives step by step, each
  with an id, joined by id into a polyline per particle through the steps, as
  VTK's `vtkTemporalPathLineFilter`, on the device and across ranks: every point
  of a particle is sorted to one rank, so particles moving between ranks keep
  one trajectory. Ids of any integer type (AMReX's `idcpu`), copies in a step
  counted once, lines split at jumps (periodic boundaries), selections, and each
  line's points consecutive for `segment_reduce` over the line offsets (#605).
