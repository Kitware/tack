### Added

- `Kernel.prepare(*args)` resolves and builds a launch once and gives a
  `PreparedLaunch`, which queues it again when called, taking new values of
  scalar arguments by name. A 12-argument kernel takes 2.9 µs of host time a
  prepared launch on CUDA, against 18.0 µs a call (DGX Spark). The plan is
  `docs/design/plans/prepared-launches.md`.
