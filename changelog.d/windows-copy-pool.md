### Fixed

- On Windows a host copy of 32 MiB or more (on two or more threads) raised
  `AttributeError`: the copy pool registered a fork handler, which Windows
  does not have.
