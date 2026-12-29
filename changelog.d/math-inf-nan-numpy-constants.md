### Added

- Kernels read `math.inf` and `math.nan`, and NumPy's `np.pi`, `np.e`,
  `np.euler_gamma`, `np.inf` and `np.nan`, as they read `math.pi`: untyped
  literals, with no `tack.constant` to declare.
