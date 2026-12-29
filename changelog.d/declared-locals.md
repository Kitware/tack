### Added

- Types for a kernel's locals and conversions (#824). `total: tack.f64 = 0` gives
  a local one type whatever is assigned to it, and `x.dtype(v)` converts `v` to the
  type of an array's elements or of another local, so `x.dtype(0)` is a zero of
  that type where `x - x` is NaN for an infinity. For a vector or matrix array `x.dtype`
  is the element and `x.scalar_dtype` its component. Without them types are
  inferred, as before.
