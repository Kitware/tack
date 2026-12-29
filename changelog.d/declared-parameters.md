### Added

- Types for the parameters of kernels and `@tack.func`s (#824). `s: tack.f64` keeps
  its type whatever the call's arrays are, `origin: tack.vec3` passes a vector by
  value (a tuple, a list or a NumPy array; `tack.vec3(tack.i32)` fixes its component
  type, and matrices work too), `a: float` and `n: int` check the kind of number,
  and `mesh: Mesh` checks the class. A `@tack.func`'s result can be declared too.

### Changed

- **Breaking:** an annotation of a kernel's or a `@tack.func`'s parameter is
  honoured or refused; it was ignored. One that names no type is refused at the first
  call, as are an argument of another kind and an integer outside its declared type.
