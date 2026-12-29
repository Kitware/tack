### Added

- Types for a device class's fields (#824). `origin: tack.vec3` in the class body
  takes a tuple and is a vector in a kernel, and `count: tack.i64` keeps its type
  whatever its value. `radius: float` and `n: int` say the kind and leave the width to
  the call, as on a parameter: an integer given to `radius` is a float in the kernel,
  and a float given to `n` is refused. A type an object holds (`self.real = tack.f64`)
  converts and declares in its methods, and an implicit array has a `dtype` in a
  kernel, its element type.

### Changed

- **Breaking:** a dataclass's fields are runtime values in a kernel whether or not
  they have a default, as are fields declared with a Tack type. A default was a
  compile-time constant, so each value of it compiled a kernel. `typing.ClassVar`,
  or a class attribute without an annotation, stays one.
- **Breaking:** a device class's field hinted `float` or `int` is checked at each call:
  `radius: float` holding an integer was an integer in the kernel, and one holding an
  array or `None` was accepted. In a class that is no dataclass, `N: int = 8` is still
  a compile-time constant.
