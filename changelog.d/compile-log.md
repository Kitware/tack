### Added

- `TACK_LOG_COMPILES=1`: every call that makes a new kernel variant writes one
  line to stderr naming what about the call made it new (an argument's type,
  a dimension the code bakes in such as a row stride, a device class's
  constant, or a class defined afresh), whether it was built or loaded from
  the disk cache, how many variants the kernel holds, and the host time of
  each stage. Calls that find their variant write nothing, and the warm
  dispatch path is unchanged (#325).
