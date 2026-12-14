### Fixed

- A CUDA variant is stored in the disk cache under the target of what it holds:
  PTX where the driver refused its CUBIN and it fell back (#384), or a CUBIN
  compiled before another thread's refusal switched the backend to PTX. A lookup
  tries the CUBIN's target, then PTX's, so a later process whose driver refuses
  CUBINs too loads the PTX without compiling (#524). Backends give the targets a
  variant may be found under (`cache_targets`) and the target of a compiled one
  (`artifact_target`).
