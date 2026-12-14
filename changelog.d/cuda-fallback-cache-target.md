### Fixed

- The CUDA variant compiling when the driver refused its CUBIN, and fell back to PTX
  (#384), is stored in the disk cache under the target that says PTX, which it
  holds, rather than the CUBIN target its key was first made with; a later process
  finds it (#524).
