### Fixed

- On AMD's Zen 1 and Zen 2 CPUs (EPYC 7001 and 7002, Ryzen 1000 to 3000), the CPU
  backend compiles for `x86-64-v3` with the host's features rather than tuning for
  the CPU, which LLVM 20 gets wrong: `gradients` at the points of wedges in f32 was
  wrong there, without an error (#794). Kernels stored in the disk cache are
  compiled again on those CPUs.
