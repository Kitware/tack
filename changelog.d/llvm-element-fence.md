### Fixed

- On x86 CPUs, kernels are compiled so that an LLVM bug cannot cut a vector to its
  first element when it is spilled, which gave wrong values without an error
  (llvm-project #240874; f32 point gradients of wedges on AMD's Zen 1 and Zen 2 were
  the case known, #794). Kernels stored in the disk cache are compiled again.
  `TACK_NO_ELEMENT_FENCE=1` turns it off.
