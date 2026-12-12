### Fixed

- On the MI300X (gfx942) with ROCm 7.0 or 7.1, kernels the compiler
  miscompiled no longer fault: high-order wedge gradients and point probes
  stopped with HIP error 700. Tack turns off the one compiler pass at fault
  (`SeparateConstOffsetFromGEP`) on gfx942 before ROCm 7.2.
