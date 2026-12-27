### Fixed

- HIP: kernels compile with ROCm 7.2, whose comgr does not find clang's headers and
  whose hipRTC does not find `hip/hip_runtime.h`; every kernel failed with "file not
  found". Tack names the headers' directory itself.
