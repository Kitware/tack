### Changed

- HIP kernels compile through comgr, the library under hipRTC, with a
  header of Tack's own instead of hipRTC's: the same machine code in about a
  quarter of the time (median 84 ms against 307 over the HIP test suite's
  kernels on an MI210 host). Kernels that sample textures still compile
  through hipRTC; `TACK_HIP_COMPILER=hiprtc` sends every kernel there.
  Tack sets `AMD_COMGR_CACHE=0` unless it is set already.
- Where comgr cannot find clang's headers (`<ROCm>/llvm` pointing at another
  ROCm's LLVM), the HIP backend warns once and compiles through hipRTC.
