### Changed

- The HIP backend's warning that comgr cannot find clang's headers names the
  remedy, with the ROCm the loaded comgr came from: `LLVM_PATH=<ROCm>/lib/llvm`,
  or `ROCM_PATH=<ROCm>`, points comgr at its own LLVM where another ROCm's
  packages have redirected `<ROCm>/llvm`.
