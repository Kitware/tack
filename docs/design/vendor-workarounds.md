# Vendor workarounds

Tack generates source for five toolchains and calls four vendor runtimes
through bindings, and some of what it emits is shaped around a defect in one
of them rather than by the language contract. This page lists each such
workaround with the vendor and version it was found on, what goes wrong
without it, where it lives, and the test that would notice if it were
removed. The point is to know when one can go: a workaround guards a version
range, and a driver fix makes it dead weight that still costs something
(a function call, a slower path, a missed optimization).

To retire one, run its test on the newest toolchain with the workaround
switched off. If the test passes there and on the oldest version Tack still
supports, remove it and record the versions here.

Design choices that look like workarounds but are not are listed at the
end: they follow from the contract, and no vendor fix would remove them.

## Metal (Apple)

| Workaround | Found on | Without it | Where | Test |
|---|---|---|---|---|
| A kernel whose sequential loop stores to an array (or runs an atomic) has its body in a `noinline` function, `__tack_body__`, that the entry calls; workgroup arrays are declared in the entry and passed as pointers. | M1 Max, Apple's GPU back end at pipeline creation (2026) | Wrong results: the compiler read an array element once before the loop when its address did not depend on the thread and the loop stored to another array of the same type (`total[0] += x[k]; counter[0] += 1`). The front end's LLVM IR is correct; alias metadata is not the cause, and `restrict`, opaque pointers and compile options do not avoid it. | `msl_gen._stores_inside_sequential_loop`, `_BODY_FUNCTION` | `test_array_updates_in_loops.py` |
| i64/u64 additions that update an accumulator inside a runtime-bound loop go through separate `noinline` helpers. | M1 Max compiler | The Metal compiler crashed. | `msl_gen` (`_opaque_integer_add`), `codegen/integer_ops.py` | none dedicated; i64 accumulator loops on Metal would crash the compiler again |
| A typed or integer constant array read at a runtime index is one constant table (`IRTableLoad`), not a select chain. | Metal's compiler service | Select chains inside a storing loop crashed the compiler service. | `codegen/tables.py`, `ast_transform` (`constant_table`) | `test_constant_tables.py` |
| Every `new...` selector Tack calls is registered as returning an owned object (`_OWNED_RESULTS`) before any is called. | pyobjc-framework-Metal 12.1 | Its metadata omits `already_retained`, so PyObjC retained each buffer, texture, library and pipeline once more and none was ever freed; a benchmark's temporaries reached 150 GB. | `runtime/metal.py` | `test_arrays_own_their_buffers_alone` in `test_metal.py` |

## CUDA (NVIDIA)

| Workaround | Found on | Without it | Where | Test |
|---|---|---|---|---|
| i8/i16 negation and `abs` go through an inline-PTX `sub.u32` (`__tack_ptx_neg_u32__`). | H100, driver 595.58 (CUDA 13.2): ptxas 12.0-13.2 and the PTX JIT of drivers before 13.3, on sm_80, sm_89 and sm_90 alike | PTX `neg.s16`/`abs.s16` were widened without re-extending, so the wrapped minimum came back as its magnitude. | `codegen/integer_ops.py` (`_negates_in_ptx`), `_ptx_negation` in `cuda_gen.py` | `test_narrow_negation_avoids_ptx_neg_s16` (`test_cuda.py`) checks the PTX, since drivers from 13.3 pass the widening test either way |

| NVRTC compiles with `--fmad=false`; a `+` or `-` with a product operand is emitted as `__fmaf_rn`/`__fma_rn`, and every other floating product as `__fmul_rn`/`__dmul_rn`. | NVRTC 13 (`--fmad=true`), RTX 4060 Ti, 2026-10-23 | NVRTC fuses a multiply into an add in a later statement: `p = a * b; out = p + c` became one fma, `p` never rounded (100k of 100k values), against the contract's one rounding per named value. Found while the locator's point-side and cell-side searches disagreed at shared vertices on CUDA (that disagreement was fixed by a margin on the locator's holds test; this one is the contract). NVRTC has no `-ffp-contract=on`, and its fusion inside an expression also varied with the code around it: two kernels inlining one function differed in the last bit (streamlines with and without the previous-cell try, curved wedges, 2026-11-04). So the generator writes the permitted fusions itself. | `cuda_gen.py` (`_rounded_products`, `_fused`) | `test_f32/f64_a_named_product_is_rounded_before_a_later_sum` (`test_float_semantics.py`) |
| A GPU-aware MPI is handed `cuMemAlloc` memory, never the stream-ordered pool's: `tack.communication` copies an array into a buffer from `allocate_mpi_array` before a send and receives into one (`CUDABackend.mpi_direct`), as on HIP. | Cray MPICH 9.1.0 (ANL 4.3.0a1) with `MPICH_GPU_SUPPORT_ENABLED=1`, libfabric over Slingshot; A100s (Perlmutter, 2026-10-24) | A send of pool memory (`cuMemAllocAsync`) to a rank on the same node fails exporting it for CUDA IPC (`MPIDI_CRAY_Common_lmt_export_mem`: "Invalid count"), and to another node registering it ("OFI tagged senddata failed ... Invalid argument"). Staged through the host, the same exchanges pass; with `cuMemAlloc` memory, 22.2 GB/s a rank on one node and 5.9 across two, once each rank's device is current before MPI starts. A dropped `cuMemAlloc` buffer waits for `_free_dropped`, since `cuMemFree` waits for the whole device. | `runtime/cuda_backend.py`, `communication/_world.py` (`_direct`, `_empty_for_mpi`) | `test_cuda.py::test_memory_for_a_gpu_aware_mpi`; `test_communication.py`'s `gpu-aware-not-direct` MPI run (the CPU standing in) |
| Exportable memory uses `CU_MEM_HANDLE_TYPE_WIN32_KMT` on Windows, and a successful allocation is trusted over the device attribute. | GeForce RTX 5060; cuda-python 13.3.1 | `cuMemCreate` refused the NT handle type despite the attribute claiming support, and cuda-python segfaulted when asked for it with security attributes. | `cuda_backend._EXPORT_HANDLE_TYPES`, `_create_backing` | none dedicated (Windows only) |

## HIP (AMD)

| Workaround | Found on | Without it | Where | Test |
|---|---|---|---|---|
| `hiprtcDestroyProgram` is never called (a small leak, bounded by kernel caching). | hip-python 7.1; still crashing on hip-python 7.2.2 with ROCm 7.0.2 (MI300X, 2026-08-11) | SIGSEGV on the first call, after a successful compile. The documented convention (`hiprtcDestroyProgram(prog)`) is the one that crashes; a pointer to the program is refused as a type error. | `runtime/hip_backend.py` | none: removing it crashes the process |
| hipRTC compiles with `-ffp-contract=on` (`_HIPRTC_OPTIONS`). | hipRTC's default `fast` contraction | A product was fused into one read of a variable while another read of it stayed rounded, so `a - a != 0.0` was true for finite `a` (the finiteness test in `_crossing`). | `runtime/hip_backend.py` | none dedicated; the dataset contour tests on HIP failed without it (`_crossing` in `tack.dataset.algorithms._common`) |
| Waits go through ctypes on the runtime library (`_runtime`, `_StreamMarker`), never hip-python's `hipStreamSynchronize`. | hip-python 7.x wrappers; ROCm 7.1 | hip-python holds the GIL while the runtime waits (another thread ran 6 times during a 357 ms wait, 353 through ctypes), and ROCm 7.1's stream synchronize holds the stream, so another thread's launch waited the whole 350 ms. | `runtime/hip_backend.py` | `test_hip_async.py`, `test_asyncio.py` |
| `HIPTextureImage` writes array handles and fixed-size arrays through ctypes, located from neighbouring views. | hip-python 7.x struct wrappers | `make_hipExtent` and friends are gone, `hipCreateChannelDesc` returns `(err, desc)`, nested members are read-only views, and `res.array.array`, `hipMemcpy3DParms.dstArray` and `hipTextureDesc.addressMode` are not exposed at all. | `runtime/hip_backend.py` | `test_hip.py` (texture tests; MI210 with point filtering) |
| Textures fall back to software sampling where the device has no image hardware, and on gfx90a. | MI300 (gfx940-942) has no texture hardware; gfx90a (MI200) reports image support but refuses a linearly filtered 3D texture (`hipErrorNotSupported`) | hipRTC refuses `tex3D` ("The image/texture API not supported on the device"), or texture creation fails. | `HIPBackend.texture_in_hardware` (asks `hipDeviceAttributeImageSupport` and tries a 2×2×2 texture at init) | `test_texture_snapshot.py` |
| Debug mode's bounds check helper (`__tack_in_bounds__`) is `__noinline__` (the `hip` dialect in `codegen/bounds.py`, `HIPCodeGen._BOUNDS_DIALECT`). | ROCm 7.1.1's hipRTC on two MI210s (gfx90a; illyad, 2026-11-05) | Inlined, at `-O2` and above (hipRTC's default `-O3`) some checks were given a 64-bit index whose low half was right and whose high half was `0x3f000000`, so an access in bounds was reported out of bounds and skipped. Seen only in `_values` of `subdivide` (the `edge_id` check of a high-order space); `-O0`/`-O1` were right, and plain mode, which has no helper, is unaffected. | `codegen/bounds.py`, `codegen/hip_gen.py` | `TACK_DEBUG=1` on `test_high_order.py`'s HIP cases (`test_subdividing_an_l2_geometry_keeps_its_cells_apart`, `test_a_tolerance_chooses_the_steps`, `test_an_order_two_bound_holds_the_interior`, `test_mixed_meshes_subdivide_and_contour_as_one`) |
| On gfx942 with ROCm before 7.2, comgr and hipRTC compile with `-mllvm -disable-separate-const-offset-from-gep` (`_compile_options`). | ROCm 7.0.2 on an MI300X (gfx942; mustafar-rocm, 2026-12-06); 7.1.1's clang the same; not 7.2's clang 22, nor gfx90a on 7.1.1 | AMD clang 20's `SeparateConstOffsetFromGEP` (a backend pass, `-O2` and up) miscompiled tack-dataset's order-3 wedge `_gradients` and `_values_from_points`, which faulted with HIP error 700 and poisoned the context for every later launch. Found by bisecting `llc`'s passes. | `hip_backend._compile_options`, `HIPBackend._hiprtc_options` | `test_hip.py` (`test_gep_splitting_is_off_on_gfx942_before_rocm_72`); the order-3 wedge cases of `test_bernstein.py`, `test_dof_table.py` and others faulted without it |
| A launch is capped below 2^32 work-items. | AMD's dispatch packet | The packet counts work-items in 32 bits; a larger grid would wrap. | `HIPBackend._query_max_launch` | `test_launch_limits.py` |
| Kernels compile through comgr with Tack's own `hip/hip_runtime.h` (`runtime/hip_comgr.py`), not through hipRTC; textures still go to hipRTC. | ROCm 7.1.1's hipRTC on two MI210s (gfx90a; an EPYC 7402 host; illyad, 2026-12-06) | About 280 ms a kernel, 270 of it clang parsing `hiprtc_runtime.h` (NVRTC: 17 ms on the same host). Through comgr with the preamble: median 84 ms over the suite's 7,473 HIP sources, the same instructions, descriptors and metadata; the HIP suite took 6:38 instead of 10:35 on 16 workers, and example 42 32 s instead of 89 with Tack's cache off. | `runtime/hip_comgr.py`, `hip_backend._compile_code_object` | `test_hip_comgr.py` |
| Where comgr cannot find a header the preamble includes, Tack names clang's header directory beside the loaded comgr (`<ROCm>/lib/llvm/lib/clang/<version>`, `-resource-dir`) and compiles again; where that is not to be found, it warns once and compiles through hipRTC for the rest of the process. | ROCm 7.2.4's image (`rocm/dev-ubuntu-24.04:7.2.4`) on an MI210 (gfx90a, 2026-12-24); ROCm 7.0.2 on an MI300X host (mustafar-rocm, 2026-12-06), where another ROCm's alternatives pointed `/opt/rocm-7.0.2/llvm` at clang 23 | clang's `__clang_hip_runtime_wrapper.h` is on disk, not built in as hipRTC's header is. 7.2.4's comgr does not find it though it is in place, and `ROCM_PATH` does not help; on the MI300X host comgr (clang 20) looked under a clang 23. Without the switch, every kernel was a failed comgr compile, then hipRTC, then a false entry in `_comgr_refused`. The warning names the remedy left, `LLVM_PATH=<ROCm>/lib/llvm`. | `hip_comgr._find_resource_dir`, `hip_comgr.HeadersNotFound`, `hip_comgr._turn_off` | `test_hip_comgr.py` (`test_comgr_is_shown_the_headers_it_lost`, `test_missing_headers_warn_once_and_switch_to_hiprtc`) |
| A source goes to hipRTC without its `#include <hip/hip_runtime.h>`. | ROCm 7.2.4's image on an MI210 (2026-12-24) | hipRTC includes the runtime's header itself (`hiprtc_runtime.h`), and 7.2.4's finds no file of that name: "fatal error: 'hip/hip_runtime.h' file not found" for every kernel. The line is left blank, so that diagnostics keep their line numbers. | `hip_backend._compile_with_hiprtc` | `test_hip_comgr.py`, on ROCm 7.2 |
| `AMD_COMGR_CACHE` is set to 0 when `hip_backend` is imported, unless set already. | ROCm 7.1.1's comgr with `~/.cache` on NFS (illyad, 2026-12-05) | comgr's cache added 1.1-1.3 s to every compile (1.55 s a kernel through hipRTC, 0.28 s without it), and saved nothing on local disk either. comgr reads the variable at its first action. | `runtime/hip_backend.py` | none dedicated; `test_hip_comgr.py` runs with it |
| Arrays take `hipMalloc` memory through Tack's cache of dropped arrays' buffers (`buffer_cache.BufferCache`, `_Queue.cache`), not the stream-ordered pool. | ROCm 7.1.1 on two MI210s (illyad, 2026-10-27) | `hipMallocAsync` slows with every allocation the pool has made (`amd::VmHeap::InsertBlock`): over the 512 eta pieces' global ids from 63 to 600 µs a call, 2.7 ms when trimmed after each step, and the port stalled for two hours. Plain `hipMalloc` stays at 17 µs, but each `hipFree` waits for the device (the pieces' contours 24.7 s against 7.8 pooled). | `runtime/hip_backend.py` (`HIPBuffer`, `_Queue`), `runtime/buffer_cache.py`; `TACK_HIP_ALLOCATOR=pool` for the pool | `test_buffer_cache.py`; `test_multi_device_switching.py` (each device's cache its own) |
| A GPU-aware MPI is handed `hipMalloc` memory, never the stream-ordered pool's: `tack.communication` copies an array into a buffer from `allocate_mpi_array` before a send and receives into one (`HIPBackend.mpi_direct`). | MVAPICH-Plus 4.1 for ROCm 7.1.1, its embedded UCX with `libuct_rocm`; two MI210s (illyad, 2026-10-24) | HSA reports pool memory (`hipMallocAsync`) as `HSA_EXT_POINTER_TYPE_HSA_VMEM`, which this UCX takes for host memory: a send asserts (`rndv_rtr.c:121 rkey_size == packed_rkey_size`) or, eagerly, segfaults reading the device address. `hipMalloc` memory (`HSA`) goes through at 44 GB/s a rank; the copy costs a device-to-device pass. | `runtime/hip_backend.py`, `communication/_world.py` (`_direct`, `_empty_for_mpi`) | `test_hip.py::test_memory_for_a_gpu_aware_mpi`; `test_communication.py`'s `gpu-aware-not-direct` MPI run (the CPU standing in) |

**A known defect left in place.** ROCm 7.0.2 and 7.1.1's device compiler
(AMD clang 20, in hipRTC's comgr) miscompiles one generated integer
expression at `-O1` and above (a 64-bit signed `-253 < -1` inside the full
expression evaluates false). It depends on the surrounding expression, so
Tack does not try to avoid it; `test_integer_expression_differential.py`
marks that case as a strict expected failure when `hipRuntimeGetVersion()`
reports ROCm 7.0 or 7.1, and a fixed toolchain reports XPASS, when the mark
goes. Details in [Backend implementations](backend-implementations.md#hip).

hip-python 10 is a compatibility package over `rocm.bindings` that moved
several names (`LONG_VERSION`, `hip.chip`, output structs, string fields);
`hip_backend.py` supports both. That is an API change rather than a defect,
and goes when 7.x support does.

## Level Zero and IGC (Intel)

| Workaround | Found on | Without it | Where | Test |
|---|---|---|---|---|
| Signed negation below 32 bits and `abs` below 64 are `noinline` helpers. | IGC 2.7.11 (compute runtime 25.05, Max 1100) | The wrapped minimum was widened as its magnitude: i16 `-(-32768)` came back as 32768. | `codegen/integer_ops.py`, `opencl_gen.py` | `test_opencl_gen.py` (`test_widenable_negation_and_abs_are_noinline`), `test_integer_semantics.py` (`test_wrapped_negation_and_abs_survive_widening`) on Level Zero |
| Signed 16-bit `+`, `-` and `*` are `noinline` helpers. | Arc A770, compute runtime 26.44; not an Arc B580 with the same runtime | A shift or `max` of the result used it before it was wrapped: i16 `(-32768 + -32768) >> 1` was -32768, not 0. See below. | `codegen/integer_ops.py`, `opencl_gen.py` | `test_opencl_gen.py` (`test_i16_sums_differences_and_products_are_noinline`), `test_integer_semantics.py` (`test_what_uses_a_wrapped_result_sees_it_wrapped`) on Level Zero |
| The global index is built from `get_group_id(0)`, widened, times the group size, not from `get_global_id(0)`. | Intel's OpenCL builtins (compute runtime 25.05) | `get_global_id(0)` wraps at 2^32 despite returning `size_t`, so item 2^32 + k ran as item k. | `opencl_gen.py`, `codegen/reductions.py` | `test_opencl_gen.py` (the generated index) |
| Each queued launch, fill and copy is followed by a barrier on an asynchronous immediate list, rather than using an in-order list. | Driver 25.05 | In-order lists (`ZE_COMMAND_QUEUE_FLAG_IN_ORDER`) cost about 100 µs of device time per kernel; a barrier costs about 5. | `level_zero_backend._ordered` | `test_level_zero_async.py` |
| Copies to the device up to 16 MiB and from it up to 64 KiB go through pooled USM host memory (`_HostStaging`). | Driver 25.05 | Appending a copy from pageable memory did not return until the queue drained (to the device up to 4 MiB, from it up to 1 KiB), so a launch's scalar upload waited for every kernel before it. | `level_zero_backend.py` | `test_level_zero_async.py` |
| `f64` `floor` and `ceil` are wrapped as `copysign(floor(x), x)`. | Max 1100, intel-opencl-icd 25.05.32567.17 | The double overloads returned `+0.0` for `ceil(-0.1)` and `floor(-0.0)`, where IEEE 754 requires `-0.0`; the f32 overloads are correct. Exact for every input, since neither function changes its operand's sign. | `OpenCLCodeGen._expr_call` | `test_float_semantics.py` on Level Zero |
| A runtime vector or matrix component index is compared as an i32: the selector is cast once where it is captured. | IGC 2.7.11 (compute runtime 25.05, Max 1100) | A chain of 64-bit equality tests on a selector that a conditional expression defined (`rows[f][j + 1 if j + 1 < size else 0]` in a sequential loop) selected the first component for an even selector and the last for an odd one, so the polyhedra face kernels read a triangle's padded -1 under debug mode's bounds checks (TA-48). `-ze-opt-disable` avoided it, as did a 32-bit selector, a `switch` or plain index arithmetic; the generated OpenCL C is correct and the CPU agrees. Not the SIMD32 bug below: with every kernel at sub-groups of 16 and the cast off, the test still fails the same way (#375, checked 2026-12-05 on IGC 2.7.11). | `lowering/vectors.py` (`_narrow_selector`) | `test_new_features.py` (`test_runtime_component_from_a_conditional_in_a_loop`) on Level Zero |
| A box set's quadrilaterals compare an edge's number as an i32 to choose its side's slot (`face_slot`). | IGC 2.11.54 (compute runtime 25.18, Max 1100) | Under debug mode's bounds checks, `traces` of a point field on a 2D box set wrote 512 of 2,640 values to the wrong side, so `jump` was nonzero on the boundary: 64-bit equality tests choosing a value, as in the row above. `-ze-opt-disable` for that one kernel avoided it, as did a 32-bit number or a product of the tests; an `if` in place of the conditional expression did not. Without debug mode the values are right, and the generated OpenCL C is correct. | `tack.dataset._box_faces` | `test_box_set_faces.py` (`test_the_face_filters_in_debug_mode`) with Level Zero the default device |
| Every kernel requires sub-groups of 16 (`intel_reqd_sub_group_size(16)`), so none is compiled SIMD32. | IGC 2.7.11 (compute runtime 25.05.32567.17, Max 1100) | Five tack-dataset kernels computed wrong crossings, lattice points and AMR ghost marks; see below. | `opencl_gen.py` (`OCL_SUB_GROUP_SIZE`) | `test_opencl_gen.py` (`test_every_kernel_requires_sub_groups_of_16`); on Level Zero, with `--ids=i32` and `--ids=i64`, `test_high_order.py` (`test_everything_in_f32_on_every_backend`), `test_simplex_order.py` (contours and slices) and `test_bernstein.py` (`test_pieces_share_their_coefficients_to_the_bit`), and `vis2_amr` |
| A structured grid's cells have a `face_position` of their own, without the branch for collapsed faces, which a grid never has. | IGC 2.42.6 and 2.43.10 (compute runtimes 26.40 on a Max 1100 and 26.44 on an Arc B580); not IGC 2.11.54 | In a kernel that sums over a quad's edges and their points, `face_position` was wrong on 13 of 48 cells of a 9 by 7 image, and on a 40 by 30 one the wrong index read outside the array and the device was lost. The branch's condition is always false; dropping it, `opencl_unroll_hint(1)` on the loop over an edge's points, or `-ze-opt-disable` avoided it. The generated OpenCL C is correct and the CPU agrees. Unstructured quads and triangles, and hexahedra, keep the branch where they need it and are right. | `tack.dataset.views` (`_GridFaceIncidence.face_position`) | `test_kernel_api.py` (`test_face_position_on_an_image_of_quads`) on Level Zero |
| A stored native binary the driver refuses is rebuilt from the stored SPIR-V. | Drivers that refuse another build's native binary | The disk cache entry would be unusable. Counted as `native_refused` in the cache stats. | `level_zero_backend.load_variant` | `test_disk_cache.py` (`test_a_refused_native_binary_falls_back_to_spirv`) |

## CPU (LLVM)

| Workaround | Found on | Without it | Where | Test |
|---|---|---|---|---|
| The native assembly parser is initialized before the thread pool is built. | llvmlite on Apple silicon | The pool program uses inline asm (`yield`); without the parser LLVM aborts the process instead of raising. | `runtime/cpu_pool.py` (`_target_machine`) | `test_cpu_pool.py` |
| `tack-core[cpu]` requires `llvmlite<0.48`, the last built on LLVM 20. | llvmlite 0.48 to 0.50 (LLVM 22.1, PyPI's builds, with LLVM's assertions on) on a Xeon Platinum 8568Y+ (Emerald Rapids), 2026-12-15; 0.50 came in with PyMFEM's numba 0.68 in a synced venv, and 0.49 fails alike | Compiling `subdivide._straddling` (contour by tolerance and of order 3) and kernels of `test_degenerate_inputs` aborts the process in the loop vectorizer ("VPlan cost model and legacy cost model disagreed"), with AVX-512 on or off, and with the vectorizer turned off in the pipeline options. `cell_quality`'s min edge is wrong for 16 of 60 hexahedra where the vectorizer uses gathers (`+prefer-no-gather` fixes that one). Compiling for `x86-64-v3` avoids both but `structured_locator`'s rotated case then fails, as it does for `haswell`, `x86-64-v2` and `x86-64`; 0.46 and 0.47 (LLVM 20.1) pass with either target. The Mac (arm64) passes on 0.50. LLVM 23 fixes all three (22.1.8 still miscompiles the gathers; #681), so the cap goes once a llvmlite built on LLVM 23 is out (numba/llvmlite#1522), after the CPU tests pass with it on an AVX-512 host. | `packages/tack-core/pyproject.toml` (`cpu` extra) | the suite on an AVX-512 host with llvmlite 0.50 |
| On x86, every scalar float the optimized IR takes out of a vector (`extractelement`, a bit cast to a float, `llvm.vector.reduce`) goes through `llvm.arithmetic.fence` before code generation, and so does every float vector whose length is no power of two, with the vectors taken out of it. `TACK_NO_ELEMENT_FENCE=1` turns it off; the disk cache's target says which. | LLVM's register coalescer ([llvm-project #240874](https://github.com/llvm/llvm-project/issues/240874), open; a fix is proposed in #242583), in LLVM 15.0.7, 20.1.8 and 22.1 (llvmlite 0.44, 0.46, 0.50), whatever x86-64 CPU the code is for; 2026-12-23 | A vector live together with its own element 0 may come back from a spill with zeros for its other elements, and nothing is raised: see below. | `runtime/cpu.py` (`_fence_elements`) | `test_element_fence.py`: with the fence taken out, `test_a_spilled_vector_keeps_its_elements` fails on x86-64 and `test_only_whole_vectors_are_spilled` on any host, until LLVM has the fix |
| A host LLVM names `znver1` or `znver2` is compiled for as `x86-64-v3`, with its own features. | LLVM 20.1.8 (llvmlite 0.45 to 0.47) on an EPYC 7402 (Zen 2), 2026-12-23; Zen 1 by its tuning alone, tried on that machine | f32 point gradients of wedges (`gradients._corner_gradients`) were wrong at every point (#794), by the coalescer bug above: tuned for either CPU, the optimizer leaves the vectors and elements of that kernel as the bug needs them. LLVM 15 and 22 have the bug too and were right on this kernel by chance. The fence above covers this kernel as well; this row stays as a second guard for the CPUs known to have met it. | `runtime/cpu_pool.py` (`host_target`) | `test_cpu_jit.py`; `test_gradients.py`'s linear field, on such a host |

### Vectors cut to their first element

An xmm register holds a `<2 x float>` or `<2 x double>` whole, or one scalar float,
and LLVM moves either with the same register copy. Its register coalescer
(`JoinVals::followCopyChain`) follows those copies to see whether two registers hold
one value, and passes through scalar ones: a vector and its element 0, kept as a
scalar, count as the same, so it may drop the vector's copy and take the scalar's
register for both. Moved about in registers the other elements survive. Spilled, a
scalar's register saves 4 or 8 bytes, and the vector reloaded from them has zeros
above its element 0.

Kernels have the form after the optimizer packs scalars into vectors (a loop that
carries a point as a vector and its `x` as a scalar), and need every register taken
for the spill. Which kernels are hit changes with the LLVM version, the CPU tuned for
and the order of the blocks, so no list of CPUs or kernels guards against it.

A fence is not a copy to the coalescer, so an element that has passed one is never
taken for its vector. It emits no instruction and changes no value; it goes in after
the optimizer, and keeps code generation from folding the element into what reads it.
On a Xeon E5-2650, 20 kernels and filters are 0.3% slower with it on average, first
calls take as long, and `gradients` at points, the one clearly slower, loses 3 to 5%.
A vector whose length is no power of two (the optimizer joins loop variables into
`<10 x double>`, say) is carried from block to block as scalars that code generation
takes out itself, so it is fenced whole, where it is made.
Code generation also moves scalars through vector registers of its own (scalar `min`
and `max`), which the fence does not reach; nothing reads past element 0 there.

Turning the coalescer off (`-join-liveintervals=false`) is a guard too, but it is an
option of the whole process, Numba's code included, and on that Xeon it slowed them by
5% on average and `gradients` at cells by 59%.

## Not workarounds

These shape generated code or runtime behavior for reasons in the language
contract or in Tack's own design; no vendor fix would remove them.

- Metal array arguments are members of one argument buffer: separate
  device-buffer arguments promise disjoint storage in MSL, and arrays may
  alias (`docs/design/memory-and-aliasing.md`).
- CUDA/HIP widen `blockIdx.x` before multiplying by `blockDim.x`, because
  the built-ins are 32-bit; this is C's arithmetic, not a defect.
- Precise floating options (no `--use_fast_math`, `fastMathEnabled` off) are
  the floating-point contract.
- Level Zero refuses arrays from another context because Intel's driver
  resolves pointers from any context, so Tack's check is the only one
  (`test_level_zero_context.py`).
- Integer helpers for floor division, remainder, wrapping and power exist on
  every GPU backend because C leaves those cases undefined or different.
- Two CUDA spellings that OpenCL C forbids are rewritten for Level Zero: a
  floating condition in `?:` (`_ifexp_condition` compares it against zero)
  and `__local` declarations in nested scopes (`_declare_local` hoists them
  to the kernel's outermost scope). These are the dialect's rules.

## Details

The longer history of the narrowest ones, kept from the backend notes.

**HIP: `hiprtcDestroyProgram` is never called.** In hip-python it
segfaults on the first call after a successful compile. Recorded against
7.1 and confirmed again on 2026-08-11 with hip-python 7.2.2 on ROCm 7.0.2
(MI300X). The documented calling convention is the one that crashes. Tack
skips the call in `_compile_code_object`; each compile leaks one program
object, which the variant cache keeps rare.

**Metal: an opaque 64-bit add in one loop shape.** On an M1 Max, pipeline
compilation crashed when a wrapping 64-bit addition took part in reduction
optimization inside a loop with a runtime bound. `MSLCodeGen._emit_assign`
sets `_opaque_integer_add` while emitting an assignment whose value reads
its own target, inside a sequential loop whose end is not a constant;
`_expr_binop` then emits that `i64`/`u64` `+` through a helper declared
`__attribute__((noinline))` (`IntegerCodeGen` in `codegen/integer_ops.py`).
Every other integer operation stays inline.

**Level Zero: opaque signed negation and `abs`.** On an Intel Data Center
GPU Max 1100 (IGC 2.7.11), a wrapped negation or `abs` of a signed minimum
was correct at its own width but lost its sign when widened: i16
`-(-32768)` stored to an i32 array read `32768`, and `abs` of the i8, i16
and i32 minimum widened as its magnitude. The SPIR-V from `ocloc` was
correct, `-ze-opt-disable` hid the error, and no inlined form tried —
`as_short`, a select on the minimum, complement-plus-one, a sign mask —
survived the driver's folding; LLVM canonicalizes them all to the same
shape. `OpenCLCodeGen` sets `_opaque_signed`, and `IntegerCodeGen`
emits `neg` below 32 bits and `abs` below 64 bits as
`__attribute__((noinline))` helpers. i32 negation, i64 `abs` and every
other operation but the next paragraph's stay inline.
`test_wrapped_negation_and_abs_survive_widening` covers the widened results
on each backend.

**Level Zero: opaque i16 `+`, `-` and `*`.** On an Arc A770 with compute
runtime 26.44, the i16 result of a sum, difference or product was shifted
right, or compared in a `max`, before it was wrapped to 16 bits:
`(x + y) >> 1` of two -32768s gave -32768, not 0. It shows in small kernels
and comes and goes with the code around it: `_arithmetic` in
`test_integer_semantics.py`, which computes the same among fifteen other
things, was right except in debug mode. `-ze-opt-disable` avoided it. An
Arc B580 with the same runtime gets every case right, as did i8, u8, u16
and the 32-bit types on the A770, and i16 left shifts, powers and casts from
i32. Again no inlined form helped (`as_short`, a plain cast, a shift up and
down in 32 bits, a noinline wrap), so `IntegerCodeGen` emits the three
operations as noinline helpers where `_opaque_signed` is set.

**CUDA: signed negation and `abs` below 32 bits as inline PTX.** On an
H100 with driver 595.58 (CUDA 13.2), the same symptom: i16 `-(-32768)` and
`abs(-32768)` widened as `32768`. Tack's C and NVRTC's PTX are correct
(`neg.s16`, then `cvt.s64.s16`); the driver's JIT is not. ptxas 12.0
through 13.2 sign-extend the input, negate in 32 bits and widen that
without re-extending from bit 15; ptxas 13.3 does not, and the architecture
does not matter (sm_80, sm_89 and sm_90 alike). Only `neg.s16` and
`abs.s16` are affected. NVVM narrows every C spelling of the negation to
those instructions, so `CUDACodeGen` sets `_ptx_negation` and
`IntegerCodeGen` negates i8 and i16 (for `neg` and `abs`) with
`__tack_ptx_neg_u32__`, an inline-PTX `sub.u32` on the 32-bit carrier,
then narrows as before. A noinline helper also gave the right answer, but
only because its caller re-extended the returned `short`. HIP and OpenCL
inherit `CUDACodeGen` and turn the option off. `test_narrow_negation_avoids_ptx_neg_s16`
checks the PTX, since drivers from 13.3 pass the widening test either way.

**Level Zero: `f64` `floor` and `ceil` lose the sign of zero.** On an Intel
Data Center GPU Max 1100 (intel-opencl-icd 25.05.32567.17), the double
overloads returned `+0.0` for `ceil(-0.1)` and `floor(-0.0)`, where IEEE 754
requires `-0.0`. The `f32` overloads are correct. `OpenCLCodeGen._expr_call`
wraps those two builtins at double width as `copysign(floor(x), x)`. Neither
function ever changes the sign of its operand, so restoring it is exact for
every input, and a no-op where the runtime is already correct.

**Level Zero: no SIMD32 kernels.** On an Intel Data Center GPU Max 1100
(IGC 2.7.11, compute runtime 25.05.32567.17), five tack-dataset kernels gave
wrong answers as IGC compiled them: `_roots` and `_straight_rows` in
`_crossings.py`, `_trace_simplex_straight` in `subdivide.py` (288 of 5914
lattice points of a six-step subdivision misplaced) and
`_ghost_points_of`/`_ghost_cells_of` in `amr_ghosts.py`. They failed the
high-order contour in f32, and with 64-bit ids the Bernstein pieces and
the simplex contour and slice; AMR `ghost_cells` of `vis2_amr`'s hierarchy
marked the wrong points. The generated OpenCL C was correct, and the CPU
and debug mode agreed. Each kernel was found by building halves of a
test's kernels with `-ze-opt-disable`. That flag fixed each kernel's own
test, but `_roots` unoptimized hung the f32 contour with 32-bit ids;
`-ze-opt-large-register-file` fixed `_roots` there and not with 64-bit
ids, and `-ze-opt-disable-recompilation` did the reverse. `_roots` with
required SIMD32 failed both cases and with required SIMD16 passed both,
fully optimized, as did all five kernels at SIMD16 in every case.
Rewriting their selections as integer arithmetic fixed some cases and
moved the error in others, and would have changed every backend's code.
Compute runtime 26.40 (IGC 2.42) fixed `_roots` but gave NaNs in
`_straight_rows`, so this is not gated on a version. `OpenCLCodeGen`
puts `__attribute__((intel_reqd_sub_group_size(16)))` on every kernel;
Intel GPUs from Gen9 on have sub-groups of 16.

**OpenCL C dialect rules.** Two inherited CUDA spellings are illegal OpenCL
C and failed only on the device: a floating-point condition in `?:`
(`_ifexp_condition` compares it against zero), and `__local` declarations
in nested scopes (`_declare_local` hoists them to the kernel's outermost
scope, which is legal because local memory is per-workgroup and statically
sized).

**CUDA exports avoid Win32 NT handles.** `_EXPORT_HANDLE_TYPES` uses
`CU_MEM_HANDLE_TYPE_WIN32_KMT` on Windows. On a GeForce RTX 5060 the NT
handle type was refused by `cuMemCreate` despite the device attribute
claiming support, and cuda-python 13.3.1 segfaulted when asked for it with
security attributes; `_create_backing` therefore trusts a successful
allocation, not the attribute.
