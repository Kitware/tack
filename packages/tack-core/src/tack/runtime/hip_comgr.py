# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Compiling Tack's HIP C through comgr, with a header of Tack's own.

hipRTC is a thin layer over comgr, ROCm's compiler library: it compiles a
program with ``-nogpuinc -include hiprtc_runtime.h`` and links it, two comgr
actions. Nearly all of its time is clang parsing ``hiprtc_runtime.h``, the
whole HIP device runtime (about 270 ms of 280 for a one-line kernel on an
EPYC host, against 17 ms for NVRTC on the same host). Tack's generated code
uses a sliver of it: thread and block indices, ``__syncthreads``, a few bit
casts and atomics, and the math functions, which ROCm's header takes from
clang's own ``__clang_hip_math.h`` anyway.

So the HIP backend runs the same two actions itself, and gives comgr
`PREAMBLE` under the name ``hip/hip_runtime.h``: the ``#include`` every
generated source starts with resolves to it (comgr puts its include data
objects first on the include path), and the source stays what hipcc or
hipRTC would compile. The preamble includes clang's HIP wrapper for the math
and copies the rest from ROCm's headers (``amd_hip_runtime.h``,
``amd_device_functions.h``, ``amd_hip_atomic.h``), so the code objects are
the same: over the 7,473 sources the HIP test suite generates, the same
instructions and kernel metadata as hipRTC's, the only difference the
``__hip_cuid_*`` symbol, a hash of the source (and, where it prints a digit
shorter, the layout after it). A kernel compiles in about a quarter of the
time (a median of 84 ms against 307 over those sources on an MI210 host).

Textures are not in the preamble: a source that samples one goes to hipRTC
(`needs_hiprtc`), as does any source when comgr cannot be loaded.
"""

import ctypes
import glob
import hashlib
import os
import re
import threading
import warnings

PREAMBLE = r"""// Tack's stand-in for hip/hip_runtime.h (tack.runtime.hip_comgr).
#include <__clang_hip_runtime_wrapper.h>

// amd_hip_runtime.h: threadIdx, blockIdx, blockDim, gridDim.
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_local_id(unsigned int);
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_group_id(unsigned int);
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_local_size(unsigned int);
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_num_groups(unsigned int);
#define __TACK_HIP_BUILTIN(NAME, FUNCTION)                                        \
  struct __tack_hip_##NAME##_t {                                                \
    __declspec(property(get = __get_x)) unsigned int x;                         \
    __declspec(property(get = __get_y)) unsigned int y;                         \
    __declspec(property(get = __get_z)) unsigned int z;                         \
    static inline __device__ unsigned int __get_x(void) { return FUNCTION(0); } \
    static inline __device__ unsigned int __get_y(void) { return FUNCTION(1); } \
    static inline __device__ unsigned int __get_z(void) { return FUNCTION(2); } \
  };                                                                            \
  extern const __device__ __attribute__((weak)) __tack_hip_##NAME##_t NAME;
__TACK_HIP_BUILTIN(threadIdx, __ockl_get_local_id)
__TACK_HIP_BUILTIN(blockIdx, __ockl_get_group_id)
__TACK_HIP_BUILTIN(blockDim, __ockl_get_local_size)
__TACK_HIP_BUILTIN(gridDim, __ockl_get_num_groups)
#undef __TACK_HIP_BUILTIN

// amd_device_functions.h: the barrier, printf and bit casts.
__device__ inline __attribute__((convergent)) void __syncthreads() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
extern "C" __device__ int printf(const char* fmt, ...);
#define __TACK_HIP_BITS(NAME, FROM, TO) \
  __device__ static inline TO NAME(FROM x) { TO t; __builtin_memcpy(&t, &x, sizeof(t)); return t; }
__TACK_HIP_BITS(__float_as_int, float, int)
__TACK_HIP_BITS(__float_as_uint, float, unsigned int)
__TACK_HIP_BITS(__int_as_float, int, float)
__TACK_HIP_BITS(__uint_as_float, unsigned int, float)
__TACK_HIP_BITS(__double_as_longlong, double, long long int)
__TACK_HIP_BITS(__longlong_as_double, long long int, double)
#undef __TACK_HIP_BITS

// amd_hip_atomic.h: relaxed, agent scope; floating point marked for
// fine-grained and remote memory, as ROCm 7 marks it.
#if defined(__has_extension) && __has_extension(clang_atomic_attributes)
#define __TACK_HIP_FINE_GRAINED [[clang::atomic(fine_grained_memory, remote_memory)]]
#else
#define __TACK_HIP_FINE_GRAINED
#endif
#define __TACK_HIP_CAS(T)                                                         \
  __device__ inline T atomicCAS(T* address, T compare, T val) {                   \
    __hip_atomic_compare_exchange_strong(address, &compare, val, __ATOMIC_RELAXED,\
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); \
    return compare;                                                               \
  }
#define __TACK_HIP_RMW(NAME, OP, T)                                               \
  __device__ inline T NAME(T* address, T val) {                                   \
    return __hip_atomic_##OP(address, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); \
  }
#define __TACK_HIP_RMW_FP(NAME, OP, T)                                            \
  __device__ inline T NAME(T* address, T val) {                                   \
    __TACK_HIP_FINE_GRAINED {                                                     \
      return __hip_atomic_##OP(address, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); \
    }                                                                             \
  }
#define __TACK_HIP_INTEGER(T) __TACK_HIP_CAS(T) __TACK_HIP_RMW(atomicAdd, fetch_add, T) \
  __TACK_HIP_RMW(atomicMin, fetch_min, T) __TACK_HIP_RMW(atomicMax, fetch_max, T)
__TACK_HIP_INTEGER(int)
__TACK_HIP_INTEGER(unsigned int)
__TACK_HIP_INTEGER(unsigned long)
__TACK_HIP_INTEGER(unsigned long long)
__TACK_HIP_RMW(atomicMin, fetch_min, long long)
__TACK_HIP_RMW(atomicMax, fetch_max, long long)
__TACK_HIP_CAS(float)
__TACK_HIP_CAS(double)
__TACK_HIP_RMW_FP(atomicAdd, fetch_add, float)
__TACK_HIP_RMW_FP(atomicAdd, fetch_add, double)
__TACK_HIP_RMW_FP(atomicMin, fetch_min, float)
__TACK_HIP_RMW_FP(atomicMin, fetch_min, double)
__TACK_HIP_RMW_FP(atomicMax, fetch_max, float)
__TACK_HIP_RMW_FP(atomicMax, fetch_max, double)
#undef __TACK_HIP_CAS
#undef __TACK_HIP_RMW
#undef __TACK_HIP_RMW_FP
#undef __TACK_HIP_INTEGER
#undef __TACK_HIP_FINE_GRAINED
"""

# What hipRTC passes comgr, less what only its own header reads
# (--hip-version, HIP_VERSION_*) and warnings; -ffp-contract=on is the HIP
# backend's option (_HIPRTC_OPTIONS), which it passes in.
OPTIONS = (b"-O3", b"-nogpuinc", b"-D__HIPCC_RTC__")

# Named in the HIP backend's disk-cache target, so that a change to the
# preamble or the options misses the code objects compiled before it.
FINGERPRINT = hashlib.sha256(PREAMBLE.encode() + b"\0".join(OPTIONS)).hexdigest()[:16]

_SONAMES = ("libamd_comgr.so.3", "libamd_comgr.so.2")

# amd_comgr.h
_SUCCESS, _ERROR = 0, 1
_SOURCE, _INCLUDE, _LOG, _RELOCATABLE, _EXECUTABLE = 1, 2, 5, 7, 8
_HIP = 3
_COMPILE_SOURCE_TO_RELOCATABLE, _LINK_RELOCATABLE_TO_EXECUTABLE = 0xD, 0x7


class _Handle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class CompileError(RuntimeError):
    """comgr refused the source; ``log`` is its diagnostics."""

    def __init__(self, log):
        super().__init__(log)
        self.log = log


class HeadersNotFound(CompileError):
    """clang found no header the preamble includes: clang's HIP wrapper
    comes from comgr's resource directory on disk, unlike hipRTC's header,
    which is built in. Raised once; comgr is then off for the process."""


# comgr's log line for an #include in the preamble that clang cannot find.
_MISSING_HEADER = re.compile(
    r"include/hip/hip_runtime\.h:\d+:\d+: fatal error: '([^']+)' file not found")


class _Comgr:
    """The comgr library, with the signatures Tack calls."""

    def __init__(self, lib):
        h, p, st = _Handle, ctypes.POINTER(_Handle), ctypes.c_int
        size_p, char_p = ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p
        signatures = {
            "amd_comgr_create_data": [ctypes.c_int, p],
            "amd_comgr_set_data": [h, ctypes.c_size_t, char_p],
            "amd_comgr_set_data_name": [h, char_p],
            "amd_comgr_release_data": [h],
            "amd_comgr_get_data": [h, size_p, ctypes.c_void_p],
            "amd_comgr_create_data_set": [p],
            "amd_comgr_destroy_data_set": [h],
            "amd_comgr_data_set_add": [h, h],
            "amd_comgr_action_data_count": [h, ctypes.c_int, size_p],
            "amd_comgr_action_data_get_data": [h, ctypes.c_int, ctypes.c_size_t, p],
            "amd_comgr_create_action_info": [p],
            "amd_comgr_destroy_action_info": [h],
            "amd_comgr_action_info_set_isa_name": [h, char_p],
            "amd_comgr_action_info_set_language": [h, ctypes.c_int],
            "amd_comgr_action_info_set_option_list": [h, ctypes.POINTER(char_p),
                                                      ctypes.c_size_t],
            "amd_comgr_action_info_set_logging": [h, ctypes.c_bool],
            "amd_comgr_do_action": [ctypes.c_int, h, h, h],
        }
        for name, argtypes in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = st
            setattr(self, name[len("amd_comgr_"):], fn)
        major, minor = ctypes.c_size_t(), ctypes.c_size_t()
        lib.amd_comgr_get_version(ctypes.byref(major), ctypes.byref(minor))
        self.version = (major.value, minor.value)

    def check(self, status, what):
        if status != _SUCCESS:
            raise RuntimeError(f"comgr: {what} failed with status {status}")

    def new_data(self, kind, name, payload):
        data = _Handle()
        self.check(self.create_data(kind, ctypes.byref(data)), "create_data")
        try:
            self.check(self.set_data(data, len(payload), payload), "set_data")
            self.check(self.set_data_name(data, name), "set_data_name")
        except Exception:
            self.release_data(data)
            raise
        return data

    def read(self, data_set, kind):
        """The first data object of ``kind`` in ``data_set``, as bytes."""
        count = ctypes.c_size_t()
        self.check(self.action_data_count(data_set, kind, ctypes.byref(count)),
                   "action_data_count")
        if count.value == 0:
            return b""
        data = _Handle()
        self.check(self.action_data_get_data(data_set, kind, 0, ctypes.byref(data)),
                   "action_data_get_data")
        try:
            size = ctypes.c_size_t()
            self.check(self.get_data(data, ctypes.byref(size), None), "get_data")
            buffer = ctypes.create_string_buffer(size.value)
            self.check(self.get_data(data, ctypes.byref(size), buffer), "get_data")
            return buffer.raw[:size.value]
        finally:
            self.release_data(data)

    def action(self, kind, isa, options, inputs, result):
        info = _Handle()
        self.check(self.create_action_info(ctypes.byref(info)), "create_action_info")
        try:
            self.check(self.action_info_set_isa_name(info, isa), "set_isa_name")
            self.check(self.action_info_set_language(info, _HIP), "set_language")
            self.check(self.action_info_set_logging(info, True), "set_logging")
            array = (ctypes.c_char_p * len(options))(*options)
            self.check(self.action_info_set_option_list(info, array, len(options)),
                       "set_option_list")
            status = self.do_action(kind, info, inputs, result)
        finally:
            self.destroy_action_info(info)
        if status == _ERROR:
            raise CompileError(self.read(result, _LOG).decode(errors="replace"))
        self.check(status, f"action {kind}")


_lock = threading.Lock()
_comgr = None
_loaded = False
_missing_header = None  # Why a loaded comgr was disabled, if it was.
_resource_dir = ()       # The option naming clang's headers, once comgr lost them.


def _load():
    """The comgr the HIP runtime loaded (so the one hipRTC uses), or None."""
    for soname in _SONAMES:
        for mode in (os.RTLD_NOLOAD | ctypes.RTLD_LOCAL, ctypes.RTLD_LOCAL):
            try:
                return _Comgr(ctypes.CDLL(soname, mode=mode))
            except (OSError, AttributeError):
                continue
    return None


def comgr():
    """The comgr bindings, or None where the library is not there."""
    global _comgr, _loaded
    if not _loaded:
        with _lock:
            if not _loaded:
                _comgr = None if os.environ.get("TACK_HIP_COMPILER") == "hiprtc" else _load()
                _loaded = True
    return _comgr


def _rocm_root(maps="/proc/self/maps"):
    """The ROCm directory of the comgr this process loaded (``/opt/rocm-7.0.2``
    for ``/opt/rocm-7.0.2/lib/libamd_comgr.so.3``), or None where it cannot tell."""
    try:
        with open(maps) as f:
            for line in f:
                path = line.rsplit(None, 1)[-1] if line.strip() else ""
                if os.path.basename(path).startswith("libamd_comgr.so"):
                    lib = os.path.dirname(path)
                    if os.path.basename(lib) in ("lib", "lib64"):
                        return os.path.dirname(lib)
    except OSError:
        pass
    return None


def _find_resource_dir():
    """The option that points clang at the headers beside the comgr this process
    loaded (``<ROCm>/lib/llvm/lib/clang/<version>``): empty where there are none,
    or several to choose from, since they have to be of comgr's own clang."""
    root = _rocm_root()
    if root is None:
        return ()
    found = glob.glob(os.path.join(glob.escape(root), "lib", "llvm", "lib", "clang", "*",
                                   "include", "__clang_hip_runtime_wrapper.h"))
    if len(found) != 1:
        return ()
    return (b"-resource-dir=" + os.fsencode(os.path.dirname(os.path.dirname(found[0]))),)


def remedy():
    """How to point comgr at its own LLVM: the environment to set before the
    process starts, with the ROCm comgr came from where it can be found."""
    root = _rocm_root()
    if root is None:
        return "LLVM_PATH=<ROCm>/lib/llvm (of the ROCm comgr comes from)"
    return f"LLVM_PATH={root}/lib/llvm"


def _turn_off(header):
    """Compile through hipRTC for the rest of the process, saying why once."""
    global _comgr, _loaded, _missing_header
    with _lock:
        if _comgr is None:
            return
        _missing_header = header
        _comgr, _loaded = None, True
    warnings.warn(
        f"Tack's HIP backend: comgr cannot find {header!r}, which Tack's "
        "kernel header includes from clang's resource directory (usually "
        "<ROCm>/llvm/lib/clang/<version>/include; it is missing where "
        "<ROCm>/llvm is not the LLVM that comgr was built with). Kernels "
        "compile through hipRTC from now on: the same code, but about four "
        "times as slow to compile. To use comgr, point it at its own LLVM "
        f"before starting the process: {remedy()}. "
        "TACK_HIP_COMPILER=hiprtc chooses hipRTC without this warning.",
        RuntimeWarning, stacklevel=2)


def needs_hiprtc(source):
    """Whether ``source`` uses what the preamble leaves out: textures."""
    return "tex3D" in source


def compile_source(source, name, isa, options=()):
    """A code object for ``isa`` (``amdgcn-amd-amdhsa--`` and a gcnArchName)
    from HIP C ``source``. Raises `CompileError` with comgr's log for a
    source it refuses, RuntimeError for anything else. Where clang cannot
    find a header the preamble includes, names the directory beside comgr that
    has them (`_find_resource_dir`), for this compile and every later one. If
    that does not help, warns, turns comgr off for the process (`comgr` returns
    None from then on) and raises `HeadersNotFound`."""
    global _resource_dir
    lib = comgr()
    if lib is None:
        raise RuntimeError("comgr is not available")
    isa = isa.encode() if isinstance(isa, str) else isa
    given = [o.encode() if isinstance(o, str) else o for o in options]
    resource_dir = _resource_dir
    all_options = [*OPTIONS, *resource_dir, *given]
    sets = [_Handle() for _ in range(3)]
    made = []
    try:
        for data_set in sets:
            lib.check(lib.create_data_set(ctypes.byref(data_set)), "create_data_set")
            made.append(data_set)
        inputs, relocatable, executable = sets
        for kind, data_name, payload in (
                (_SOURCE, f"{name}.hip".encode(), source.encode()),
                (_INCLUDE, b"hip/hip_runtime.h", PREAMBLE.encode())):
            data = lib.new_data(kind, data_name, payload)
            try:
                lib.check(lib.data_set_add(inputs, data), "data_set_add")
            finally:
                lib.release_data(data)       # the set holds its own reference
        try:
            lib.action(_COMPILE_SOURCE_TO_RELOCATABLE, isa, all_options, inputs, relocatable)
        except CompileError as e:
            missing = _MISSING_HEADER.search(e.log)
            if missing is None:
                raise
            if not resource_dir:
                _resource_dir = _find_resource_dir()
                if _resource_dir:
                    return compile_source(source, name, isa, options)
            _turn_off(missing.group(1))
            raise HeadersNotFound(e.log) from None
        lib.action(_LINK_RELOCATABLE_TO_EXECUTABLE, isa, [], relocatable, executable)
        code = lib.read(executable, _EXECUTABLE)
        if not code:
            raise RuntimeError("comgr linked no code object")
        return code
    finally:
        for data_set in made:
            lib.destroy_data_set(data_set)
