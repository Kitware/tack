# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""HIP kernels compile through comgr with Tack's own header
(`tack.runtime.hip_comgr`), to the machine code hipRTC makes with ROCm's.

Each source here is compiled both ways, and the code objects must have the
same instructions, kernel descriptors and metadata; the symbol table differs
by ``__hip_cuid_*``, a hash of the source. Between them the kernels use
every part of the header: indices in three dimensions, shared memory and
barriers, block reductions, every atomic the HIP backend supports, the bit
casts, printf, and the math functions in f32 and f64.
"""

import functools
import struct
import warnings

import numpy as np
import pytest

import tack
from tack.codegen.reductions import array_reduction_source
from tack.runtime import dispatch, hip_comgr

try:
    from tack.runtime import hip_backend
except ImportError:
    hip_backend = None

pytestmark = pytest.mark.quick


EMPTY = '#include <hip/hip_runtime.h>\nextern "C" __global__ void empty() {}\n'


@pytest.fixture
def hip_device():
    """The HIP backend as the default device, and the default put back after."""
    was = dispatch._current_backend
    try:
        tack.set_default_device("hip")
    except (ImportError, RuntimeError) as e:
        pytest.skip(f"HIP not available: {e}")
    yield dispatch.get_backend()
    dispatch._current_backend = was


@functools.cache
def _probe_headers(isa):
    """Try one compile per ISA. A missing header disables comgr for the process."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hip_comgr.compile_source(EMPTY, "empty", isa)
        except hip_comgr.HeadersNotFound:
            pass  # compile_source recorded the header before raising.


def _require_comgr(isa):
    if hip_comgr.comgr() is not None:
        _probe_headers(isa)
    header = hip_comgr._missing_header
    if header is not None:
        pytest.fail(f"comgr is installed but cannot find {header!r}, so every kernel "
                    "compiles through hipRTC. Point comgr at its own LLVM with "
                    f"{hip_comgr.remedy()}, or test hipRTC alone with "
                    "TACK_HIP_COMPILER=hiprtc.", pytrace=False)
    if hip_comgr.comgr() is None:
        pytest.skip("comgr is not available")


@pytest.fixture
def hip(hip_device):
    """The HIP backend, where comgr compiles with Tack's header.

    Skips where comgr is not installed, or ``TACK_HIP_COMPILER=hiprtc`` turns
    it off. Fails where comgr is installed but cannot find clang's headers:
    every kernel then compiles through hipRTC, four times slower, and a skip
    here hid that on an MI300X host whose ``<ROCm>/llvm`` was another ROCm's."""
    _require_comgr(hip_device._isa)
    return hip_device


def _sections(code, names=(".text", ".rodata", ".note")):
    """The named sections of an ELF64 code object, as bytes."""
    shoff, = struct.unpack_from("<Q", code, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", code, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", code, shoff + k * shentsize)
               for k in range(shnum)]
    strings_offset = headers[shstrndx][4]

    def name(h):
        start = strings_offset + h[0]
        return code[start:code.index(b"\0", start)].decode()

    found = {name(h): code[h[4]:h[4] + h[5]] for h in headers}
    return {n: found.get(n) for n in names}


def _same_code(source, name, backend):
    comgr_code = hip_comgr.compile_source(source, name, backend._isa,
                                          hip_backend._HIPRTC_OPTIONS)
    hiprtc_code = hip_backend._compile_with_hiprtc(source, name)
    ours, theirs = _sections(comgr_code), _sections(hiprtc_code)
    assert ours[".text"], "no instructions"
    for section in ours:
        assert ours[section] == theirs[section], f"{name}: {section} differs from hipRTC's"


@tack.kernel
def math_f32(x, y):
    for i in range(x.shape[0]):
        v = x[i]
        y[i] = (tack.sqrt(abs(v)) + tack.sin(v) + tack.cos(v) + tack.tan(v)
                + tack.asin(v * 0.1) + tack.acos(v * 0.1) + tack.atan(v)
                + tack.atan2(v, 2.0) + tack.sinh(v) + tack.cosh(v) + tack.tanh(v)
                + tack.exp(v) + tack.exp2(v) + tack.log(abs(v) + 1.0)
                + tack.log2(abs(v) + 1.0) + tack.log10(abs(v) + 1.0)
                + tack.floor(v) + tack.ceil(v) + min(v, 1.0) + max(v, 0.5)
                + tack.pow(abs(v), 1.5) + v // 0.3 + v % 0.7)


@tack.kernel
def atomics(fi, fu, fl, fq, ff, fd, out):
    for i in range(out.shape[0]):
        tack.atomic_add(fi, 0, tack.i32(i))
        tack.atomic_min(fi, 1, tack.i32(i))
        tack.atomic_max(fi, 2, tack.i32(i))
        tack.atomic_add(fu, 0, tack.u32(i))
        tack.atomic_min(fu, 1, tack.u32(i))
        tack.atomic_max(fu, 2, tack.u32(i))
        tack.atomic_add(fl, 0, tack.i64(i))
        tack.atomic_min(fl, 1, tack.i64(i))
        tack.atomic_max(fl, 2, tack.i64(i))
        tack.atomic_add(fq, 0, tack.u64(i))
        tack.atomic_min(fq, 1, tack.u64(i))
        tack.atomic_max(fq, 2, tack.u64(i))
        tack.atomic_add(ff, 0, tack.f32(i))
        tack.atomic_min(ff, 1, tack.f32(i))
        tack.atomic_max(ff, 2, tack.f32(i))
        tack.atomic_add(fd, 0, tack.f64(i))
        tack.atomic_min(fd, 1, tack.f64(i))
        out[i] = tack.atomic_max(fd, 2, tack.f64(i))


@tack.kernel
def workgroup(x, out):
    smem = tack.shared(tack.f32, 256)
    for i in range(x.shape[0]):
        tid = tack.thread_id()
        smem[tid] = x[i] * 2.0
        tack.barrier()
        out[i] = smem[255 - tid] + tack.block_sum(x[i]) + tack.block_min(x[i]) \
            + tack.block_max(x[i])


@tack.kernel
def grid_3d(out):
    for i, j, k in tack.ndindex(out.shape[0], out.shape[1], out.shape[2]):
        out[i, j, k] = tack.f32(i * 100 + j * 10 + k)


@tack.kernel
def integers(a, b, out):
    for i in range(out.shape[0]):
        out[i] = (a[i] // b[i] + a[i] % b[i] + a[i] ** 3 + (a[i] << 2)
                  + (a[i] >> 1) + (a[i] ^ b[i]))


@tack.kernel
def printing(x):
    for i in range(x.shape[0]):
        if i == 0:
            print("x0:", x[i])


def _cases():
    f32 = tack.zeros(256, tack.f32)
    f64 = tack.zeros(256, tack.f64)
    i64 = tack.zeros(256, tack.i64)
    return {
        "math_f32": (math_f32, (f32, f32)),
        "math_f64": (math_f32, (f64, f64)),
        "atomics": (atomics, (tack.zeros(3, tack.i32), tack.zeros(3, tack.u32),
                              tack.zeros(3, tack.i64), tack.zeros(3, tack.u64),
                              tack.zeros(3, tack.f32), tack.zeros(3, tack.f64), f64)),
        "workgroup": (workgroup, (f32, f32)),
        "grid_3d": (grid_3d, (tack.zeros((4, 5, 6), tack.f32),)),
        "integers_i64": (integers, (i64, i64, i64)),
        "integers_u8": (integers, (tack.zeros(256, tack.u8),) * 3),
        "printing": (printing, (f32,)),
    }


CASES = ["math_f32", "math_f64", "atomics", "workgroup", "grid_3d",
         "integers_i64", "integers_u8", "printing"]


@pytest.mark.parametrize("case", CASES)
def test_kernels_compile_to_hiprtcs_code(case, hip):
    kernel, args = _cases()[case]
    source = tack.inspect(kernel, *args, mode="source")
    assert source.startswith("#include <hip/hip_runtime.h>")
    _same_code(source, case, hip)


@pytest.mark.parametrize("op", ["sum", "min", "max"])
def test_array_reductions_compile_to_hiprtcs_code(op, hip):
    _same_code(array_reduction_source("hip", op), f"reduce_{op}_f32", hip)


def test_kernels_run_through_comgr(hip, monkeypatch):
    compiled = []
    original = hip_comgr.compile_source

    def spy(source, name, isa, options=()):
        compiled.append(name)
        return original(source, name, isa, options)

    monkeypatch.setattr(hip_comgr, "compile_source", spy)
    refused = len(hip_backend._comgr_refused)

    @tack.kernel
    def axpy(a: float, x, y):
        for i in range(x.shape[0]):
            y[i] = a * x[i] + y[i]

    x = tack.asarray(np.arange(1000, dtype=np.float32))
    y = tack.ones(1000, tack.f32)
    axpy(2.0, x, y)
    np.testing.assert_array_equal(y.numpy(), 2.0 * np.arange(1000) + 1.0)
    assert y.max() == 1999.0
    assert len(compiled) >= 1
    assert len(hip_backend._comgr_refused) == refused


def test_a_source_comgr_refuses_gets_hiprtcs_diagnostics(hip):
    bad = '#include <hip/hip_runtime.h>\nextern "C" __global__ void k() { undeclared(); }\n'
    with pytest.raises(hip_comgr.CompileError, match="undeclared"):
        hip_comgr.compile_source(bad, "bad", hip._isa)
    refused = len(hip_backend._comgr_refused)
    with pytest.raises(RuntimeError, match="hipRTC compilation failed"):
        hip_backend._compile_code_object(bad, "bad", hip._isa)
    assert len(hip_backend._comgr_refused) == refused


def test_textures_compile_through_hiprtc():
    assert hip_comgr.needs_hiprtc("tex3D<float>(t, u, v, w)")
    assert not hip_comgr.needs_hiprtc("out[i] = x[i];")


def test_the_disk_cache_target_names_the_compiler(hip):
    target = hip.cache_target()
    assert f"header {hip_comgr.FINGERPRINT}" in target
    assert "hiprtc" in target


def test_the_devices_options_reach_either_compiler(monkeypatch):
    """The options `_compile_options` gives a device (on gfx942 before ROCm 7.2, the
    GEP splitting pass turned off) reach comgr, and hipRTC for a source comgr refuses
    or a texture kernel: both compilers miscompile there."""
    if hip_backend is None:
        pytest.skip("HIP bindings unavailable")
    options = hip_backend._compile_options("gfx942:sramecc+:xnack-", 70002000)
    assert options[-2:] == [b"-mllvm", b"-disable-separate-const-offset-from-gep"]
    seen = []

    def comgr_compile(source, name, isa, given):
        seen.append(("comgr", list(given)))
        if "refused" in name:
            raise hip_comgr.CompileError("refused")
        return b"comgr"

    def hiprtc_compile(source, name, given=None):
        seen.append(("hiprtc", list(given)))
        return b"hiprtc"

    monkeypatch.setattr(hip_comgr, "comgr", lambda: object())
    monkeypatch.setattr(hip_comgr, "needs_hiprtc", lambda source: "tex3D" in source)
    monkeypatch.setattr(hip_comgr, "compile_source", comgr_compile)
    monkeypatch.setattr(hip_backend, "_compile_with_hiprtc", hiprtc_compile)
    monkeypatch.setattr(hip_backend, "_comgr_refused", [])
    isa = "amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-"
    assert hip_backend._compile_code_object(EMPTY, "plain", isa, options) == b"comgr"
    assert hip_backend._compile_code_object(EMPTY, "refused", isa, options) == b"hiprtc"
    assert hip_backend._compile_code_object("tex3D", "texture", isa, options) == b"hiprtc"
    assert seen == [("comgr", options), ("comgr", options), ("hiprtc", options),
                    ("hiprtc", options)]


def test_previous_missing_header_fails_the_comgr_check(monkeypatch):
    monkeypatch.setattr(hip_comgr, "_comgr", object())
    monkeypatch.setattr(hip_comgr, "_loaded", True)
    monkeypatch.setattr(hip_comgr, "_missing_header", None)
    with pytest.warns(RuntimeWarning, match="__clang_hip_runtime_wrapper.h"):
        hip_comgr._turn_off("__clang_hip_runtime_wrapper.h")
    with pytest.raises(pytest.fail.Exception, match="__clang_hip_runtime_wrapper.h.*LLVM_PATH"):
        _require_comgr("gfx942")


def test_the_remedy_names_the_rocm_comgr_came_from(tmp_path, monkeypatch):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
        "7f02-7f03 r-xp 00000000 08:01 2 /opt/rocm-7.0.2/lib/libamd_comgr.so.3.0\n"
        "7f04-7f05 rw-p 00000000 00:00 0\n")
    assert hip_comgr._rocm_root(str(maps)) == "/opt/rocm-7.0.2"
    assert hip_comgr._rocm_root(str(tmp_path / "missing")) is None
    monkeypatch.setattr(hip_comgr, "_rocm_root", lambda: "/opt/rocm-7.0.2")
    assert hip_comgr.remedy() == "LLVM_PATH=/opt/rocm-7.0.2/lib/llvm"
    monkeypatch.setattr(hip_comgr, "_rocm_root", lambda: None)
    assert "LLVM_PATH=<ROCm>/lib/llvm" in hip_comgr.remedy()


def _headers(root, *versions):
    """A ROCm at ``root`` with clang's HIP wrapper for each of ``versions``."""
    for version in versions:
        include = root / "lib/llvm/lib/clang" / version / "include"
        include.mkdir(parents=True)
        (include / "__clang_hip_runtime_wrapper.h").touch()


def test_clangs_headers_are_found_beside_comgr(tmp_path, monkeypatch):
    monkeypatch.setattr(hip_comgr, "_rocm_root", lambda: str(tmp_path))
    assert hip_comgr._find_resource_dir() == ()
    _headers(tmp_path, "22")
    assert hip_comgr._find_resource_dir() == (
        f"-resource-dir={tmp_path}/lib/llvm/lib/clang/22".encode(),)
    _headers(tmp_path, "23")                 # which of them is comgr's is not known
    assert hip_comgr._find_resource_dir() == ()
    monkeypatch.setattr(hip_comgr, "_rocm_root", lambda: None)
    assert hip_comgr._find_resource_dir() == ()


class _LostHeaders:
    """A comgr that finds clang's headers only where an option names them."""

    def __init__(self):
        self.compiles = []

    def action(self, kind, isa, options, inputs, result):
        if kind != hip_comgr._COMPILE_SOURCE_TO_RELOCATABLE:
            return
        self.compiles.append(options)
        if not any(o.startswith(b"-resource-dir=") for o in options):
            raise hip_comgr.CompileError(
                "/tmp/include/hip/hip_runtime.h:2:10: fatal error: "
                "'__clang_hip_runtime_wrapper.h' file not found")

    def read(self, data_set, kind):
        return b"code"

    def __getattr__(self, name):
        return lambda *args: hip_comgr._SUCCESS


@pytest.mark.parametrize("found", [True, False])
def test_comgr_is_shown_the_headers_it_lost(tmp_path, monkeypatch, found):
    """ROCm 7.2's comgr does not find clang's headers: the first compile names
    their directory and later ones do at once. Without one, comgr goes off."""
    lib = _LostHeaders()
    for name, value in (("_comgr", lib), ("_loaded", True), ("_missing_header", None),
                        ("_resource_dir", ()), ("_rocm_root", lambda: str(tmp_path))):
        monkeypatch.setattr(hip_comgr, name, value)
    if not found:
        with pytest.warns(RuntimeWarning, match="__clang_hip_runtime_wrapper.h"), \
                pytest.raises(hip_comgr.HeadersNotFound):
            hip_comgr.compile_source(EMPTY, "empty", "gfx90a")
        assert hip_comgr.comgr() is None and len(lib.compiles) == 1
        return
    _headers(tmp_path, "22")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            assert hip_comgr.compile_source(EMPTY, "empty", "gfx90a", ["-g"]) == b"code"
    named = [any(o.startswith(b"-resource-dir=") for o in c) for c in lib.compiles]
    assert named == [False, True, True] and hip_comgr.comgr() is lib


def test_missing_headers_warn_once_and_switch_to_hiprtc(hip_device, monkeypatch,
                                                        no_disk_cache):
    lib = hip_comgr.comgr() or hip_comgr._load()
    if lib is None:
        pytest.skip("comgr is not available")
    monkeypatch.setattr(hip_comgr, "_comgr", lib)     # restored after the test
    monkeypatch.setattr(hip_comgr, "_loaded", True)
    monkeypatch.setattr(hip_comgr, "_missing_header", None)
    monkeypatch.setattr(hip_comgr, "_resource_dir", hip_comgr._resource_dir)
    monkeypatch.setattr(hip_comgr, "PREAMBLE",
                        "#include <__tack_no_such_header.h>\n" + hip_comgr.PREAMBLE)
    through_hiprtc = []
    original = hip_backend._compile_with_hiprtc

    def spy(source, name, options=None):
        through_hiprtc.append(name)
        return original(source, name, options)

    monkeypatch.setattr(hip_backend, "_compile_with_hiprtc", spy)
    refused = len(hip_backend._comgr_refused)

    with pytest.warns(RuntimeWarning,
                      match="__tack_no_such_header.h.*hipRTC.*LLVM_PATH="):
        code = hip_backend._compile_code_object(EMPTY, "empty", hip_device._isa)
    assert code[:4] == b"\x7fELF"
    assert hip_comgr.comgr() is None
    assert through_hiprtc == ["empty"]

    # From then on: hipRTC, without another warning, and kernels run.
    @tack.kernel
    def double(x, y):
        for i in range(x.shape[0]):
            y[i] = 2.0 * x[i]

    x = tack.asarray(np.arange(100, dtype=np.float32))
    y = tack.zeros(100, tack.f32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        double(x, y)
    np.testing.assert_array_equal(y.numpy(), 2.0 * np.arange(100))
    assert len(through_hiprtc) == 2
    assert len(hip_backend._comgr_refused) == refused
