# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""LLVM's register coalescer can cut a spilled vector to its first element on x86
(llvm-project #240874, #794). Tack passes every scalar float taken out of a vector
through ``llvm.arithmetic.fence``, which keeps it from (`cpu._fence_elements`)."""

import ctypes

import numpy as np
import pytest
from llvmlite import binding as llvm

import tack
from tack.runtime import cpu

pytestmark = pytest.mark.quick      # the inner-loop set; see CLAUDE.md, Tests

#: ``f`` stores its vector argument, live with its element 0 where every register is
#: taken. LLVM 15, 20 and 22 store (1, 0) for (1, 2), generating code above -O0.
_CUT = """
define void @f(<2 x float>* %from, <2 x float>* %to, float %t0, float %s0, i1 %c1, i1 %c2, i1 %c3, float* %p) {
entry:
  %x = load <2 x float>, <2 x float>* %from, align 4
  br label %start
start:
  %x0 = extractelement <2 x float> %x, i64 0
  %v0 = insertelement <2 x float> undef, float %s0, i64 0
  store <2 x float> %v0, <2 x float>* %to, align 4
  br i1 %c1, label %lo, label %exit
busy:
  call void asm sideeffect "", "~{xmm0},~{xmm1},~{xmm2},~{xmm3},~{xmm4},~{xmm5},~{xmm6},~{xmm7},~{xmm8},~{xmm9},~{xmm10},~{xmm11},~{xmm12},~{xmm13},~{xmm14},~{xmm15}"()
  br i1 %c3, label %exit, label %ret2
lo:
  br i1 %c2, label %busy, label %ret1
ret1:
  store float %x0, float* %p
  ret void
ret2:
  ret void
exit:
  %t = phi float [ %t0, %start ], [ %x0, %busy ]
  %s = phi float [ %s0, %start ], [ %x0, %busy ]
  %v = phi <2 x float> [ %v0, %start ], [ %x, %busy ]
  store float %t, float* %p
  %p1 = getelementptr float, float* %p, i64 1
  store float %s, float* %p1
  store <2 x float> %v, <2 x float>* %to, align 4
  ret void
}
"""


def _module(text):
    """``text``, written with LLVM 15's typed pointers, for the LLVM there is."""
    if llvm.llvm_version_info[0] > 15:
        text = text.replace("<2 x float>*", "ptr").replace("float*", "ptr")
    return text


def _x86_64():
    return llvm.get_process_triple().split("-")[0] in ("x86_64", "amd64")


@pytest.mark.skipif(not _x86_64(), reason="runs x86-64 code")
def test_a_spilled_vector_keeps_its_elements():
    engine = llvm.create_mcjit_compiler(
        llvm.parse_assembly(cpu._fence_elements(_module(_CUT))),
        llvm.Target.from_default_triple().create_target_machine(opt=3))
    engine.finalize_object()
    f = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
                         ctypes.c_bool, ctypes.c_bool, ctypes.c_bool, ctypes.c_void_p)(
        engine.get_function_address("f"))
    x, to, p = np.array([1, 2], np.float32), np.zeros(2, np.float32), np.zeros(2, np.float32)
    f(x.ctypes.data, to.ctypes.data, 3, 4, True, True, True, p.ctypes.data)
    assert to.tolist() == [1, 2] and p.tolist() == [1, 1]


@pytest.mark.parametrize("name", ["x86-64", "x86-64-v3", "znver2"])
def test_only_whole_vectors_are_spilled(name):
    """The same on any host, from the code LLVM writes for x86-64."""
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    try:
        target = llvm.Target.from_triple("x86_64-unknown-linux-gnu")
    except RuntimeError:
        pytest.skip("this llvmlite has no x86 target")
    machine = target.create_target_machine(cpu=name, features="", opt=3)
    machine.set_asm_verbosity(True)
    code = machine.emit_assembly(llvm.parse_assembly(cpu._fence_elements(_module(_CUT))))
    assert "16-byte Spill" in code and "4-byte Spill" not in code


def test_every_scalar_out_of_a_vector_is_fenced():
    text = """
define double @g(<4 x float> %v, <2 x double> %w, <2 x float> %u, <4 x i32> %i, i32 %bits) {
  %1 = extractelement <4 x float> %v, i64 0
  %"a b" = extractelement <4 x float> %v, i32 %bits
  %d = extractelement <2 x double> %w, i64 1
  %n = extractelement <4 x i32> %i, i64 0
  %both = bitcast <2 x float> %u to double
  %f = bitcast i32 %bits to float
  %ints = bitcast <4 x float> %v to <4 x i32>
  %sum = tail call float @llvm.vector.reduce.fadd.v4f32(float 0.0, <4 x float> %v)
  %2 = fadd float %1, %"a b"
  ret double %d
}
declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>)
"""
    fenced = cpu._fence_elements(text)
    llvm.parse_assembly(fenced).verify()
    calls = [line.split(" = ")[0].strip() for line in fenced.splitlines()
             if "= call" in line and "arithmetic.fence" in line]
    assert calls == ["%1", '%"a b"', "%d", "%both", "%f", "%sum"]


@pytest.mark.skipif(llvm.llvm_version_info[0] < 16, reason="written with LLVM 16's pointers")
def test_vectors_code_generation_splits_are_fenced():
    """Those whose length is no power of two, which it carries between blocks as
    scalars, and vectors taken out of them."""
    text = """
define void @g(ptr %p, <2 x double> %a, <2 x double> %b, <3 x i1> %mask, i1 %c) {
entry:
  %w = shufflevector <2 x double> %a, <2 x double> %b, <3 x i32> <i32 0, i32 1, i32 2>
  %l = load <10 x double>, ptr %p, align 8
  %m = fmul <10 x double> %l, %l
  %k = tail call <3 x double> @llvm.fabs.v3f64(<3 x double> %w)
  %y = select i1 %c, <3 x double> %w, <3 x double> %k
  %z = select <3 x i1> %mask, <3 x double> %w, <3 x double> %y
  %"q r" = insertelement <3 x double> %z, double 1.0, i64 1
  %o = bitcast <6 x i32> zeroinitializer to <3 x double>
  %n = shufflevector <10 x double> %m, <10 x double> %l, <2 x i32> <i32 0, i32 1>
  %one = shufflevector <2 x double> %a, <2 x double> %b, <1 x i32> zeroinitializer
  %same = shufflevector <2 x double> %a, <2 x double> %n, <2 x i32> <i32 0, i32 2>
  %less = fcmp olt <3 x double> %"q r", %w
  %sum = call double @llvm.vector.reduce.fadd.v3f64(double 0.0, <3 x double> %o)
  %add = fadd <2 x double> %same, %n
  br label %next
next:
  %carried = phi <3 x double> [ %"q r", %entry ]
  store <3 x double> %carried, ptr %p, align 8
  store <2 x double> %add, ptr %p, align 8
  store <1 x double> %one, ptr %p, align 8
  store <3 x i1> %less, ptr %p, align 1
  store double %sum, ptr %p, align 8
  ret void
}
declare <3 x double> @llvm.fabs.v3f64(<3 x double>)
declare double @llvm.vector.reduce.fadd.v3f64(double, <3 x double>)
"""
    fenced = cpu._fence_elements(text)
    llvm.parse_assembly(fenced).verify()
    calls = [line.split(" = ")[0].strip() for line in fenced.splitlines()
             if "= call" in line and "arithmetic.fence" in line]
    assert calls == ["%w", "%l", "%m", "%k", "%y", "%z", '%"q r"', "%o", "%n", "%one", "%sum"]


@pytest.mark.skipif(llvm.llvm_version_info[0] < 16, reason="written with LLVM 16's pointers")
@pytest.mark.parametrize("instruction", [
    "alloca <3 x double>, align 32", "alloca [4 x <3 x double>], align 32",
    "extractvalue { <3 x double>, i32 } %s, 1", "insertvalue { <3 x double>, i32 } %s, i32 3, 1",
    "getelementptr inbounds <3 x double>, ptr %p, i64 1", "fcmp olt <3 x double> %w, %w",
    "fptosi <3 x double> %w to <3 x i32>", "bitcast <3 x double> %w to <6 x i32>"])
def test_what_names_a_vector_but_gives_none_is_left_alone(instruction):
    text = f"""
define void @g(ptr %p, <3 x double> %w, {{ <3 x double>, i32 }} %s) {{
  %a = {instruction}
  ret void
}}
"""
    llvm.parse_assembly(text).verify()
    assert cpu._fence_elements(text) is None


def test_code_without_vectors_is_left_alone():
    assert cpu._fence_elements("""
define float @g(float %x, <4 x i32> %i) {
  %n = extractelement <4 x i32> %i, i64 0
  %y = fadd float %x, 1.0
  ret float %y
}
""") is None


@pytest.mark.parametrize("fences", [True, False])
def test_kernels_compute_the_same_fenced(monkeypatch, fences):
    monkeypatch.setattr(cpu, "_fences_elements", lambda: fences)
    seen = []
    fence = cpu._fence_elements
    monkeypatch.setattr(cpu, "_fence_elements", lambda text: seen.append(fence(text)) or seen[-1])
    tack.set_default_device("cpu")

    @tack.kernel
    def normals(a, b, out, length):
        for i in range(a.shape[0]):
            n = a[i].cross(b[i])
            length[i] = n.norm()
            out[i] = n / length[i]

    rng = np.random.default_rng(0)
    a, b = rng.random((2, 100, 3)).astype(np.float32)
    out, length = tack.empty((100,), tack.vec3()), tack.empty((100,))
    normals(tack.array(a, tack.vec3()), tack.array(b, tack.vec3()), out, length)
    cross = np.cross(a, b)
    np.testing.assert_allclose(length.numpy(), np.linalg.norm(cross, axis=1), rtol=1e-4)
    np.testing.assert_allclose(out.numpy(), cross / np.linalg.norm(cross, axis=1)[:, None],
                               atol=1e-4)
    assert bool(seen) == fences


@pytest.mark.parametrize("triple, value, fences", [
    ("x86_64-unknown-linux-gnu", None, True), ("x86_64-unknown-linux-gnu", "0", True),
    ("x86_64-unknown-linux-gnu", "1", False), ("arm64-apple-darwin", None, False)])
def test_where_it_applies_and_the_cache_knows(monkeypatch, triple, value, fences):
    """On x86 unless ``TACK_NO_ELEMENT_FENCE`` is set, and code stored one way is not
    loaded the other."""
    monkeypatch.setattr(llvm, "get_process_triple", lambda: triple)
    monkeypatch.delenv("TACK_NO_ELEMENT_FENCE", raising=False)
    if value is not None:
        monkeypatch.setenv("TACK_NO_ELEMENT_FENCE", value)
    assert cpu._fences_elements() == fences
    assert cpu._cache_target().endswith("; elements fenced") == fences
