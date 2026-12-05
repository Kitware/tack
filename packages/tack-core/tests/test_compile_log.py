# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``TACK_LOG_COMPILES``: one stderr line per new variant, naming what changed in its
key since the last one logged (`kernel_utils.variant_key_parts`), its outcome and
its stages' times. Calls that find their variant log nothing, the warm fast path
never reaches the log, and the log keeps nothing alive."""

import gc
import os
import subprocess
import sys
import textwrap
import weakref

import numpy as np
import pytest

import tack
from tack.runtime import compile_log, dispatch
from tack.runtime import kernel_utils as ku

pytestmark = pytest.mark.quick


@pytest.fixture
def log(monkeypatch, capsys, no_debug):
    """The log on, and a function giving the lines written since the last call."""
    monkeypatch.setattr(compile_log, "enabled", True)

    def lines():
        return [line for line in capsys.readouterr().err.splitlines()
                if line.startswith("tack: compiled")]
    return lines


def _changed(line):
    return line.split('changed="', 1)[1].rstrip('"')


def _field(line, name):
    return next(part.split("=", 1)[1] for part in line.split() if part.startswith(name + "="))


def test_a_baked_stride_is_named_and_a_launch_length_or_scalar_is_not(log):
    @tack.kernel
    def scale(a, out, s):
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                out[i, j] = a[i, j] * s

    def call(shape, s, dtype=np.float32):
        a = tack.array(np.ones(shape, dtype))
        scale(a, tack.empty(shape, a.dtype), s)

    call((4, 32), 2.0)
    first = log()
    assert len(first) == 1 and "first variant" in _changed(first[0])
    assert _field(first[0], "outcome") == "built" and _field(first[0], "variants") == "1"
    assert _field(first[0], "device") == "cpu"
    call((8, 32), 3.0)                      # the launch length and a scalar: no variant
    assert log() == []
    call((4, 64), 2.0)
    line, = log()
    assert _changed(line) == "a.shape[1] (baked): 32 -> 64; out.shape[1] (baked): 32 -> 64"
    assert _field(line, "variants") == "2"
    for stage in ("frontend_ms", "passes_ms", "backend_ms", "disk_ms"):
        assert float(_field(line, stage)) >= 0.0
    call((4, 64), 2.0, np.float64)
    line, = log()
    assert "a: f32 array -> f64 array" in _changed(line)
    assert "s: f32 scalar -> f64 scalar" in _changed(line)


def _model(gain):
    @tack.device_class
    class Model:
        K = gain

        def __init__(self, x):
            self.x = x

        @tack.func
        def get(self, i):
            return self.x[i] * self.K
    return Model


@tack.kernel
def _apply(m, out):
    for i in range(out.shape[0]):
        out[i] = m.get(i)


def test_a_class_constant_and_a_class_defined_afresh_are_named(log):
    x = tack.array(np.ones(8, np.float32))
    out = tack.empty((8,), tack.f32)
    model = _model(2.0)
    _apply(model(x), out)
    log()
    model.K = 3.0
    _apply(model(x), out)
    line, = log()
    assert _changed(line) == "m.K (class constant): 2.0 -> 3.0"
    again = _model(3.0)                     # the same name, another class
    _apply(again(x), out)
    line, = log()
    before, after = _changed(line).split(": ", 1)[1].split(" -> ")
    assert before.startswith("_model.<locals>.Model#") and after.startswith("_model.<locals>.Model#")
    assert before != after


def test_a_variant_found_on_the_slow_path_logs_nothing(log):
    """Debug mode resolves every call on the slow path; the variant it finds there
    the second time is not new, and logs no line."""
    @tack.kernel
    def double(a):
        for i in range(a.shape[0]):
            a[i] = a[i] * 2.0

    a = tack.array(np.ones(4, np.float32))
    tack.set_debug(True)
    try:
        double(a)
        first = log()
        double(a)
        assert log() == []
    finally:
        tack.set_debug(False)
    assert len(first) == 1 and _field(first[0], "debug") == "1"


def test_the_warm_fast_path_never_reaches_the_log(log, monkeypatch):
    @tack.kernel
    def add(a, b):
        for i in range(a.shape[0]):
            a[i] = a[i] + b[i]

    a = tack.array(np.ones(4, np.float32))
    b = tack.array(np.ones(4, np.float32))
    add(a, b)
    add(a, b)                               # the fast path records it

    def refuse(*args, **kwargs):
        raise AssertionError("a warm call reached the compile log")

    for on in (True, False):
        monkeypatch.setattr(compile_log, "enabled", on)
        monkeypatch.setattr(compile_log, "logged", refuse)
        monkeypatch.setattr(ku, "variant_key_parts", refuse)
        for _ in range(3):
            add(a, b)
    np.testing.assert_array_equal(a.numpy(), np.full(4, 9.0))   # 1 + 8 additions


def test_off_it_writes_nothing(monkeypatch, capsys):
    monkeypatch.setattr(compile_log, "enabled", False)

    @tack.kernel
    def fill(a):
        for i in range(a.shape[0]):
            a[i] = 1.0

    fill(tack.empty((4,), tack.f32))
    assert "tack: compiled" not in capsys.readouterr().err


def test_a_failed_build_is_logged_and_its_error_kept(log, monkeypatch):
    backend = dispatch.get_backend()

    def broken(ir_func, effective_args):
        raise RuntimeError("the backend refused")

    monkeypatch.setattr(backend, "_build_variant", broken)

    @tack.kernel
    def fill(a):
        for i in range(a.shape[0]):
            a[i] = 1.0

    with pytest.raises(Exception, match="the backend refused"):
        fill(tack.empty((4,), tack.f32))
    line, = log()
    assert _field(line, "outcome") == "failed-in-backend"


def test_the_parts_name_every_position_of_the_key(log):
    """Every parameter, vector width, template part and baked dimension of the real
    key has a name, and no part is guessed: the names follow the key's positions."""
    captured = {}
    real = ku.variant_key_parts

    def keep(key, probe, template, template_args):
        parts = real(key, probe, template, template_args)
        captured.update(key=key, probe=probe, template=template, parts=parts)
        return parts

    ku_parts = pytest.MonkeyPatch()
    ku_parts.setattr(ku, "variant_key_parts", keep)
    try:
        x = tack.array(np.ones((8, 3), np.float32))
        v = tack.empty((8,), tack.vec3())
        out = tack.empty((8,), tack.f32)

        @tack.kernel
        def mixed(m, v, out):
            for i in range(out.shape[0]):
                out[i] = m.get(i) + v[i][0]

        mixed(_model(2.0)(x), v, out)
    finally:
        ku_parts.undo()
    key, probe, parts = captured["key"], captured["probe"], captured["parts"]
    param_sig, vec_sig, tmpl_key, shape_sig, _ = key
    assert len(param_sig) == len(probe.params)
    assert all(p.name in parts for p in probe.params)
    assert all(f"{name} components" in parts for name, _ in vec_sig)
    assert len(shape_sig) == len(ku.ir_shape_deps(captured["template"]))
    assert "m class" in parts and "m.K (class constant)" in parts
    assert not any(name.startswith("template part") for name in parts)
    assert parts["arrays disjoint"] in ("True", "False")


def test_the_log_keeps_no_class_alive(log):
    x = tack.array(np.ones(8, np.float32))
    out = tack.empty((8,), tack.f32)
    model = _model(5.0)
    _apply(model(x), out)
    assert log()
    gone = weakref.ref(model)
    del model
    gc.collect()
    assert gone() is None


def test_the_environment_switches_it_on_and_a_stored_variant_is_loaded(tmp_path):
    """``TACK_LOG_COMPILES=1`` before Tack is imported; a second process finds the
    variant on disk and says it loaded it."""
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent("""
        import numpy as np
        import tack

        @tack.kernel
        def twice(a):
            for i in range(a.shape[0]):
                a[i] = a[i] * 2.0

        twice(tack.array(np.ones(4, np.float32)))
    """))
    env = dict(os.environ, TACK_LOG_COMPILES="1", TACK_CACHE="write",
               TACK_CACHE_DIR=str(tmp_path / "cache"))
    env.pop("TACK_DEBUG", None)
    outcomes = []
    for _ in range(2):
        done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True,
                              text=True, timeout=300, check=True)
        lines = [line for line in done.stderr.splitlines() if line.startswith("tack: compiled")]
        outcomes.append([_field(line, "outcome") for line in lines])
    assert outcomes == [["built"], ["loaded"]]
