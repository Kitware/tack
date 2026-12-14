# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""What ``import tack`` offers: ``__all__``, submodules on first use, typing.

``tack`` is marked typed (``py.typed``), and a typed package's ``__init__``
re-exports only what ``__all__`` names, as far as type checkers go: a name
missing from it reads to pyright as private.
"""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import tack

pytestmark = pytest.mark.quick      # the inner-loop set; see CLAUDE.md, Tests


def test_all_names_exist_and_cover_the_vocabulary():
    assert not [n for n in tack.__all__ if not hasattr(tack, n)]
    for name in ("kernel", "func", "device_class", "Array", "empty", "ScalarType", "f32",
                 "vec3", "set_default_device", "sync"):
        assert name in tack.__all__


def test_public_submodules_load_on_first_use():
    """``import tack`` alone reaches them; it used to need ``import tack.arrays``."""
    check = ("import tack; print(tack.arrays.CountingArray(3).size, "
             "tack.algorithms.exclusive_scan.__name__, tack.math.__name__, "
             "tack.random.__name__, tack.cache.__name__)")
    run = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True,
                         timeout=120)
    assert run.stdout.split() == ["3", "exclusive_scan", "tack.math", "tack.random",
                                  "tack.cache"], run.stderr
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        _ = tack.nope


def test_a_cast_on_the_host_says_what_to_use():
    with pytest.raises(RuntimeError, match=r"np\.float32\(x\) or array\.astype\(tack\.f32\)"):
        tack.f32(1.0)


@tack.kernel
def _truncate(x, out):
    for i in range(x.shape[0]):
        out[i] = tack.f32(tack.i32(x[i]))


def test_casts_inside_kernels_are_unchanged(backend):
    x = tack.array(np.array([1.7, -2.5, 3.2], np.float32))
    out = tack.zeros((3,))
    _truncate(x, out)
    np.testing.assert_array_equal(out.numpy(), [1, -2, 3])


def test_both_packages_are_marked_typed():
    packages = pathlib.Path(__file__).resolve().parents[2]
    assert (packages / "tack-core" / "src" / "tack" / "py.typed").exists()
    for sub in ("dataset", "interop", "expr"):
        assert (packages / "tack-dataset" / "src" / "tack" / sub / "py.typed").exists()


# Each form of reaching another package's module, run with that package hidden.
_FORMS = ("import tack.dataset", "from tack import dataset", "import tack.dataset.views",
          "from tack.interop import vtk", "import tack; tack.expr", "import tack; tack.rendering")


@pytest.mark.parametrize("form", _FORMS)
def test_a_module_of_a_package_not_installed_says_which_to_install(form):
    """``import tack.dataset``, ``from tack import dataset`` and the attribute all say
    which package to install when it is not (#539), through the last finder on
    ``sys.meta_path``; core's own modules load as before. The other packages are
    hidden by leaving every other directory holding a ``tack/`` off the path."""
    import tack

    core = os.path.dirname(os.path.dirname(tack.__file__))
    hide = (f"import os, sys; sys.path = [p for p in sys.path if p == {core!r} or not "
            f"os.path.isdir(os.path.join(p or '.', 'tack'))]; sys.path.insert(0, {core!r}); ")
    run = subprocess.run([sys.executable, "-c", hide + form], capture_output=True, text=True,
                         cwd=os.path.dirname(core))
    package = "tack-rendering" if "rendering" in form else "tack-dataset"
    assert run.returncode != 0
    assert "ModuleNotFoundError" in run.stderr and f"pip install {package}" in run.stderr, \
        run.stderr
    ok = subprocess.run([sys.executable, "-c", hide + "import tack; tack.arrays; tack.algorithms"],
                        capture_output=True, text=True, cwd=os.path.dirname(core))
    assert ok.returncode == 0, ok.stderr


def test_find_spec_still_says_a_package_not_installed_is_none():
    """``importlib.util.find_spec``, the way to ask whether a package is installed,
    gets ``None`` for a package that is not, before and after ``import tack``,
    rather than the import's error."""
    import tack

    core = os.path.dirname(os.path.dirname(tack.__file__))
    hide = (f"import os, sys; sys.path = [p for p in sys.path if p == {core!r} or not "
            f"os.path.isdir(os.path.join(p or '.', 'tack'))]; sys.path.insert(0, {core!r}); ")
    probe = ("import importlib.util as u; "
             "assert u.find_spec('tack.rendering') is None; "
             "assert u.find_spec('tack.dataset') is None; import tack; "
             "assert u.find_spec('tack.expr') is None; "
             "assert u.find_spec('tack.arrays') is not None; print('ok')")
    run = subprocess.run([sys.executable, "-c", hide + probe], capture_output=True, text=True,
                         cwd=os.path.dirname(core))
    assert run.returncode == 0 and run.stdout.strip() == "ok", run.stderr
