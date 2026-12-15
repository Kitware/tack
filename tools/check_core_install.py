# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Check an installed tack-core with no tack-dataset, as a PyPI install of tack-core alone is:
``python tools/check_core_install.py`` from outside the source tree.

tack is the installed package (not a source tree on the path), a kernel runs on
the CPU, and ``tack.dataset`` and ``tack.rendering`` say that tack-dataset and
tack-rendering are not installed and how to install them from PyPI."""

import sys

import numpy as np

import tack

assert "site-packages" in tack.__file__, f"tack comes from {tack.__file__}, not an install"
tack.set_default_device("cpu")


@tack.kernel
def double(x, out):
    for i in range(x.shape[0]):
        out[i] = 2.0 * x[i]


x = tack.arange(8, dtype=tack.f32)
out = tack.empty_like(x)
double(x, out)
assert np.array_equal(out.numpy(), 2 * np.arange(8, dtype=np.float32)), out.numpy()

# Each form says which package to install (#539): the attribute, the import, the
# from-import and a submodule, through tack's last finder on sys.meta_path.
for form, package in (("tack.dataset", "tack-dataset"),
                      ("import tack.dataset", "tack-dataset"),
                      ("from tack import dataset", "tack-dataset"),
                      ("import tack.dataset.views", "tack-dataset"),
                      ("from tack.interop import vtk", "tack-dataset"),
                      ("tack.expr", "tack-dataset"),
                      ("tack.rendering", "tack-rendering"),
                      ("from tack import rendering", "tack-rendering")):
    try:
        exec(form)
    except ModuleNotFoundError as error:
        message = str(error)
        assert f"pip install {package}" in message, (form, message)
    else:
        sys.exit(f"{form!r} worked: {package} is installed, so this checks nothing")

# ...while find_spec, the way to ask whether a package is installed, says None.
import importlib.util

for name in ("tack.dataset", "tack.expr", "tack.rendering"):
    assert importlib.util.find_spec(name) is None, name

print(f"OK: tack-core {tack.__version__} alone runs a kernel on the CPU, and "
      "tack.dataset and tack.rendering name their packages' installs")
