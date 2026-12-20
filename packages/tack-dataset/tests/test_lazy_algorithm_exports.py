# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import sys
from textwrap import dedent

import pytest

pytestmark = pytest.mark.quick


def test_lazy_algorithm_exports_in_fresh_interpreter():
    subprocess.run([sys.executable, "-c", dedent("""
        import sys
        from importlib import import_module
        import tack.dataset as td
        from tack.dataset import UnstructuredTopology, algorithms

        # The kernel compiler reads these bindings without invoking __getattr__.
        for name in ("edge_crossing", "world_gradient", "world_hessian", "world_jet"):
            assert name in vars(td)

        name = "tack.dataset.algorithms.advect"
        assert name not in sys.modules
        assert "advect" in dir(algorithms)
        assert name not in sys.modules
        implementation = import_module(name)
        from tack.dataset import advect
        assert advect is algorithms.advect is implementation.advect

        from tack.dataset.algorithms import *
        assert all(callable(globals()[name]) for name in algorithms.__all__)
        from tack.dataset import *
        assert all(globals()[name] is getattr(algorithms, name) for name in algorithms.__all__)
    """)], check=True)
