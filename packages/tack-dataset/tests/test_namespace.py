# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The ``tack`` namespace as tack-dataset extends it.

tack-core and tack-dataset share the ``tack`` namespace through ``extend_path``,
which merges the directories' *contents* but runs only one ``__init__.py``,
so only one package may ship a given ``tack/<name>/``. ``tack.algorithms`` is
tack-core's primitives alone; tack-dataset's algorithms are ``tack.dataset``.
These tests pin that, and that retired packages stay gone.
"""

import pathlib

import pytest

pytestmark = pytest.mark.quick      # the inner-loop set; see CLAUDE.md, Tests


def test_tack_algorithms_is_core_alone():
    import tack.algorithms

    assert "flying_edges" not in tack.algorithms.__all__
    assert callable(tack.algorithms.exclusive_scan)


def test_tack_dataset_ships_no_algorithms_directory():
    """A second ``tack/algorithms/__init__.py`` would be dead code: only the
    first one found on the path runs. A directory left holding only
    ``__pycache__`` (an old checkout) ships nothing."""
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "tack"
    assert not list((src / "algorithms").glob("**/*.py"))


def test_tack_dataset_ships_no_tack_init_and_core_initializes_first_or_second():
    """tack-dataset's ``tack/`` is a namespace portion, with no ``__init__.py``:
    one there (holding only ``extend_path``) was the package Python ran when
    tack-dataset came first on the path, so tack-core's never ran and ``tack``
    had no ``kernel``. Without it, tack-core's runs in either order and
    ``extend_path`` adds tack-dataset's portion."""
    import os
    import subprocess
    import sys

    packages = pathlib.Path(__file__).resolve().parents[2]
    vis, core = packages / "tack-dataset" / "src", packages / "tack-core" / "src"
    assert not (vis / "tack" / "__init__.py").exists()
    check = ("import tack, tack.dataset, tack.algorithms; "
             "print(callable(tack.kernel), tack.dataset.__name__)")
    for order in ((vis, core), (core, vis)):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in order))
        run = subprocess.run([sys.executable, "-c", check], env=env,
                             capture_output=True, text=True, timeout=120)
        assert run.stdout.split() == ["True", "tack.dataset"], run.stdout + run.stderr


def test_dataset_package_exports_the_canonical_model():
    import importlib

    from tack import dataset
    from tack.dataset.dataset import DataSet, Field

    assert dataset.DataSet is DataSet
    assert dataset.Field is Field
    assert DataSet.__module__ == "tack.dataset.dataset"
    assert Field.__module__ == "tack.dataset.dataset"
    assert dataset.contour is importlib.import_module(
        "tack.dataset.algorithms.contour").contour
    for name in dataset.__all__:
        assert hasattr(dataset, name), name


@pytest.mark.parametrize("name", ["data", "deprecated", "fe"])
def test_retired_packages_are_not_shipped(name):
    import importlib.util

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "tack"
    assert not list((src / name).glob("**/*.py"))
    assert importlib.util.find_spec(f"tack.{name}") is None


def test_expr_loads_on_first_use():
    """``tack.expr`` (tack-dataset's) is a public submodule ``import tack`` reaches."""
    import tack

    assert callable(tack.expr.evaluate)
    assert tack._ELSEWHERE["expr"] == "tack-dataset"


def test_tack_expr_is_tack_expr_under_its_old_name():
    """``tack_expr``, the expressions' package before 0.8, imports ``tack.expr`` with a
    deprecation warning at the importing line, until 0.9."""
    import importlib
    import sys

    import tack
    import tack.expr

    sys.modules.pop("tack_expr", None)
    with pytest.warns(tack.TackDeprecationWarning, match="use import tack.expr") as caught:
        old = importlib.import_module("tack_expr")
    assert old is tack.expr
    assert caught[0].filename != str(pathlib.Path(sys.modules["tack.expr"].__file__).parents[2]
                                     / "tack_expr" / "__init__.py")
