# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""VTK selection for the guide validator and the examples' offscreen renderer."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_markdown_vtk_selection(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "docs/examples"))
    import validate

    monkeypatch.setattr(validate, "__file__", str(tmp_path / "examples/validate.py"))
    for name in ("install", "use-cases"):
        (tmp_path / f"{name}.md").touch()
    # A mention in prose or a string must still be checked on a machine without VTK.
    blocks = {
        "ordinary": '# from vtkmodules import unused\nassert "tack.interop.vtk"',
        "vtk-alias": "import math, vtk as v",
        "vtk-from": "from vtkmodules.vtkCommonCore import vtkVersion",
        "tack-vtk": "from tack.interop import (\n    vtk as adapter,\n)",
        "nested": "def read():\n    from tack.interop.vtk.algorithms import Contour",
    }
    (tmp_path / "index.md").write_text("".join(
        f"<!-- tack-check: {name} -->\n```python\n{code}\n```\n" for name, code in blocks.items()))
    launched = []

    def run(command, *, check, **kwargs):
        assert check
        launched.append(Path(command[1]).read_text().strip())

    monkeypatch.setattr(validate.subprocess, "run", run)
    count, skipped = validate.check_quickstarts()
    assert count == 1
    assert skipped == [f"index.md/{name}" for name in blocks if name != "ordinary"]
    assert launched == [blocks["ordinary"]]
    launched.clear()
    assert validate.check_quickstarts(with_vtk=True) == (len(blocks), [])
    assert launched == list(blocks.values())


def test_views_require_show_and_named_lookup_tables(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packages/tack-dataset/examples"))
    import _scene

    try:
        from vtkmodules.vtkViewsScivis import vtkScivisView
    except ImportError:
        assert not _scene.has_views()
        return
    if not _scene.has_views():
        pytest.skip("this VTK lacks the full scene API")
    view = getattr(vtkScivisView, "__override__", None) or vtkScivisView
    with monkeypatch.context() as patch:
        patch.setattr(view, "show", None)
        assert not _scene.has_views()

    class IndexOnlyManager:
        def __getitem__(self, index):
            return int(index)

    monkeypatch.setattr("vtkmodules.vtkViewsScivis.vtkLookupTableManager", IndexOnlyManager)
    assert not _scene.has_views()
