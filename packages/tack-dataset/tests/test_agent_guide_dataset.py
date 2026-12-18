# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The agent guide (``tack/dataset/_guide/*.md``, shipped in the wheel): every topic has a
title, and every example marked ``<!-- tack-check: name -->`` runs, on the CPU, as
``docs/examples/validate.py`` runs the docs' examples."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import tack.dataset

GUIDE = Path(tack.dataset.__file__).parent / "_guide"
BLOCK = re.compile(r"<!-- tack-check: ([a-z0-9-]+) -->\s*```python\n(.*?)```", re.S)
EXAMPLES = [(page.stem, name, code) for page in sorted(GUIDE.glob("*.md"))
            for name, code in BLOCK.findall(page.read_text(encoding="utf-8"))]


def test_the_guide_ships_its_topics():
    topics = {p.stem for p in GUIDE.glob("*.md")}
    assert {"datasets", "filters", "vtk"} <= topics
    for page in GUIDE.glob("*.md"):
        assert page.read_text(encoding="utf-8").startswith("# "), page.name


@pytest.mark.parametrize("topic, name, code", EXAMPLES,
                         ids=[f"{t}-{n}" for t, n, _ in EXAMPLES])
def test_an_example_runs(topic, name, code, tmp_path):
    if "vtkmodules" in code:
        pytest.importorskip("vtkmodules.vtkCommonDataModel")
    script = tmp_path / f"{topic}-{name}.py"
    script.write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(Path(p).resolve()) for p in sys.path)}
    done = subprocess.run([sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
