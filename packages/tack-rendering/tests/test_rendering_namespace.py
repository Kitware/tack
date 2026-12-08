# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The ``tack`` namespace as tack-rendering extends it: a portion with no
``__init__.py``, whose ``tack.rendering`` ``import tack`` reaches."""

import pathlib
import subprocess
import sys

SOURCE = pathlib.Path(__file__).resolve().parents[1] / "src"


def test_tack_rendering_ships_no_tack_init():
    assert not (SOURCE / "tack" / "__init__.py").exists()
    assert sorted(p.name for p in (SOURCE / "tack").iterdir()) == ["rendering"]


def test_import_tack_reaches_tack_rendering():
    """``tack.rendering`` loads on first use, as ``tack.dataset`` does."""
    out = subprocess.run(
        [sys.executable, "-c", ("import tack; print(tack.rendering.AMRRenderer.__name__, "
                                "tack._ELSEWHERE['rendering'])")],
        capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["AMRRenderer", "tack-rendering"]
