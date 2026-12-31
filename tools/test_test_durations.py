# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``test_durations.py`` reads the shares' lines in a CI log, and pytest's report."""

from test_durations import durations


def test_the_shares_lines_in_a_ci_log():
    lines = [
        "tests (py3.13, 1/6)\tRun the suite\t2026-12-26T00:00:00.0Z 12.5s in packages/a/tests/test_a.py\n",
        "tests (py3.12, 2/6)\tRun the suite\t2026-12-26T00:00:00.0Z 13.5s in packages/a/tests/test_a.py\n",
        "tests (py3.13, 2/6)\tRun the suite\t2026-12-26T00:00:00.0Z 0.0s in packages/a/tests/test_b.py\n",
        "tests (py3.13, 2/6)\tRun the suite\t2026-12-26T00:00:00.0Z 5 passed in 3.21s\n",
    ]
    assert durations(lines) == {"packages/a/tests/test_a.py": 13.0, "packages/a/tests/test_b.py": 0.0}


def test_pytests_durations_report():
    lines = ["1.25s call     packages/a/tests/test_a.py::test_x[cpu]\n",
             "0.50s setup    packages/a/tests/test_a.py::test_x[cpu]\n", "5 passed in 3.21s\n"]
    assert durations(lines) == {"packages/a/tests/test_a.py": 1.8}
