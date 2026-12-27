# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Write the test files' durations the root conftest's ``--shard`` balances by.

Reads a log on stdin and writes ``test-durations.json`` at the repository root:
each test file's seconds (calls, setups and teardowns summed, to a tenth).
Refresh it when shares come out uneven, from a CI run whose ``tests`` jobs ran
every test (a push to main or a merge-queue run), so the times are CI's::

    gh run view RUN --log | grep '^tests (py3.13' | python tools/test_durations.py

It reads the seconds per file each share ends with (a file in several jobs, one
per Python version, gets their mean), else pytest's ``--durations=0`` report::

    uv run pytest -n auto -q --durations=0 | python tools/test_durations.py
"""

import json
import re
import sys
from pathlib import Path

#: A share's line (conftest's ``pytest_terminal_summary``), after whatever a CI
#: log puts before it.
_FILE = re.compile(r"(?:^|\s)(\d+\.\d)s in (\S+\.py)\s*$")
_TEST = re.compile(r"^(\d+(?:\.\d+)?)s (?:call|setup|teardown)\s+(\S+?)::")


def durations(lines):
    """Seconds per test file from the shares' lines, else a ``--durations`` report's."""
    files, tests = {}, {}
    for line in lines:
        if match := _FILE.search(line):
            files.setdefault(match.group(2), []).append(float(match.group(1)))
        elif match := _TEST.match(line):
            tests[match.group(2)] = tests.get(match.group(2), 0.0) + float(match.group(1))
    out = {path: sum(runs) / len(runs) for path, runs in files.items()} or tests
    return {path: round(seconds, 1) for path, seconds in sorted(out.items())}


def main():
    table = durations(sys.stdin)
    if not table:
        sys.exit("no test file's seconds on stdin; test-durations.json is unchanged")
    target = Path(__file__).resolve().parent.parent / "test-durations.json"
    target.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
