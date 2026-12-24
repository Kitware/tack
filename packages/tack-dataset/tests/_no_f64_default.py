# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A pytest plugin that runs the suite with a device without f64 as the default.

    PYTHONPATH=packages/tack-dataset/tests uv run pytest -p _no_f64_default packages/tack-dataset/tests

The device is a CPU backend posing as Metal (or Intel's Arc A770): it has no
f64, and its memory domain is its own, so a test that builds some of its
arrays on ``tack.device("cpu")`` and others on the default device meets the
same "arrays on two devices" error a GPU default gives. It is set before each
test's fixtures, so a test that left the CPU as the default (``set_default_device("cpu")``)
does not hide the next one; the root conftest's ``backend`` and
``f64_backend`` fixtures still choose their own device and put this one back.
Tests of a GPU need no GPU to be checked this way.
"""

import pytest

_device = None


def _stand_in():
    global _device
    if _device is None:
        import tack
        from tack.runtime import dispatch
        from tack.runtime.cpu import CPUBackend

        class NoF64CPU(CPUBackend):
            display_name = "device without f64"

            def __init__(self):
                super().__init__()
                self.supported_dtypes = frozenset(d for d in self.supported_dtypes
                                                  if d is not tack.f64)

            @property
            def memory_domain(self):
                return ("cpu", 4)

        _device = dispatch.as_device(NoF64CPU())
    return _device


def pytest_sessionstart(session):
    from tack.runtime import dispatch
    dispatch._current_backend = _stand_in()._backend


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    from tack.runtime import dispatch
    dispatch._current_backend = _stand_in()._backend
