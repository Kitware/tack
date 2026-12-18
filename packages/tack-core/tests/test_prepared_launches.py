# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Prepared launches (`Kernel.prepare`): a launch resolved and built once and
queued again, with the results of the calls it replaces.

``docs/design/plans/prepared-launches.md`` has the decisions these check.
"""

import gc

import numpy as np
import pytest

import tack
from tack.runtime import dispatch, residency

pytestmark = pytest.mark.quick

N = 1000


@tack.kernel
def _accumulate(a, s):
    for i in range(a.shape[0]):
        a[i] = a[i] + s


@tack.kernel
def _first(a, n, s):
    for i in range(n):
        a[i] = a[i] + s


@tack.kernel
def _step(src, dst, s):
    for i in range(dst.shape[0]):
        dst[i] = src[i] * s


@tack.kernel
def _head(a) -> float:
    for i in range(a.shape[0]):
        a[i] = a[i] + 1.0
    return a[0]


def test_a_prepared_launch_queues_what_a_call_would(backend):
    a = tack.zeros((N,))
    launch = _accumulate.prepare(a, 0.5)
    np.testing.assert_array_equal(a.numpy(), 0.0)      # preparing queues nothing
    for _ in range(5):
        launch()
    np.testing.assert_array_equal(a.numpy(), 2.5)
    _accumulate(a, 0.5)                                 # calls and launches mix
    launch()
    np.testing.assert_array_equal(a.numpy(), 3.5)
    assert repr(launch) == "PreparedLaunch(_accumulate)"


def test_new_scalars_by_name_are_kept(backend):
    a = tack.zeros((N,))
    launch = _accumulate.prepare(a, 1.0)
    launch()
    launch(s=-0.25)
    launch()
    np.testing.assert_array_equal(a.numpy(), 0.5)
    launch(s=2)                                         # an int: another variant
    np.testing.assert_array_equal(a.numpy(), 2.5)


def test_a_scalar_range_is_evaluated_again(backend):
    a = tack.zeros((N,))
    launch = _first.prepare(a, 10, 1.0)
    launch()
    launch(n=20)
    launch(n=0)                                         # an empty launch queues nothing
    expected = np.zeros(N, np.float32)
    expected[:10] += 1.0
    expected[:20] += 1.0
    np.testing.assert_array_equal(a.numpy(), expected)


def test_swapped_buffers_take_a_launch_each(backend):
    x = tack.array(np.ones(N, np.float32))
    y = tack.zeros((N,))
    forward, back = _step.prepare(x, y, 2.0), _step.prepare(y, x, 2.0)
    for _ in range(3):
        forward()
        back()
    np.testing.assert_array_equal(x.numpy(), 64.0)
    np.testing.assert_array_equal(y.numpy(), 32.0)


def test_a_launch_counts_its_stores(backend):
    a = tack.zeros((N,))
    launch = _accumulate.prepare(a, 1.0)
    before = a._buffer.version
    launch()
    launch()
    assert a._buffer.version == before + 2


def test_what_cannot_be_prepared_or_passed_again(backend):
    a = tack.zeros((N,))
    with pytest.raises(TypeError, match="returns a value"):
        _head.prepare(a)
    launch = _accumulate.prepare(a, 1.0)
    with pytest.raises(TypeError, match="no argument 'scale'"):
        launch(scale=2.0)
    with pytest.raises(TypeError, match="'a' is not a scalar argument"):
        launch(a=tack.zeros((N,)))
    with pytest.raises(TypeError, match="_accumulate"):
        _accumulate.prepare(a)                          # an argument short, as a call


def test_a_read_only_array_is_refused_as_a_call_refuses_it(backend):
    a = tack.zeros((N,)).read_only()
    with pytest.raises(ValueError, match="read-only"):
        _accumulate.prepare(a, 1.0)


def test_a_spill_makes_a_launch_build_again(backend, monkeypatch):
    device = dispatch.get_backend()
    if not residency.spills(device):
        if not hasattr(device, "_spillables"):
            pytest.skip(f"{device.label} cannot spill")
        monkeypatch.setattr(type(device), "spills", True)   # memory shared with the host
    a = tack.zeros((N,))
    launch = _accumulate.prepare(a, 1.0)
    launch()
    gc.collect()
    root = a._buffer
    residency.spill(device, 1 << 62)
    assert root._spilled
    launch()
    assert not root._spilled
    np.testing.assert_array_equal(a.numpy(), 2.0)


def test_in_debug_mode_a_launch_is_a_call(backend):
    a = tack.zeros((N,))
    launch = _accumulate.prepare(a, 1.0)
    was = dispatch.debug_enabled()
    dispatch.set_debug(not was)
    try:
        launch()
    finally:
        dispatch.set_debug(was)
    launch()
    np.testing.assert_array_equal(a.numpy(), 2.0)
