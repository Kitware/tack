# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Sealed storage, read-only views and arrays handed over (#323, the
mutation-rules plan's D1 and D2, ``docs/design/plans/mutation-rules.md``).

``Array.modified()`` reports a write made outside Tack (D4). A seal is on the storage (`DeviceBuffer.sealed`): every array over it, views and
reshapes made before or after, refuses host writes and kernel stores, and a copy
is writable. ``Array.read_only()`` and handing over are on one array object
(`Array._writable`): other arrays over the memory write as before.
"""

import ctypes

import numpy as np
import pytest

import tack
from tack import arrays
from tack.lang import dlpack

pytestmark = pytest.mark.quick


@tack.kernel
def _add_one(x):
    for i in range(x.shape[0]):
        x[i] = x[i] + 1


@tack.kernel
def _read(x, out):
    for i in range(x.shape[0]):
        out[i] = x[i]


def test_a_seal_refuses_every_array_over_the_storage():
    a = tack.array(np.arange(6, dtype=np.int32))
    before = a[1:4]                     # a view made before the seal
    arrays._seal(a)
    after = a.reshape((2, 3))           # and one made after
    for array in (a, before, after, a[2:5]):
        with pytest.raises(RuntimeError, match="sealed.*read-only once built"):
            array.fill(0)
    with pytest.raises(ValueError, match="sealed"):
        _add_one(before)
    with pytest.raises(ValueError, match="sealed"):
        _add_one(a)
    np.testing.assert_array_equal(a.numpy(), np.arange(6))


def test_sealed_storage_reads_and_its_copy_writes():
    a = tack.array(np.arange(4, dtype=np.float32))
    arrays._seal(a)
    out = tack.zeros((4,), tack.f32)
    _read(a, out)
    np.testing.assert_array_equal(out.numpy(), np.arange(4))
    copy = a.copy()
    _add_one(copy)
    np.testing.assert_array_equal(copy.numpy(), np.arange(4) + 1)
    assert a.to_device(a.device) is a


def test_a_seal_keeps_what_it_is_told_to():
    given = tack.array(np.arange(4, dtype=np.int32))
    made = tack.array(np.arange(4, dtype=np.int32))
    arrays._seal((made, given.reshape((2, 2))), keep=given)
    given.fill(1)                       # the caller's: never sealed
    with pytest.raises(RuntimeError, match="sealed"):
        made.fill(1)


def test_a_seal_reaches_soa_components_and_implicit_operands():
    x, y = (tack.array(np.zeros(3, np.float32)) for _ in range(2))
    arrays._seal(tack.soa(x, y))
    with pytest.raises(RuntimeError, match="sealed"):
        y.fill(1)
    stored = tack.array(np.arange(3, dtype=np.int32))
    arrays._seal(arrays.Cast(stored, tack.i64))
    with pytest.raises(RuntimeError, match="sealed"):
        stored.fill(1)


def test_sealed_storage_exports_read_only():
    a = tack.array(np.arange(4, dtype=np.float32))
    arrays._seal(a)
    capsule = a.__dlpack__(max_version=(1, 0))
    pointer = dlpack._PyCapsule_GetPointer(ctypes.c_void_p(id(capsule)), b"dltensor_versioned")
    tensor = ctypes.cast(pointer, ctypes.POINTER(dlpack.DLManagedTensorVersioned)).contents
    assert tensor.flags & dlpack.DLPACK_FLAG_BITMASK_READ_ONLY
    assert not np.from_dlpack(a).flags.writeable


def test_a_read_only_view_shares_memory_and_never_writes():
    a = tack.array(np.arange(5, dtype=np.int32))
    view = a.read_only()
    for array in (view, view[1:3], view.reshape((5, 1))):
        with pytest.raises(RuntimeError, match="read-only"):
            array.fill(0)
        with pytest.raises(ValueError, match="read-only"):
            _add_one(array)
    with pytest.raises(RuntimeError, match=r"Array\.read_only\(\)"):
        view.fill(0)
    _add_one(a)                         # the original writes, and the view sees it
    np.testing.assert_array_equal(view.numpy(), np.arange(5) + 1)
    assert arrays._revision(view) == arrays._revision(a)
    assert a._writable


def test_a_read_only_soa_view():
    x, y = (tack.array(np.zeros(3, np.float32)) for _ in range(2))
    v = tack.soa(x, y)
    view = v.read_only()
    with pytest.raises(RuntimeError, match="read-only"):
        view.fill(1.0)
    v.fill(2.0)
    np.testing.assert_array_equal(view.numpy(), np.full((3, 2), 2.0))


def test_handing_over_marks_the_object_and_says_why():
    a = tack.array(np.arange(4, dtype=np.int32))
    other = a.reshape((2, 2))
    arrays._hand_over(a, "handed over: copy it")
    with pytest.raises(RuntimeError, match="handed over: copy it"):
        a.fill(0)
    with pytest.raises(ValueError, match="handed over: copy it"):
        _add_one(a)
    other.fill(7)                       # its memory is not sealed
    np.testing.assert_array_equal(a.numpy(), np.full(4, 7))


def test_modified_reports_a_write_outside_tack():
    """A write through shared memory moves no revision until ``modified()`` reports
    it, on any array over the memory, a read-only view included."""
    a = tack.array(np.zeros(4, np.float32), device="cpu")
    view = a.read_only()
    before = arrays._revision(a)
    np.from_dlpack(a)[:] = 1                       # written outside Tack
    assert arrays._revision(a) == before
    view.modified()
    assert arrays._revision(a) != before
    assert arrays._revision(view) == arrays._revision(a)


def test_modified_on_sealed_storage_is_refused():
    a = tack.array(np.zeros(4, np.float32))
    arrays._seal(a)
    with pytest.raises(RuntimeError, match="sealed"):
        a.modified()


def test_modified_on_soa_reaches_every_component():
    x, y = (tack.array(np.zeros(3, np.float32)) for _ in range(2))
    v = tack.soa(x, y)
    before = arrays._revision(v)
    v.read_only().modified()
    assert arrays._revision(x) != before[0] and arrays._revision(y) != before[1]
