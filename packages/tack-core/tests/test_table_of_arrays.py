# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack.ArrayTable``: many separately allocated arrays read by one launch.

A kernel reads ``table[b, k]``, element ``k`` of the table's array ``b``,
through the arrays' addresses (`IRIndirectLoad`), with no copy and one
compiled kernel for any number of arrays. Dispatch knows the argument:
debug mode checks both indices, a write through a table is refused, and
the CPU's alias check counts a table's arrays as read
(``docs/design/plans/box-set-tables.md``, D1, D2 and D5). Every test but the
alias check runs on each available backend; on the GPUs the generators read
a table's entries as device pointers, Metal through GPU addresses with the
arrays declared resident on each launch.
"""

import numpy as np
import pytest

import tack
from tack.lang.source_validation import UnsupportedSyntaxError
from tack.runtime import dispatch
from tack.runtime.kernel_utils import (
    _array_slots,
    _disjoint_by_slots,
    arrays_disjoint,
    kernel_cache_slot,
)

pytestmark = pytest.mark.quick

LENGTHS = (3, 5, 1, 4)


def _requires(*dtypes):
    """Skip on a backend without one of ``dtypes`` (Metal has no 64-bit floats)."""
    names = {np.float64: tack.f64, np.int64: tack.i64}
    missing = [names[t] for t in dtypes if t in names
               and names[t] not in dispatch.get_backend().supported_dtypes]
    if missing:
        pytest.skip(f"{dispatch.get_backend().label} has no {missing[0]}")


def _arrays(dtype=np.float32, lengths=LENGTHS):
    return [np.arange(n).astype(dtype) + 10 * b for b, n in enumerate(lengths)]


def _pairs(lengths=LENGTHS):
    """Every (array, index) of ``lengths``, in a shuffled order."""
    pairs = [(b, k) for b, n in enumerate(lengths) for k in range(n)]
    order = np.random.default_rng(3).permutation(len(pairs))
    pairs = np.array(pairs)[order]
    return tack.array(pairs[:, 0].astype(np.int32)), tack.array(pairs[:, 1].astype(np.int32)), \
        pairs


@tack.kernel
def _gather(table, boxes, index, out):
    for i in range(out.shape[0]):
        out[i] = table[boxes[i], index[i]]


@tack.kernel
def _gather_vectors(table, boxes, index, out, norms):
    for i in range(out.shape[0]):
        v = table[boxes[i], index[i]]
        out[i] = v
        norms[i] = v.norm()


@tack.kernel
def _lengths(table, out):
    for b in range(len(table)):
        out[b] = len(table)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.uint8, np.int64])
def test_a_kernel_reads_every_array_of_a_table(backend, dtype):
    """``table[b, k]`` is element ``k`` of array ``b``, for every element type."""
    _requires(dtype)
    host = _arrays(dtype)
    table = tack.ArrayTable([tack.array(a) for a in host])
    assert len(table) == len(LENGTHS) and table.element_dtype == tack.array(host[0]).dtype
    boxes, index, pairs = _pairs()
    out = tack.zeros(len(pairs), table.element_dtype)
    _gather(table, boxes, index, out)
    np.testing.assert_array_equal(out.numpy(), [host[b][k] for b, k in pairs])


def test_vector_elements(backend):
    """A table of vec3 arrays reads a vec3, whose methods work as any vector's."""
    host = [np.random.default_rng(b).random((n, 3)).astype(np.float32)
            for b, n in enumerate(LENGTHS)]
    table = tack.ArrayTable([tack.array(a, tack.vec3(tack.f32)) for a in host])
    boxes, index, pairs = _pairs()
    out = tack.zeros(len(pairs), tack.vec3(tack.f32))
    norms = tack.zeros(len(pairs), tack.f32)
    _gather_vectors(table, boxes, index, out, norms)
    expected = np.array([host[b][k] for b, k in pairs])
    np.testing.assert_array_equal(out.numpy(), expected)
    np.testing.assert_allclose(norms.numpy(), np.linalg.norm(expected, axis=1), rtol=1e-6)


def test_views_and_read_only_arrays_are_read_where_they_are(backend):
    """Views of one buffer, and read-only imports, are read in place: the table
    holds their addresses, so a later write to them is seen."""
    whole = tack.array(np.arange(12, dtype=np.float32))
    if dispatch.get_backend().name == "cpu":
        held = np.arange(4, dtype=np.float32) + 100
        held.setflags(write=False)
        imported = tack.from_dlpack(held)          # read-only, and not Tack's memory
        assert not imported._writable
    else:
        imported = tack.array(np.arange(4, dtype=np.float32) + 100)
    table = tack.ArrayTable([whole[2:5], whole[8:12], imported])
    boxes = tack.array(np.array([0, 1, 2, 0], np.int32))
    index = tack.array(np.array([0, 3, 1, 2], np.int32))
    out = tack.zeros(4, tack.f32)
    _gather(table, boxes, index, out)
    np.testing.assert_array_equal(out.numpy(), [2, 11, 101, 4])
    whole.fill(-1.0)
    _gather(table, boxes, index, out)
    np.testing.assert_array_equal(out.numpy(), [-1, -1, 101, -1])


def test_one_kernel_for_any_number_of_arrays(backend):
    """The number of arrays is not part of the variant: a table of 2 and one of
    5 arrays run the same compiled kernel. ``len(table)`` is the count."""
    backend = dispatch.get_backend()
    counts = []
    for lengths in ((2, 3), (1, 1, 4, 2, 6), (7,)):
        table = tack.ArrayTable([tack.array(a) for a in _arrays(lengths=lengths)])
        boxes, index, pairs = _pairs(lengths)
        out = tack.zeros(len(pairs), tack.f32)
        _gather(table, boxes, index, out)
        np.testing.assert_array_equal(out.numpy(), [10 * b + k for b, k in pairs])
        counts.append(len(kernel_cache_slot(backend._cache, _gather)))
        sizes = tack.zeros(len(lengths), tack.i32)
        _lengths(table, sizes)
        np.testing.assert_array_equal(sizes.numpy(), len(lengths))
    assert counts[0] == counts[-1]


@tack.kernel
def _gather_typed(table, boxes, index, out):
    for i in range(out.shape[0]):
        out[i] = table[boxes[i], index[i]]


def test_the_element_type_is_part_of_the_variant(backend):
    """Tables of f32 and of f64 arrays: two variants, each reading its own type."""
    _requires(np.float64)
    boxes, index, pairs = _pairs()
    backend = dispatch.get_backend()
    for dtype in (np.float32, np.float64, np.float32):
        table = tack.ArrayTable([tack.array(a) for a in _arrays(dtype)])
        out = tack.zeros(len(pairs), table.element_dtype)
        _gather_typed(table, boxes, index, out)
        np.testing.assert_array_equal(out.numpy(), [10 * b + k for b, k in pairs])
    assert len(kernel_cache_slot(backend._cache, _gather_typed)) == 2


def test_an_empty_table(backend):
    table = tack.ArrayTable([], tack.f32)
    assert len(table) == 0
    out = tack.zeros(0, tack.f32)
    _gather(table, tack.zeros(0, tack.i32), tack.zeros(0, tack.i32), out)
    sizes = tack.zeros(0, tack.i32)
    _lengths(table, sizes)


@tack.func
def _read(table, b, k):
    return table[b, k] + 1.0


@tack.kernel
def _through_a_function(table, boxes, index, out):
    for i in range(out.shape[0]):
        out[i] = _read(table, boxes[i], index[i])


def test_a_table_passed_to_a_device_function(backend):
    host = _arrays()
    table = tack.ArrayTable([tack.array(a) for a in host])
    boxes, index, pairs = _pairs()
    out = tack.zeros(len(pairs), tack.f32)
    _through_a_function(table, boxes, index, out)
    np.testing.assert_array_equal(out.numpy(), [host[b][k] + 1 for b, k in pairs])


@tack.device_class
class _Boxes:
    def __init__(self, table, scale):
        self.table = table
        self.scale = scale

    @tack.func
    def get(self, b, k):
        return self.table[b, k] * self.scale


@tack.kernel
def _through_a_device_class(boxes_of, boxes, index, out):
    for i in range(out.shape[0]):
        out[i] = boxes_of.get(boxes[i], index[i])


def test_a_table_held_by_a_device_class(backend):
    """A device class holding a table reads it in its methods, as it would an
    array; the fast path tells two of its tables' element types apart."""
    boxes, index, pairs = _pairs()
    f64 = tack.f64 in dispatch.get_backend().supported_dtypes
    for dtype in (np.float32, np.float64, np.float32) if f64 else (np.int32, np.float32):
        host = _arrays(dtype)
        holder = _Boxes(tack.ArrayTable([tack.array(a) for a in host]), 2.0)
        out = tack.zeros(len(pairs), holder.table.element_dtype)
        _through_a_device_class(holder, boxes, index, out)
        np.testing.assert_array_equal(out.numpy(), [2 * host[b][k] for b, k in pairs])


def test_debug_mode_checks_both_indices(backend, monkeypatch):
    """Out of the table, or past an array's length: an IndexError naming the
    access and the dimension, the load skipped (0); each access counted once."""
    monkeypatch.setattr(dispatch, "_debug", True)
    table = tack.ArrayTable([tack.array(a) for a in _arrays()])
    out = tack.full(2, 7.0, tack.f32)
    boxes = tack.array(np.array([0, 1], np.int32))
    with pytest.raises(IndexError, match=r"table\[boxes\[i\], index\[i\]\].*index 5 of "
                                         r"dimension 1 is outside \[0, 5\)\. The access "
                                         r"was skipped \(a load gives 0\)\.$"):
        _gather(table, boxes, tack.array(np.array([2, 5], np.int32)), out)
    np.testing.assert_array_equal(out.numpy(), [2, 0])
    with pytest.raises(IndexError, match=r"index 4 of dimension 0 is outside \[0, 4\)\. "
                                         r"The access was skipped \(a load gives 0\)\. "
                                         r"1 more out-of-bounds access in the launch"):
        _gather(table, tack.array(np.array([4, -1], np.int32)),
                tack.array(np.array([0, 0], np.int32)), out)
    np.testing.assert_array_equal(out.numpy(), [0, 0])
    _gather(table, boxes, tack.array(np.array([2, 4], np.int32)), out)
    np.testing.assert_array_equal(out.numpy(), [2, 14])


@tack.kernel
def _store(table, out):
    for i in range(out.shape[0]):
        table[0, i] = out[i]


@tack.kernel
def _store_entry(table, out):
    for i in range(out.shape[0]):
        table[i] = [0, 0, 0, 0, 0, 0, 0, 0]


@tack.kernel
def _atomic(table, out):
    for i in range(out.shape[0]):
        tack.atomic_add(table, i, 1)


@tack.kernel
def _one_index(table, out):
    for i in range(out.shape[0]):
        out[i] = table[i]


@pytest.mark.parametrize("kernel, message", [
    (_store, "writes through an array table"),
    (_store_entry, "writes through an array table"),
    (_atomic, "writes through an array table"),
    (_one_index, r"takes two indices: table\[array, index\]"),
])
def test_tables_are_read_as_table_of_array_and_index(backend, kernel, message):
    table = tack.ArrayTable([tack.array(a) for a in _arrays()])
    with pytest.raises((UnsupportedSyntaxError, TypeError, NotImplementedError),
                       match=message):
        kernel(table, tack.zeros(3, tack.f32))


def test_the_table_is_a_read_only_array(backend):
    table = tack.ArrayTable([tack.array(a) for a in _arrays()])
    with pytest.raises(RuntimeError, match="read-only"):
        table.fill(0)


@tack.kernel
def _shift(table, out):
    for i in range(out.shape[0]):
        out[i] = table[0, i + 1]


def test_a_written_array_overlapping_a_tables_array_is_not_disjoint():
    """The CPU's noalias variant only for calls where no written array shares a
    byte with a table's array; read arrays may overlap them freely."""
    with tack.device("cpu"):
        _overlapping_writes()


def _overlapping_writes():
    whole = tack.array(np.arange(16, dtype=np.float32))
    table = tack.ArrayTable([whole[0:6], whole[10:12]])
    ir = _shift.get_ir({"table": ("table", tack.f32, None, False, False)}, template_args=None,
                       texture_arrays={}).functions[0]
    elsewhere = tack.zeros(5, tack.f32)
    for args, disjoint in (([table, elsewhere], True), ([table, whole[6:10]], True),
                           ([table, whole[5:8]], False), ([table, whole[11:13]], False),
                           ([table, whole], False)):
        assert arrays_disjoint(ir, args) is disjoint
        assert _disjoint_by_slots(args, _array_slots(ir, args)) is disjoint
    # In place: each element read before the one before it is written, as
    # without the table.
    out = whole[0:5]
    _shift(table, out)
    np.testing.assert_array_equal(whole.numpy()[:6], [1, 2, 3, 4, 5, 5])


@pytest.mark.parametrize("arrays, error, message", [
    ([np.zeros(2, np.float32), np.zeros(2, np.int32)], TypeError, "one element type"),
    ([np.zeros((2, 2), np.float32)], ValueError, "1-D arrays"),
    ([], TypeError, "needs its element type"),
])
def test_what_a_table_holds(backend, arrays, error, message):
    with pytest.raises(error, match=message):
        tack.ArrayTable([tack.array(a) for a in arrays])


def test_a_table_holds_arrays_of_whole_elements(backend):
    with pytest.raises(TypeError, match="item 0 is ndarray"):
        tack.ArrayTable([np.zeros(3, np.float32)])
    with pytest.raises(TypeError, match="layout"):
        tack.ArrayTable([tack.zeros(3, tack.f32), _fabs(1, 3)[0][0]])
    with pytest.raises(TypeError, match="matrix elements"):
        tack.ArrayTable([tack.zeros(3, tack.mat2(tack.f32))])


def test_arrays_of_devices_sharing_memory():
    """A table's arrays share one device's memory: two CPU devices of different
    thread counts do, so their arrays make one table."""
    a = tack.array(np.arange(3, dtype=np.float32), device="cpu")
    b = tack.array(np.arange(2, dtype=np.float32) + 5, device=tack.device("cpu", num_threads=1))
    table = tack.ArrayTable([a, b])
    out = tack.zeros(2, tack.f32, device="cpu")
    _gather(table, tack.array(np.array([0, 1], np.int32), device="cpu"),
            tack.array(np.array([2, 1], np.int32), device="cpu"), out)
    np.testing.assert_array_equal(out.numpy(), [2, 6])


@tack.kernel
def _gather_past_the_limit(table, boxes, index, out):
    for i in range(out.shape[0]):
        out[i] = table[boxes[i], index[i]]


def test_a_table_among_arrays_read_from_the_kernels_own_table(backend, monkeypatch):
    """Past a device's argument limit a kernel reads its array arguments from a
    table of its own (#480's `ir_array_table`); an `ArrayTable` among them is
    then read through the pointer that table gives it, and on Level Zero the
    kernel is told of indirect access for both."""
    device = dispatch.get_backend()
    if device.name not in ("cuda", "hip", "level_zero"):
        pytest.skip(f"{device.label} has no limit on its kernels' arguments")
    monkeypatch.setattr(device, "_max_argument_bytes", 16)
    host = _arrays()
    table = tack.ArrayTable([tack.array(a) for a in host])
    boxes, index, pairs = _pairs()
    out = tack.zeros(len(pairs), tack.f32)
    _gather_past_the_limit(table, boxes, index, out)
    np.testing.assert_array_equal(out.numpy(), [host[b][k] for b, k in pairs])
    variants = list(kernel_cache_slot(device._cache, _gather_past_the_limit).values())
    assert variants and all(v.payload[3] is not None for v in variants)


# ── Windows of grown grids, and components stored apart (AMReX FABs) ──


def _fabs(count, n, g=1, width=None, seed=0):
    """``count`` FAB-like boxes of ``n^3`` cells grown by ``g`` ghost layers, junk in
    the ghosts: per box ``(item, own)``, ``item`` a ``Window`` of the grown grid (for
    vectors, ``Components`` of windows of one allocation, components slowest) and
    ``own`` its own values, x fastest, as a table reads them."""
    rng = np.random.default_rng(seed)
    grown = n + 2 * g
    out = []
    for _ in range(count):
        comps = width or 1
        fab = np.full((comps, grown, grown, grown), 1e30, np.float32)  # junk ghosts
        fab[:, g:g + n, g:g + n, g:g + n] = rng.random((comps, n, n, n), np.float32)
        base = tack.array(fab.reshape(-1))
        size = grown ** 3
        windows = [tack.arrays.Window(base[c * size:(c + 1) * size], (grown,) * 3,
                                      (g,) * 3, (n,) * 3) for c in range(comps)]
        own = fab[:, g:g + n, g:g + n, g:g + n].reshape(comps, -1).T
        out.append((tack.arrays.Components(*windows) if width else windows[0],
                    own if width else own[:, 0]))
    return out


@tack.kernel
def _gather_ijk(table, boxes, i, j, k, out):
    for e in range(out.shape[0]):
        out[e] = table[boxes[e], i[e], j[e], k[e]]


@pytest.mark.parametrize("width", [None, 3])
def test_windows_of_grown_grids_read_their_own_cells(backend, width):
    """A table of windows (``tack.arrays.Window``) reads each box's own cells inside
    its grown array, the ghosts never: by the index in the window, and by (i, j, k);
    a vector's components stored apart (a FAB's, slowest) read as one vector."""
    n = 3
    fabs = _fabs(4, n, width=width)
    table = tack.ArrayTable([item for item, _ in fabs])
    pairs = np.array([(b, k) for b in range(4) for k in range(n ** 3)])
    pairs = pairs[np.random.default_rng(5).permutation(len(pairs))]
    boxes = tack.array(pairs[:, 0].astype(np.int32))
    out = tack.zeros(len(pairs), table.element_dtype)
    _gather(table, boxes, tack.array(pairs[:, 1].astype(np.int32)), out)
    expected = np.array([fabs[b][1][k] for b, k in pairs])
    np.testing.assert_array_equal(out.numpy(), expected)
    i, j, k = pairs[:, 1] % n, (pairs[:, 1] // n) % n, pairs[:, 1] // (n * n)
    out = tack.zeros(len(pairs), table.element_dtype)
    _gather_ijk(table, boxes, *(tack.array(a.astype(np.int32)) for a in (i, j, k)), out)
    np.testing.assert_array_equal(out.numpy(), expected)


def test_windows_in_debug_mode(backend, monkeypatch):
    """Past a window's own cells is out of bounds, though the grown array holds it:
    by index against the window's length, by (i, j, k) against its sizes."""
    monkeypatch.setattr(dispatch, "_debug", True)
    table = tack.ArrayTable([item for item, _ in _fabs(2, 3)])
    out = tack.zeros(1, tack.f32)
    one = tack.array(np.array([1], np.int32))
    with pytest.raises(IndexError, match=r"index 27 of dimension 1 is outside \[0, 27\)"):
        _gather(table, one, tack.array(np.array([27], np.int32)), out)
    three = tack.array(np.array([3], np.int32))
    zero = tack.array(np.array([0], np.int32))
    with pytest.raises(IndexError, match=r"index 3 of dimension 2 is outside \[0, 3\)"):
        _gather_ijk(table, one, zero, three, zero, out)


def test_components_must_be_evenly_spaced():
    joined = tack.zeros(24, tack.f32)
    tack.ArrayTable([tack.arrays.Components(joined[0:8], joined[8:16], joined[16:24])])
    with pytest.raises(ValueError, match="evenly spaced|ascending"):
        tack.ArrayTable([tack.arrays.Components(joined[0:8], joined[16:24], joined[8:16])])


def test_a_written_array_overlapping_a_windows_grid_is_not_disjoint():
    """A window's whole grown array counts as read, ghosts included."""
    with tack.device("cpu"):
        base = tack.zeros(125, tack.f32)
        table = tack.ArrayTable([tack.arrays.Window(base, (5, 5, 5), (1, 1, 1), (3, 3, 3))])
        ir = _shift.get_ir({"table": ("table", tack.f32, None, True, False)},
                           template_args=None, texture_arrays={}).functions[0]
        for args, disjoint in (([table, tack.zeros(4, tack.f32)], True),
                               ([table, base[0:4]], False)):
            assert arrays_disjoint(ir, args) is disjoint


def test_windows_of_different_sizes_in_one_table(backend):
    """Boxes of different shapes, each a window of its own grown grid, in one table."""
    rng = np.random.default_rng(9)
    items, owns = [], []
    for nx, ny, nz in ((2, 3, 4), (5, 1, 2), (3, 3, 3)):
        grid = np.full((nz + 2, ny + 2, nx + 2), -1.0, np.float32)
        grid[1:-1, 1:-1, 1:-1] = rng.random((nz, ny, nx), np.float32)
        items.append(tack.arrays.Window(tack.array(grid.reshape(-1)), (nx + 2, ny + 2, nz + 2),
                                        (1, 1, 1), (nx, ny, nz)))
        owns.append(grid[1:-1, 1:-1, 1:-1].reshape(-1))
    table = tack.ArrayTable(items)
    pairs = [(b, k) for b, own in enumerate(owns) for k in range(len(own))]
    out = tack.zeros(len(pairs), tack.f32)
    _gather(table, tack.array(np.array([b for b, _ in pairs], np.int32)),
            tack.array(np.array([k for _, k in pairs], np.int32)), out)
    np.testing.assert_array_equal(out.numpy(), np.concatenate(owns))
