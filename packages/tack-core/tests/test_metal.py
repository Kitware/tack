# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Metal compute backend."""

import numpy as np
import pytest

import tack


@pytest.fixture(autouse=True)
def metal_backend():
    """Make Metal the default device for each test in this module, then put back
    the default it found. Left set, every later module in the shard ran on Metal:
    test_gradients' f64 arrays failed once a new test file dealt it into this
    module's shard (#606)."""
    from tack.runtime import dispatch

    was = dispatch._current_backend
    try:
        tack.set_default_device("metal")
    except (ImportError, RuntimeError) as e:
        pytest.skip(f"Metal not available: {e}")
    yield
    dispatch._current_backend = was


# --- Basic correctness ---

@pytest.mark.parametrize("dtype", [tack.i8, tack.u8, tack.i16, tack.u16,
                                   tack.i32, tack.u32, tack.i64, tack.u64, tack.f32])
def test_imported_buffer_alias_preserves_order(dtype):
    """Distinct wrappers of an MTLBuffer preserve ordered typed accesses."""
    a = tack.empty((7,), dtype)
    alias = tack.array_from_ptr(a._buffer.metal_buffer, (7,), dtype, writable=True)
    assert alias._buffer is not a._buffer
    out = tack.empty((7,), dtype)
    a.fill(19)

    @tack.kernel
    def ordered(a, b, out):
        for i in range(out.shape[0]):
            before = a[i]
            # Explicit unsigned literal also works with the full u64 range.
            b[i] = before + tack.u8(2)
            out[i] = a[i] - before

    ordered(a, alias, out)
    np.testing.assert_array_equal(a.numpy(), np.full(7, 21))
    np.testing.assert_array_equal(out.numpy(), np.full(7, 2))


def test_alias_bindings_with_mixed_scalar_packs():
    """Both scalar pack buffers stay correctly bound alongside aliases."""
    a = tack.empty((7,))
    alias = a.reshape((7,))
    out = tack.empty((7,))

    @tack.kernel
    def ordered(a, scale, b, increment, out):
        for i in range(out.shape[0]):
            a[i] = scale
            b[i] = a[i] + increment
            out[i] = a[i]

    for scale, increment in ((1.5, 2), (3.5, 4), (0.5, 1)):
        ordered(a, scale, alias, increment, out)
        np.testing.assert_array_equal(out.numpy(), np.full(7, scale + increment))


def test_atomic_updates_through_aliases():
    """Indirect buffer bindings keep atomic updates visible through aliases."""
    out = tack.empty((1,), tack.i32)
    alias = out.reshape((1,))
    out.fill(0)

    @tack.kernel
    def increment(a, b, n):
        for i in range(n):
            tack.atomic_add(a, 0, 1)
            tack.atomic_add(b, 0, 1)

    increment(out, alias, 257)
    np.testing.assert_array_equal(out.numpy(), [514])


def test_vector_add():
    n = 1024
    x = tack.empty((n,))
    y = tack.empty((n,))
    out = tack.empty((n,))

    tack.copyto(x, np.arange(n, dtype=np.float32))
    tack.copyto(y, np.ones(n, dtype=np.float32) * 2.0)

    @tack.kernel
    def add(x, y, out):
        for i in range(x.shape[0]):
            out[i] = x[i] + y[i]

    add(x, y, out)

    result = out.numpy()
    expected = np.arange(n, dtype=np.float32) + 2.0
    assert np.allclose(result, expected)


def test_saxpy():
    n = 1024
    x = tack.empty((n,))
    y = tack.empty((n,))
    out = tack.empty((n,))

    tack.copyto(x, np.ones(n, dtype=np.float32) * 3.0)
    tack.copyto(y, np.ones(n, dtype=np.float32) * 1.0)

    @tack.kernel
    def saxpy(x, y, out):
        for i in range(x.shape[0]):
            out[i] = 2.0 * x[i] + y[i]

    saxpy(x, y, out)

    result = out.numpy()
    expected = 2.0 * 3.0 + 1.0  # 7.0
    assert np.allclose(result, expected)


def test_subtraction():
    n = 512
    a = tack.empty((n,))
    b = tack.empty((n,))
    out = tack.empty((n,))

    tack.copyto(a, np.full(n, 10.0, dtype=np.float32))
    tack.copyto(b, np.full(n, 3.0, dtype=np.float32))

    @tack.kernel
    def sub(a, b, out):
        for i in range(a.shape[0]):
            out[i] = a[i] - b[i]

    sub(a, b, out)

    result = out.numpy()
    assert np.allclose(result, 7.0)


def test_conditional():
    n = 1024
    x = tack.empty((n,))
    out = tack.empty((n,))

    data = np.arange(n, dtype=np.float32) - 512.0
    tack.copyto(x, data)

    @tack.kernel
    def relu(x, out):
        for i in range(x.shape[0]):
            if x[i] > 0.0:
                out[i] = x[i]
            else:
                out[i] = 0.0

    relu(x, out)

    result = out.numpy()
    expected = np.maximum(data, 0.0)
    assert np.allclose(result, expected)


def test_negation():
    n = 256
    x = tack.empty((n,))
    out = tack.empty((n,))

    tack.copyto(x, np.arange(n, dtype=np.float32))

    @tack.kernel
    def neg(x, out):
        for i in range(x.shape[0]):
            out[i] = -x[i]

    neg(x, out)

    result = out.numpy()
    expected = -np.arange(n, dtype=np.float32)
    assert np.allclose(result, expected)


def test_multiple_ops():
    n = 512
    a = tack.empty((n,))
    b = tack.empty((n,))
    c = tack.empty((n,))
    out = tack.empty((n,))

    tack.copyto(a, np.full(n, 10.0, dtype=np.float32))
    tack.copyto(b, np.full(n, 3.0, dtype=np.float32))
    tack.copyto(c, np.full(n, 2.0, dtype=np.float32))

    @tack.kernel
    def kern(a, b, c, out):
        for i in range(a.shape[0]):
            out[i] = (a[i] - b[i]) * c[i] / 2.0

    kern(a, b, c, out)

    result = out.numpy()
    expected = (10.0 - 3.0) * 2.0 / 2.0  # 7.0
    assert np.allclose(result, expected)


def test_math_sqrt():
    n = 256
    x = tack.empty((n,))
    out = tack.empty((n,))

    data = np.arange(1, n + 1, dtype=np.float32)
    tack.copyto(x, data)

    @tack.kernel
    def kern(x, out):
        for i in range(x.shape[0]):
            out[i] = sqrt(x[i])

    kern(x, out)

    result = out.numpy()
    expected = np.sqrt(data)
    assert np.allclose(result, expected, rtol=1e-5)


def test_cached_reuse():
    """Second call should use cached pipeline."""
    n = 256
    x = tack.empty((n,))
    y = tack.empty((n,))
    out = tack.empty((n,))

    tack.copyto(x, np.ones(n, dtype=np.float32))
    tack.copyto(y, np.ones(n, dtype=np.float32) * 2.0)

    @tack.kernel
    def add(x, y, out):
        for i in range(x.shape[0]):
            out[i] = x[i] + y[i]

    add(x, y, out)
    assert np.allclose(out.numpy(), 3.0)

    # Second call — cached
    tack.copyto(x, np.ones(n, dtype=np.float32) * 5.0)
    add(x, y, out)
    assert np.allclose(out.numpy(), 7.0)


def test_atomic_add():
    """Test atomic_add on Metal."""
    n = 256
    x = tack.empty((n,))
    out = tack.empty((1,))

    tack.copyto(x, np.ones(n, dtype=np.float32))
    tack.copyto(out, np.zeros(1, dtype=np.float32))

    @tack.kernel
    def sum_kernel(x, out):
        for i in range(x.shape[0]):
            tack.atomic_add(out, 0, x[i])

    sum_kernel(x, out)
    np.testing.assert_allclose(out.numpy()[0], 256.0, rtol=1e-5)


def test_atomic_min_max():
    """Test atomic_min and atomic_max on Metal."""
    n = 64
    x = tack.empty((n,))
    min_out = tack.empty((1,))
    max_out = tack.empty((1,))

    data = np.arange(n, dtype=np.float32) - 20.0
    tack.copyto(x, data)
    tack.copyto(min_out, np.array([1e10], dtype=np.float32))
    tack.copyto(max_out, np.array([-1e10], dtype=np.float32))

    @tack.kernel
    def minmax_kernel(x, min_out, max_out):
        for i in range(x.shape[0]):
            tack.atomic_min(min_out, 0, x[i])
            tack.atomic_max(max_out, 0, x[i])

    minmax_kernel(x, min_out, max_out)
    np.testing.assert_allclose(min_out.numpy()[0], -20.0)
    np.testing.assert_allclose(max_out.numpy()[0], 43.0)


def test_range_with_step():
    """Test for-loop with step on Metal."""
    n = 64
    out = tack.empty((n,))

    @tack.kernel
    def step_test(out):
        for i in range(out.shape[0]):
            out[i] = 0.0
            for j in range(0, 10, 3):
                out[i] = out[i] + float(j)

    step_test(out)
    # 0 + 3 + 6 + 9 = 18
    np.testing.assert_allclose(out.numpy(), 18.0)


def test_shared_memory():
    """Test shared memory, thread_id, and barrier on Metal."""
    n = 256
    x = tack.empty((n,))
    out = tack.empty((n,))
    tack.copyto(x, np.arange(n, dtype=np.float32))

    @tack.kernel
    def shared_test(x, out):
        smem = tack.shared(tack.f32, 256)
        for i in range(x.shape[0]):
            tid = tack.thread_id()
            smem[tid] = x[i] * 2.0
            tack.barrier()
            out[i] = smem[tid]

    shared_test(x, out)
    expected = np.arange(n, dtype=np.float32) * 2.0
    np.testing.assert_allclose(out.numpy(), expected)


def test_gpu_reductions():
    """Test GPU-side array.sum(), array.min(), array.max()."""
    n = 10000
    x = tack.empty((n,))
    data = np.arange(n, dtype=np.float32)
    tack.copyto(x, data)

    np.testing.assert_allclose(x.sum(), data.sum(), rtol=1e-5)
    np.testing.assert_allclose(x.min(), data.min())
    np.testing.assert_allclose(x.max(), data.max())


# --- Ownership ---

def test_arrays_own_their_buffers_alone():
    """An array's MTLBuffer is held by the array alone -- retained once -- so it is
    freed with the array. pyobjc-framework-Metal 12.1 describes Metal's new...
    methods without "already_retained"; unpatched, every buffer kept one
    retain too many and was never freed."""

    @tack.kernel
    def fill(a):
        for i in range(a.shape[0]):
            a[i] = i * 0.5

    a = tack.empty((1000,))
    assert a._buffer.metal_buffer.retainCount() == 1
    fill(a)
    tack.sync()     # a queued launch's command buffer holds the buffer until it runs
    assert a._buffer.metal_buffer.retainCount() == 1
    assert a.sum() == pytest.approx(0.5 * 999 * 1000 / 2)
    assert a._buffer.metal_buffer.retainCount() == 1
    from tack.runtime.dispatch import get_backend

    scratch = get_backend()._device.newBufferWithBytes_length_options_(b"\0" * 64, 64, 0)
    assert scratch.retainCount() == 1


# --- Queued launches ---

@tack.kernel
def _add_into(acc, k: tack.i32):
    for i in range(acc.shape[0]):
        acc[i] = acc[i] + k + i


def test_queued_launches_run_in_order_across_batches():
    """Launches are queued, committed 64 at a time with a few batches in flight:
    400 of them, each reading what the one before wrote, still add up in order."""
    from tack.runtime.metal import MetalBackend

    assert 400 > MetalBackend._BATCH * (MetalBackend._IN_FLIGHT + 1)
    acc = tack.zeros((1000,), tack.i32)
    for k in range(400):
        _add_into(acc, k)
    expected = sum(range(400)) + 400 * np.arange(1000)
    np.testing.assert_array_equal(acc.numpy(), expected)


def test_each_queued_launch_keeps_its_own_scalars():
    """A variant's scalars were packed into one buffer, rewritten per call; with
    launches queued, a rewrite would reach launches that have not run yet."""
    outs = [tack.zeros((16,), tack.i32) for _ in range(40)]
    for k, out in enumerate(outs):
        _add_into(out, k)
    for k, out in enumerate(outs):
        np.testing.assert_array_equal(out.numpy(), k + np.arange(16))


def test_host_writes_wait_for_the_launches_before_them():
    acc = tack.zeros((64,), tack.i32)
    _add_into(acc, 1)
    tack.copyto(acc, np.full(64, 100, np.int32))     # after the launch, not under it
    _add_into(acc, 2)
    np.testing.assert_array_equal(acc.numpy(), 102 + np.arange(64))


@tack.kernel
def _record_value(value, out, k: int, n: int):
    for i in range(n):
        out[k * n + i] = value[()] + 0.0 * float(i)


def test_host_writes_wait_after_tack_init_runs_again():
    """An array made on one Metal backend is still written by the host and read
    by launches queued on another: the host's write has
    to wait for those, not for its first backend's (empty) queue. mpm128 in
    tack-examples rewrote its gravity under queued launches that way, 299 of
    300 launches here reading a later value."""
    value = tack.empty(())
    tack.set_default_device("metal")
    n, steps = 4096, 300
    out = tack.empty((steps * n,))
    for k in range(steps):
        value.fill(float(k))
        _record_value(value, out, k, n)
    np.testing.assert_array_equal(out.numpy().reshape(steps, n)[:, 0], np.arange(steps))


def test_sync_waits_for_queued_launches():
    acc = tack.zeros((64,), tack.i32)
    _add_into(acc, 5)
    tack.sync()
    from tack.runtime.dispatch import get_backend

    backend = get_backend()
    assert backend._open is None and not backend._committed
    np.testing.assert_array_equal(acc._buffer._view, 5 + np.arange(64))


def test_zeros_do_not_wait_for_queued_launches(monkeypatch):
    """A new buffer is already zero and no queued launch can use it, so
    ``tack.zeros`` neither fills it nor waits: waiting cost a GPU round trip
    per call, most of a small filter's time on Metal. The ordinary fast path:
    with new arrays filled (TACK_FILL_NEW, debug mode), ``zeros`` overwrites the
    pattern, so that fill is turned off here."""
    from tack.lang import array as array_module
    from tack.runtime import metal

    monkeypatch.setattr(array_module, "_FILL_NEW", array_module._FILL_OFF)

    @tack.kernel
    def dirty(a):
        for i in range(a.shape[0]):
            a[i] = 7

    a = tack.empty((1000,), tack.i32)
    dirty(a)
    waits = []
    monkeypatch.setattr(metal.MetalBackend, "synchronize",
                        lambda self, _real=metal.MetalBackend.synchronize:
                        (waits.append(self), _real(self)))
    z = tack.zeros((1000,), tack.i32)
    assert not waits
    monkeypatch.undo()
    assert not z.numpy().any()
    np.testing.assert_array_equal(a.numpy(), np.full(1000, 7))
    # Other fills still wait, since the array may be in use.
    dirty(a)
    a.fill(3)
    np.testing.assert_array_equal(a.numpy(), np.full(1000, 3))


def test_zeros_are_zero_on_reused_buffers():
    """A new array's contents are unspecified; `tack.zeros` takes a fresh Metal
    buffer as it is (Metal clears it) and fills a reused one (`_BufferPool`).
    Hold it to that where reuse shows -- the same sizes again, after buffers
    the CPU and the GPU dirtied were freed -- and hold the pool to reusing
    them."""
    import gc

    @tack.kernel
    def dirty(a):
        for i in range(a.shape[0]):
            a[i] = 7

    for n in (1, 1000, 1 << 20, 3 << 20):
        for _ in range(5):
            a = tack.zeros((n,), tack.i32)
            assert not a.numpy().any()
            tack.copyto(a, np.full(n, -1, np.int32))
            b = tack.zeros((n,), tack.i32)
            assert not b.numpy().any()
            dirty(b)
            tack.sync()
            del a, b
            gc.collect()
    first = tack.empty((3 << 20,), tack.i32)
    tack.copyto(first, np.full(3 << 20, 5, np.int32))
    held = first._buffer.metal_buffer
    del first
    gc.collect()
    again = tack.empty((3 << 20,), tack.i32)           # the same class: reused
    assert again._buffer.metal_buffer is held




def test_the_pool_keeps_the_latest_buffers():
    """Past its limit the pool lets the oldest buffers go, so the sizes a program
    uses now stay; it once kept the first ones, and a pipeline's earlier
    temporaries left no room for the next filter's (a 20M-cell cell-to-point
    took 46 ms, 21 with the latest kept)."""
    from tack.runtime.metal import _BufferPool

    pool = _BufferPool(10)
    for i, capacity in enumerate((4, 4, 3, 5)):
        pool.give(("buffer", i), capacity)
    assert pool.held == 8
    assert pool.take(4) is None                       # both 4s went, oldest first
    assert pool.take(3) == ("buffer", 2) and pool.take(5) == ("buffer", 3)
    pool.give(("too large", 0), 11)                   # past the limit alone: not kept
    assert pool.held == 0
    assert _BufferPool.capacity(1 << 20) == 1 << 20
    assert _BufferPool.capacity((1 << 20) + 1) == (1 << 20) + (1 << 18)


@tack.kernel
def _churn(src, dst, rounds: tack.i32):
    for i in range(src.shape[0]):
        v = src[i]
        for _ in range(rounds):
            v = (v * 3 + 1) % 1000003
        dst[i] = v


@tack.kernel
def _overwrite(a):
    for i in range(a.shape[0]):
        a[i] = -1


def test_a_dropped_array_goes_back_to_the_pool_before_its_launches_complete():
    """An array dropped while launches that use it are queued gives its MTLBuffer
    back to the pool at once, as CUDA's and HIP's stream-ordered pools give memory
    back (#483): the count drops with it, and the next array of its size takes
    the buffer. The queue keeps them apart: that array's launches run after the
    first array's, and its host access waits for them."""
    import gc

    from tack.runtime import memory_stats

    n, rounds = 1 << 20, 200
    src = tack.array(np.arange(n, dtype=np.int32))
    v = np.arange(n, dtype=np.int64)
    for _ in range(rounds):
        v = (v * 3 + 1) % 1000003
    expected = v.astype(np.int32)
    # Compiled outside: a compiling call's arrays outlive it until the next
    # collection (the IR traversals' cycle, #318), and this test disables it.
    warm = tack.empty((n,), tack.i32)
    _churn(src, warm, 1)
    _overwrite(warm)
    tack.sync()
    del warm
    for host_write in (False, True):
        out = tack.empty((n,), tack.i32)
        tack.sync()
        gc.collect()
        gc.disable()
        try:
            temp = tack.empty((n,), tack.i32)
            held = temp._buffer.metal_buffer
            live = memory_stats.live()
            _churn(src, temp, rounds)              # slow: still queued below
            _churn(temp, out, 0)                   # reads temp after it
            del temp
            assert memory_stats.live() == live - 4 * n
            if host_write:
                again = tack.array(np.full(n, 5, np.int32))   # waits first
            else:
                again = tack.empty((n,), tack.i32)
                _overwrite(again)                  # queued after both
            assert again._buffer.metal_buffer is held
        finally:
            gc.enable()
        np.testing.assert_array_equal(out.numpy(), expected)
        np.testing.assert_array_equal(again.numpy(), np.full(n, 5 if host_write else -1))
        del again


def _slow_launch(n=1 << 18, rounds=100_000, device=None):
    """A launch that runs a while (a few hundred ms), committed but not waited
    for, so the GPU is running it while the test goes on: its output."""
    from tack.runtime.dispatch import get_backend

    src = tack.array(np.arange(n, dtype=np.int32), device=device)
    out = tack.empty((n,), tack.i32, device=device)
    _churn(src, out, 1)                       # compiled before it is timed
    get_backend().synchronize()
    _churn(src, out, rounds)
    get_backend().async_marker()              # commits the open batches, waits for none
    return out


class _Hold:
    """Holds this thread's open command buffer on the GPU until released: it waits
    for a shared event (``encodeWaitForEvent``) before the launches encoded after
    it, so a test tells what waits for them from what does not without timing the
    GPU. Committed by ``commit()``; released on leaving."""

    def __enter__(self):
        from tack.runtime.dispatch import get_backend

        self.backend = get_backend()
        self.backend.synchronize()
        self.event = self.backend._device.newSharedEvent()
        self.command_buffer = self.hold_here()
        return self

    def hold_here(self):
        """Hold the calling thread's open command buffer (opened if need be)."""
        with self.backend._batch_lock:
            command_buffer, _keep = self.backend._open_batch()
            command_buffer.encodeWaitForEvent_value_(self.event, 1)
        return command_buffer

    def commit(self):
        """Commit the held command buffer, with the launches encoded into it."""
        with self.backend._batch_lock:
            queue = self.backend._queue()
            assert queue.open[0] is self.command_buffer
            self.backend._commit_open(queue)

    def held(self):
        return self.command_buffer.status() < 4

    def release(self):
        self.event.setSignaledValue_(1)

    def __exit__(self, *exc):
        self.release()
        self.backend.synchronize()


def _within(target, seconds=10):
    """Run ``target`` on a thread of its own: whether it finished in ``seconds``."""
    import threading

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    return not thread.is_alive()


def _still_waiting(target, seconds=0.3):
    """Start ``target`` on a thread of its own: the thread, if it has not finished
    in ``seconds`` (it waits for something held), else None."""
    import threading

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    return thread if thread.is_alive() else None


def _compiled_pair():
    """An array of 4096 and one to copy into, the copy and overwrite kernels compiled."""
    src = tack.array(np.arange(4096, dtype=np.int32))
    out = tack.empty((4096,), tack.i32)
    _copy_kernel(src, out)
    _overwrite(out)
    tack.sync()
    return src, out


def test_a_host_access_waits_only_for_the_launches_using_its_buffer():
    """A host access waits for the queued launches that use its buffer, not for
    every launch queued: a new array uploaded, read back and filled while a launch
    on other arrays is held does not wait for it (another thread's long launch
    held a renderer's small uploads until it was done); the launch's output waits."""
    _src, out = _compiled_pair()
    got = {}
    with _Hold() as hold:
        _copy_kernel(_src, out)
        hold.commit()
        other = tack.array(np.arange(1000, dtype=np.int32))
        np.testing.assert_array_equal(other.numpy(), np.arange(1000))
        other.fill(7)
        np.testing.assert_array_equal(other.numpy(), np.full(1000, 7))
        assert hold.held()
        reader = _still_waiting(lambda: got.update(out=out.numpy()))
        assert reader is not None, "the output was read while its launch was held"
        hold.release()
        reader.join(30)
    np.testing.assert_array_equal(got["out"], np.arange(4096))


def test_another_threads_arrays_do_not_wait_for_this_ones_launch():
    """As a rendering thread uploads and reads its own arrays while a pipeline
    thread's launch is queued: the second thread's launch and host accesses go
    while this thread's launch is held on the GPU (with one queue, they waited for
    it)."""
    src, out = _compiled_pair()
    got = {}

    def other_thread():
        a = tack.array(np.full(4096, 3.0, np.float32))
        b = tack.empty((4096,), tack.f32)
        _copy_kernel(a, b)                    # a launch of its own, and its read
        got["values"] = b.numpy()

    with _Hold() as hold:
        _copy_kernel(src, out)
        hold.commit()
        assert _within(other_thread), "the other thread waited for the held launch"
        assert hold.held()
        np.testing.assert_array_equal(got["values"], np.full(4096, 3.0, np.float32))
    np.testing.assert_array_equal(out.numpy(), np.arange(4096))


def test_a_launch_on_another_thread_waits_for_the_launches_writing_its_input():
    """Each thread launches on a queue of its own, and two queues are not ordered:
    a launch on one thread that reads what a long launch queued on another wrote
    waits for it first (a pipeline thread's output, drawn by a rendering thread)."""
    import threading

    out = _slow_launch()                          # queued on this thread's queue
    got = {}

    def reader():
        copy = tack.empty(out.shape, tack.i32)
        _copy_kernel(out, copy)                   # on the other thread's queue
        got["copy"] = copy.numpy()

    thread = threading.Thread(target=reader)
    thread.start()
    thread.join()
    np.testing.assert_array_equal(got["copy"], out.numpy())


def test_sync_waits_for_every_threads_launches():
    """``tack.sync()`` waits for the launches every thread queued, not only its own."""
    import threading

    made = {}

    def launcher():
        made["out"] = _slow_launch()              # queued, not waited for

    thread = threading.Thread(target=launcher)
    thread.start()
    thread.join()
    tack.sync()
    from tack.runtime.dispatch import get_backend

    backend = get_backend()
    assert all(q.open is None and not q.committed for q in backend._queues)
    expected = made["out"].numpy()
    assert expected.any()


@tack.kernel
def _copy_kernel(a, b):
    for i in range(a.shape[0]):
        b[i] = a[i]


def test_a_view_and_its_root_wait_for_each_others_launches():
    """A view's binding is its root's MTLBuffer: a launch writing through a view is
    waited for by a read of the root, and one writing the root by a read of a view."""
    whole = tack.zeros((1 << 16,), tack.i32)
    part = whole[100:200]
    _overwrite(part)
    expected = np.zeros(1 << 16, np.int32)
    expected[100:200] = -1
    np.testing.assert_array_equal(whole.numpy(), expected)
    _overwrite(whole)
    np.testing.assert_array_equal(whole[5000:5010].numpy(), np.full(10, -1))


def test_which_buffers_a_queued_launch_lets_go():
    """A queued launch keeps only the MTLBuffer of an array from its own backend's
    pool, not handed outside Tack; anything else it keeps whole: another
    backend's (its queue is not ordered with this one), shared memory, and
    buffers too small for the pool."""
    from tack.runtime import dispatch, metal

    backend = dispatch.get_backend()
    other = metal.MetalBackend()
    pooled = tack.empty((1 << 20,), tack.i32)
    small = tack.empty((16,), tack.i32)
    shared = tack.empty((1 << 20,), tack.i32)
    shared._buffer.share()
    view = pooled[10:100]
    assert metal._reusable_while_queued(pooled._buffer, backend)
    assert metal._reusable_while_queued(view._buffer, backend)
    assert not metal._reusable_while_queued(pooled._buffer, other)
    assert not metal._reusable_while_queued(small._buffer, backend)
    assert not metal._reusable_while_queued(shared._buffer, backend)
    scalars = metal._Uniforms(backend._device, tack.i32, [(None, 0, 0)], [3])
    assert not metal._reusable_while_queued(scalars, backend)


def test_a_launch_and_a_read_each_time_keep_the_queue_bounded():
    """A loop that launches and reads one buffer each time commits every batch
    early, before it reaches ``_BATCH`` launches: the command buffers that have
    completed are dropped, with what they kept alive, rather than piling up until
    the next ``tack.sync()``."""
    from tack.runtime.dispatch import get_backend

    backend = get_backend()
    a = tack.array(np.arange(4096, dtype=np.int32))
    b = tack.empty((4096,), tack.i32)
    for _ in range(100):
        _copy_kernel(a, b)
        np.testing.assert_array_equal(b.numpy(), np.arange(4096))
    assert len(backend._committed) <= 1
    assert sum(len(keep) for _, keep in backend._committed) <= 4


class _FakeCommandBuffer:
    """A finished command buffer, failed when given an error."""

    def __init__(self, error=None):
        self._error = error

    def status(self):
        return 5 if self._error else 4

    def error(self):
        return self._error

    def waitUntilCompleted(self):
        pass


class _FakeBackend:
    def __init__(self):
        import threading

        self._batch_lock = threading.RLock()


def _fake_queue():
    import threading

    from tack.runtime import metal

    return metal._Queue(_FakeBackend(), None, threading.current_thread())


def _queue_use(queue, buffer, command_buffer):
    from tack.runtime import metal

    metal._opened(command_buffer, queue)
    metal._used(buffer, queue, command_buffer)
    queue.committed.append((command_buffer, []))


def test_a_read_raises_the_failure_of_an_earlier_launch_using_its_buffer():
    """The latest command buffer that used a buffer succeeded, an earlier one
    failed: a host access of the buffer raises the earlier one's error (once),
    rather than return what it left; so does one whose failed command buffer was
    dropped from its queue without a wait."""
    from tack.runtime import metal

    queue = _fake_queue()
    buffer = bytearray(1)                     # stands for an MTLBuffer
    _queue_use(queue, buffer, _FakeCommandBuffer("first failed"))
    _queue_use(queue, buffer, _FakeCommandBuffer())
    with pytest.raises(RuntimeError, match="first failed"):
        metal._wait_for(buffer)
    metal._wait_for(buffer)                   # raised once
    assert not queue.committed

    _queue_use(queue, buffer, _FakeCommandBuffer("dropped unwaited"))
    with queue.backend._batch_lock:
        metal._retire_completed(queue)
    assert not queue.committed
    with pytest.raises(RuntimeError, match="dropped unwaited"):
        metal._wait_for(buffer)


def test_sync_raises_a_failure_no_read_raised():
    """A failed launch whose buffers nobody reads is raised by the next
    synchronize of its backend, though its command buffer was dropped unwaited."""
    from tack.runtime import metal

    queue = _fake_queue()
    buffer = bytearray(1)
    _queue_use(queue, buffer, _FakeCommandBuffer("nobody read it"))
    with queue.backend._batch_lock:
        metal._retire_completed(queue)
    with pytest.raises(RuntimeError, match="nobody read it"):
        metal._report_unreported(lambda _cb, q: q.backend is queue.backend)
    metal._report_unreported(lambda _cb, q: q.backend is queue.backend)   # raised once
    metal._forget_failure(buffer)


def test_a_launch_waiting_for_another_queue_holds_no_lock(monkeypatch):
    """A launch that waits for another thread's held launch (it reads that one's
    output) waits outside the backend's lock: a third thread's launch and read of
    its own arrays go meanwhile, and the waiting launch then reads what the held
    one wrote."""
    import threading

    from tack.runtime import metal

    src, out = _compiled_pair()
    waiting = threading.Event()
    real = metal._wait_for

    def noted(*args, **kwargs):
        if threading.current_thread().name == "reader":
            waiting.set()
        return real(*args, **kwargs)

    monkeypatch.setattr(metal, "_wait_for", noted)
    got = {}

    def reader():
        copy = tack.empty(out.shape, tack.i32)
        _copy_kernel(out, copy)                   # waits for the held launch
        got["copy"] = copy.numpy()

    def third():
        a = tack.array(np.full(4096, 2, np.int32))
        b = tack.empty((4096,), tack.i32)
        _copy_kernel(a, b)
        got["third"] = b.numpy()

    with _Hold() as hold:
        _copy_kernel(src, out)
        hold.commit()
        waiter = threading.Thread(target=reader, name="reader", daemon=True)
        waiter.start()
        assert waiting.wait(30)
        assert _within(third), "the third thread waited behind the reader's wait"
        assert hold.held() and waiter.is_alive()
        np.testing.assert_array_equal(got["third"], np.full(4096, 2))
        hold.release()
        waiter.join(30)
    np.testing.assert_array_equal(got["copy"], np.arange(4096))


def test_two_backends_launching_on_each_others_buffers_do_not_deadlock():
    """Backend A's queue writes x and B's writes y; at once, a thread launches on A
    reading y and another on B reading x. Each waits for the other backend's
    queue, holding no lock, so neither waits for the other's lock. (The launches
    are short: two long ones at once on two queues hog the GPU, and macOS fails
    them as "Impacting Interactivity". The deadlock was over the locks, which a
    queued launch's entry made each thread take, however long it ran.)"""
    import threading

    from tack.runtime import dispatch, metal

    a = dispatch.as_device(dispatch.get_backend())
    b = dispatch.as_device(metal.MetalBackend())
    for _ in range(3):
        with a:
            x = _slow_launch(rounds=5_000, device=a)
        with b:
            y = _slow_launch(rounds=5_000, device=b)
        barrier = threading.Barrier(2)
        got = {}

        def copy_on(device, source, name, barrier=barrier, got=got):
            with device:
                into = tack.empty(source.shape, tack.i32, device=device)
                barrier.wait()
                _copy_kernel(source, into)
                got[name] = into.numpy()

        threads = [threading.Thread(target=copy_on, args=(a, y, "y"), daemon=True),
                   threading.Thread(target=copy_on, args=(b, x, "x"), daemon=True)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert not any(thread.is_alive() for thread in threads), "deadlocked"
        np.testing.assert_array_equal(got["x"], x.numpy())
        np.testing.assert_array_equal(got["y"], y.numpy())
    b.synchronize()


@tack.kernel
def _add_one(x):
    for i in range(x.shape[0]):
        x[i] = x[i] + 1


def test_two_backends_cannot_both_take_a_buffer(monkeypatch):
    """A launch on backend A and one on backend B writing one buffer: A's checks for
    other queues' launches on it and pauses before encoding; B's check comes after
    A's launch is registered, and finds it (each saw the other not yet registered,
    and both encoded on their own queues, unordered), so the two adds both land."""
    import threading
    import time

    from tack.runtime import dispatch, metal

    a = dispatch.as_device(dispatch.get_backend())
    b = dispatch.as_device(metal.MetalBackend())
    shared = tack.zeros((4096,), tack.i32, device=a)
    shared.numpy()
    checked, go = threading.Event(), threading.Event()
    seen = {}
    real = metal._used_elsewhere

    def paused(buffers, queue):
        found = real(buffers, queue)
        name = threading.current_thread().name
        if name == "first" and "first" not in seen:
            seen["first"] = found
            checked.set()
            go.wait(5)
        elif name == "second":
            seen.setdefault("second", found)
        return found

    monkeypatch.setattr(metal, "_used_elsewhere", paused)

    def launch(device):
        with device:
            _add_one(shared)

    first = threading.Thread(target=launch, args=(a,), name="first")
    second = threading.Thread(target=launch, args=(b,), name="second")
    first.start()
    assert checked.wait(5)
    second.start()
    time.sleep(0.3)                    # the second launches while the first is paused
    go.set()
    first.join(10)
    second.join(10)
    assert seen["first"] == []
    assert len(seen["second"]) == 1, "the second backend's launch saw the buffer free"
    np.testing.assert_array_equal(shared.numpy(), np.full(4096, 2))
    b.synchronize()


def test_sync_async_raises_an_earlier_failure():
    """A failed command buffer, then a successful one using the same buffer, on one
    queue: ``sync_async``'s marker raises the first's error (it waited for each
    queue's last alone, which took the failure for done)."""
    import threading

    from tack.runtime import dispatch, metal

    backend = dispatch.get_backend()
    queue = metal._Queue(backend, None, threading.current_thread())
    buffer = bytearray(1)
    with backend._batch_lock:
        backend._queues.append(queue)
    try:
        _queue_use(queue, buffer, _FakeCommandBuffer("the first failed"))
        _queue_use(queue, buffer, _FakeCommandBuffer())
        marker = backend.async_marker()
        with pytest.raises(RuntimeError, match="the first failed"):
            marker.wait()
    finally:
        with backend._batch_lock:
            backend._queues.remove(queue)
        metal._forget_failure(buffer)


def test_a_pooled_buffers_next_array_does_not_raise_the_last_ones_failure():
    """An array's launch failed, the array died and its 4 MiB buffer went back to
    the pool before the failure was found: ``tack.sync()`` raises it, and the next
    array the pool gives that buffer does not (its first fill raised it again)."""
    import threading

    from tack.runtime import dispatch, metal

    backend = dispatch.get_backend()
    backend.synchronize()
    old = tack.empty((1 << 20,), tack.f32)
    metal_buffer = old._buffer.metal_buffer
    queue = metal._Queue(backend, None, threading.current_thread())
    with backend._batch_lock:
        backend._queues.append(queue)
    try:
        failed = _FakeCommandBuffer("the old array's launch failed")
        metal._opened(failed, queue)
        metal._used(metal_buffer, queue, failed, old._buffer._generation)
        queue.committed.append((failed, []))
        del old                                   # back to the pool, unwaited
        with pytest.raises(RuntimeError, match="old array's launch failed"):
            backend.synchronize()
        new = tack.empty((1 << 20,), tack.f32)
        assert new._buffer.metal_buffer is metal_buffer
        new.fill(1.0)
        assert new.numpy()[0] == 1.0
    finally:
        with backend._batch_lock:
            backend._queues.remove(queue)


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("waited", [False, True])
def test_threads_that_end_leave_nothing_queued(retained, waited):
    """Sixteen threads each launch once and end, their `Thread` objects dropped or
    kept, ``sync_async`` awaited after each or not: their queues' batches are
    committed once another thread opens a batch, and dropped with their queues once
    done (each stayed open for good, with what it kept alive)."""
    import asyncio
    import threading

    from tack.runtime import dispatch

    backend = dispatch.get_backend()
    backend.synchronize()
    kept = []

    def work():
        a = tack.array(np.arange(1024, dtype=np.int32))
        b = tack.empty((1024,), tack.i32)
        _copy_kernel(a, b)

    for _ in range(16):
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        if waited:
            asyncio.run(tack.sync_async())
        if retained:
            kept.append(thread)
    x = tack.array(np.arange(16, dtype=np.int32))
    y = tack.empty((16,), tack.i32)
    _copy_kernel(x, y)
    y.numpy()                                     # commits this thread's batch
    _copy_kernel(x, y)                            # and opens another

    def ended():
        with backend._batch_lock:
            return [queue for queue in backend._queues
                    if queue.thread() is None or not queue.thread().is_alive()]

    # Committed: the GPU may still be running the last, which stays queued till done.
    assert not [queue for queue in ended() if queue.open is not None]
    backend.synchronize()
    assert not ended(), f"{len(ended())} queues of ended threads kept"
    np.testing.assert_array_equal(y.numpy(), np.arange(16))


def test_a_reduction_waits_for_another_backends_write_into_its_array():
    """Backend B queues a write of 32 ones into backend A's array: A's sum waits for
    it (it waited for A's launches alone, and gave 0)."""
    from tack.runtime import dispatch, metal

    a = dispatch.as_device(dispatch.get_backend())
    b = dispatch.as_device(metal.MetalBackend())
    values = tack.zeros((32,), tack.f32, device=a)
    values.numpy()
    with b:
        _add_one(values)
    assert values.sum() == 32.0
    b.synchronize()


def test_a_write_on_another_queue_waits_for_a_reduction_reading_its_array():
    """A reduction is registered as a launch is: a write into its array queued on
    another thread while the reduction is held on the GPU waits for it, so the sum
    is of what the array held (one on the backend's own queue, unregistered, let
    the write of 32 ones and its read go, then summed them: 32 for 0)."""
    import threading
    import time

    from tack.runtime import metal

    values = tack.zeros((32,), tack.f32)
    _add_one(values)                              # compiled
    values.fill(0.0)
    tack.sync()
    got = {}

    def write():
        _add_one(values)
        got["after"] = values.numpy()

    with _Hold() as hold:
        hold.commit()                             # this thread's: nothing on it

        def held_sum():
            hold.hold_here()                      # this thread's batch, before the sum
            got["sum"] = values.sum()

        summing = threading.Thread(target=held_sum, daemon=True)
        summing.start()
        deadline = time.monotonic() + 5          # held long, macOS fails the GPU work
        while metal._in_use(values._buffer.metal_buffer) is None:
            assert time.monotonic() < deadline, "the reduction was not registered"
            time.sleep(0.01)
        writer = _still_waiting(write)
        assert writer is not None, "the write went before the reduction reading it"
        hold.release()
        summing.join(30)
        writer.join(30)
    assert got["sum"] == 0.0
    np.testing.assert_array_equal(got["after"], np.ones(32, np.float32))


_FINALIZER_SCRIPT = """
import threading

import tack
from tack.runtime import dispatch, metal

tack.set_default_device("metal")
backend = dispatch.get_backend()
array = tack.empty((1 << 20,), tack.f32)
small = tack.empty((16,), tack.f32)
held = array._buffer.metal_buffer
done = threading.Event()


def die_inside_the_locks():
    global array, small
    with metal._uses_lock, backend._pool._lock:
        del array, small                          # finalized here, holding both
    done.set()


thread = threading.Thread(target=die_inside_the_locks, daemon=True)
thread.start()
thread.join(20)
assert done.is_set(), "an array's finalizer took a lock its thread held"
again = tack.empty((1 << 20,), tack.f32)
assert again._buffer.metal_buffer is held, "the buffer did not go back to the pool"
print("ok")
"""


def test_an_array_dying_inside_the_tracking_locks_does_not_deadlock(tmp_path):
    """A collection may finalize an array anywhere, so also on a thread holding
    ``_uses_lock`` or a pool's lock (a cycle of arrays collected in
    `_used_elsewhere` hung its thread): the finalizer takes neither, and leaves
    its cleanup to the next Tack call, whose allocation takes the buffer back from
    the pool. In a process of its own, which a deadlock would hold."""
    import os
    import subprocess
    import sys

    script = tmp_path / "finalizer.py"
    script.write_text(_FINALIZER_SCRIPT)
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                            timeout=120, env={**os.environ, "TACK_CACHE": "off"})
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


def test_a_marker_does_not_take_another_backends_failure():
    """A ``sync_async`` marker holds the failed command buffers it covers, not their
    ids: one raised by another wait and dropped left its id free for another
    backend's next failure, which the marker then raised in its place (in 19 runs
    of 20, where CPython gave the id out again), and that backend never did. Held,
    the id cannot come back; the other backend's failure is its own to raise."""
    import gc
    import threading
    import weakref

    from tack.runtime import dispatch, metal

    backend = dispatch.get_backend()
    backend.synchronize()
    mine = metal._Queue(backend, None, threading.current_thread())
    with backend._batch_lock:
        backend._queues.append(mine)
    buffer, other_buffer = bytearray(1), bytearray(1)
    theirs = _fake_queue()
    try:
        failed = _FakeCommandBuffer("mine failed")
        _queue_use(mine, buffer, failed)
        with backend._batch_lock:
            metal._retire_completed(mine)
        marker = backend.async_marker()
        with pytest.raises(RuntimeError, match="mine failed"):
            metal._report_unreported(lambda _cb, queue: queue is mine)
        metal._forget_failure(buffer)
        held = weakref.ref(failed)
        del failed
        gc.collect()
        assert held() is not None, "the marker let its failed command buffer go"
        _queue_use(theirs, other_buffer, _FakeCommandBuffer("theirs failed"))
        with theirs.backend._batch_lock:
            metal._retire_completed(theirs)
        marker.wait()
        with pytest.raises(RuntimeError, match="theirs failed"):
            metal._report_unreported(lambda _cb, queue: queue is theirs)
        del marker
        gc.collect()
        assert held() is None
    finally:
        with backend._batch_lock:
            backend._queues.remove(mine)
        metal._forget_failure(other_buffer)


def test_an_imported_buffers_failures_go_with_it():
    """A wrapped MTLBuffer (``wrap_ptr``) has a generation of its own: a failure of a
    launch that used it is forgotten with the wrapper (with generation 0, it was
    kept, and the MTLBuffer with it, for good), and its backend's synchronize
    still raises it."""
    import gc
    import threading

    from tack.runtime import dispatch, metal

    backend = dispatch.get_backend()
    backend.synchronize()
    metal_buffer = backend._device.newBufferWithLength_options_(4 << 20, 0)
    wrapped = backend.wrap_ptr(metal_buffer, tack.f32, (1 << 20,))
    generation = wrapped._generation
    assert generation != 0 and generation in metal._live
    queue = metal._Queue(backend, None, threading.current_thread())
    with backend._batch_lock:
        backend._queues.append(queue)
    try:
        failed = _FakeCommandBuffer("the import's launch failed")
        metal._opened(failed, queue)
        metal._used(metal_buffer, queue, failed, generation)
        queue.committed.append((failed, []))
        with backend._batch_lock:
            metal._retire_completed(queue)
        assert (id(metal_buffer), generation) in metal._failed
        del wrapped, failed
        gc.collect()
        with pytest.raises(RuntimeError, match="import's launch failed"):
            backend.synchronize()
        assert not [key for key in metal._failed if key[1] == generation]
        assert generation not in metal._live
    finally:
        with backend._batch_lock:
            backend._queues.remove(queue)


class _ReportsAnError:
    """A real command buffer whose completion reports ``error``: a launch's
    failure on real queues, without making the GPU fail."""

    def __init__(self, real, error):
        self._real, self._error = real, error

    def __getattr__(self, name):
        return getattr(self._real, name)

    def error(self):
        return self._error


class _QueueOfFailures:
    """A real command queue whose command buffers report ``error`` (`_ReportsAnError`)."""

    def __init__(self, real, error):
        self._real, self._error = real, error

    def commandBuffer(self):
        return _ReportsAnError(self._real.commandBuffer(), self._error)


def _failing_here(monkeypatch, error):
    """Make this thread's launches report ``error`` when they complete."""
    from tack.runtime.dispatch import get_backend

    backend = get_backend()
    backend.synchronize()
    queue = backend._queue()
    monkeypatch.setattr(queue, "command_queue", _QueueOfFailures(queue.command_queue, error))
    return backend


def test_a_reduction_raises_a_finished_unretired_failure_on_another_queue():
    """A launch on another queue that wrote the array failed and finished, but was
    not yet retired: the sum raises its error (it skipped launches that had
    finished, returned a value, and the next read raised the error instead)."""
    import threading

    from tack.runtime import dispatch, metal

    backend = dispatch.get_backend()
    values = tack.zeros((32,), tack.f32)
    values.numpy()
    theirs = metal._Queue(backend, None, threading.current_thread())
    with backend._batch_lock:
        backend._queues.append(theirs)
    try:
        failed = _FakeCommandBuffer("the producer failed")
        metal._opened(failed, theirs)
        metal._used(values._buffer.metal_buffer, theirs, failed, values._buffer._generation)
        theirs.committed.append((failed, []))
        with pytest.raises(RuntimeError, match="the producer failed"):
            values.sum()
        values.numpy()                            # raised once
    finally:
        with backend._batch_lock:
            backend._queues.remove(theirs)


def test_a_reduction_raises_its_own_failure(monkeypatch):
    """The reduction's command buffer failed, and a read of the array on another
    thread took the failure recorded for it before the reduction reported: the
    reduction raises its own error rather than return what the failed command
    left."""
    from tack.runtime import metal

    values = tack.ones((32,), tack.f32)
    values.numpy()
    backend = _failing_here(monkeypatch, "the reduction failed")
    real = metal._report

    def taken_meanwhile(metal_buffer, generation=0):
        try:
            real(metal_buffer, generation)        # another thread's read raises it
        except RuntimeError:
            pass

    monkeypatch.setattr(metal, "_report", taken_meanwhile)
    with pytest.raises(RuntimeError, match="the reduction failed"):
        values.sum()
    monkeypatch.undo()
    backend.synchronize()                         # raised: nothing left to raise


def test_failed_launches_do_not_keep_their_scalars():
    """A launch's packed scalars (`_Uniforms`) are not tracked as an array's: four
    failed launches with scalars kept their command buffers, through generation 0,
    after their arrays were dropped and the backend synchronized."""
    import gc
    import weakref

    from tack.runtime import metal

    acc = tack.zeros((1024,), tack.i32)
    _add_into(acc, 1)                             # compiled
    acc.numpy()
    monkeypatch = pytest.MonkeyPatch()
    try:
        backend = _failing_here(monkeypatch, "a launch with scalars failed")
        made = []
        real = metal._opened

        def noted(command_buffer, queue):
            made.append(weakref.ref(command_buffer))
            return real(command_buffer, queue)

        monkeypatch.setattr(metal, "_opened", noted)
        for k in range(4):
            _add_into(acc, k)
            with backend._batch_lock:
                backend._commit_open(backend._queue())
        with pytest.raises(RuntimeError, match="a launch with scalars failed"):
            backend.synchronize()
    finally:
        monkeypatch.undo()
    del acc
    backend.synchronize()
    backend.release_memory()
    gc.collect()
    assert len(made) == 4
    assert not [ref for ref in made if ref() is not None], "failed command buffers kept"
