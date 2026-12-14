# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The memory Tack's own arrays hold, counted per device, with a peak (private).

Every array Tack makes is counted where it is allocated (`tack.empty`'s
``_allocate`` and ``_empty_for_mpi``, which every backend's ``allocate_array``
goes through), and its bytes are given back when its buffer is collected. So
the CPU, Metal, CUDA, HIP, Level Zero and Warp are counted alike, which the
process's allocator statistics (the CPU only) and the drivers (behind CUDA's
pool, HIP's buffer cache and Metal's pool) cannot do. What is counted:

- the bytes an array asked for (``DeviceBuffer.nbytes``), not what a pool
  rounded them up to;
- memory from outside (``wrap_ptr``, ``array_from_ptr``, a DLPack or NumPy
  import without a copy) is not Tack's, and is not counted;
- a view shares its array's buffer, and is counted once, with the buffer: the
  memory is held while any view of it is;
- a block a backend's cache hands to a new array is counted while that array
  holds it, not while it waits in the cache (``release_memory`` empties the
  caches);
- the few bytes of a compiled kernel's scalar packs are not counted;
- a texture's hardware image (``create_texture_image``: CUDA, Metal, HIP and
  Level Zero where they sample in hardware) is not counted; a texture sampled
  in software keeps an f32 array, which is.

The count is per backend, not per memory: a device made with options
(``tack.device("cpu", num_threads=2)``) is a backend of its own, so its arrays
are on its count and not the default CPU device's, though both use the same
memory. Ask the device the arrays were made on.

The count is always on: there is no switch. Counting an allocation is a weak
reference with a callback, a dict entry and a locked add, about 0.7 us, beside
about 5.6 us for the smallest ``tack.empty`` on the CPU (an M1 Max), and a
switch would leave the arrays made before it was turned on uncounted.

`reset_peak` makes the peak what is live, so a test measures one call:
``reset_peak(d); start = live(d); f(); peak(d) - start``. Each function takes a
`tack.Device`, a spec (``"cuda:1"``), a backend, or None for the default
device. The cut filters' memory plan (``docs/design/plans/cut-filters-memory.md``,
D1) is why it exists; spilling to host memory under a budget (#387) will read
it too.
"""

import contextlib
import threading
import weakref
from typing import NamedTuple

# A backend's count, kept while the backend lives. What a buffer gives back is
# held with its weak reference, the count and not the backend, so a buffer
# never keeps its backend alive here.
_counts = weakref.WeakKeyDictionary()
# Each counted buffer's weak reference: (count, bytes). A weak reference with a
# callback costs a third of `weakref.finalize` (0.2 against 0.8 us), and every
# array pays it.
_held = {}
# Reentrant: a buffer's finalizer can run inside a count's update, when the
# update's allocation sets off the garbage collector.
_lock = threading.RLock()


class _Count:
    __slots__ = ("copies", "live", "peak")

    def __init__(self):
        self.live = 0
        self.peak = 0
        self.copies = 0         # the part of `live` that copies other devices' arrays


def _count_of(backend):
    count = _counts.get(backend)
    if count is None:
        with _lock:
            count = _counts.setdefault(backend, _Count())
    return count


def _released(ref):
    # The pop is outside the lock, as `counted`'s insert is: one dict operation,
    # atomic under the GIL, each reference popped once. Free-threaded Python would
    # need both inside it.
    count, nbytes, copy = _held.pop(ref)
    with _lock:
        count.live -= nbytes
        if copy:
            count.copies -= nbytes


def counted(backend, buffer, copy=False):
    """``buffer``, just allocated on ``backend``, added to the backend's count until
    it is collected; with ``copy``, to its copies too (a copy of an array whose
    home is another device, `tack.Array.on`)."""
    nbytes = int(buffer.nbytes)
    count = _count_of(backend)
    with _lock:
        count.live += nbytes
        if copy:
            count.copies += nbytes
        if count.live > count.peak:
            count.peak = count.live
    _held[weakref.ref(buffer, _released)] = (count, nbytes, bool(copy))
    return buffer


def _backend(device):
    from tack.lang.array import _target

    return _target(device)


def live(device=None) -> int:
    """The bytes Tack's arrays hold on ``device`` now."""
    return _count_of(_backend(device)).live


def peak(device=None) -> int:
    """The most bytes Tack's arrays have held on ``device`` at once since it was
    first used or `reset_peak` was called."""
    return _count_of(_backend(device)).peak


def reset_peak(device=None) -> int:
    """Make ``device``'s peak what is live now, and return it."""
    count = _count_of(_backend(device))
    with _lock:
        count.peak = count.live
        return count.peak


class MemoryInfo(NamedTuple):
    """What `tack.memory_info` reports for one device, in bytes.

    Attributes
    ----------
    live : int
        Tack's live arrays on the device, the arrays whose home it is and the
        copies made there of other devices' arrays (`Array.on`), each counted for
        the bytes it asked for, a view with its array.
    peak : int
        The most ``live`` has been since the device was first used or
        `reset_peak_memory`.
    copies : int
        The part of ``live`` that is copies.
    cached : int
        Memory Tack's caches keep for reuse, not in ``live`` (HIP's buffer cache,
        Metal's pool, what CUDA's pool reserves beyond its use).
    device_free, device_total : int or None
        The driver's answer, ``None`` where it has none.
    integrated : bool
        Whether the device's memory is the host's (Apple silicon, an integrated
        GPU).
    """

    live: int
    peak: int
    copies: int
    cached: int
    device_free: int | None
    device_total: int | None
    integrated: bool


def memory_info(device=None) -> MemoryInfo:
    """Gives the memory Tack's arrays hold on a device.

    Memory from outside is not counted (``wrap_ptr``, ``array_from_ptr``, an
    import without a copy), nor a compiled kernel's scalar packs or a texture's
    hardware image. The count is per device: an array made on a device made with
    options (``tack.device("cpu", num_threads=2)``) is on that device's count.

    Parameters
    ----------
    device : str or tack.Device, optional
        A ``tack.Device``, a spec such as ``"cuda:1"``, or None for the default
        device.

    Returns
    -------
    MemoryInfo
        The live arrays, their peak and copies, the caches, and what the driver
        says is free.
    """
    backend = _backend(device)
    count = _count_of(backend)
    with _lock:
        live, peak, copies = count.live, count.peak, count.copies
    try:
        cached = int(backend.memory_cached())
    except Exception:
        cached = 0
    try:
        free, total = backend.device_memory()
    except Exception:
        free = total = None
    return MemoryInfo(live, peak, copies, cached, free, total,
                      bool(getattr(backend, "integrated", False)))


def reset_peak_memory(device=None) -> int:
    """Makes a device's peak what is live now.

    Parameters
    ----------
    device : str or tack.Device, optional
        The device, or None for the default device.

    Returns
    -------
    int
        The bytes live now, the new peak.
    """
    return reset_peak(device)


class _Peak:
    """`memory_peak`'s record: ``bytes``, the most the block's arrays held at once
    above what was live when it began (``None`` until it ends)."""

    __slots__ = ("bytes", "device")

    def __init__(self, device):
        self.device = device
        self.bytes = None

    def __repr__(self):
        return f"memory_peak(bytes={self.bytes})"


@contextlib.contextmanager
def memory_peak(device=None):
    """Measures a block's peak memory on a device.

    ``with tack.memory_peak() as peak: ...``, then ``peak.bytes`` is the most
    Tack's arrays held there at once during the block, above what was live when
    it began. It resets the device's peak (`reset_peak_memory`) as it begins, so
    blocks inside it measure their own and leave it the larger of the two.

    Parameters
    ----------
    device : str or tack.Device, optional
        The device, or None for the default device.

    Yields
    ------
    object
        A record whose ``bytes`` is set when the block ends.
    """
    backend = _backend(device)
    record = _Peak(backend)
    count = _count_of(backend)
    with _lock:
        before_peak, start = count.peak, count.live
        count.peak = count.live
    try:
        yield record
    finally:
        with _lock:
            record.bytes = count.peak - start
            count.peak = max(count.peak, before_peak)
