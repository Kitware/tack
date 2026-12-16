# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack Metal compute backend — compiles kernels to MSL and dispatches on GPU.

Pipeline:
    Tack IR → MSL (via msl_gen.py) → Metal compute pipeline

Array pointers are encoded in one argument buffer to permit overlapping storage.
The parallel loop range is dispatched as a 1D grid of threads.

On Apple Silicon, Metal shared buffers live in unified memory accessible by both
CPU and GPU.  Arrays are backed directly by Metal buffer memory — no per-dispatch
copies are needed.

Launches are queued, not waited for: each is encoded into the backend's open
command buffer, committed every ``_BATCH`` launches, with at most
``_IN_FLIGHT`` committed ones outstanding. The host waits
(``MetalBackend.synchronize``) only when it touches array memory -- every
``MetalBuffer`` method that reads or writes it, DLPack export, reductions,
texture uploads -- or when ``tack.sync()`` asks. Waiting after every launch
cost about 0.3 ms each, most of a small filter's time. Each queued launch
therefore owns what it reads: its own argument buffer and its own copy of
its packed scalars, and references to its arrays' MTLBuffers until it
completes. An array of the backend's pool may be dropped meanwhile: its
MTLBuffer goes back to the pool at the next Tack call (`_bury`) and a later
array may take it, as a
stream-ordered pool hands memory out again on CUDA and HIP
(`_reusable_while_queued`).
"""

import atexit
import itertools
import math
import mmap
import threading
import weakref
from collections import OrderedDict, deque

import numpy as np

from tack.codegen.reductions import array_reduction_source
from tack.lang import ir
from tack.lang.array import DeviceBuffer, ExportedMemory
from tack.lang.parallel_dims import launch_geometry
from tack.lang.types import ScalarType, f32, i8, i16, i32, i64, u8, u16, u32, u64
from tack.lang.workgroup_participation import (
    WORKGROUP_SIZE,
    check_workgroup_launch,
    requires_full_workgroups,
)
from tack.runtime.backend import DeviceMemoryError
from tack.runtime.gpu_backend import GPUBackend, _no_guard
from tack.runtime.kernel_utils import (
    new_kernel_cache,
)
from tack.runtime.reductions import REDUCTION_IDENTITIES, empty_reduction, reduce_numpy

_METAL_SUPPORTED_DTYPES = frozenset({i8, u8, i16, u16, i32, u32, i64, u64, f32})
from tack.codegen.identifiers import kernel_entry_name
from tack.codegen.msl_gen import generate_msl_source

try:
    import Metal  # pyobjc-framework-Metal
except ImportError:
    Metal = None

# The Metal protocol methods named new... return an object the caller owns,
# but pyobjc-framework-Metal (checked at 12.1) describes them without
# "already_retained", so PyObjC retains the result once more and releases
# only that retain when the Python object dies. Every buffer, texture,
# library and pipeline Tack made was never freed: a filter's temporaries
# reached 150 GB over a benchmark run. These are pyobjc's own entries with
# the ownership added; registering them before the first call is correct
# whether or not a later pyobjc fixes its metadata.
_OWNED_RESULTS = {
    b"newCommandQueue": {},
    b"newBufferWithLength:options:": {2: {"type": b"Q"}, 3: {"type": b"Q"}},
    b"newBufferWithBytes:length:options:": {
        2: {"type": b"^v", "type_modifier": b"n", "c_array_length_in_arg": 3},
        3: {"type": b"Q"}, 4: {"type": b"Q"}},
    b"newTextureWithDescriptor:": {2: {"type": b"@"}},
    b"newLibraryWithSource:options:error:": {
        2: {"type": b"@"}, 3: {"type": b"@"}, 4: {"type": b"^@", "type_modifier": b"o"}},
    b"newFunctionWithName:": {2: {"type": b"@"}},
    b"newComputePipelineStateWithFunction:error:": {
        2: {"type": b"@"}, 3: {"type": b"^@", "type_modifier": b"o"}},
    b"newArgumentEncoderWithBufferIndex:": {2: {"type": b"Q"}},
    # pyobjc passes a buffer object's own memory for its pointer (no copy); the
    # deallocator is None (the memory's owner keeps it, see _wrap_host).
    b"newBufferWithBytesNoCopy:length:options:deallocator:": {
        2: {"type": b"n^v", "c_array_length_in_arg": 3, "null_accepted": True},
        3: {"type": b"Q"}, 4: {"type": b"Q"}, 5: {"type": b"@?", "null_accepted": True}},
}

if Metal is not None:
    import objc

    for _selector, _arguments in _OWNED_RESULTS.items():
        _metadata = {"required": True, "retval": {"type": b"@", "already_retained": True}}
        if _arguments:
            _metadata["arguments"] = _arguments
        objc.registerMetaDataForSelector(b"NSObject", _selector, _metadata)

# Kernels read their index from a `uint` [[thread_position_in_grid]], so one
# dispatch can index 2^32 threads; past that the position would wrap.
_MAX_LAUNCH = 2**32

# Every live Metal backend. There is one Metal device, but a backend can be
# made beside it (directly, as tests do), and a buffer's host access has to
# wait for whichever backend may be using it, not only the one it was made
# with. Holding the buffer to its first backend's queue once let mpm128's
# host write gravity while launches queued on a second backend still had
# to read the old value.
_backends = weakref.WeakSet()


def _synchronize_all():
    """Wait for the launches queued on every live Metal backend."""
    for backend in list(_backends):
        backend.synchronize()


atexit.register(_synchronize_all)


# The command buffers whose launches use each MTLBuffer: by the buffer's id, the
# latest one on each queue (`_Queue`: a thread's on a backend) that encoded a
# launch using it (open or committed; one queue runs its command buffers in the
# order they were committed, but two queues are not ordered with each other). A
# host access of a buffer waits for those alone (`_wait_for`), and for what its
# queue committed before them, not for every launch queued (`_synchronize_all`): a
# thread's small upload no longer waits for another thread's long launches, and a
# buffer no launch has used waits for nothing. Kept by MTLBuffer, not by
# `MetalBuffer`: a view's binding is its root's buffer, and a buffer back in the
# pool may still be used by launches queued for the array that had it (#483), which
# a host access of the next array given it must wait for.
#
# ``_uses_of`` (command buffer id -> its queue and every MTLBuffer its launches
# used, not only those it is the latest for) lets the entries go once the command
# buffer has completed (`_waited`), and says which buffers a failed one may have
# left wrong: each is recorded in ``_failed`` until a host access of it raises the
# error (`_report`), so a read never returns what a failed launch made, though a
# later command buffer that used the buffer succeeded. ``_unreported`` holds the
# failed command buffers no host access has raised for yet, which the next
# `synchronize` of their backend raises; a failure is never lost when its command
# buffer is dropped from its queue unwaited (`_retire_completed`).
#
# Dependencies are kept by MTLBuffer, so a pooled buffer's next array waits for its
# last one's launches; failures by allocation too, the *generation* of the array
# whose launch used it (`MetalBuffer._generation`, its views sharing it): a failure
# of a dead array's launch is raised by its backend's `synchronize`, never by a
# host access of the next array given its buffer (``_live`` holds the generations
# of the arrays alive; 0 is a buffer no array is known to hold, which never dies).
_uses = {}           # id(MTLBuffer) -> {queue: command buffer}
_users = {}          # id(MTLBuffer) -> the thread (ident) that encoded its latest launch
_uses_of = {}        # id(command buffer) -> (queue, {id(MTLBuffer): (MTLBuffer, generation)})
_failed = {}         # (id(MTLBuffer), generation) -> (MTLBuffer, the failed command buffer)
_unreported = {}     # id(command buffer) -> (command buffer, queue), failed
_live = {0}          # generations of the arrays alive
_generations = itertools.count(1)
_uses_lock = threading.Lock()

# Held from a launch's check for other queues' launches on its buffers through
# their registration (`CompiledMetalKernel.__call__`), by every backend (there is
# one Metal device): two backends' launches writing one buffer each saw the other
# not yet registered, and both encoded on their own queues, unordered.
_submit_lock = threading.Lock()


def _new_generation():
    """A generation for a new array (`MetalBuffer`), alive until `_forget_generation`."""
    with _uses_lock:
        generation = next(_generations)
        _live.add(generation)
    return generation


def _forget_generation(generation):
    """The array of ``generation`` has died: failures recorded for it go, and later
    ones are not recorded for it (its backend's `synchronize` still raises them)."""
    if generation == 0:
        return
    with _uses_lock:
        _live.discard(generation)
        for key in [key for key in _failed if key[1] == generation]:
            del _failed[key]


# Arrays that have died, for `_bury` to clean up after. A finalizer
# (`MetalBuffer.__del__`) runs wherever the collector does, so also inside a
# section holding ``_uses_lock`` or a pool's lock: a cycle of arrays collected in
# `_used_elsewhere` took ``_uses_lock`` again on the same thread, and hung. So a
# finalizer only appends here, which takes neither.
_dead = deque()


def _bury():
    """Clean up after the arrays that have died (``_dead``): forget their
    generations (`_forget_generation`) and give their MTLBuffers back to their
    pools. Called holding neither ``_uses_lock`` nor a pool's lock: at an
    allocation, a launch, a host access and a synchronize."""
    while True:
        try:
            generation, pool, metal_buffer, capacity = _dead.popleft()
        except IndexError:
            return
        _forget_generation(generation)
        if pool is not None:
            pool.give(metal_buffer, capacity)


def _generation_of(buffer):
    """The generation of the array ``buffer`` belongs to (a view's is its root's)."""
    return getattr(getattr(buffer, "_root", buffer), "_generation", 0)

# MTLCommandBufferStatusCompleted (4) and MTLCommandBufferStatusError (5): a
# command buffer whose status is at least this has finished.
_FINISHED = 4


def _opened(command_buffer, queue):
    """Note a new command buffer of ``queue``, before any launch is encoded into
    it, so that `_waited` knows it even if no launch of it uses an array."""
    with _uses_lock:
        _uses_of[id(command_buffer)] = (queue, {})


def _used(metal_buffer, queue, command_buffer, generation=0):
    """Note that a launch encoded into ``command_buffer`` (of ``queue``) uses
    ``metal_buffer``, for the array of ``generation``."""
    key = id(metal_buffer)
    with _uses_lock:
        _uses_of.setdefault(id(command_buffer), (queue, {}))[1][key] = (metal_buffer,
                                                                      generation)
        _uses.setdefault(key, {})[queue] = command_buffer
        _users[key] = threading.get_ident()


def _use_table(encoder, reads, keep, queue, command_buffer, backend):
    """A launch reads an `ArrayTable`'s arrays (``reads``, their buffers) through
    GPU addresses Metal cannot see: declared read (resident, and hazards
    tracked against the launches around it, as an argument's are), kept until
    it completes, and noted as used, so a host access to one waits for it."""
    metal_buffers = [r._metal_buffer for r in reads]
    encoder.useResources_count_usage_(metal_buffers, len(metal_buffers),
                                      Metal.MTLResourceUsageRead)
    for r, metal_buffer in zip(reads, metal_buffers):
        keep.append(metal_buffer if _reusable_while_queued(r, backend) else r)
    with _uses_lock:
        noted = _uses_of.setdefault(id(command_buffer), (queue, {}))[1]
        thread = threading.get_ident()
        for r, metal_buffer in zip(reads, metal_buffers):
            key = id(metal_buffer)
            noted[key] = (metal_buffer, _generation_of(r))
            _uses.setdefault(key, {})[queue] = command_buffer
            _users[key] = thread


def _waited(command_buffer):
    """``command_buffer`` has finished: the buffers it was the latest use of are
    free, and if it failed, each buffer it used is recorded as failed. Once per
    command buffer; later calls do nothing."""
    with _uses_lock:
        noted = _uses_of.pop(id(command_buffer), None)
        if noted is None:
            return
        queue, used = noted
        for key in used:
            entry = _uses.get(key)
            if entry is None:
                continue
            for owner, latest in list(entry.items()):
                if latest is command_buffer:
                    del entry[owner]
            if not entry:
                del _uses[key]
                _users.pop(key, None)
        if command_buffer.error() is not None:
            for key, (metal_buffer, generation) in used.items():
                if generation in _live:
                    _failed[(key, generation)] = (metal_buffer, command_buffer)
            _unreported[id(command_buffer)] = (command_buffer, queue)


def _raise_failure(command_buffer):
    raise RuntimeError(f"Metal compute error: {command_buffer.error()}")


def _report(metal_buffer, generation=0):
    """Raise the error of a failed launch that used ``metal_buffer`` for the array
    of ``generation``, once."""
    with _uses_lock:
        failed = _failed.pop((id(metal_buffer), generation), None)
        if failed is not None:
            _unreported.pop(id(failed[1]), None)
    if failed is not None:
        _raise_failure(failed[1])


def _report_unreported(which):
    """Raise the first failure no host access has raised yet among the command
    buffers ``which(command buffer, queue)`` selects; drop them all."""
    with _uses_lock:
        chosen = [(id_, cb) for id_, (cb, queue) in _unreported.items() if which(cb, queue)]
        for id_, _cb in chosen:
            del _unreported[id_]
    if chosen:
        _raise_failure(chosen[0][1])


def _forget_failure(metal_buffer):
    """Forget the failures recorded for ``metal_buffer``, whichever array's."""
    with _uses_lock:
        for key in [key for key in _failed if key[0] == id(metal_buffer)]:
            del _failed[key]


def _in_use(metal_buffer):
    """Whether a queued launch that has not completed uses ``metal_buffer``: None
    if none does, else the thread (ident) that encoded the latest."""
    key = id(metal_buffer)
    with _uses_lock:
        entry = list(_uses.get(key, {}).values())
        user = _users.get(key)
    return user if any(command_buffer.status() < _FINISHED for command_buffer in entry) else None


def _used_elsewhere(metal_buffers, queue, *, include_finished=False):
    """Those of ``metal_buffers`` that a launch on a queue other than ``queue``
    uses and that has not finished (in an open command buffer, or committed);
    with ``include_finished``, also one that has finished but has not been
    retired, so that its failure is recorded (`_waited`) before a reduction
    reports the array's."""
    found = []
    with _uses_lock:
        for metal_buffer in metal_buffers:
            entry = _uses.get(id(metal_buffer))
            if entry and any(owner is not queue
                             and (include_finished or command_buffer.status() < _FINISHED)
                             for owner, command_buffer in entry.items()):
                found.append(metal_buffer)
    return found


def _retire_completed(queue):
    """Drop the command buffers at the front of ``queue.committed`` that have
    finished, and what they kept alive, without waiting (under the backend's
    ``_batch_lock``). A failure among them is recorded (`_waited`) and raised at
    a host access of a buffer it used or at the next `synchronize`."""
    committed = queue.committed
    while committed and committed[0][0].status() >= _FINISHED:
        command_buffer, _keep = committed.popleft()
        _waited(command_buffer)


def _retire_through(queue, command_buffer):
    """Wait for ``command_buffer``, committed on ``queue``, and for those committed
    before it, outside the backend's lock, then drop them. Nothing to do if it
    has been dropped already, as those before it have."""
    lock = queue.backend._batch_lock
    with lock:
        front = []
        for committed, _keep in queue.committed:
            front.append(committed)
            if committed is command_buffer:
                break
        else:
            front = []
    for committed in front:
        committed.waitUntilCompleted()
        _waited(committed)
    with lock:
        _retire_completed(queue)


def _wait_for(metal_buffer, but=None, report=True, generation=0):
    """Wait for the queued launches that use ``metal_buffer`` (committing an open
    batch that holds one), but those of queue ``but``, and drop their command
    buffers from their queues. With ``report``, raise the error of a failed launch
    that used it for the array of ``generation`` (`_report`). Called holding no
    backend's ``_batch_lock``: it takes each queue's in turn, and waits holding
    none."""
    _bury()
    with _uses_lock:
        entry = dict(_uses.get(id(metal_buffer), ()))
    for queue, command_buffer in entry.items():
        if queue is but:
            continue
        with queue.backend._batch_lock:
            if queue.open is not None and queue.open[0] is command_buffer:
                queue.backend._commit_open(queue)
        _retire_through(queue, command_buffer)
    if report:
        _report(metal_buffer, generation)


class _Queue:
    """A thread's command queue on a backend, and its batches: the open command
    buffer and what its launches read (kept alive until it completes; MTLBuffers,
    `_reusable_while_queued`), and the committed ones not yet waited for, oldest
    first. Each thread that launches has its own, so one thread's launches run
    beside another's rather than in a line behind them (a renderer's march waited
    seconds behind a pipeline thread's kernels in one queue); a launch that uses a
    buffer another queue's launches use first waits for them (`CompiledMetalKernel.__call__`)."""

    __slots__ = ("__weakref__", "backend", "command_queue", "committed", "open", "thread")

    def __init__(self, backend, command_queue, thread):
        self.backend = backend
        self.command_queue = command_queue
        self.thread = weakref.ref(thread)
        self.open = None               # [command buffer, keep list, launches]
        self.committed = deque()       # (command buffer, keep list)


class _BufferPool:
    """MTLBuffers of arrays that have died, by capacity, for the next arrays of
    that capacity. A new buffer's pages are mapped for the GPU and cleared on
    first touch, about 13 GB/s on an M1 Max -- 50 ms for a filter's 640 MB
    temporary, three times its kernels -- where a reused one is written at the
    kernel's speed. Only buffers of ``MIN`` bytes or more, up to ``limit``
    bytes held, and never memory handed outside Tack. A buffer goes back once
    its array dies (at the next Tack call, `_bury`), though a queued launch may
    still use it: the next array
    given it is used by later launches, which the queue runs after (one compute
    pass each, hazards tracked), and by the host only after waiting
    (`_reusable_while_queued`)."""

    MIN = 1 << 20

    def __init__(self, limit):
        self.limit = limit
        self.held = 0
        self._by_capacity = {}            # capacity -> tokens, the latest last
        self._entries = OrderedDict()     # token -> (capacity, buffer), the oldest first
        self._next = 0
        self._lock = threading.Lock()

    @staticmethod
    def capacity(nbytes):
        """The class ``nbytes`` falls in: rounded up to a quarter of its power of
        two, so a reused buffer wastes at most a quarter."""
        step = max(1 << (nbytes.bit_length() - 1) >> 2, 1)
        return -(-nbytes // step) * step

    def take(self, capacity):
        """The latest kept buffer of ``capacity`` that no other thread's queued
        launches use (this thread's may: the queue keeps their order, #483);
        None if there is none. One another thread's queued launches use is left:
        the array given it would wait for them, which may be long, at its first
        host access and in the queue (a frame's temporaries waited seconds behind
        a pipeline thread's that way)."""
        me = threading.get_ident()
        with self._lock:
            tokens = self._by_capacity.get(capacity)
            if not tokens:
                return None
            for at in range(len(tokens) - 1, -1, -1):
                if _in_use(self._entries[tokens[at]][1]) in (None, me):
                    break
            else:
                return None
            _, buffer = self._entries.pop(tokens.pop(at))
            self.held -= capacity
            return buffer

    def give(self, buffer, capacity):
        """Keep ``buffer``; past the limit, let Metal free the oldest kept, so
        the sizes a program uses now stay (holding on to the first ones kept
        once filled the pool with a pipeline's earlier temporaries, and the
        next filter's went back to Metal)."""
        if capacity > self.limit:
            return
        with self._lock:
            token, self._next = self._next, self._next + 1
            self._entries[token] = (capacity, buffer)
            self._by_capacity.setdefault(capacity, []).append(token)
            self.held += capacity
            while self.held > self.limit:
                oldest, (size, _) = self._entries.popitem(last=False)
                self._by_capacity[size].remove(oldest)
                self.held -= size

    def clear(self):
        with self._lock:
            self._by_capacity.clear()
            self._entries.clear()
            self.held = 0


#: The buffers Tack has handed outside (``MetalBuffer.share``), by the address
#: of their memory: an address cannot be turned back into an MTLBuffer, so memory
#: that comes back (a VTK array over a buffer Tack exported) is found here.
_handed_out = weakref.WeakValueDictionary()


def _wrap_host(device, host, nbytes):
    """``(MTLBuffer, owner, offset)`` over ``host`` (a NumPy array of another
    library's memory) without a copy: the buffer Tack handed out at that address
    (at its offset, for a view), or (memory on page boundaries, a whole number of
    pages long) a new buffer over it, which ``owner`` keeps alive. ``None`` where
    neither applies, for the caller to copy."""
    address = host.ctypes.data
    known = _handed_out.get(address)
    if known is not None and known.nbytes >= nbytes:
        return known.metal_buffer, known, known._offset
    page = mmap.PAGESIZE
    if (host.flags.c_contiguous and host.nbytes >= nbytes > 0 and address % page == 0
            and nbytes % page == 0):
        buffer = device.newBufferWithBytesNoCopy_length_options_deallocator_(
            host, nbytes, 0, None)
        if buffer is not None:
            return buffer, host, 0
    return None


def _reusable_while_queued(buffer, backend):
    """Whether a launch queued on ``backend`` may keep only ``buffer``'s MTLBuffer,
    rather than ``buffer`` itself, so that the array can be dropped and its
    MTLBuffer go back to the pool before the launch completes (#483).

    Safe as a stream-ordered pool is: a later array given the MTLBuffer is used
    by launches encoded after this one, on the same queue, which Metal runs
    after it (a compute pass each, hazards tracked), or on another thread's,
    which waits for it first (`CompiledMetalKernel.__call__`; the pool gives a thread a buffer
    another thread's queued launches use only when it has no other,
    `_BufferPool.take`), and by the host only
    through `MetalBuffer` methods, which wait first for every queued launch
    that uses the MTLBuffer (`_wait_for`, which keeps track by MTLBuffer).
    So only a buffer of ``backend``'s own pool, not handed outside Tack (``_shared``: read with no
    Tack call between, and its launches complete before returning anyway).
    Wrapped memory and buffers under the pool's ``MIN`` have no pool, and keep
    their owner as before: a wrapped MTLBuffer's memory lives only as long as
    its owner. A launch's packed scalars (`_Uniforms`, bound where an array is)
    are no `MetalBuffer`, and are kept as they are."""
    root = getattr(buffer, "_root", buffer)       # a view's allocation is its root's
    return (isinstance(root, MetalBuffer) and root._pool is backend._pool
            and not root._shared)


class MetalBuffer(DeviceBuffer):
    """Metal shared buffer — zero-copy on Apple Silicon unified memory.

    The numpy view points directly into Metal shared buffer memory, so
    from_numpy/to_numpy are just memory copies within CPU-accessible space
    (no DMA transfers).
    """

    backend_name = "metal"

    def _sync(self):
        """Wait for the queued launches that use this memory (`_wait_for`), and
        raise a failure of one of this array's."""
        _wait_for(self._metal_buffer, generation=_generation_of(self))

    # Memory handed outside Tack -- exported (DLPack, export_memory) or wrapped
    # from another library's MTLBuffer -- may be read with no Tack call between:
    # a launch that uses it completes before returning, as every launch once did.
    _shared = False
    # Metal clears new buffers (see __init__), so `tack.zeros` takes one as it
    # is, without a fill's pass over its memory (a fill once also waited for every
    # queued launch, about 0.26 ms each, ten times a launch).
    starts_zeroed = True

    _pool = None             # where the MTLBuffer goes back when the array dies
    _capacity = 0
    #: The allocation failures are recorded for (`_new_generation`); 0 for a buffer
    #: made without ``__init__``.
    _generation = 0
    #: Where the array's memory starts in the MTLBuffer, in bytes: nonzero for a
    #: view (``array[i:j]``, `_view_fields`), which every binding passes as the
    #: buffer's offset.
    _offset = 0

    def __init__(self, device, numpy_dtype, shape, sync=None, pool=None):
        _bury()
        self._generation = _new_generation()
        nbytes = int(math.prod(shape)) * np.dtype(numpy_dtype).itemsize
        if pool is not None and nbytes >= pool.MIN:
            capacity = pool.capacity(nbytes)
            reused = pool.take(capacity)
            self._pool, self._capacity = pool, capacity
            if reused is not None:
                # Not cleared: `tack.zeros` fills it (a new array's contents
                # are unspecified otherwise).
                self.starts_zeroed = False
                self._metal_buffer = reused
                self._view = np.frombuffer(reused.contents().as_buffer(nbytes),
                                           dtype=numpy_dtype).reshape(shape)
                if sync is not None:
                    self._sync = sync
                return
            nbytes_new = capacity
        else:
            nbytes_new = nbytes
        # MTLResourceStorageModeShared = 0 (CPU+GPU unified memory). A
        # zero-length request returns no buffer, so an empty array (the
        # result of a filter that selected nothing) gets one byte it never
        # reads; the view below still has zero elements.
        # Metal clears a new buffer (newBufferWithLength:options:), so an array
        # starts zeroed without the CPU pass over every byte that clearing it
        # here once made -- most of a large filter's time on Metal, for the
        # temporaries it allocates. test_new_arrays_are_zero holds Metal to it.
        self._metal_buffer = device.newBufferWithLength_options_(max(nbytes_new, 1), 0)
        if self._metal_buffer is None:
            raise DeviceMemoryError(f"Metal could not make a buffer of {nbytes_new} bytes")
        raw = self._metal_buffer.contents().as_buffer(nbytes)
        self._view = np.frombuffer(raw, dtype=numpy_dtype).reshape(shape)
        if sync is not None:
            self._sync = sync

    def synchronize(self):
        """Wait for the queued kernels that may be reading or writing this memory."""
        self._sync()

    def __del__(self):
        if "_root" in self.__dict__:          # a view: the memory is its root's
            return
        try:
            # A failure of this array's launches no longer concerns a host
            # access (the next array the pool gives the buffer to least of all);
            # its backend's synchronize still raises one not yet raised. Done by
            # `_bury`, at the next allocation, launch, host access or
            # synchronize: this may run inside a section holding the locks it
            # takes.
            pool = self._pool if not self._shared else None
            if pool is not None or self._generation:
                _dead.append((self._generation, pool,
                              self._metal_buffer if pool is not None else None,
                              self._capacity))
        except Exception:           # interpreter shutdown
            pass

    # Reading waits for the queued command buffers that use the memory, so
    # `Array.numpy_async` reads in a worker thread. Metal needs no per-thread
    # binding.
    waits_off_thread = True

    def share(self):
        """Hand this memory outside Tack: wait for queued kernels now, and have
        every later launch that uses it complete before returning. The buffer is
        remembered by its address, so the same memory handed back (a VTK array
        over it) wraps this MTLBuffer again (``_wrap_host``)."""
        self._shared = True
        _handed_out[self.address] = self
        self._sync()

    def host_view(self):
        """This buffer's memory as a NumPy view, for another library to read on
        the host without a copy (unified memory): shared first (``share``)."""
        self.share()
        return self._view

    @property
    def address(self) -> int:
        return self._view.ctypes.data

    @property
    def device_address(self) -> int:
        """The GPU's address of the first element (``gpuAddress`` plus the
        view's offset), which an `ArrayTable`'s kernels read through."""
        return int(self._metal_buffer.gpuAddress()) + self._offset

    @property
    def metal_buffer(self):
        return self._metal_buffer

    def from_numpy(self, arr: np.ndarray):
        # A reshaped array shares this buffer under another shape; the
        # element count already matches, so copy in the buffer's own shape.
        self._sync()
        np.copyto(self._view, arr.reshape(self._view.shape))

    def to_numpy(self) -> np.ndarray:
        self._sync()
        return self._view.copy()

    def read_range(self, start: int, count: int) -> np.ndarray:
        self._sync()
        return self._view.reshape(-1)[start:start + count].copy()

    def fill(self, value):
        self._sync()
        self._view.fill(value)

    def _view_fields(self, start, count):
        return {"_view": self._view.reshape(-1)[start:start + count],
                "_offset": self._offset + start * self._view.itemsize}

    @property
    def nbytes(self) -> int:
        return self._view.nbytes

    def export_memory(self):
        """Export as ExportedMemory with the MTLBuffer pointer."""
        import objc
        self.share()
        return ExportedMemory(
            backend="metal",
            size=self._view.nbytes,
            allocation_size=self._metal_buffer.length(),
            handle=objc.pyobjc_id(self._metal_buffer),
            handle_type="mtl_buffer",
        )


class MetalTextureImage:
    """A shader-read R32Float 3D MTLTexture.

    Owned by one `Texture3D`, which uploads its array's data at creation and
    on ``update()``. Nothing else keeps a reference, so the texture is
    released with it: no later texture can be served one that was made from
    someone else's buffer.
    """

    def __init__(self, device, command_queue, shape_3d, sync=None):
        W, H, D = shape_3d
        self._command_queue = command_queue
        self._sync = sync or (lambda: None)
        self._shape = shape_3d
        desc = Metal.MTLTextureDescriptor.alloc().init()
        desc.setTextureType_(7)  # MTLTextureType3D
        desc.setPixelFormat_(55)  # MTLPixelFormatR32Float
        desc.setWidth_(W)
        desc.setHeight_(H)
        desc.setDepth_(D)
        desc.setUsage_(1)  # MTLTextureUsageShaderRead
        desc.setStorageMode_(0)  # MTLStorageModeShared
        self.texture = device.newTextureWithDescriptor_(desc)

    def upload(self, array):
        """Copy an array's buffer into the texture via blit."""
        W, H, D = self._shape
        self._sync()          # kernels may still be writing the array
        blit_buf = self._command_queue.commandBuffer()
        blit_enc = blit_buf.blitCommandEncoder()
        bytes_per_row = W * 4
        bytes_per_image = W * H * 4
        blit_enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin_(
            array._buffer.metal_buffer, array._buffer._offset, bytes_per_row, bytes_per_image,
            Metal.MTLSizeMake(W, H, D), self.texture, 0, 0,
            Metal.MTLOriginMake(0, 0, 0))
        blit_enc.endEncoding()
        blit_buf.commit()
        blit_buf.waitUntilCompleted()


class _Uniforms:
    """One launch's packed scalars: a buffer of their values, standing where the
    launch binds an array (``arg._buffer.metal_buffer``, at ``_offset``)."""

    _offset = 0

    def __init__(self, device, dtype, entries, args):
        values = np.zeros(len(entries), dtype=dtype.numpy_dtype)
        for _, arg_index, index_in_pack in entries:
            values[index_in_pack] = args[arg_index]
        self.metal_buffer = device.newBufferWithBytes_length_options_(
            values.tobytes(), values.nbytes, 0)
        self._buffer = self


class CompiledMetalKernel:
    """A compiled Metal compute pipeline ready for dispatch."""

    _NUMPY_MAP = {f32: np.float32, i32: np.int32, i64: np.int64, u32: np.uint32, u64: np.uint64}

    def __init__(self, device, command_queue, pipeline, func_name,
                 param_types, param_is_array, param_is_texture=None,
                 argument_encoder=None, *,
                 requires_full_workgroups=False, backend=None):
        self._max_threads_per_group = pipeline.maxTotalThreadsPerThreadgroup()
        self._workgroup_size = min(self._max_threads_per_group, WORKGROUP_SIZE)
        self._requires_full_workgroups = requires_full_workgroups
        if requires_full_workgroups:
            check_workgroup_launch(func_name, 0, backend_label='Metal',
                                   workgroup_size=self._workgroup_size)
        self._device = device
        self._command_queue = command_queue
        self._pipeline = pipeline
        self._func_name = func_name
        self._param_types = param_types
        self._param_is_array = param_is_array
        self._param_is_texture = param_is_texture or [False] * len(param_types)
        self._argument_encoder = argument_encoder
        self._backend = backend
        self._thread_execution_width = pipeline.threadExecutionWidth()

    def __call__(self, kernel_args: list, loop_end: int, extents=()):
        """Dispatch the compute kernel on the GPU.

        A multi-dimensional loop (``extents``, slowest first) is dispatched
        as a grid of its own shape; dispatchThreads runs exactly that many
        threads, so the kernel needs no bounds guard.
        """
        if self._requires_full_workgroups:
            check_workgroup_launch(self._func_name, loop_end, backend_label='Metal',
                                   workgroup_size=self._workgroup_size)
        _bury()
        launch = self._prepare(kernel_args, loop_end, extents)
        arrays = [value for kind, _, value in launch[0] if kind == "array"]
        backend = self._backend
        queue = backend._queue()
        # A buffer another queue's launches use (another thread's, or another
        # backend's) is waited for first, since two queues are not ordered; the
        # wait holds no lock, so other threads launch meanwhile (and two backends
        # waiting on each other's queues cannot deadlock). The check is made
        # again under the lock, where the launch is encoded: a launch another
        # queue encoded since then is waited for too, so this one runs after
        # every launch encoded before it that uses its buffers. The check and the
        # encoding that registers this launch's buffers are one step for every
        # backend (`_submit_lock`), so no other backend's launch checks in between.
        while True:
            with backend._batch_lock, _submit_lock:
                elsewhere = _used_elsewhere(arrays, queue)
                if not elsewhere:
                    full = self._encode(queue, *launch)
                    break
            for metal_buffer in elsewhere:
                _wait_for(metal_buffer, but=queue, report=False)
        if full:
            backend._throttle(queue)
        if launch[1]:
            backend.synchronize()

    def _prepare(self, kernel_args, loop_end, extents):
        """What encoding a launch takes: its bindings, whether one is memory
        handed outside Tack, and its grid and threadgroup sizes. Everything that
        can fail on an argument (an array from another backend has no
        metal_buffer) fails here, before an encoder is open: a command buffer
        committed with an encoder still open aborts the process."""
        bindings = []
        shared = False
        for arg, ptype, is_array, is_tex in zip(kernel_args, self._param_types,
                                                self._param_is_array,
                                                self._param_is_texture):
            if is_tex:
                bindings.append(("texture", arg, arg.texture))
            elif is_array:
                bindings.append(("array", arg._buffer, arg._buffer.metal_buffer))
                shared = shared or getattr(arg._buffer, "_shared", False)
            else:
                bindings.append(("scalar", None,
                                 np.array([arg], dtype=self._NUMPY_MAP[ptype]).tobytes()))
        threads_per_group = self._workgroup_size
        if extents:
            _, block, _ = launch_geometry(extents, max_grid=(2**32 - 1,) * 3,
                                          max_block=(1024, 1024, 1024),
                                          block_size=threads_per_group)
            sizes = list(extents[::-1]) + [1] * (3 - len(extents))
            grid_size = Metal.MTLSizeMake(*sizes)
            group_size = Metal.MTLSizeMake(*block)
        else:
            grid_size = Metal.MTLSizeMake(loop_end, 1, 1)
            group_size = Metal.MTLSizeMake(threads_per_group, 1, 1)
        return bindings, shared, grid_size, group_size

    def _encode(self, queue, bindings, shared, grid_size, group_size):
        """Encode one launch into ``queue``'s open command buffer (under the
        backend's ``_batch_lock``). It runs after the launches before it (a
        compute pass per launch, buffers hazard-tracked) and owns what it reads,
        since the host may move on before it runs: its arrays' MTLBuffers, and
        for memory outside the pool their buffers (`_reusable_while_queued`).
        True if it filled the batch, which was committed (`_launched`)."""
        backend = self._backend
        command_buffer, keep = backend._open_batch()
        argument_buffer = None
        if self._argument_encoder is not None:
            argument_buffer = self._device.newBufferWithLength_options_(
                self._argument_encoder.encodedLength(), Metal.MTLResourceStorageModeShared)
            self._argument_encoder.setArgumentBuffer_offset_(argument_buffer, 0)
            keep.append(argument_buffer)
        encoder = command_buffer.computeCommandEncoderWithDescriptor_(
            Metal.MTLComputePassDescriptor.computePassDescriptor()
        )
        try:
            encoder.setComputePipelineState_(self._pipeline)
            # Array pointers go in the argument buffer (buffer 0); scalars and
            # textures bind after it, textures in their own namespace.
            buf_idx = 0
            if argument_buffer is not None:
                encoder.setBuffer_offset_atIndex_(argument_buffer, 0, 0)
                buf_idx = 1
            tex_idx = 0
            for i, (kind, owner, value) in enumerate(bindings):
                if kind == "texture":
                    encoder.setTexture_atIndex_(value, tex_idx)
                    keep.append(owner)
                    tex_idx += 1
                elif kind == "array":
                    # Encoded per launch: a cached variant can receive new
                    # buffers or a different alias relationship. The indirect
                    # resources also need residency declarations, which also
                    # let Metal track hazards between launches.
                    self._argument_encoder.setBuffer_offset_atIndex_(value, owner._offset, i)
                    encoder.useResource_usage_(
                        value, Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite)
                    keep.append(value if _reusable_while_queued(owner, backend) else owner)
                    # A launch's packed scalars are its own, kept above until it
                    # completes: no other launch or host access waits for them,
                    # and a failure recorded for them (generation 0, which never
                    # dies) kept the command buffer for good.
                    if not isinstance(owner, _Uniforms):
                        _used(value, queue, command_buffer, _generation_of(owner))
                    reads = getattr(owner, "_reads", None)
                    if reads:
                        _use_table(encoder, reads, keep, queue, command_buffer, backend)
                else:
                    # Scalar: copied into the command buffer with the launch
                    encoder.setBytes_length_atIndex_(value, len(value), buf_idx)
                    buf_idx += 1
            encoder.dispatchThreads_threadsPerThreadgroup_(grid_size, group_size)
        finally:
            encoder.endEncoding()
        return backend._launched()


def _compile_kernel(device, command_queue, ir_func: ir.IRFunction,
                    backend=None) -> CompiledMetalKernel:
    """Compile a Tack IR function to a Metal compute pipeline."""
    kernel_name = kernel_entry_name(ir_func.name)
    msl_source = generate_msl_source(ir_func)

    # Debug: dump MSL source for analysis
    from tack.runtime.dispatch import env_flag
    if env_flag("TACK_DUMP_MSL"):
        path = f"/tmp/tack_{kernel_name}.msl"
        with open(path, "w") as f:
            f.write(msl_source)
        print(f"[Tack] Dumped MSL to {path}")

    param_types = [p.type_annotation for p in ir_func.params]
    param_is_array = [p._is_array for p in ir_func.params]
    param_is_texture = [p._is_texture for p in ir_func.params]
    return _load_kernel(device, command_queue, msl_source, kernel_name, param_types,
                        param_is_array, param_is_texture, requires_full_workgroups(ir_func),
                        backend)


def _load_kernel(device, command_queue, msl_source, kernel_name, param_types,
                 param_is_array, param_is_texture, full_workgroups,
                 backend=None) -> CompiledMetalKernel:
    """Compile MSL source into a pipeline for the kernel's entry point."""
    options = Metal.MTLCompileOptions.alloc().init()
    options.setFastMathEnabled_(False)
    library, error = device.newLibraryWithSource_options_error_(
        msl_source, options, None
    )
    if library is None:
        raise RuntimeError(f"Metal shader compilation failed:\n{error}\n\nMSL source:\n{msl_source}")

    func = library.newFunctionWithName_(kernel_name)
    if func is None:
        raise RuntimeError(f"Could not find '{kernel_name}' function in Metal library")

    pipeline, error = device.newComputePipelineStateWithFunction_error_(func, None)
    if pipeline is None:
        raise RuntimeError(f"Metal pipeline creation failed: {error}")

    argument_encoder = None
    if any(is_array and not is_texture for is_array, is_texture
           in zip(param_is_array, param_is_texture)):
        argument_encoder = func.newArgumentEncoderWithBufferIndex_(0)
        if argument_encoder is None:
            raise RuntimeError(f"Could not create argument encoder for '{kernel_name}'")
    compiled = CompiledMetalKernel(device, command_queue, pipeline, kernel_name,
                                   param_types, param_is_array, param_is_texture,
                                   argument_encoder,
                                   requires_full_workgroups=full_workgroups,
                                   backend=backend)
    compiled.msl_source = msl_source   # kept for the disk cache
    return compiled


_REDUCE_MSL_SUM = array_reduction_source('metal', 'sum')
_REDUCE_MSL_MIN = array_reduction_source('metal', 'min')
_REDUCE_MSL_MAX = array_reduction_source('metal', 'max')


class _CommandBufferMarker:
    """Waits for the command buffers committed when it was taken, every queue's,
    from any thread (`Backend.async_marker`), and raises the first failure among
    them and among the failures of the backend's launches not yet raised then:
    waiting for each queue's last alone took a failed one before it for done (the
    latest use of its buffers was the last's). Then drops what has finished from
    the backend's queues (`MetalBackend._reap`).

    It holds the failed command buffers, not their ids: another wait may raise
    one of them and let it go, and a later failure of another backend's given its
    id was raised here and lost to that backend's own `synchronize`."""

    __slots__ = ("_backend", "_command_buffers", "_failed")

    def __init__(self, backend, command_buffers, failed):
        self._backend = backend
        self._command_buffers = list(command_buffers)
        self._failed = list(failed)

    def wait(self):
        for command_buffer in self._command_buffers:
            command_buffer.waitUntilCompleted()
            _waited(command_buffer)
        # By id, which is the command buffer's identity while this holds it.
        covered = {id(command_buffer): command_buffer
                   for command_buffer in self._failed + self._command_buffers}
        with self._backend._batch_lock:
            self._backend._reap()
        _report_unreported(
            lambda command_buffer, _queue: covered.get(id(command_buffer)) is command_buffer)


class MetalBackend(GPUBackend):
    """Metal GPU backend — zero-copy dispatch on Apple Silicon unified memory.

    Arrays are backed by Metal shared buffers allocated at array creation time.
    from_numpy/to_numpy operate on the numpy view into shared memory — no
    host↔device transfers needed.
    """

    name = "metal"
    display_name = "Metal"
    supported_dtypes = _METAL_SUPPORTED_DTYPES   # no f64: Apple GPUs lack it
    supports_device_reductions = True
    supports_workgroups = True
    # Metal shared buffers live in unified memory, so a pointer into one is
    # CPU-addressable; the inherited memory_space() answer is right.

    # ...which is exactly why refusing a host tensor needs explaining. The
    # generic "cannot address it" is false here and sends a reader after the
    # wrong problem: the GPU can read that memory perfectly well. What it
    # cannot do is wrap it without a copy.
    dlpack_refusal_note = (
        "Metal's own allocations are host-addressable, but not the reverse: "
        "wrapping a host pointer as an MTLBuffer without copying needs a "
        "page-aligned address, which host allocations only get by accident "
        "of size. Use tack.array(source) to copy, or "
        "tack.from_dlpack(source, copy=True)."
    )

    @classmethod
    def device_count(cls) -> int:
        """1 where there is a Metal GPU to start on, else 0."""
        return int(Metal is not None and Metal.MTLCreateSystemDefaultDevice() is not None)

    def __init__(self):
        if Metal is None:
            raise ImportError(
                "Metal backend requires pyobjc-framework-Metal. "
                "Install the [metal] extra: pip install 'tack-core[metal]' "
                "(in a clone of the repository: uv sync --extra metal)"
            )

        self._device = Metal.MTLCreateSystemDefaultDevice()
        if self._device is None:
            raise RuntimeError("No Metal-capable GPU found")

        self._command_queue = self._device.newCommandQueue()
        # A quarter of the memory Metal recommends a process keep in use, at most
        # 8 GiB, held for reuse (`_BufferPool`).
        self._pool = _BufferPool(min(int(self._device.recommendedMaxWorkingSetSize()) // 4,
                                     8 << 30))
        self._cache = new_kernel_cache()  # Kernel -> {variant_key: CompiledMetalKernel}
        self._reduce_pipelines: dict[str, object] = {}
        # Queued launches: a queue of its own for each thread that launches
        # (`_Queue`). One lock: launches from several threads encode one at a
        # time, as they launched one at a time before; their command buffers then
        # run on their own queues.
        self._batch_lock = threading.RLock()
        self._queues = []              # every thread's `_Queue`
        self._local = threading.local()
        _backends.add(self)

    _BATCH = 64          # launches per command buffer before it is committed
    _IN_FLIGHT = 4       # committed command buffers before the oldest is waited for

    def _queue(self):
        """This thread's queue (made on its first launch)."""
        queue = getattr(self._local, "queue", None)
        if queue is None:
            queue = _Queue(self, self._device.newCommandQueue(), threading.current_thread())
            with self._batch_lock:
                self._reap()
                self._queues.append(queue)
            self._local.queue = queue
        return queue

    def _reap(self):
        """The queues of threads that have ended (their `Thread` collected or no
        longer alive), under ``_batch_lock``: an open batch is committed, finished
        command buffers dropped, and a queue with none left let go. Each thread's
        open batch was committed only by that thread, so a worker that launched
        and ended held its command buffer, open, and what it kept alive, for
        good. Run when a queue opens a batch or is made, and by synchronize and
        `tack.sync_async`."""
        kept = []
        for queue in self._queues:
            thread = queue.thread()
            if thread is None or not thread.is_alive():
                if queue.open is not None:
                    self._commit_open(queue)
                _retire_completed(queue)
                if not queue.committed:
                    continue
            kept.append(queue)
        self._queues = kept

    # This thread's batches, as one queue's were the backend's.
    @property
    def _open(self):
        return self._queue().open

    @property
    def _committed(self):
        return self._queue().committed

    def _open_batch(self):
        """This thread's open command buffer and its keep list (under
        ``_batch_lock``)."""
        queue = self._queue()
        if queue.open is None:
            self._reap()
            queue.open = [queue.command_queue.commandBuffer(), [], 0]
            _opened(queue.open[0], queue)
        return queue.open[0], queue.open[1]

    def _launched(self):
        """Count a launch, and commit the batch when full (under ``_batch_lock``):
        True if it did, and the launch then bounds what is in flight outside the
        lock (`_throttle`), as only a full batch's commit did before."""
        queue = self._queue()
        queue.open[2] += 1
        if queue.open[2] >= self._BATCH:
            self._commit_open(queue)
            return True
        return False

    def _throttle(self, queue):
        """Wait while ``queue`` has more than ``_IN_FLIGHT`` command buffers
        committed, holding no lock, so other threads keep launching. A failure
        among them surfaces at a host access of a buffer it used, or at the next
        `synchronize`."""
        while len(queue.committed) > self._IN_FLIGHT:
            with self._batch_lock:
                if len(queue.committed) <= self._IN_FLIGHT:
                    return
                oldest = queue.committed[0][0]
            _retire_through(queue, oldest)

    def _commit_open(self, queue=None):
        """Commit ``queue``'s open batch (under ``_batch_lock``), and drop the
        committed ones that have finished, so a program that waits for one
        buffer at a time (a launch, then a read) keeps a bounded queue."""
        queue = queue or self._queue()
        command_buffer, keep, _ = queue.open
        queue.open = None
        command_buffer.commit()
        queue.committed.append((command_buffer, keep))
        _retire_completed(queue)

    def synchronize(self):
        """Commit the open batches and wait for every queued launch, every
        thread's. A launch's error surfaces here (or at a host access of a buffer
        it used), rather than at its call.

        The wait itself is outside ``_batch_lock``, so other threads keep
        launching while one waits: `Array.numpy_async` reads in a worker
        thread, and an event loop that launches meanwhile would otherwise
        block on the lock until the read was done. Command buffers are only
        ever removed from the front of a queue's ``committed``, so the ones
        waited for here are its front, less any already removed, when they are
        dropped (`_retire_completed`). The error raised is the first failure
        of this backend's launches no host access has raised yet, including
        those of command buffers dropped earlier without a wait.
        """
        _bury()
        with self._batch_lock:
            self._reap()
            queues = list(self._queues)
            pending = []
            for queue in queues:
                if queue.open is not None:
                    self._commit_open(queue)
                pending += [command_buffer for command_buffer, _keep in queue.committed]
        for command_buffer in pending:
            command_buffer.waitUntilCompleted()
            _waited(command_buffer)
        with self._batch_lock:
            for queue in queues:
                _retire_completed(queue)
            self._reap()
        _report_unreported(lambda _command_buffer, queue: queue.backend is self)

    def async_marker(self):
        """Every queue's committed command buffers, after committing the open
        batches, and this backend's failures not yet raised, for `tack.sync_async`
        to wait on in a worker thread (`_CommandBufferMarker`); what is launched
        after it is not waited for."""
        _bury()
        with self._batch_lock:
            self._reap()
            pending = []
            for queue in self._queues:
                if queue.open is not None:
                    self._commit_open(queue)
                pending += [command_buffer for command_buffer, _keep in queue.committed]
            with _uses_lock:
                failed = [command_buffer for command_buffer, queue in _unreported.values()
                          if queue.backend is self]
        return _CommandBufferMarker(self, pending, failed)

    def allocate_array(self, dtype: ScalarType, shape: tuple[int, ...],
                        exportable: bool = False) -> MetalBuffer:
        return MetalBuffer(self._device, dtype.numpy_dtype, shape, pool=self._pool)

    def release_memory(self):
        """Let Metal free the buffers the pool keeps (and those of arrays that have
        died since the last Tack call, `_bury`)."""
        _bury()
        self._pool.clear()

    #: Apple silicon's GPU shares the host's memory.
    integrated = True

    def memory_cached(self) -> int:
        """The bytes of dropped arrays' buffers the pool keeps for reuse."""
        return int(self._pool.held)

    def device_memory(self):
        """Metal's working set: ``recommendedMaxWorkingSetSize`` as the total, and
        what it leaves beside ``currentAllocatedSize`` (every buffer the device
        holds, Tack's and others') as free."""
        total = int(self._device.recommendedMaxWorkingSetSize())
        return max(total - int(self._device.currentAllocatedSize()), 0), total

    def texture_in_hardware(self, shape_3d) -> bool:
        return True

    def create_texture_image(self, shape_3d) -> MetalTextureImage:
        return MetalTextureImage(self._device, self._command_queue, shape_3d,
                                 sync=_synchronize_all)

    def wrap_ptr(self, ptr, dtype, shape):
        """Wrap an existing MTLBuffer as a MetalBuffer without copying.

        An MTLBuffer *object*, not an address: Metal owns the mapping
        between the two and there is no way back from an integer. Saying
        so costs a line and saves reading `AttributeError: 'int' object
        has no attribute 'contents'` from four frames down. Or a NumPy
        array of host memory (``_wrap_host``): a buffer Tack handed out, or
        memory on whole pages, wrapped in place.
        """
        nbytes = int(math.prod(shape)) * np.dtype(dtype.numpy_dtype).itemsize
        owner, offset = None, 0
        if isinstance(ptr, np.ndarray):
            # Host memory (unified): a buffer Tack handed out, or page-aligned
            # memory wrapped in place; anything else is copied by the caller.
            found = _wrap_host(self._device, ptr, nbytes)
            if found is None:
                raise TypeError(
                    "the Metal backend wraps host memory without a copy only where it "
                    "is a buffer Tack handed out or lies on whole pages; copy it with "
                    "tack.array()")
            ptr, owner, offset = found
        if not hasattr(ptr, "contents"):
            raise TypeError(
                f"the Metal backend wraps an MTLBuffer object, not "
                f"{type(ptr).__name__}. An address cannot be turned back "
                f"into an MTLBuffer; allocate with tack.empty() and copy "
                f"into it with tack.copyto().")
        _bury()
        buf = MetalBuffer.__new__(MetalBuffer)
        # Failures are recorded for its own generation, which goes with it
        # (generation 0 never dies: what a failure left in an imported buffer was
        # kept after the wrapper had gone). Its backend's synchronize still
        # raises a failure no host access raised.
        buf._generation = _new_generation()
        buf._owner = owner       # what keeps the memory under it alive
        buf._sync = _synchronize_all
        buf._shared = True       # another library's buffer, read without Tack
        buf._metal_buffer = ptr  # expects an MTLBuffer object
        buf._offset = offset     # a view handed out comes back at its place
        raw = ptr.contents().as_buffer(offset + nbytes)
        buf._view = np.frombuffer(raw, dtype=dtype.numpy_dtype, count=int(math.prod(shape)),
                                  offset=offset).reshape(shape)
        return buf

    _max_launch = _MAX_LAUNCH

    def _compile_kernel(self, packed_ir):
        return _compile_kernel(self._device, self._command_queue, packed_ir, backend=self)

    def _launch(self, compiled, kernel_args, loop_end, extents):
        compiled(kernel_args, loop_end, extents)

    # Launches are queued, so each owns its packed scalars (`_Uniforms`):
    # a variant's shared pack, rewritten for the next call, could change
    # under a launch that has not run yet. Nothing to lock, then, and
    # memory handed outside Tack is completed by the launch itself.
    def _variant_scalar_buffers(self, pack_info, effective_args):
        return None

    def _scalar_buffers(self, pack_info, pack_arrays, effective_args):
        return [_Uniforms(self._device, dtype, entries, effective_args)
                for _, dtype, entries in pack_info]

    def _launch_guard(self, variant):
        return _no_guard

    def _must_complete(self, kernel_args):
        return False

    def cache_target(self):
        # The stored artifact is MSL source, which does not depend on the
        # device; the device and system are named for a later binary archive.
        import platform
        return f"{self._device.name()}; macOS {platform.mac_ver()[0]}"

    def variant_artifact(self, payload):
        compiled, pack_info, _, _ = payload
        return {"msl": compiled.msl_source, "name": compiled._func_name,
                "param_types": compiled._param_types,
                "param_is_array": compiled._param_is_array,
                "param_is_texture": compiled._param_is_texture,
                "full_workgroups": compiled._requires_full_workgroups,
                "pack_info": pack_info}

    def load_variant(self, ir_func, artifact, effective_args=None):
        compiled = _load_kernel(self._device, self._command_queue, artifact["msl"],
                                artifact["name"], artifact["param_types"],
                                artifact["param_is_array"], artifact["param_is_texture"],
                                artifact["full_workgroups"], backend=self)
        return compiled, artifact["pack_info"], None, None

    def _get_reduce_pipeline(self, op: str):
        """Get or compile a Metal reduction pipeline."""
        if op in self._reduce_pipelines:
            return self._reduce_pipelines[op]

        sources = {"sum": _REDUCE_MSL_SUM, "min": _REDUCE_MSL_MIN, "max": _REDUCE_MSL_MAX}
        func_names = {"sum": "reduce_sum_f32", "min": "reduce_min_f32", "max": "reduce_max_f32"}
        msl_source = sources[op]
        func_name = func_names[op]

        options = Metal.MTLCompileOptions.alloc().init()
        options.setFastMathEnabled_(False)
        library, error = self._device.newLibraryWithSource_options_error_(
            msl_source, options, None)
        if library is None:
            raise RuntimeError(f"Metal reduce kernel compilation failed: {error}")

        func = library.newFunctionWithName_(func_name)
        pipeline, error = self._device.newComputePipelineStateWithFunction_error_(func, None)
        if pipeline is None:
            raise RuntimeError(f"Metal reduce pipeline failed: {error}")

        self._reduce_pipelines[op] = pipeline
        return pipeline

    def reduce_array(self, array, op: str) -> float:
        """GPU-side reduction: sum, min, or max. Submitted as a launch is
        (`CompiledMetalKernel.__call__`), on this thread's queue after its
        launches: it waits first for other queues' launches that use the array,
        whichever backend queued them (this backend's alone left another
        backend's write into it unread: a sum of 0 for 32), including those that
        have finished but have not been retired, so that their failures are
        raised here rather than a value returned; and its use of the
        array is registered under the same lock, so a launch on another queue
        that writes the array afterwards waits for the reduction (one encoded on
        the backend's own queue, unregistered, read what the write left)."""
        from tack.lang.types import f32
        _bury()
        n = int(math.prod(array.shape))
        if n == 0 or array.dtype is not f32 or n >= _MAX_LAUNCH:
            array._buffer.synchronize()
            if n == 0:
                return empty_reduction(op)
            if array.dtype is not f32:
                return reduce_numpy(array.numpy(), op)
            # The kernel holds the count and its thread position in 32 bits.
            # Reduce the shared buffer in place rather than copy 16 GB.
            return reduce_numpy(array._buffer._view, op)

        pipeline = self._get_reduce_pipeline(op)

        # Create output buffer: [result, n_as_float_bits]
        import struct
        init_vals = REDUCTION_IDENTITIES
        out_data = np.array([init_vals[op], 0.0], dtype=np.float32)
        # Pack n as uint32 bits into float slot
        out_data[1] = np.frombuffer(struct.pack('I', n), dtype=np.float32)[0]
        out_buf = self._device.newBufferWithBytes_length_options_(
            out_data.tobytes(), out_data.nbytes, 0)

        buffer = array._buffer
        metal_buffer = buffer.metal_buffer
        generation = _generation_of(buffer)
        queue = self._queue()
        while True:
            with self._batch_lock, _submit_lock:
                # Finished but unretired launches too: their failures are the
                # array's, which a sum must raise rather than return a value.
                elsewhere = _used_elsewhere([metal_buffer], queue, include_finished=True)
                if not elsewhere:
                    command_buffer, keep = self._open_batch()
                    keep += [out_buf, buffer]
                    encoder = command_buffer.computeCommandEncoderWithDescriptor_(
                        Metal.MTLComputePassDescriptor.computePassDescriptor())
                    encoder.setComputePipelineState_(pipeline)
                    encoder.setBuffer_offset_atIndex_(metal_buffer, buffer._offset, 0)
                    encoder.setBuffer_offset_atIndex_(out_buf, 0, 1)
                    block_dim = 256
                    num_groups = (n + block_dim - 1) // block_dim
                    encoder.dispatchThreadgroups_threadsPerThreadgroup_(
                        Metal.MTLSizeMake(num_groups, 1, 1), Metal.MTLSizeMake(block_dim, 1, 1))
                    encoder.endEncoding()
                    _used(metal_buffer, queue, command_buffer, generation)
                    self._commit_open(queue)
                    break
            for other in elsewhere:
                _wait_for(other, but=queue, report=False)
        _retire_through(queue, command_buffer)
        _report(metal_buffer, generation)
        # Its own failure too, which a host access of the array on another
        # thread may have raised (and taken) since it was recorded.
        if command_buffer.error() is not None:
            _raise_failure(command_buffer)

        # Read result
        raw = out_buf.contents().as_buffer(8)
        result = np.frombuffer(raw, dtype=np.float32)[0]
        return float(result)
