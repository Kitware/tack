# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The transport between blocks: what moves messages and gathers values across ranks."""

import math
import time

import numpy as np

import tack
from tack.lang.array import _empty_for_mpi

# Every payload of an exchange travels under one tag on the world's own
# communicator: MPI keeps the order of messages between two ranks on one tag,
# and the receiver posts its receives in the order the header lists them.
_TAG = 7
# Exchanges between known partners send each partner a header of its own, and
# a flag's word travels on its own tag, so neither meets another's payloads.
_HEADER = 8
_FLAG = 9
# Waiting for a request (arrivals, until_all): spin for this long, as a
# compositor's partners answer within milliseconds and a sleep lasts a
# millisecond or more on macOS whatever it asks, then sleep between polls.
_SPIN_S = 0.005
_POLL_S = 0.0002


class _Patience:
    """Paces a polling loop: no sleep for ``_SPIN_S``, then ``_POLL_S`` between polls,
    and from the start again after any progress."""

    def __init__(self):
        self.since = time.perf_counter()

    def progressed(self):
        self.since = time.perf_counter()

    def wait(self):
        if time.perf_counter() - self.since > _SPIN_S:
            time.sleep(_POLL_S)


class World:
    """Holds the processes blocks live in, and moves messages between them.

    ``World()`` is this process alone (rank 0 of 1): its blocks may be on any
    of its devices, and a message reaches its destination as copies of its
    arrays on the destination block's device -- the arrays themselves when
    that device can already address them.

    ``World(comm)`` spans the ranks of an MPI communicator. Tack communicates
    on a duplicate, so its messages never meet the application's; make one
    ``World`` for a run. Messages between ranks are staged through host
    memory, or with ``gpu_aware=True`` passed to MPI as the arrays
    themselves (through DLPack). Tack imports no MPI module: the caller makes
    the communicator.

    Parameters
    ----------
    comm : mpi4py.MPI.Comm, optional
        The communicator, or anything with its ``Dup``, ``Get_rank``,
        ``Get_size``, ``allgather``, ``alltoall``, ``Isend``, ``Irecv``,
        ``isend``, ``recv``, ``iprobe`` and ``Ibarrier``; by default this
        process alone.
    gpu_aware : bool, optional
        Whether the MPI reads and writes device memory, so arrays go to it
        without staging (default ``False``).

    Raises
    ------
    ValueError
        If ``gpu_aware`` is given without a communicator.

    Notes
    -----
    Where a backend says the MPI may not take an array's memory as it is
    (the stream-ordered pools of CUDA and HIP, which Cray MPICH cannot export
    and MVAPICH-Plus's UCX takes for host memory), the array goes as a
    device copy in memory the MPI does take, and arrives in such memory.

    A GPU-aware MPI uses the device that is current when MPI starts. Make the
    rank's device first, with ``tack.device("cuda:N")``, and only then import
    ``mpi4py.MPI``, which starts MPI. A rank that moves to another device
    afterwards loses Cray MPICH's CUDA IPC between ranks on a node (7 GB/s a
    rank against 22 on Perlmutter's A100s), or fails across nodes. CUDA IPC
    also needs every rank to see its node's GPUs (Slurm's
    ``--gpu-bind=none``, not ``--gpus-per-task=1``), each rank taking its own
    by local rank.
    """

    def __init__(self, comm=None, *, gpu_aware=False):
        self.gpu_aware = bool(gpu_aware)
        if comm is None:
            if gpu_aware:
                raise ValueError("gpu_aware applies to messages between ranks; "
                                 "World() is one process")
            self._comm = None
            self.rank, self.size = 0, 1
        else:
            self._comm = comm.Dup()
            self.rank, self.size = self._comm.Get_rank(), self._comm.Get_size()
        # Host buffers between known partners, kept from one exchange to the
        # next: ("send" or "receive", rank) -> bytes.
        self._buffers = {}

    def __repr__(self):
        kind = "" if self._comm is None else ", MPI" + (", GPU-aware" if self.gpu_aware else "")
        return f"World(rank={self.rank}, size={self.size}{kind})"

    def _allgather(self, value):
        """Every rank's ``value``, by rank."""
        return [value] if self._comm is None else self._comm.allgather(value)

    def _local(self, messages, rank_of, device_of, keep=False):
        """``messages`` split into those to this rank's blocks, delivered (over the
        sent array's memory where the destination's device addresses it, a copy if
        ``keep``: `_delivered`), and the rest by the rank holding their destination."""
        delivered, remote = [], {}
        for source, destination, message in messages:
            rank = rank_of(destination)
            if rank == self.rank:
                delivered.append((source, destination, {
                    name: _delivered(values, device_of(destination), keep)
                    for name, values in message.items()}))
            else:
                remote.setdefault(rank, []).append((source, destination, message))
        return delivered, remote

    def _exchange(self, messages, rank_of, device_of, sources=None, keep=False):
        """Deliver ``messages``, ``(source, destination, {name: Array})`` triples from
        this rank's blocks, to the ranks holding their destinations (``rank_of(gid)``),
        and return those addressed to this rank's blocks, each array on its
        destination's device (``device_of(gid)``, a `tack.Device`); on this rank, over
        the sent array's memory, or a copy if ``keep`` (`_delivered`). With
        ``sources``, the ranks this rank receives from, no collective runs
        (`_arrivals`)."""
        if sources is not None:
            return list(self._arrivals(messages, rank_of, device_of, sources, keep))
        delivered, remote = self._local(messages, rank_of, device_of, keep)
        if self._comm is None:
            return delivered

        # What each rank sends every other: per message its blocks and, per
        # array, its name, element type, shape and NumPy shape.
        comm = self._comm
        headers = comm.alltoall([
            [(source, destination, [(name, values.dtype, values.shape, values._host_shape)
                                    for name, values in message.items()])
             for source, destination, message in remote.get(rank, ())]
            for rank in range(self.size)])
        requests, held = [], []
        for rank, sent in remote.items():
            arrays = [values for _, _, message in sent for values in message.values()]
            if self.gpu_aware:
                for values in arrays:
                    direct = _direct(values)
                    held.append(direct)
                    requests.append(comm.Isend(direct, dest=rank, tag=_TAG))
            else:
                staged = _staged(arrays)
                held.append(staged)
                requests.append(comm.Isend(staged, dest=rank, tag=_TAG))
        arriving = []
        for rank, listed in enumerate(headers):
            if rank == self.rank or not listed:
                continue
            if self.gpu_aware:
                for source, destination, entries in listed:
                    message = {}
                    for name, dtype, shape, _ in entries:
                        values = _empty_for_mpi(shape, dtype, device_of(destination))
                        requests.append(comm.Irecv(values, source=rank, tag=_TAG))
                        message[name] = values
                    delivered.append((source, destination, message))
            else:
                total = sum(_nbytes(dtype, host_shape) for _, _, entries in listed
                            for _, dtype, _, host_shape in entries)
                staged = np.empty(total, np.uint8)
                requests.append(comm.Irecv(staged, source=rank, tag=_TAG))
                arriving.append((listed, staged))
        for request in requests:
            request.Wait()
        for listed, staged in arriving:
            delivered.extend(_unstaged(listed, staged, device_of))
        return delivered

    def _arrivals(self, messages, rank_of, device_of, sources, keep=False):
        """As `_exchange`, between known partners: ``sources`` are the ranks this
        rank receives from, each of which sends it a header of its own (no
        collective), and the messages are yielded as they complete, those to
        this rank's own blocks first. Every send and receive has completed once
        the generator is done or closed."""
        delivered, remote = self._local(messages, rank_of, device_of, keep)
        partners = set(sources) - {self.rank}
        if self._comm is None:
            if partners:
                raise ValueError(f"World() is one process; it receives from no rank "
                                 f"{sorted(partners)}")
            yield from delivered
            return
        comm = self._comm
        sends, held = [], []
        for rank, sent in remote.items():
            listed = [(source, destination, [(name, values.dtype, values.shape, values._host_shape)
                                             for name, values in message.items()])
                      for source, destination, message in sent]
            sends.append(comm.isend(listed, dest=rank, tag=_HEADER))
            arrays = [values for _, _, message in sent for values in message.values()]
            if self.gpu_aware:
                for values in arrays:
                    direct = _direct(values)
                    held.append(direct)
                    sends.append(comm.Isend(direct, dest=rank, tag=_TAG))
            elif arrays:
                staged = _staged(arrays, self._buffer("send", rank, sum(
                    _nbytes(values.dtype, values._host_shape) for values in arrays)))
                held.append(staged)
                sends.append(comm.Isend(staged, dest=rank, tag=_TAG))
        waiting = sorted(partners)                     # for their headers
        arriving = []                                  # (requests, messages or staged)
        patience = _Patience()
        try:
            yield from delivered
            while waiting or arriving:
                progressed = False
                for rank in list(waiting):
                    if not comm.iprobe(source=rank, tag=_HEADER):
                        continue
                    listed = comm.recv(source=rank, tag=_HEADER)
                    waiting.remove(rank)
                    progressed = True
                    arriving.append(self._receive(comm, rank, listed, device_of))
                for entry in list(arriving):
                    requests, finish = entry
                    if all(request.Test() for request in requests):
                        arriving.remove(entry)
                        progressed = True
                        yield from finish()
                if progressed:
                    patience.progressed()
                else:
                    patience.wait()
        finally:
            # Closed early: take what is still coming, so no message is left for
            # the next exchange to meet.
            for rank in waiting:
                arriving.append(self._receive(comm, rank, comm.recv(source=rank, tag=_HEADER),
                                              device_of))
            for requests, _ in arriving:
                for request in requests:
                    request.Wait()
            for request in sends:
                request.wait()

    def _receive(self, comm, rank, listed, device_of):
        """The receives of what ``listed`` (a header) says ``rank`` sends: their
        requests, and what gives the messages once they complete."""
        if self.gpu_aware:
            requests, messages = [], []
            for source, destination, entries in listed:
                message = {}
                for name, dtype, shape, _ in entries:
                    values = _empty_for_mpi(shape, dtype, device_of(destination))
                    requests.append(comm.Irecv(values, source=rank, tag=_TAG))
                    message[name] = values
                messages.append((source, destination, message))
            return requests, lambda: messages
        total = sum(_nbytes(dtype, host_shape) for _, _, entries in listed
                    for _, dtype, _, host_shape in entries)
        if not any(entries for _, _, entries in listed):
            return [], lambda: _unstaged(listed, None, device_of)
        staged = self._buffer("receive", rank, total)
        return ([comm.Irecv(staged, source=rank, tag=_TAG)],
                lambda: _unstaged(listed, staged, device_of))

    def _buffer(self, kind, rank, nbytes):
        """``nbytes`` of host memory kept for messages to or from ``rank``: every
        request on it completes before its exchange ends, and what arrives in it
        is copied out, so the next exchange with that partner takes it again."""
        kept = self._buffers.get((kind, rank))
        if kept is None or len(kept) < nbytes:
            kept = np.empty(1 << max(nbytes - 1, 1).bit_length(), np.uint8)
            self._buffers[(kind, rank)] = kept
        return kept[:nbytes]

    def _until_all(self, poll=None):
        """Returns once every rank has called it, calling ``poll()`` while it waits."""
        if self._comm is None:
            if poll is not None:
                poll()
            return
        request = self._comm.Ibarrier()
        patience = _Patience()
        while True:
            if poll is not None:
                poll()
            if request.Test():
                return
            patience.wait()

    def _flag(self, root):
        return Flag._made(self, root)


class Flag:
    """A word one rank (the root) may raise for every rank, without a collective.

    Made by `Blocks.flag`, once a frame or a phase of work: every other rank
    tests it as it goes (one test of a receive, about a microsecond), and
    every rank closes it at the end, which completes every message it sent
    or posted. A flag is used once.
    """

    @classmethod
    def _made(cls, world, root):
        if not isinstance(root, (int, np.integer)) or not 0 <= root < world.size:
            raise ValueError(f"a flag's root is a rank, 0 to {world.size - 1}, not {root!r}")
        flag = cls.__new__(cls)
        flag._world, flag.root = world, int(root)
        flag._raised, flag._closed, flag._sends = False, False, []
        comm = world._comm
        flag._request = None
        if comm is not None and world.rank != flag.root:
            flag._word = np.zeros(1, np.uint8)
            flag._request = comm.Irecv(flag._word, source=flag.root, tag=_FLAG)
        return flag

    def __repr__(self):
        return f"Flag(root={self.root}, raised={self._raised})"

    def raise_(self):
        """Raises the flag on every rank; the root alone may.

        Raises
        ------
        ValueError
            If this rank is not the root, or the flag is closed.
        """
        world = self._world
        if world.rank != self.root:
            raise ValueError(f"only the flag's root, rank {self.root}, raises it; "
                             f"this is rank {world.rank}")
        if self._closed:
            raise ValueError("the flag is closed")
        if not self._raised:
            self._raised = True
            self._send(1)

    def raised(self):
        """Tells whether the root has raised the flag, as far as this rank has heard.

        Returns
        -------
        bool
            Whether it is raised.
        """
        if not self._raised and self._request is not None and self._request.Test():
            self._request = None
            self._raised = bool(self._word[0])
        return self._raised

    def close(self):
        """Ends the flag's use on this rank, and says whether it was raised.

        Every rank closes it. The root tells the ranks it has not raised it on
        that it never will; a rank other than the root waits for that word,
        so it returns once the root has closed it or raised it.

        Returns
        -------
        bool
            Whether the root raised it.
        """
        if self._closed:
            return self._raised
        self._closed = True
        if self._world.rank == self.root:
            if not self._raised:
                self._send(0)
            for request, _ in self._sends:
                request.Wait()
        elif self._request is not None:
            self._request.Wait()
            self._request = None
            self._raised = bool(self._word[0])
        return self._raised

    def _send(self, word):
        world = self._world
        if world._comm is None:
            return
        for rank in range(world.size):
            if rank != self.root:
                value = np.full(1, word, np.uint8)
                self._sends.append((world._comm.Isend(value, dest=rank, tag=_FLAG), value))


def _delivered(values, device, keep):
    """A sent array as a receiver on the sender's rank gets it, on ``device``: a copy
    where ``device`` does not address its memory, or the sender keeps its arrays
    (``keep``); else a new array over the same memory, as writable as the sent one,
    which becomes read-only to its sender (`Blocks.exchange`). Every transport's
    same-rank delivery goes through it."""
    moved = values.to_device(device)
    if moved is not values:
        return moved
    if keep:
        return values.copy()
    out = object.__new__(type(values))  # the same memory and layout, a new object
    out.__dict__.update((k, v) for k, v in vars(values).items()
                        if k not in ("_sig", "_on_arrays"))
    return out


def _direct(values):
    """``values`` as memory a GPU-aware MPI reads directly: itself, or a device copy
    in ``Backend.allocate_mpi_array``'s memory (CUDA's and HIP's pools are not
    such memory)."""
    if values._backend.mpi_direct(values._buffer):
        return values
    copy = _empty_for_mpi(values.shape, values.dtype, values.device)
    tack.copyto(copy, values)
    return copy


def _scalar(dtype):
    """The scalar type of an element type, or the type itself."""
    return getattr(dtype, "scalar_dtype", dtype)


def _nbytes(dtype, host_shape):
    return math.prod(host_shape) * _scalar(dtype).numpy_dtype.itemsize


def _unstaged(listed, staged, device_of):
    """The messages ``listed`` (a header) says came in ``staged``, one host buffer,
    each array on its destination's device."""
    offset, delivered = 0, []
    for source, destination, entries in listed:
        message = {}
        for name, dtype, _, host_shape in entries:
            size = _nbytes(dtype, host_shape)
            host = staged[offset:offset + size].view(_scalar(dtype).numpy_dtype)
            message[name] = tack.array(host.reshape(host_shape), dtype,
                                       device=device_of(destination))
            offset += size
        delivered.append((source, destination, message))
    return delivered


def _staged(arrays, out=None):
    """The bytes of ``arrays``, one after another, in one host buffer (``out``, if
    given, of their size)."""
    if not arrays:
        return np.empty(0, np.uint8)
    return np.concatenate([np.ascontiguousarray(values.numpy()).reshape(-1).view(np.uint8)
                           for values in arrays], out=out)
