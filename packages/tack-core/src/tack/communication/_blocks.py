# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Blocks: units of work with global ids, each on a device, and what passes between them."""

import operator

import numpy as np

from tack.arrays import _hand_over
from tack.lang.array import SENT_REMEDY, Array
from tack.runtime.dispatch import as_device, backend_of

from ._world import World

# Each reduction's operation on Python numbers and on NumPy arrays.
_OPS = {
    "sum": (operator.add, np.add),
    "min": (min, np.minimum),
    "max": (max, np.maximum),
}


class Blocks:
    """Holds this rank's blocks, one per device given, in a ``World``.

    Global ids run over every rank's blocks, contiguous by rank: rank 0's
    first, then rank 1's, as VTK numbers a partitioned dataset's pieces
    across ranks. ``local`` is the range of this rank's, and ``count`` the
    number of blocks over every rank.

    Parameters
    ----------
    devices : sequence of str or tack.Device
        One device per block on this rank, a ``tack.Device`` or a spec such
        as ``"cuda:1"``.
    world : World, optional
        The processes the blocks live in; by default ``World()``, this
        process alone.
    """

    def __init__(self, devices, world=None):
        self.world = World() if world is None else world
        self._devices = [backend_of(d) for d in devices]
        counts = self.world._allgather(len(self._devices))
        starts = np.concatenate(([0], np.cumsum(counts))).astype(int)
        self._starts = starts
        self.count = int(starts[-1])
        self.local = range(int(starts[self.world.rank]), int(starts[self.world.rank + 1]))

    def __repr__(self):
        return f"Blocks({self.count} blocks, {len(self.local)} on rank {self.world.rank})"

    def rank_of(self, gid):
        """Finds the rank holding a block.

        Parameters
        ----------
        gid : int
            The block's global id, any rank's.

        Returns
        -------
        int
            The rank.

        Raises
        ------
        ValueError
            If ``gid`` is not a block id.
        """
        self._check_gid(gid, "block")
        return int(np.searchsorted(self._starts, gid, side="right")) - 1

    def device(self, gid):
        """Gives the device of one of this rank's blocks: where its arrays are, sent and received.

        Parameters
        ----------
        gid : int
            The block's global id.

        Returns
        -------
        tack.Device
            The block's device.

        Raises
        ------
        ValueError
            If the block is another rank's.
        """
        return as_device(self._backend(gid))

    def _backend(self, gid):
        if gid not in self.local:
            raise ValueError(f"block {gid} is not on this rank (its blocks are "
                             f"{_span(self.local)})")
        return self._devices[gid - self.local.start]

    def _check_gid(self, gid, what):
        if not isinstance(gid, (int, np.integer)) or not 0 <= gid < self.count:
            raise ValueError(f"{what} {gid!r} is not a block id (0 to {self.count - 1})")

    def _local_keys(self, values, what):
        for gid in values:
            if gid not in self.local:
                raise ValueError(f"{what} names block {gid!r}, which is not on this rank "
                                 f"(its blocks are {_span(self.local)})")

    def _every_local(self, values, what):
        self._local_keys(values, what)
        missing = [gid for gid in self.local if gid not in values]
        if missing:
            raise ValueError(f"{what} needs a value for every block on this rank; "
                             f"blocks {missing} have none")

    def exchange(self, outgoing, sources=None, keep=False):
        """Sends messages between blocks and returns what each block received.

        Parameters
        ----------
        outgoing : dict of int to dict of int to dict of str to tack.Array
            ``{source: {destination: message}}`` for blocks on this rank, to any
            block: a message is a dict of names to Tack arrays on the source
            block's device.
        sources : dict of int to iterable of int, optional
            ``{destination: [source, ...]}``: the blocks each of this rank's
            blocks receives from, where the caller knows them (a schedule of
            partners). No collective over every rank runs then: each rank sends
            a header to the ranks it sends to alone. Every source named must
            send its destination a message, an empty one if it has nothing,
            and every message must be named. By default anything may come from
            anywhere, and the ranks first tell each other what they send.
        keep : bool, optional
            Whether the senders keep their arrays writable, to send from the same
            buffers again (a halo exchange's, step after step). A receiver on the
            sender's rank then gets a copy rather than the sender's memory; across
            ranks it gets its own memory either way. Default false: the sent arrays
            become read-only to their senders.

        Returns
        -------
        dict of int to dict of int to dict of str to tack.Array
            ``{destination: {source: message}}`` for every block on this rank, in
            order of global id, with an empty dict where nothing came; each
            message's arrays are on the destination block's device.

        Raises
        ------
        TypeError
            If a message is not a dict of names to Tack arrays, or holds a
            structure of arrays.
        ValueError
            If a source is not on this rank, a destination is not a block's
            global id, or an array is not on its source block's device; with
            ``sources``, if what came differs from what was named.

        Notes
        -----
        A message's arrays belong to the receiver afterwards: where the
        destination's device addresses the source's memory, the receiver gets
        new arrays over that memory, and the sent arrays become read-only to
        their sender (a write is refused, naming ``keep=True``), on every
        transport. Views of a sent array made before sending can still write.
        With ``keep=True`` nothing is handed over.

        With ``sources``, a rank waits for every rank holding a source it
        names: a source that sends its destination nothing leaves it waiting.
        """
        if sources is not None:
            named = self._named_sources(sources)
            incoming = {gid: {} for gid in self.local}
            for destination, source, message in self.arrivals(outgoing, sources, keep=keep):
                incoming[destination][source] = message
            self._check_named(named, incoming)
            return {gid: dict(sorted(received.items())) for gid, received in incoming.items()}
        messages = self._messages(outgoing, "exchange()")
        incoming = {gid: {} for gid in self.local}
        for source, destination, message in self.world._exchange(
                messages, self.rank_of, self.device, keep=keep):
            incoming[destination][source] = message
        if not keep:
            # Sent: the receivers' now (the mutation-rules plan's D5).
            _hand_over([values for _, _, message in messages for values in message.values()],
                       SENT_REMEDY)
        return {gid: dict(sorted(received.items())) for gid, received in incoming.items()}

    def arrivals(self, outgoing, sources, keep=False):
        """Sends messages between known partners and yields each as it arrives.

        Every send and receive is posted at once; each message to one of this
        rank's blocks is yielded as soon as it has come, so a caller combines
        one partner's data while the others' are still on their way. It is
        `exchange` with ``sources``, one message at a time.

        Parameters
        ----------
        outgoing : dict of int to dict of int to dict of str to tack.Array
            ``{source: {destination: message}}``, as for `exchange`.
        sources : dict of int to iterable of int
            ``{destination: [source, ...]}``: the blocks each of this rank's
            blocks receives from. Every source named must send its destination
            a message, an empty one if it has nothing, and every message must
            be named.
        keep : bool, optional
            As for `exchange`: whether the senders keep their arrays writable.
            Without it, the sent arrays are handed over once the iteration ends.

        Yields
        ------
        destination : int
            One of this rank's blocks.
        source : int
            The block that sent it.
        message : dict of str to tack.Array
            Its arrays, on the destination block's device.

        Raises
        ------
        TypeError, ValueError
            As `exchange` does.

        Notes
        -----
        Messages to this rank's own blocks come first, then the others in the
        order they complete. Every message has been sent and received once the
        iteration ends; closing it early (``break``) still takes what is
        coming, so the next exchange meets none of it. Messages of one source
        come in order of destination.
        """
        named = self._named_sources(sources)
        messages = self._messages(outgoing, "arrivals()")
        ranks = {self.rank_of(source) for received in named.values() for source in received}
        arriving = self.world._arrivals(messages, self.rank_of, self.device, ranks, keep=keep)
        try:
            for source, destination, message in arriving:
                if source not in named.get(destination, ()):
                    raise ValueError(f"block {destination} received a message from block "
                                     f"{source}, which its sources do not name")
                yield destination, source, message
        finally:
            arriving.close()
            if not keep:
                # Every send has completed: the receivers' now, as `exchange` does.
                _hand_over([values for _, _, message in messages
                            for values in message.values()], SENT_REMEDY)

    def flag(self, root=0):
        """Makes a flag one rank may raise for every rank, without a collective.

        It is how a press heard on one rank (the one with the display) stops
        work on every rank: every rank makes the flag, the root raises it when
        it must, every other rank tests it as it goes, and every rank closes it
        at the end. Testing costs one test of a posted receive.

        Parameters
        ----------
        root : int, optional
            The rank that may raise it (default 0).

        Returns
        -------
        Flag
            ``raise_()`` (the root), ``raised()`` and ``close()``.

        Raises
        ------
        ValueError
            If ``root`` is not a rank.

        Notes
        -----
        Every rank makes its flags in the same order and closes each. A rank
        other than the root returns from ``close()`` once the root has raised
        or closed it; pair it with `until_all`, which the root may poll while
        the others finish.
        """
        return self.world._flag(root)

    def until_all(self, poll=None):
        """Waits for every rank to call it, calling ``poll`` while it waits.

        A barrier that keeps this rank responsive: a rank done before the
        others still hears a press (``poll`` asks for it, and raises a flag).

        Parameters
        ----------
        poll : callable, optional
            Called with no arguments while waiting, at least once.
        """
        self.world._until_all(poll)

    def _messages(self, outgoing, what):
        self._local_keys(outgoing, what)
        messages = []
        for source in sorted(outgoing):
            device = self._backend(source)
            for destination in sorted(outgoing[source]):
                self._check_gid(destination, "a message's destination")
                message = outgoing[source][destination]
                _check_message(message, source, destination, device)
                messages.append((source, destination, message))
        return messages

    def _named_sources(self, sources):
        self._local_keys(sources, "sources")
        named = {}
        for destination, received in sources.items():
            named[destination] = set()
            for source in received:
                self._check_gid(source, f"block {destination}'s source")
                named[destination].add(int(source))
        return named

    def _check_named(self, named, incoming):
        for destination, received in named.items():
            missing = sorted(received - set(incoming[destination]))
            if missing:
                raise ValueError(f"block {destination} names sources {missing}, which sent "
                                 f"it nothing; a named source sends a message, an empty "
                                 f"one if it has nothing")

    def all_gather(self, values):
        """Gathers every block's value on every rank.

        Parameters
        ----------
        values : dict of int to object
            ``{gid: value}`` for every block on this rank; small Python objects,
            which MPI pickles.

        Returns
        -------
        list
            Every block's value, indexed by global id.

        Raises
        ------
        ValueError
            If a block on this rank has no value, or a key is not one of its
            blocks.
        """
        self._every_local(values, "all_gather()")
        gathered = {}
        for part in self.world._allgather({gid: values[gid] for gid in self.local}):
            gathered.update(part)
        return [gathered[gid] for gid in range(self.count)]

    def all_reduce(self, values, op="sum"):
        """Combines every block's value by an operation.

        Parameters
        ----------
        values : dict of int to (int or float or numpy.ndarray)
            ``{gid: value}`` for every block on this rank.
        op : str, optional
            ``"sum"`` (default), ``"min"`` or ``"max"``.

        Returns
        -------
        int or float or numpy.ndarray
            The combined value, the same on every rank.

        Raises
        ------
        ValueError
            If ``op`` is unknown, there are no blocks, or a block on this rank
            has no value.

        Notes
        -----
        Values combine in order of global id, the same order whichever rank
        holds which block, so a floating-point sum has the same bits however the
        blocks are assigned.
        """
        if op not in _OPS:
            raise ValueError(f"all_reduce() takes op 'sum', 'min' or 'max', not {op!r}")
        every = self.all_gather(values)
        if not every:
            raise ValueError("all_reduce() over no blocks has no value")
        scalar, array = _OPS[op]
        result = every[0]
        for value in every[1:]:
            both_numbers = not isinstance(result, np.ndarray) and \
                not isinstance(value, np.ndarray)
            result = scalar(result, value) if both_numbers else array(result, value)
        return result

    def exclusive_scan(self, counts):
        """Computes each block's offset, the sum of the counts of the blocks before it.

        It gives where each block's share of a global numbering starts.

        Parameters
        ----------
        counts : dict of int to int
            ``{gid: count}`` for every block on this rank, each at least 0.

        Returns
        -------
        offsets : dict of int to int
            ``{gid: offset}`` for the blocks on this rank.
        total : int
            The sum of every block's count.

        Raises
        ------
        ValueError
            If a count is negative or not an integer, or a block on this rank has
            none.
        """
        every = self.all_gather(counts)
        for gid, count in enumerate(every):
            if not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError(f"exclusive_scan() takes counts that are integers of at "
                                 f"least 0; block {gid}'s is {count!r}")
        starts = np.concatenate(([0], np.cumsum(every, dtype=np.int64)))
        return {gid: int(starts[gid]) for gid in self.local}, int(starts[-1])

    def link_by_bounds(self, boxes, margin=0.0):
        """Finds each block's neighbours by their boxes.

        A neighbour is every block whose box overlaps or touches the block's box
        grown by ``margin`` on every side. Blocks that share a face touch, so a
        margin of 0 finds the neighbours of a decomposition into abutting
        pieces; a margin of ``r`` finds every block within ``r``.

        Parameters
        ----------
        boxes : dict of int to tuple of (array_like, array_like)
            ``{gid: (lower, upper)}`` for every block on this rank, two corners of
            equal length.
        margin : float, optional
            How far to grow each box (default 0.0).

        Returns
        -------
        dict of int to list of int
            ``{gid: [other gids]}`` for the blocks on this rank.

        Raises
        ------
        ValueError
            If ``margin`` is negative, a box's corners differ in length or are
            out of order, or the boxes differ in dimension.
        """
        if margin < 0:
            raise ValueError(f"link_by_bounds() takes a margin of at least 0, not {margin}")
        for gid, box in boxes.items():
            lower, upper = (np.asarray(corner, float) for corner in box)
            if lower.shape != upper.shape or lower.ndim != 1:
                raise ValueError(f"block {gid}'s box needs two corners of equal length, "
                                 f"not {box!r}")
            if (lower > upper).any():
                raise ValueError(f"block {gid}'s box has a lower corner above its upper "
                                 f"one: {box!r}")
        every = self.all_gather({gid: tuple(np.asarray(c, float) for c in box)
                                 for gid, box in boxes.items()})
        dims = {len(lower) for lower, _ in every}
        if len(dims) > 1:
            raise ValueError(f"link_by_bounds() needs boxes of one dimension, not {sorted(dims)}")
        lower = np.array([box[0] for box in every]).reshape(self.count, -1)
        upper = np.array([box[1] for box in every]).reshape(self.count, -1)
        links = {}
        for gid in self.local:
            near = np.all((lower <= upper[gid] + margin) & (lower[gid] <= upper + margin), axis=1)
            near[gid] = False
            links[gid] = [int(g) for g in np.flatnonzero(near)]
        return links


def _check_message(message, source, destination, device):
    if not isinstance(message, dict):
        raise TypeError(f"the message from block {source} to block {destination} is a "
                        f"{type(message).__name__}, not a dict of names to arrays")
    for name, values in message.items():
        if not isinstance(name, str):
            raise TypeError(f"the message from block {source} to block {destination} "
                            f"names an array {name!r}, not a string")
        if not isinstance(values, Array):
            raise TypeError(f"{name!r} in the message from block {source} to block "
                            f"{destination} is a {type(values).__name__}, not a Tack array")
        if values.layout != "aos":
            raise TypeError(f"{name!r} in the message from block {source} to block "
                            f"{destination} is a structure of arrays; send its "
                            f"components")
        if values._backend.memory_domain != device.memory_domain:
            raise ValueError(f"{name!r} in the message from block {source} to block "
                             f"{destination} is on {values.device}, not on its source "
                             f"block's device {as_device(device)}")


def _span(local):
    return "none" if not local else f"{local.start} to {local.stop - 1}"
