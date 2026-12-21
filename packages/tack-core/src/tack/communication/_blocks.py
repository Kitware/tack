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

    def exchange(self, outgoing, keep=False):
        """Sends messages between blocks and returns what each block received.

        Parameters
        ----------
        outgoing : dict of int to dict of int to dict of str to tack.Array
            ``{source: {destination: message}}`` for blocks on this rank, to any
            block: a message is a dict of names to Tack arrays on the source
            block's device.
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
            global id, or an array is not on its source block's device.

        Notes
        -----
        A message's arrays belong to the receiver afterwards: where the
        destination's device addresses the source's memory, the receiver gets
        new arrays over that memory, and the sent arrays become read-only to
        their sender (a write is refused, naming ``keep=True``), on every
        transport. Views of a sent array made before sending can still write.
        With ``keep=True`` nothing is handed over.
        """
        self._local_keys(outgoing, "exchange()")
        messages = []
        for source in sorted(outgoing):
            device = self._backend(source)
            for destination in sorted(outgoing[source]):
                self._check_gid(destination, "a message's destination")
                message = outgoing[source][destination]
                _check_message(message, source, destination, device)
                messages.append((source, destination, message))
        incoming = {gid: {} for gid in self.local}
        for source, destination, message in self.world._exchange(
                messages, self.rank_of, self.device, keep=keep):
            incoming[destination][source] = message
        if not keep:
            # Sent: the receivers' now (the mutation-rules plan's D5).
            _hand_over([values for _, _, message in messages for values in message.values()],
                       SENT_REMEDY)
        return {gid: dict(sorted(received.items())) for gid, received in incoming.items()}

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
