# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Batches sized by the memory there is (``docs/design/plans/filters-memory.md``, D10).

A filter whose working memory is per input entity (a cell, a corner, a face
record) and whose output is smaller works through its input in batches when the
whole would not fit, and whole when it does: one answer to "how many at once?"
for every such filter.

- **Whole when it fits.** The room is the device's budget less what is live
  (``tack.set_memory_budget``), if it has one, else the device's free memory less
  a margin (``tack.memory_info().device_free``). Where neither is known (the CPU
  on macOS reports no free memory) the work is done whole, as before.
- **Batches when it does not,** each holding at least ``_LEAST`` entities, so a
  GPU stays busy, and processed in order: a filter's results are the same, bit for
  bit, in any number of batches, since batches are ranges of its input and its
  output is written in their order.

``batch_count`` gives the number of batches; ``bucket_ranges`` cuts a counting
sort's buckets (``offsets``, one more than the buckets) into that many ranges of
about equal entries, never splitting a bucket; ``done`` ends a batch, so that what
it dropped is free before the next one allocates.
"""

import itertools

import tack

#: The fewest entities a batch holds, whatever the room: a few million keep a
#: GPU's launches large (not measured per backend).
_LEAST = 1 << 22

#: The part of the device's free memory a batch may take, when it has no budget:
#: the rest is left to other allocations of the filter and to other libraries.
_FREE_SHARE = 0.75


def room(device=None):
    """Gives the bytes a batch may use on a device.

    Returns
    -------
    int or None
        The budget less the live arrays (at least 0) where a budget is set, else
        ``_FREE_SHARE`` of the driver's free memory, else None (unknown).
    """
    info = tack.memory_info(device)
    if info.budget is not None:
        return max(info.budget - info.live, 0)
    if info.device_free is not None:
        return int(info.device_free * _FREE_SHARE)
    return None


def batch_count(total, nbytes, device=None):
    """Gives how many batches ``total`` entities of ``nbytes`` each take.

    Parameters
    ----------
    total : int
        The entities to work through.
    nbytes : int
        The working bytes an entity needs.
    device : tack.Device or str, optional
        The device the work runs on; the default device if None.

    Returns
    -------
    int
        1 when the whole fits the room (or the room is unknown), else as many as
        keep each batch within it, each batch holding at least ``_LEAST``
        entities.
    """
    space = room(device)
    need = total * nbytes
    if space is None or need <= space or total <= _LEAST:
        return 1
    per = max(space // max(nbytes, 1), _LEAST)
    return -(-total // per)


def bucket_ranges(offsets, nbuckets, batches):
    """Gives ``batches`` ranges of buckets of about equal entries.

    Parameters
    ----------
    offsets : tack.Array
        Each bucket's first entry, ``nbuckets + 1`` of them, the last the total.
    nbuckets : int
        The buckets.
    batches : int
        The ranges to cut them into.

    Returns
    -------
    list of tuple
        ``(lo, hi, base, end)``: buckets ``[lo, hi)``, holding entries ``[base,
        end)``. The ranges cover the buckets in order; a bucket is never split, so
        a range holds at most one bucket more than its share.
    """
    total = int(offsets[nbuckets])
    bounds = [0]
    for k in range(1, batches):
        # The first bucket starting at or past this batch's share of the entries,
        # found by bisection, a few elements read.
        want, lo, hi = total * k // batches, bounds[-1], nbuckets
        while lo < hi:
            mid = (lo + hi) // 2
            if int(offsets[mid]) < want:
                lo = mid + 1
            else:
                hi = mid
        bounds.append(lo)
    bounds.append(nbuckets)
    ranges = []
    for lo, hi in itertools.pairwise(bounds):
        if hi > lo:
            ranges.append((lo, hi, int(offsets[lo]), int(offsets[hi])))
    return ranges


def done(batches, device=None):
    """Ends one of ``batches`` batches: waits for the device when there are more
    than one, so the arrays the batch dropped are freed before the next batch
    allocates its own.

    A backend that queues launches keeps the arrays a queued launch uses until it
    completes (Metal holds them with its command buffer), so without the wait
    every batch's working arrays would be held at once, as the whole's are. One
    batch waits for nothing.

    Parameters
    ----------
    batches : int
        The batches the work is in.
    device : tack.Device or str, optional
        The device the work runs on; the default device if None.
    """
    if batches > 1:
        (tack.get_default_device() if device is None else tack.device(device)).synchronize()
