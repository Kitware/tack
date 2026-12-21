# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Stopping a running algorithm from outside.

An algorithm that runs long looks, at points of its own choosing (between launches,
rounds or pieces), whether its caller wants it to stop, and raises ``Stopped`` if so.
The caller says how to tell with ``stop_when``::

    with td.stop_when(cancelled.is_set):
        lines = td.streamlines(data, "velocity", seeds, 0.01, 5000)   # may raise Stopped

Where an algorithm looks depends on the algorithm: one kernel launch is never
interrupted. Over pieces on several ranks the decision is collective (any rank
stopping stops every rank), so no rank is left waiting in an exchange. Tack's VTK
algorithms stop this way when VTK's abort flag is set (``CheckAbort()``).

The setting belongs to the current Python context. A new asyncio task inherits
the context in which it was created.
"""

import contextlib
import contextvars

__all__ = ["Stopped", "check_stop", "stop_when", "stopping"]

_should_stop = contextvars.ContextVar("tack_dataset_should_stop", default=None)


class Stopped(Exception):
    """An algorithm stopped because ``stop_when``'s function said so.

    What it was making is incomplete and was dropped; its inputs are as they were.
    """


@contextlib.contextmanager
def stop_when(should_stop):
    """Stops algorithms that look for it once ``should_stop()`` is true.

    Within the block, an algorithm that runs long calls ``should_stop`` at points
    of its own choosing and raises `Stopped` when it returns true.

    Parameters
    ----------
    should_stop : callable or None
        Called with no arguments from the algorithm's thread at each point it
        looks; it must be quick. ``None`` stops nothing.

    Yields
    ------
    None

    Notes
    -----
    Blocks nest: the innermost applies. A fresh context starts with no
    callback. A copied context initially shares the current callback.

    Examples
    --------
    >>> import threading
    >>> cancelled = threading.Event()
    >>> with stop_when(cancelled.is_set):
    ...     stopping()
    False
    """
    token = _should_stop.set(should_stop)
    try:
        yield
    finally:
        _should_stop.reset(token)


def stopping():
    """Whether the caller wants the running algorithm to stop.

    For an algorithm that must decide with others before raising, as over ranks:
    it combines this answer with theirs (``tack.communication.Blocks.all_reduce``)
    and raises `Stopped` on every rank if any said yes.

    Returns
    -------
    bool
        ``True`` if the innermost `stop_when`'s function says so.
    """
    should_stop = _should_stop.get()
    return should_stop is not None and bool(should_stop())


def check_stop():
    """Raises `Stopped` if the caller wants the running algorithm to stop.

    An algorithm of one's own calls it between its launches, where stopping
    leaves nothing half done. Not between steps that every rank must take
    together: there, use `stopping` and decide with the other ranks.

    Raises
    ------
    Stopped
        If the innermost `stop_when`'s function returns true.
    """
    if stopping():
        raise Stopped("stopped by its caller")


@contextlib.contextmanager
def _unchecked(when=True):
    """Within the block (if ``when``), ``check_stop`` and ``stopping`` say no: for
    work between collective steps, where a rank stopping alone would leave the
    others waiting, and for work that changes state a stop part way would leave
    half changed."""
    if not when:
        yield
        return
    token = _should_stop.set(None)
    try:
        yield
    finally:
        _should_stop.reset(token)
