# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Kernel launches resolved and built once, to queue again (`Kernel.prepare`).

A call resolves its variant, writes its scalars, binds its arrays and builds
the driver's arguments every time. A prepared launch does that once, in
`GPUBackend.prepare`, and queues what it built (`GPUBackend.launch_prepared`).
See ``docs/design/plans/prepared-launches.md``.
"""

from tack.runtime import dispatch

_SCALARS = dispatch._SCALARS


class PreparedLaunch:
    """Holds a kernel launch resolved and built once, which calling queues again.

    `tack.Kernel.prepare` makes one.

    Parameters
    ----------
    kernel : tack.Kernel
        The kernel.
    args : tuple
        Its arguments, as a call takes them.

    Notes
    -----
    A prepared launch holds its arguments, so its arrays live as long as it
    does. It is used from one thread at a time.
    """

    def __init__(self, kernel, args):
        self._kernel = kernel
        self._args = tuple(args)
        code = kernel.func.__code__
        self._names = code.co_varnames[:code.co_argcount]
        self._backend = dispatch.launch_backend(kernel.name, self._args)
        prepare = getattr(self._backend, "prepare", None)
        self._state = (None if prepare is None or _calls() else
                       kernel._checked(self._backend, prepare, kernel, self._args))

    def __call__(self, **scalars):
        """Queues the launch.

        Parameters
        ----------
        **scalars : int, float or bool
            New values of scalar arguments, by name; they are kept for the
            launches after this one.

        Raises
        ------
        TypeError
            If a name is not one of the kernel's scalar arguments.
        """
        if scalars:
            self._set(scalars)
        state = self._state
        if state is None or _calls():
            self._kernel(*self._args)
        else:
            self._backend.launch_prepared(state)

    def _set(self, scalars):
        args = list(self._args)
        name = self._kernel.name
        for key, value in scalars.items():
            if key not in self._names:
                raise TypeError(f"Kernel '{name}' has no argument '{key}'")
            i = self._names.index(key)
            if type(args[i]) not in _SCALARS or type(value) not in _SCALARS:
                raise TypeError(f"Kernel '{name}': '{key}' is not a scalar argument; "
                                f"prepare another launch for other arrays")
            args[i] = value
        self._args = tuple(args)
        if self._state is not None:
            self._kernel._checked(self._backend, self._backend.rebind_prepared,
                                  self._state, self._args)

    def __repr__(self):
        return f"PreparedLaunch({self._kernel.name})"


def _calls() -> bool:
    """Whether launches go through a call instead: in debug mode (hidden
    arguments and a check per launch) or inside `tack.run_on` (arrays read
    through copies made per call)."""
    return dispatch._debug or (dispatch._open_run_on and dispatch.running_on() is not None)
