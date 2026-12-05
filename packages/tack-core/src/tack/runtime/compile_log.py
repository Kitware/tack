# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Why a kernel call compiled: one line per new variant on stderr (``TACK_LOG_COMPILES``).

With ``TACK_LOG_COMPILES=1`` set before Tack is imported, every variant a call
builds or loads from the disk cache logs a line::

    tack: compiled kernel=scale (pipeline.py:12) device=cpu outcome=built variants=2 \\
    frontend_ms=0.1 passes_ms=0.4 backend_ms=6.9 disk_ms=0.0 \\
    changed="a.shape[1] (baked): 32 -> 64"

- ``outcome`` is ``built`` (passes, code generation, compilation) or ``loaded``
  (from the disk cache: no passes, though a backend may still compile what was
  stored -- Metal its MSL, CUDA its PTX).
- ``variants`` is how many variants this kernel holds on this device now: a
  class collected, or a cache dropped, makes it fewer.
- The times are the host's, flat: ``frontend_ms`` the IR (lowered, or read from
  the IR caches), ``passes_ms`` the IR passes, ``backend_ms`` code generation and
  compilation (or, loaded, reading and loading the stored entry, ``disk_ms`` then
  0), ``disk_ms`` storing the new entry.
- ``changed`` compares the variant's key, part by named part
  (`kernel_utils.variant_key_parts`), with the last variant this log saw for the
  kernel on the device: not the last call, since calls that find their variant
  log nothing. The first has nothing to compare with, and says so.

A call that finds its variant in memory logs nothing, nor does the warm fast path
(`kernel_utils._fast_resolve`), which this module never touches. A line that
cannot be written is dropped: the log never changes what a call does.
"""

import sys
import weakref

from tack.runtime.dispatch import as_device, env_flag

#: Whether new variants are logged: ``TACK_LOG_COMPILES``, read when Tack is
#: imported. Tests set it directly.
enabled = env_flag("TACK_LOG_COMPILES")

#: Per kernel, weakly, the last logged variant's parts on each device (by name):
#: strings only, so the log keeps no argument, class, function or IR alive.
_last = weakref.WeakKeyDictionary()


def _where(kernel) -> str:
    code = getattr(getattr(kernel, "func", None), "__code__", None)
    if code is None:
        return ""
    return f" ({code.co_filename.rsplit('/', 1)[-1]}:{code.co_firstlineno})"


def _changes(before, after) -> str:
    if before is None:
        return "first variant logged for this kernel on this device"
    changed = [f"{name}: {before[name]} -> {after[name]}"
               for name in after if name in before and before[name] != after[name]]
    changed += [f"{name}: (none) -> {after[name]}" for name in after if name not in before]
    changed += [f"{name}: {before[name]} -> (none)" for name in before if name not in after]
    return "; ".join(changed) or "no part of the key (a variant dropped and made again)"


def logged(kernel, backend, parts, outcome, variants, times, debug=False):
    """Write the line for a new variant of ``kernel`` on ``backend``: ``parts`` its
    key's named parts, ``outcome`` ``built`` or ``loaded``, ``variants`` the
    kernel's count on the device, ``times`` ``{stage: seconds}``."""
    try:
        device = str(as_device(backend))      # "cpu", "cuda:0": tack.device's spelling
        per_device = _last.setdefault(kernel, {})
        before = per_device.get(device)
        per_device[device] = parts
        stages = " ".join(f"{stage}_ms={seconds * 1e3:.1f}" for stage, seconds in times.items())
        line = (f"tack: compiled kernel={kernel.name}{_where(kernel)} device={device} "
                f"outcome={outcome}{' debug=1' if debug else ''} variants={variants} "
                f"{stages} changed=\"{_changes(before, parts)}\"\n")
        sys.stderr.write(line)
    except Exception:                       # never let the log break a call
        pass
