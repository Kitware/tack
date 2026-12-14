# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A table of arrays: many separately allocated arrays read by one launch.

A kernel reads ``table[b, k]``, element ``k`` of the table's array ``b``,
wherever each array is: one argument however many arrays, and one compiled
kernel however many arrays a call's table holds. It is how the AMR box set
reads boxes that each hold their own array (an AMReX FAB, a VTK array
shared box by box) without joining them by a copy
(``docs/design/plans/box-set-tables.md``).

A table is passed to a kernel as an array of entries, one per array: its
address and its length in elements (``ENTRY`` u64 values; the
``ArrayTable`` itself is that array, read-only). Lowering turns
``table[b, k]`` into a load of entry ``b``'s address and an
``IRIndirectLoad`` through it (`tack.lang.lowering.arrays`); debug mode
checks ``b`` against the entries and ``k`` against the array's length.
Dispatch treats the table as the array it is and, for the CPU's alias
check, its arrays as read (`overlaps`).
"""

from bisect import bisect_right

import numpy as np

from tack.lang.array import Array, SoaArray, array
from tack.lang.types import u64

#: u64 values an entry holds: the array's address and its length in elements.
ENTRY = 2


class ArrayTable(Array):
    """Holds a list of arrays that a kernel reads as one argument, ``table[b, k]``.

    Each array is 1-D, and all have one element type and live on one device.
    In a kernel, ``table[b, k]`` reads element ``k`` of array ``b`` (a vector
    for a vector element type), and ``len(table)`` is the number of arrays.
    A kernel reads a table and never writes through it. A launch reads the
    arrays where they are, with no copy, and one compiled kernel serves any
    number of arrays.

    The table holds its arrays, so they live while it does. It records their
    addresses when it is made: memory Tack did not allocate (``wrap_ptr``, a
    DLPack import) must stay where it is while the table is used, and a table
    over such memory belongs to one step of a simulation, made again for the
    next.

    The table is the array of its entries (an address and a length each),
    read-only; ``arrays`` and ``element_dtype`` describe what it holds.
    Kernels read tables on the CPU, CUDA, HIP, Level Zero and Metal.

    Parameters
    ----------
    arrays : sequence of Array
        The arrays, each 1-D, of one element type, on one device.
    dtype : tack type, optional
        The element type, needed only for a table of no arrays.
    device : str or tack.Device, optional
        The device, for a table of no arrays; else the arrays'.

    Raises
    ------
    TypeError
        For something other than an array, an array stored one component per
        array (``layout="soa"``), elements of differing types, or matrix
        elements.
    ValueError
        For an array of more than one dimension, or arrays on devices whose
        memory differs.
    NotImplementedError
        For arrays on a device whose kernels do not read tables (Warp).
    """

    def __init__(self, arrays, dtype=None, *, device=None):
        from tack.runtime.dispatch import backend_of, get_backend

        arrays = tuple(arrays)
        if not arrays and dtype is None:
            raise TypeError("ArrayTable of no arrays needs its element type: dtype=")
        for position, item in enumerate(arrays):
            if not isinstance(item, Array) or isinstance(item, ArrayTable):
                raise TypeError(f"ArrayTable holds arrays; item {position} is "
                                f"{type(item).__name__}")
            if isinstance(item, SoaArray):
                raise TypeError(f"ArrayTable: array {position} stores one component per "
                                "array (layout='soa'); a table holds arrays of whole "
                                "elements")
            if item.ndim != 1:
                raise ValueError(f"ArrayTable holds 1-D arrays; array {position} has "
                                 f"shape {item.shape} (reshape it first)")
        element = arrays[0].dtype if arrays else dtype
        if dtype is not None and arrays and dtype != element:
            raise TypeError(f"ArrayTable: dtype={dtype!r} but the arrays hold {element!r}")
        for position, item in enumerate(arrays):
            if item.dtype != element:
                raise TypeError(f"ArrayTable holds arrays of one element type: array 0 "
                                f"holds {element!r}, array {position} {item.dtype!r}")
        shape = getattr(element, 'shape', ())
        if len(shape) > 1:
            raise TypeError(f"ArrayTable: matrix elements ({element!r}) are not supported")
        if arrays:
            backend = arrays[0]._backend
            for position, item in enumerate(arrays):
                if item._backend.memory_domain != backend.memory_domain:
                    raise ValueError(f"ArrayTable holds arrays on one device: array 0 is "
                                     f"on {arrays[0].device}, array {position} on "
                                     f"{item.device}")
        else:
            backend = backend_of(device) if device is not None else get_backend()
        if not backend.reads_array_tables:
            raise NotImplementedError(
                f"ArrayTable: kernels on {backend.label} do not read array tables")

        entries = np.empty((len(arrays), ENTRY), np.uint64)
        spans = []
        for b, item in enumerate(arrays):
            buffer = item._buffer
            entries[b, 0] = buffer.device_address
            entries[b, 1] = item.shape[0]
            try:
                start, end = buffer.span          # host memory: the CPU's alias check
            except AttributeError:
                continue
            if end > start:
                spans.append((start, end))
        stored = array(entries.reshape(-1), u64, device=backend)
        super().__init__(u64, stored._shape, stored._buffer, writable=False, device=backend)
        self._stored = stored           # the buffer's owner, which must outlive it
        # The arrays' storage, for a backend whose launch must make memory it
        # reaches through addresses resident and wait-for-able (Metal).
        self._buffer._reads = tuple(item._buffer for item in arrays)
        self._vector_n = ENTRY
        self._logical_shape = (len(arrays),)
        self._arrays = arrays
        self._element = element
        # What lowering is told of a table parameter: its scalar type and the
        # element's width (None for scalars). Part of the IR's and the
        # variant's keys; the number of arrays is not.
        self._table_element = (element.scalar_dtype if shape else element,
                               shape[0] if shape else None)
        self._sig = (0, self.dtype, self.shape, self._logical_shape, ENTRY, None, "aos",
                     ("table", *self._table_element))
        # The arrays' storage merged into disjoint ranges, sorted, for the
        # alias check of a call that writes an array (`overlaps`).
        merged = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self._starts = [s for s, _ in merged]
        self._ends = [e for _, e in merged]

    @property
    def arrays(self) -> tuple:
        """Gives the arrays the table holds, in order."""
        return self._arrays

    @property
    def element_dtype(self):
        """Gives the type of an element of the table's arrays."""
        return self._element

    def overlaps(self, start: int, end: int) -> bool:
        """Whether any of the table's arrays shares a byte with ``[start, end)``."""
        i = bisect_right(self._ends, start)
        return i < len(self._starts) and self._starts[i] < end

    def __repr__(self):
        return (f"ArrayTable({len(self._arrays)} arrays of {self._element!r}, "
                f"device={self.device})")


def reads_through_tables(ir_func) -> bool:
    """Whether a kernel reads memory through an array table's addresses
    (`IRIndirectLoad`), which Level Zero must be told (indirect access)."""
    from tack.lang import ir
    from tack.lang.ir_traversal import walk_ir
    return any(isinstance(node, ir.IRIndirectLoad) for node in walk_ir(ir_func.body))
