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

#: u64 values an entry holds: the address of the array's first element (its
#: first component's), its length in elements, then for an array that is a
#: window of a grid (``tack.arrays.Window``) the window's elements along x, y
#: and z and the grid's row and plane strides, and for components stored apart
#: (``tack.arrays.Components``, an SOA array) the scalars from one component to
#: the next, signed. A plain array leaves the rest zero.
ENTRY = 8
ADDRESS, LENGTH, NX, NY, NZ, ROW, PLANE, COMPONENT_STRIDE = range(ENTRY)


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
        parts = [_described(item, position) for position, item in enumerate(arrays)]
        element = parts[0].element if parts else dtype
        if dtype is not None and parts and dtype != element:
            raise TypeError(f"ArrayTable: dtype={dtype!r} but the arrays hold {element!r}")
        for position, part in enumerate(parts):
            if part.element != element:
                raise TypeError(f"ArrayTable holds arrays of one element type: array 0 "
                                f"holds {element!r}, array {position} {part.element!r}")
            if (bool(part.grid), part.components) != (bool(parts[0].grid), parts[0].components):
                raise TypeError(f"ArrayTable holds arrays of one layout: array 0 is "
                                f"{parts[0].layout}, array {position} {part.layout}")
        shape = getattr(element, 'shape', ())
        if len(shape) > 1:
            raise TypeError(f"ArrayTable: matrix elements ({element!r}) are not supported")
        if parts:
            backend = parts[0].buffers[0][1]._backend
            for position, part in enumerate(parts):
                for _, owner in part.buffers:
                    if owner._backend.memory_domain != backend.memory_domain:
                        raise ValueError(f"ArrayTable holds arrays on one device: array "
                                         f"0 is on {backend.label}, array {position} on "
                                         f"{owner._backend.label}")
        else:
            backend = backend_of(device) if device is not None else get_backend()
        if not backend.reads_array_tables:
            raise NotImplementedError(
                f"ArrayTable: kernels on {backend.label} do not read array tables")

        entries = np.zeros((len(parts), ENTRY), np.uint64)
        spans = []
        reads = {}
        for b, part in enumerate(parts):
            entries[b] = part.entry()
            for buffer, _ in part.buffers:
                reads[id(buffer)] = buffer
                try:
                    start, end = buffer.span      # host memory: the CPU's alias check
                except AttributeError:
                    continue
                if end > start:
                    spans.append((start, end))
        stored = array(entries.reshape(-1), u64, device=backend)
        super().__init__(u64, stored._shape, stored._buffer, writable=False, device=backend)
        self._stored = stored           # the buffer's owner, which must outlive it
        # The arrays' storage, for a backend whose launch must make memory it
        # reaches through addresses resident and wait-for-able (Metal).
        self._buffer._reads = tuple(reads.values())
        self._vector_n = ENTRY
        self._logical_shape = (len(parts),)
        self._arrays = arrays
        self._element = element
        grid = bool(parts[0].grid) if parts else False
        components = bool(parts[0].components) if parts else False
        # What lowering is told of a table parameter: its scalar type and the
        # element's width (None for scalars). Part of the IR's and the
        # variant's keys; the number of arrays is not.
        self._table_element = (element.scalar_dtype if shape else element,
                               shape[0] if shape else None, grid, components)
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


class _Part:
    """One array of a table, as an entry describes it (`ENTRY`)."""

    def __init__(self, element, address, length, buffers, grid=None, components=False,
                 stride=0):
        self.element, self.address, self.length = element, address, length
        self.buffers, self.grid, self.components, self.stride = (
            buffers, grid, components, stride)

    @property
    def layout(self):
        return ("a window" if self.grid else "a flat array") + (
            ", its components apart" if self.components else "")

    def entry(self):
        nx, ny, nz, row, plane = self.grid or (0, 0, 0, 0, 0)
        return np.array([self.address, self.length, nx, ny, nz, row, plane,
                         self.stride & (2**64 - 1)], np.uint64)


def _stored(values):
    """A stored 1-D array of whole elements (an implicit array's ``_Explicit``
    wrapping unwrapped), or None."""
    from tack.arrays import _Explicit

    if isinstance(values, _Explicit):
        values = values.values
    if (isinstance(values, Array) and not isinstance(values, (ArrayTable, SoaArray))
            and values.layout == "aos" and values.ndim == 1):
        return values
    return None


def _placed(values):
    """``(stored array, first element, grid)`` of a stored array or a ``Window`` of
    one (``grid`` its ``(nx, ny, nz, row, plane)``, else None); or None."""
    from tack.arrays import Window

    if isinstance(values, Window):
        base = _stored(values.base)
        if base is None:
            return None
        nx, ny, nz = values._window_size
        return base, values.offset, (nx, ny, nz, values.row, values.plane)
    base = _stored(values)
    return None if base is None else (base, 0, None)


def _described(item, position):
    """``item`` as a table's entry: a stored 1-D array, a ``Window`` of one, or the
    components of a vector stored apart -- ``tack.arrays.Components`` of such
    scalar arrays, or an SOA array -- one component to the next the same number of
    scalars apart (an AMReX FAB's, slowest)."""
    from tack import arrays

    if isinstance(item, SoaArray):
        components = item.components
    elif isinstance(item, arrays._Implicit) and type(item).__name__.startswith(
            "_Components"):
        components = [getattr(item, f"c{c}") for c in range(arrays.width_of(item))]
    else:
        components = None
    if components is None:
        placed = _placed(item)
        if placed is None and isinstance(item, Array) and item.ndim != 1:
            raise ValueError(f"ArrayTable holds 1-D arrays; array {position} has shape "
                             f"{item.shape} (reshape it first)")
        if placed is None:
            raise TypeError(f"ArrayTable holds stored 1-D arrays, windows of them "
                            f"(tack.arrays.Window) or their components "
                            f"(tack.arrays.Components); item {position} is "
                            f"{type(item).__name__}")
        base, first, grid = placed
        width = base._vector_n if hasattr(base, "_vector_n") else 1
        if getattr(base, "_matrix_shape", None):
            raise TypeError(f"ArrayTable: matrix elements ({base.dtype!r}) are not "
                            f"supported")
        size = base.scalar_dtype.bits // 8
        address = base._buffer.device_address + first * width * size
        length = grid[0] * grid[1] * grid[2] if grid else base.shape[0]
        return _Part(base.dtype, address, length, [(base._buffer, base)], grid)
    placed = [_placed(c) for c in components]
    if any(p is None or hasattr(p[0], "_vector_n") for p in placed):
        raise TypeError(f"ArrayTable: item {position}'s components must each be a stored "
                        f"scalar array or a window of one")
    if len({p[2] for p in placed}) != 1 or len({p[0].dtype for p in placed}) != 1:
        raise TypeError(f"ArrayTable: item {position}'s components differ in type or "
                        f"window")
    scalar = placed[0][0].dtype
    size = scalar.bits // 8
    addresses = [p[0]._buffer.device_address + p[1] * size for p in placed]
    stride = (addresses[1] - addresses[0]) // size
    if stride <= 0:
        raise ValueError(f"ArrayTable: item {position}'s components are not in ascending "
                         f"order in memory")
    if any((a - addresses[0]) != c * stride * size for c, a in enumerate(addresses)):
        raise ValueError(f"ArrayTable: item {position}'s components are not evenly "
                         f"spaced in memory (as a FAB's are); join them first")
    grid = placed[0][2]
    length = grid[0] * grid[1] * grid[2] if grid else placed[0][0].shape[0]
    from tack.lang.types import _element
    return _Part(_element(scalar, (len(placed),)), addresses[0], length,
                 [(p[0]._buffer, p[0]) for p in placed], grid, True, stride)
