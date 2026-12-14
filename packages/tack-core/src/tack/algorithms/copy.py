# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Array copy and fill utilities, each a kernel on its arrays' device.

Usage:
    from tack import algorithms
    from tack.algorithms.copy import copy_with_offset

    algorithms.copy(src, dst, n)
    algorithms.fill_value(array, value, n)
    copy_with_offset(src, dst, dst_offset, n)
"""

import tack


@tack.kernel
def _copy_kernel(src, dst, n):
    for i in range(n):
        dst[i] = src[i]


@tack.kernel
def _fill_kernel(dst, val, n):
    for i in range(n):
        dst[i] = val


@tack.kernel
def _affine_kernel(dst, start, step, n):
    """dst[i] = start + step * i: an integer range, in i64 and stored as dst's type."""
    for i in range(n):
        dst[i] = start + step * tack.i64(i)


@tack.kernel
def _copy_offset_kernel(src, dst, dst_offset, n):
    """Copy n elements from src into dst starting at dst_offset."""
    for i in range(n):
        dst[dst_offset + i] = src[i]


def copy(src, dst, n):
    """Copies the first ``n`` elements of one array into another with a kernel.

    Parameters
    ----------
    src : tack.Array or tack.arrays implicit array
        Array to read.
    dst : tack.Array
        Array to write, of at least ``n`` elements.
    n : int
        Number of elements to copy.
    """
    _copy_kernel(src, dst, n)


def copy_with_offset(src, dst, dst_offset, n):
    """Copies the first ``n`` elements of ``src`` into ``dst`` from an offset, with a kernel.

    Parameters
    ----------
    src : tack.Array or tack.arrays implicit array
        Array to read.
    dst : tack.Array
        Array to write, of at least ``dst_offset + n`` elements.
    dst_offset : int
        Index in ``dst`` of the first element written.
    n : int
        Number of elements to copy.
    """
    _copy_offset_kernel(src, dst, dst_offset, n)


def fill_value(dst, value, n):
    """Fills the first ``n`` elements of an array with a value, with a kernel.

    Parameters
    ----------
    dst : tack.Array
        Array to write.
    value : int or float
        Value to store, converted to the array's element type.
    n : int
        Number of elements to fill.
    """
    _fill_kernel(dst, value, n)
