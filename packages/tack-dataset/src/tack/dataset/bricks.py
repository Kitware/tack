# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A lattice sampled in bricks: the same-shaped blocks of a fine image that a surface
passes through, without the rest of the image.

The bricks are stacked along z into one structured grid with a hidden layer of cells
between each two, as a box set's groups are (``box_set.stacked``), so fields, point
expressions and flying edges take it as any structured grid. A point's position is
computed from its place in the whole lattice, so the copies of a point on the faces
bricks share have the same bits, a field computed from positions has too, and the
bricks' surfaces join exactly: ``merge_points(contour(...))`` is the surface of the
whole image.
"""

import numpy as np

import tack
from tack.arrays import _Implicit, _metadata
from tack.dataset.box_set import _hidden_layers
from tack.dataset.dataset import DataSet
from tack.dataset.ghosts import Ghosts
from tack.dataset.topology import StructuredTopology

__all__ = ["brick_grid"]


@tack.device_class
class _BrickPoints(_Implicit):
    """Point ``(i, j, kb)`` of the stack is point ``(i, j, kb % nz)`` of brick
    ``kb // nz``, at ``origin + lattice index * spacing``."""

    def __init__(self, first, frame, dims, count, dtype):
        self.first = first                  # the lattice index of each brick's lowest point
        self.frame = frame                  # origin, then spacing
        self.nx, self.ny, self.nz = dims
        self.point_dims = (dims[0], dims[1], dims[2] * count)
        _metadata(self, dims[0] * dims[1] * dims[2] * count, 3, dtype)

    @tack.func
    def get_ijk(self, at):
        b = at[2] // self.nz
        i = self.first[3 * b] + at[0]
        j = self.first[3 * b + 1] + at[1]
        k = self.first[3 * b + 2] + at[2] % self.nz
        return [self.frame[0] + i * self.frame[3], self.frame[1] + j * self.frame[4],
                self.frame[2] + k * self.frame[5]]

    @tack.func
    def get(self, p):
        rest = p // self.nx
        return self.get_ijk([p % self.nx, rest % self.ny, rest // self.ny])


def brick_grid(bricks, shape, origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0), dtype=None,
               device=None, unit=None):
    """Makes a dataset of same-shaped bricks of one lattice of points.

    Parameters
    ----------
    bricks : array_like
        Each brick's place among the bricks that would fill the lattice, three
        integers a brick: brick ``(a, b, c)`` starts at point ``(a, b, c) * shape``.
    shape : sequence of int
        The cells of a brick along x, y and z.
    origin : sequence of float, optional
        The lattice's point ``(0, 0, 0)`` (default zero).
    spacing : sequence of float, optional
        The distances between its points (default one).
    dtype : tack.ScalarType, optional
        Type of the positions; by default the default float type.
    device : str or tack.Device, optional
        Device of the dataset; by default the default device.
    unit : str or sequence of str or None, optional
        Coordinate units in x, y, z order, or one shared unit.

    Returns
    -------
    DataSet
        A structured grid of the bricks one after another along z, the layer of
        cells between two bricks hidden. Points on faces bricks share are each
        brick's own, at the same positions to the bit.

    Raises
    ------
    ValueError
        If there are no bricks, or ``bricks`` is not three integers a brick, or
        ``shape`` is not three positive integers, or a point's lattice index does
        not fit in 32 bits.
    """
    dtype = tack.get_default_float() if dtype is None else dtype
    cells = np.asarray(shape)
    if cells.shape != (3,) or cells.dtype.kind not in "iu" or (cells < 1).any():
        raise ValueError(f"shape must be three positive integers, not {shape!r}")
    places = np.asarray(bricks)
    if places.ndim != 2 or places.shape[1] != 3 or places.dtype.kind not in "iu" or not len(places):
        raise ValueError("bricks must be three integers a brick, for at least one brick")
    # Places and cells within 32 bits first, so that their products cannot wrap in 64.
    if (int(places.min()) < -2**31 or int(places.max()) >= 2**31 or int(cells.max()) >= 2**31):
        raise ValueError("the bricks' points must have lattice indices within 32-bit integers")
    cells, places = cells.astype(np.int64), places.astype(np.int64)
    start = places * cells
    if start.min() < -2**31 or (start + cells).max() >= 2**31:
        raise ValueError("the bricks' points must have lattice indices within 32-bit integers")
    frame = np.concatenate([np.broadcast_to(np.asarray(v, float), (3,)) for v in (origin, spacing)])
    dims, count = tuple(int(c) + 1 for c in cells), len(places)
    with tack.get_default_device() if device is None else tack.device(device):
        first = tack.array(start.astype(np.int32).ravel())
        points = _BrickPoints(first, tack.array(frame.astype(dtype.numpy_dtype)), dims, count, dtype)
        grid = StructuredTopology((dims[0], dims[1], dims[2] * count))
        data = DataSet(grid, points, dtype=dtype, unit=unit)
        marks = tack.empty((grid.num_cells,), tack.u8)
        _hidden_layers(int(cells[0] * cells[1]), int(cells[2]), int(Ghosts.HIDDENCELL), marks)
        data.ghosts = Ghosts(cells=marks)
    return data
