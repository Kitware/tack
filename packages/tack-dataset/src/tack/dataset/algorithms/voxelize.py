# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``voxelize``: data onto an image's voxels -- the fraction of each voxel the data
covers and each field's mean over that part, by sampling every voxel."""

import numpy as np

import tack
from tack import arrays
from tack.arrays import UniformCoordinates
from tack.dataset import units
from tack.dataset.dataset import DataSet, Field
from tack.dataset.spaces import Values

__all__ = ['voxelize']

#: Samples per batch: what one probe takes at a time. Its working memory is about
#: 150 bytes a sample over a hierarchy's ranks (the points routed and their values
#: replied); 2**20 took the time 2**22 did on AMR-Wind, with a quarter the peak.
_BATCH = 1 << 20


@tack.kernel
def _samples(coords, v0, cx, cy, kx, ky, kz, hx, hy, hz, dx, dy, dz, per, out):
    # Sample s of voxel v0 + t // per: the voxel's index plus (s + 1/2) / k along
    # each axis the image has cells on (plus 0 on the others), through the
    # image's coordinates, moved from its origin to the data's.
    for t in range(out.shape[0]):
        v = v0 + t // per
        s = t % per
        i = v % cx
        j = (v // cx) % cy
        m = v // (cx * cy)
        a = s % kx
        b = (s // kx) % ky
        c = s // (kx * ky)
        x = coords.get_ijk([i + (a + hx) / kx, j + (b + hy) / ky, m + (c + hz) / kz])
        out[t] = [x[0] + dx, x[1] + dy, x[2] + dz]


@tack.kernel
def _fractions(valid, v0, per, fraction, hidden, n):
    for v in range(n):
        inside = 0
        for s in range(per):
            inside += valid[v * per + s]
        fraction[v0 + v] = inside / per
        hidden[v0 + v] = 0 if inside > 0 else 1


@tack.kernel
def _means(values, valid, v0, per, out, n):
    # Each voxel's mean over its samples inside, in sample order (the same bits
    # every run); 0 where none is.
    for v in range(n):
        total = out[v0 + v] * 0.0
        inside = 0
        for s in range(per):
            if valid[v * per + s] == 1:
                total += values[v * per + s]
                inside += 1
        out[v0 + v] = total / inside if inside > 0 else total


def _like(data):
    """A dataset standing for ``data``'s frame and type: itself, a first piece or box,
    an octree's roots; on a rank with no pieces or boxes, a piece of nothing in the
    others' frame (``_stand_in``, so collective for pieces and hierarchies)."""
    from tack.dataset.algorithms._common import _stand_in
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.octree import OctreeDataSet
    from tack.dataset.partitioned import PartitionedDataSet, common_origin

    if isinstance(data, OctreeDataSet):
        return data.roots
    if isinstance(data, AMRDataSet):
        data = data._as_pieces()
    if isinstance(data, PartitionedDataSet):
        nothing = _stand_in(data, common_origin(data, "voxelize"))
        return nothing if nothing is not None else next(iter(data))
    return data


def _share(data, grid, coords, k, fields, n, batch):
    """``(first, last, rounds, world)``: the voxels ``[first, last)`` this rank samples,
    in ``rounds`` probes of ``batch`` voxels at most, and the world whose ranks
    sample the rest (``None``: all of them here). Over ranks that all give the same
    image (and samples and fields), each samples its share and ``_gathered`` joins
    the shares, rather than every rank sampling every voxel; every rank probes as
    many times, since a probe over ranks is collective. Collective where ``data``
    is over more than one rank."""
    world = getattr(data, "world", None)
    if world is not None and world.size > 1:
        key = (tuple(coords.dims), tuple(coords._origin), tuple(coords._spacing),
               np.asarray(coords._matrix, np.float64).tobytes(), tuple(grid.origin),
               str(grid.dtype), k, None if fields is None else list(fields),
               sorted(grid.fields))
        keys = world._allgather(key)
        if all(other == key for other in keys):
            share = -(-n // world.size)
            first = min(n, world.rank * share)
            return first, min(n, first + share), -(-share // batch), world
    return 0, n, -(-n // batch), None


def _gathered(world, first, last, arrays_):
    """Each of ``arrays_`` (an element a voxel, this rank's ``[first, last)`` written)
    made whole on every rank from every rank's share, the shares in rank order."""
    mine = [a.numpy()[first:last] for a in arrays_]
    shares = world._allgather(mine)
    for i, array in enumerate(arrays_):
        tack.copyto(array, np.concatenate([part[i] for part in shares]))


def voxelize(data, grid, fields=None, samples=4):
    """Samples a dataset on an image's voxels: the share each covers and fields' means.

    It is what a simulation's fields are on a uniform grid for analysis or
    learning. Each voxel is sampled at ``samples`` points along each axis it
    spans (``samples ** 3`` in 3D, ``** 2`` on a 2D image), evenly, at the
    centres of its sub-voxels; a sample is inside where ``probe`` finds a
    cell holding it, and takes ``probe``'s value there. So ``fraction`` is
    right to about one sample's share, and a mean is the samples' mean, not
    an integral; more samples cost more probes. Over MPI ranks that all give the
    same image, each rank samples a share of the voxels and every rank gets
    the whole image.

    Parameters
    ----------
    data : DataSet, PartitionedDataSet, AMRDataSet or OctreeDataSet
        Anything ``probe`` takes: a dataset, pieces over MPI ranks, an AMR
        hierarchy (its finest level at each sample) or an octree.
    grid : DataSet
        An image (``uniform_grid``), in ``data``'s spatial unit.
    fields : sequence, optional
        The point and cell fields with a basis to average, by key; all by
        default.
    samples : int, optional
        The samples along each axis of a voxel, at least 1 (default 4).

    Returns
    -------
    DataSet
        The image, keeping its fields, with ``fraction``, the share of each
        voxel's volume the data covers, and each field's mean over that
        share, as cell data, on the image's device, at its origin and time.
        A voxel the data does not reach is hidden (``HIDDENCELL``), its means
        0.

    Raises
    ------
    TypeError
        If ``grid`` is not an image.
    ValueError
        If ``samples`` is below 1, or the two spatial units differ.
    """
    from tack.dataset.algorithms._extract import _vertices
    from tack.dataset.algorithms.probe import _prober
    from tack.dataset.ghosts import Ghosts, keep_marks
    from tack.dataset.topology import StructuredTopology

    coords = grid.geometry.values
    if not isinstance(coords, UniformCoordinates) or \
            not isinstance(grid.topology, StructuredTopology):
        raise TypeError("voxelize goes onto an image's voxels (uniform_grid)")
    k = int(samples)
    if k < 1:
        raise ValueError(f"samples is at least 1 a side, not {samples!r}")
    like = _like(data)
    units.check("voxelize's data and image spatial units", like.unit, grid.unit)
    cells = [max(d - 1, 1) for d in coords.dims]
    spans = [d > 1 for d in coords.dims]
    ks = [k if s else 1 for s in spans]
    halves = [0.5 if s else 0.0 for s in spans]
    per = int(np.prod(ks))
    n = grid.num_cells
    shift = np.asarray(grid.origin, np.float64) - np.asarray(like.origin, np.float64)
    device = grid.device
    batch = max(1, _BATCH // per)
    first, last, rounds, world = _share(data, grid, coords, k, fields, n, batch)
    prober = _prober(data, fields) if rounds else None
    with device:
        fraction = tack.empty((n,), like.dtype)
        hidden = tack.empty((n,), tack.u8)
        means = {}
        for r in range(rounds):
            v0 = first + r * batch
            nb = max(0, min(batch, last - v0))
            points = tack.empty((nb * per,), tack.vec3(like.dtype))
            _samples(coords, v0, cells[0], cells[1], ks[0], ks[1], ks[2], *halves, *shift,
                     per, points)
            probed = prober(_vertices(points, like))
            valid = probed.fields["valid"].values
            _fractions(valid, v0, per, fraction, hidden, nb)
            for name, field in probed.fields.items():
                if name == "valid" or name in grid.fields:
                    continue
                values = field.values
                if name not in means:
                    width = arrays.width_of(values)
                    dtype = arrays.dtype_of(values)
                    dtype = dtype if dtype.numpy_dtype.kind == "f" else like.dtype
                    means[name] = (tack.zeros((n,), tack.vec(width, dtype) if width else dtype),
                                   field.unit)
                _means(values, valid, v0, per, means[name][0], nb)
            # One batch's samples live at a time: the next is made after these go.
            points = probed = valid = values = field = None
        if world is not None:
            _gathered(world, first, last, [fraction, hidden] + [m for m, _ in means.values()])
    out = dict(grid.fields)
    space = Values(grid, "cells")
    out["fraction"] = Field(space, fraction, "dimensionless")
    for name, (values, unit) in means.items():
        out[name] = Field(space, values, unit)
    result = keep_marks(grid, DataSet(grid.topology, grid.geometry, fields=out,
                                      sets=dict(grid.sets)))
    # Empty voxels hidden, beside whatever marks the image had; on its device.
    marks = hidden.numpy() * np.uint8(Ghosts.HIDDENCELL)
    if grid.ghosts is not None and grid.ghosts.cells is not None:
        marks |= grid.ghosts.cells.numpy()
    result.ghosts = Ghosts(cells=tack.array(marks.astype(np.uint8), device=device),
                           points=None if grid.ghosts is None else grid.ghosts.points)
    return result
