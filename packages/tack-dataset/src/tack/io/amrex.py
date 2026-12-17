# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Read AMReX plotfiles as native Tack AMR hierarchies.

    from tack.io.amrex import read_plotfile

    data = read_plotfile("plt255900", fields=["velocity"], max_level=2)
    coarse_boxes = data.levels[0]
"""

import itertools
import math
from collections import Counter

import numpy as np

import tack
from tack.arrays import UniformCoordinates
from tack.communication import World
from tack.dataset import H1, AMRDataSet, Constant, DataSet, Field, StructuredTopology, ids
from tack.dataset.partitioned import agree
from tack.io._amrex import (
    PlotfileHeader,
    directory,
    local_boxes,
    node_threads,
    read_columns,
    read_header,
    select_fields,
)

__all__ = ["PlotfileHeader", "read_header", "read_plotfile"]


def _levels(header, boxes, fields, vectors, dtype, device, threads):
    selected = select_fields(header.names, fields, vectors)
    offsets = list(itertools.accumulate((math.prod(b.shape) for b in boxes), initial=0))
    uses = Counter(p for parts in selected.values() for p in parts)
    arrays = read_columns(boxes, offsets, header.names, uses, dtype.numpy_dtype, threads)
    views = {}
    for name, parts in selected.items():
        if len(parts) == 1:
            host, element = arrays[parts[0]], dtype
        else:
            host = np.column_stack([arrays[p] for p in parts])
            element = tack.vec(len(parts), dtype)
        for part in parts:
            uses[part] -= 1
            if not uses[part]:
                del arrays[part]
        # The reader owns these contiguous buffers. CPU boxes can retain
        # their storage directly; other devices get one transfer per field.
        if device.type == "cpu":
            values = tack.array_from_ptr(host, len(host), element, device=device, writable=True)
        else:
            values = tack.array(host, element, device=device)
        views[name] = values._row_views(offsets)
        del host
    d = header.dimension
    origin = header.origin + (0.0,) * (3 - d)
    levels = [[] for _ in header.prefixes]
    for i, box in enumerate(boxes):
        dims = tuple(n + 1 for n in box.shape)
        h = header.spacings[box.level]
        # prob_lo is the physical position of the domain's low index, which may
        # be nonzero. Keep it in the dataset's double-precision world origin.
        corner = tuple((l - a) * step for l, a, step in zip(box.lo, header.domains[box.level][0], h))
        idt = ids.choose(None, max(math.prod(dims), 12 * math.prod(box.shape)))
        topology = StructuredTopology._assembled(dims, box.lo, idt, device._backend)
        coords = UniformCoordinates._assembled(dims + (1,) * (3 - d), corner + (0.0,) * (3 - d),
                                               h + (1.0,) * (3 - d), dtype, device)
        cells = Constant(topology)
        fields_here = [(name, Field._assembled(cells, v[i])) for name, v in views.items()]
        levels[box.level].append(DataSet._assembled(topology, Field._assembled(H1(topology), coords),
                                                    fields_here, origin=origin, time=header.time))
    return levels


def read_plotfile(path, fields=None, *, max_level=None, vectors=None, dtype=None, device=None,
                  world=None, threads=None, partition="space", mode="mesh", species=None):
    """Read one 2D or 3D cell-centred AMReX plotfile as an `AMRDataSet`.

    Parameters
    ----------
    path : path-like
        Plotfile directory containing Header.
    fields : str or sequence of str, optional
        Scalars or grouped vectors to read. The default reads all fields. An
        empty sequence reads geometry alone.
    max_level : int, optional
        Finest level to include, starting at zero.
    vectors : mapping, optional
        Vector names and their component names. By default, matching x/y/z
        components form vectors. An empty mapping keeps all components separate.
    dtype : Tack floating type, optional
        Precision of field values and local coordinates, f32 or f64. Defaults to
        the current Tack float type.
    device : Tack device or str, optional
        Device to hold the returned boxes. Defaults to the current device.
    world : tack.communication.World, optional
        All ranks in this world call together. Each reads and holds its own boxes.
        Defaults to a serial world.
    threads : int, optional
        Data files read at once by each rank. By default 16 a node, shared among
        the node's ranks (``16 // ranks on the node``, at least 1), so many ranks
        a node do not crowd a parallel file system's metadata server. A value of 1
        reads serially.
    partition : {"space", "file"} or tack.dataset.Cuts, optional
        How ranks share the boxes. ``"space"`` (the default) deals them by a
        kd-tree of the domain balanced by cells (``tack.dataset.kd_cuts``), each
        rank the boxes whose centres lie in its region, at every level: what
        filters over ranks read of their neighbours stays a few boxes deep, and
        the volume renderer's regions are these, so its ranks hold their data
        already. The hierarchy carries the cuts (``cuts``). A ``Cuts`` (another
        hierarchy's ``cuts``, a mesh's ``kd_cuts``) deals the boxes into its
        regions the same way, as ``tack.dataset.redistribute`` would move them,
        each box read where it belongs. ``"file"`` gives each rank one stretch of
        the files in offset order, the fewest file regions a rank, but a rank's
        boxes then lie anywhere: on AMR-Wind (15,598 boxes) at 16 ranks a rank's
        neighbours' boxes it needs were most of the hierarchy.

    mode : {"mesh", "particles"}, optional
        Read mesh fields or particle point clouds.
    species : str or sequence of str, optional
        Particle species to read. Defaults to all species.

    Returns
    -------
    tack.dataset.AMRDataSet or dict of str to PartitionedDataSet
        Hierarchy with physical time, refinement marks and shared field storage for
        each rank's boxes.

    Notes
    -----
    Supports VisMF version 1 FABs containing IEEE float or double data with no
    stored ghost layers.
    """
    world = World() if world is None else world
    if threads is None:
        threads = node_threads(world)

    if mode == "particles":
        from tack.io._amrex_particles import read
        return read(path, fields, species, max_level, world, dtype, device, threads)
    if mode != "mesh" or species is not None:
        raise ValueError("use mode='mesh' or mode='particles' (with optional species)")

    def layout():
        if world.rank == 0:
            header = read_header(path, max_level)
            return header, directory(path, header)
        return None

    header, boxes = agree(world, layout)[0]
    levels = []

    def load_local():
        target = tack.get_default_device() if device is None else tack.device(device)
        precision = tack.get_default_float() if dtype is None else dtype
        if precision not in (tack.f32, tack.f64):
            raise ValueError("AMReX field dtype must be tack.f32 or tack.f64")
        with target:
            levels.extend(_levels(header, local_boxes(boxes, world, partition, header), fields, vectors,
                                  precision, target, threads))

    # Only errors cross ranks here. No rank enters the hierarchy's collectives
    # while another is still handling a short FAB read or a device allocation error.
    agree(world, load_local)
    lo, hi = header.domains[0]
    amr = AMRDataSet(levels, header.ratios, domain=(lo, tuple(x + 1 for x in hi)), world=world)
    amr.cuts = _cuts_of(amr, partition)
    return amr


def _cuts_of(amr, partition):
    """The regions a hierarchy was read into: the ``Cuts`` given, or for
    ``"space"`` its own ``kd_cuts`` (the regions ``deal`` dealt by; from the boxes
    every rank holds, no message), or None."""
    from tack.dataset.algorithms.redistribute import Cuts, kd_cuts

    if isinstance(partition, Cuts):
        return partition
    if partition != "space":
        return None
    try:
        return kd_cuts(amr)
    except (ValueError, NotImplementedError):
        # A domain too small for a region a rank is dealt along an axis instead.
        return None
