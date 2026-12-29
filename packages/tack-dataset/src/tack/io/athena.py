# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Read Athena++'s HDF5 output (``.athdf``) as native Tack AMR hierarchies.

    from tack.io.athena import read_athdf

    data = read_athdf("Blast.out1.00010.athdf", fields=["rho", "vel"])

It needs h5py: install ``tack-dataset[athena]``."""

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import tack
from tack.communication import World
from tack.dataset import AMRDataSet
from tack.dataset.partitioned import agree
from tack.io._amrex import node_threads, read_files, select_fields, thread_count

__all__ = ["AthenaHeader", "read_athdf", "read_header"]

#: Coordinate systems whose cells are boxes along x, y and z.
_CARTESIAN = ("cartesian", "minkowski")

#: The bytes of the file one job reads at once.
_READ_BYTES = 16 << 20


@dataclass(frozen=True)
class AthenaHeader:
    """What an ``.athdf`` file says of its mesh and variables.

    Attributes
    ----------
    names : tuple of str
        The variables, in the file's order.
    dimension : int
        1, 2 or 3.
    root_size : tuple of int
        The root grid's cells along each of the ``dimension`` axes.
    block_size : tuple of int
        A block's cells along each axis, without ghost zones.
    ghosts : int
        The layers of ghost zones the file holds around each block.
    origin, spacing : tuple of float
        The root grid's low corner, and its cells' size.
    time : float
        The time of the output, in the code's units.
    cycle : int
        The number of steps taken.
    levels : numpy.ndarray
        Each block's level, counted from the root grid.
    locations : numpy.ndarray
        Each block's place on its level, in blocks, ``(blocks, dimension)``.
    """

    names: tuple
    dimension: int
    root_size: tuple
    block_size: tuple
    ghosts: int
    origin: tuple
    spacing: tuple
    time: float
    cycle: int
    levels: np.ndarray = field(repr=False)
    locations: np.ndarray = field(repr=False)
    #: Each variable's ``(dataset, index in it)``.
    _stored: tuple = field(repr=False)

    @property
    def num_levels(self):
        """The levels from the root grid's to the finest block's."""
        return int(self.levels.max()) + 1


def _h5py():
    try:
        import h5py
    except ImportError as error:
        raise ImportError("reading .athdf files needs h5py: install tack-dataset[athena]") \
            from error
    return h5py


def _text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def read_header(path):
    """Read an ``.athdf`` file's mesh and variable names, and none of its values.

    Parameters
    ----------
    path : path-like
        The file.

    Returns
    -------
    AthenaHeader
        What it says.

    Raises
    ------
    ImportError
        If h5py is not installed.
    ValueError
        If the file is not Athena++'s, or is inconsistent.
    NotImplementedError
        If its cells are not uniform boxes along x, y and z (curvilinear coordinates,
        a stretched root grid), or it is a slice or a sum of the blocks.
    """
    with _h5py().File(path, "r") as file:
        return _header(path, file)


def _header(path, file):
    said = file.attrs
    missing = [name for name in ("RootGridSize", "MeshBlockSize", "RootGridX1", "RootGridX2",
                                 "RootGridX3", "Coordinates", "DatasetNames", "NumVariables",
                                 "VariableNames", "Time") if name not in said]
    missing += [name for name in ("Levels", "LogicalLocations") if name not in file]
    if missing:
        raise ValueError(f"{path} is not an Athena++ .athdf file: it has no "
                         f"{', '.join(missing)}")
    coordinates = _text(said["Coordinates"])
    if coordinates not in _CARTESIAN:
        raise NotImplementedError(f"{path} is in {coordinates} coordinates: only Cartesian "
                                  "meshes are read yet")
    root = np.asarray(said["RootGridSize"], np.int64)
    stored = np.asarray(said["MeshBlockSize"], np.int64)
    bounds = np.array([said[f"RootGridX{a}"] for a in (1, 2, 3)], np.float64)
    d = int((root > 1).sum())
    if d == 0 or (root[:d] == 1).any():
        raise ValueError(f"{path} has a root grid of {tuple(root.tolist())} cells: a mesh has "
                         "more than one along x1, and along x2 if it does along x3")
    for a in range(d):
        if stored[a] == 1:
            raise NotImplementedError(f"{path} has blocks of one cell along x{a + 1}, where the "
                                      f"root grid has {root[a]}: a slice or a sum of the mesh "
                                      "is not read yet")
        if bounds[a, 2] != 1.0:
            raise NotImplementedError(f"{path} has cells that grow along x{a + 1} (its ratio, "
                                      f"x{a + 1}rat, is {bounds[a, 2]:.6g}): only uniform "
                                      "spacing is read yet")
    low, high = bounds[:d, 0], bounds[:d, 1]
    if not (np.isfinite(bounds[:d, :2]).all() and (high > low).all()):
        raise ValueError(f"{path} has a root grid from {tuple(low.tolist())} to "
                         f"{tuple(high.tolist())}")
    spacing = (high - low) / root[:d]
    levels = np.asarray(file["Levels"][()], np.int64)
    where = np.asarray(file["LogicalLocations"][()], np.int64)
    if levels.ndim != 1 or not len(levels) or where.shape != (len(levels), 3) or \
            levels.min() < 0:
        raise ValueError(f"{path} has no blocks, or none it says the level and place of")
    where = where[:, :d]

    ghosts = 0
    faces = [f"x{a + 1}f" for a in range(d)]
    if all(name in file for name in faces):
        # Where each block starts, from its faces, against where its place says.
        begin = np.stack([np.asarray(file[name][()], np.float64)[:, 0] for name in faces], 1)
        h = spacing / 2.0 ** levels[:, None]
        behind = (low - begin) / h + where * stored[:d]
        layers = np.rint(behind[0] / (2 * where[0] + 1))
        ghosts = int(layers[0])
        off = np.abs(behind - ghosts * (2 * where + 1))
        # Faces may be in single precision.
        allowed = 1e-2 + 4 * np.finfo(np.float32).eps * np.abs(bounds[:d, :2]).max() / h
        if ghosts < 0 or (stored[:d] <= 2 * ghosts).any() or (off > allowed).any():
            raise NotImplementedError(f"{path} has blocks whose faces are not where uniform "
                                      "cells of its root grid would put them: only uniform "
                                      "spacing is read yet")
    size = stored[:d] - 2 * ghosts
    if (root[:d] % size != 0).any() or (where < 0).any() or \
            ((where + 1) * size > root[:d] * 2 ** levels[:, None]).any():
        raise ValueError(f"{path} has blocks of {tuple(size.tolist())} cells that do not fit "
                         f"its root grid of {tuple(root[:d].tolist())}"
                         + ("" if all(name in file for name in faces) else
                            " (blocks with ghost zones need the mesh data in the file, "
                            "x1f, x2f and x3f)"))

    datasets = [_text(name) for name in np.atleast_1d(said["DatasetNames"])]
    counts = np.atleast_1d(said["NumVariables"]).tolist()
    names = tuple(_text(name) for name in np.atleast_1d(said["VariableNames"]))
    at = tuple((name, i) for name, n in zip(datasets, counts) for i in range(n))
    if len(counts) != len(datasets) or len(at) != len(names) or len(set(names)) != len(names):
        raise ValueError(f"{path} names {len(names)} variables, {names}, for the "
                         f"{len(at)} of its datasets {datasets}")
    for name, n in zip(datasets, counts):
        shape = (n, len(levels), *stored[::-1].tolist())
        if name not in file or file[name].shape != shape or file[name].dtype.kind != "f":
            raise ValueError(f"{path} has no array {name!r} of {shape} floating-point values")
    return AthenaHeader(names, d, tuple(root[:d].tolist()), tuple(size.tolist()), ghosts,
                        tuple(low.tolist()), tuple(spacing.tolist()), float(said["Time"]),
                        int(said.get("NumCycles", 0)), levels, where, at)


def _vector_groups(names):
    """The vectors among ``names``: a name ending in 1, 2 and 3, one after another. A
    numbered list (``r0``, ``r1``, ...: passive scalars, user output) is none."""
    known = set(names)
    return {a[:-1]: (a, b, c) for a, b, c in zip(names, names[1:], names[2:])
            if len(a) > 1 and (a[-1], b, c) == ("1", a[:-1] + "2", a[:-1] + "3")
            and a[:-1] not in known and a[:-1] + "0" not in known}


def _owners(header, order, parts):
    """The rank of each block of ``order`` (level by level), dealt by space as the
    AMReX reader's boxes are (``tack.dataset._kd.deal``)."""
    from tack.dataset._kd import deal

    d, level = header.dimension, header.levels[order]
    lo = np.zeros((len(order), 3))
    hi = np.ones((len(order), 3))
    size = np.array(header.block_size)
    scale = 0.5 ** level[:, None]
    lo[:, :d] = header.locations[order] * size * scale
    hi[:, :d] = (header.locations[order] + 1) * size * scale
    return deal((0, 0, 0), (*header.root_size, *(1,) * (3 - d)), np.stack([lo, hi], 1),
                np.full(len(order), math.prod(header.block_size)), parts)


def _stretches(rows, block_bytes):
    """``rows``, ascending, cut into slices of it that are read at once: of at most
    ``_READ_BYTES`` of the file, and none across a gap longer than what it reads."""
    if not len(rows):
        return []
    most = max(1, _READ_BYTES // block_bytes)
    cut = [0, *(np.flatnonzero(np.diff(rows) > 16) + 1).tolist(), len(rows)]
    out = []
    for a, b in itertools.pairwise(cut):
        while a < b:
            c = a + int(np.searchsorted(rows[a:b], rows[a] + most))
            out.append(slice(a, c))
            a = c
    return out


def _read(path, header, rows, uses, threads):
    """Fill arrays from the file: ``uses`` is ``[(variable, target)]``, ``target`` a host
    array ``(len(rows), nz, ny, nx)``; ``rows`` the blocks, in any order."""
    order = np.argsort(rows, kind="stable")
    rows = rows[order]
    inside = [slice(header.ghosts, header.ghosts + n) for n in header.block_size]
    inside = (slice(None),) * (4 - header.dimension) + tuple(reversed(inside))
    with _h5py().File(path, "r") as file:
        places = {}
        for name in {header._stored[v][0] for v, _ in uses}:
            data = file[name]
            # An array in one piece is read past HDF5, whose calls take turns.
            plain = data.chunks is None and not data.external and not file.userblock_size
            places[name] = data, data.id.get_offset() if plain else None
        jobs, slow = [], []
        for v, target in uses:
            name, index = header._stored[v]
            data, start = places[name]
            block = math.prod(data.shape[2:]) * data.dtype.itemsize
            for part in _stretches(rows, block):
                (slow if start is None else jobs).append(
                    (data, index, start, block, part, target))

        def work(job):
            data, index, start, block, part, target = job
            first, last = int(rows[part.start]), int(rows[part.stop - 1]) + 1
            values = np.empty((last - first, *data.shape[2:]), data.dtype)
            if start is None:
                data.read_direct(values, np.s_[index, first:last])
            else:
                with open(path, "rb", buffering=0) as stream:
                    stream.seek(start + (index * data.shape[1] + first) * block)
                    into, done = memoryview(values).cast("B"), 0
                    while done < len(into):
                        n = stream.readinto(into[done:])
                        if not n:
                            raise ValueError(f"{path} ends inside its values")
                        done += n
            values = values[inside]
            # Runs of blocks that are together in the file and in the target.
            here, there = rows[part] - first, order[part]
            cut = np.flatnonzero((np.diff(here) != 1) | (np.diff(there) != 1)) + 1
            for a, b in itertools.pairwise([0, *cut.tolist(), len(here)]):
                target[there[a]:there[a] + b - a] = values[here[a]:here[a] + b - a]

        read_files(work, slow, 1)
        read_files(work, jobs, threads)


def _fields(path, header, rows, selected, dtype, device, threads):
    """Each field of ``selected`` as one array: the blocks ``rows``' values end to end."""
    shape = (len(rows), *(1,) * (3 - header.dimension), *reversed(header.block_size))
    count, on_host = math.prod(shape), device.type == "cpu"
    out, hosts, uses = {}, {}, []
    for name, parts in selected.items():
        n = len(parts)
        out[name] = tack.empty((count,), dtype if n == 1 else tack.vec(n, dtype), device=device)
        # Into the array's own memory on the CPU; elsewhere one transfer a field.
        host = hosts[name] = np.from_dlpack(out[name]) if on_host and count else \
            np.empty((count,) if n == 1 else (count, n), dtype.numpy_dtype)
        for c, part in enumerate(parts):
            uses.append((header.names.index(part),
                         (host if n == 1 else host[:, c]).reshape(shape, copy=False)))
    _read(path, header, rows, uses, threads)
    if not on_host and count:
        for name, host in hosts.items():
            tack.copyto(out[name], host)
    return out


def read_athdf(path, fields=None, *, vectors=None, dtype=None, device=None, world=None,
               threads=None):
    """Read one Athena++ HDF5 output, of a uniform Cartesian mesh, as an `AMRDataSet`.

    Athena++ keeps a refined mesh's finest blocks alone. They are the hierarchy's leaves;
    the coarser blocks under them are added, holding their averages, as
    ``AMRDataSet.from_leaves`` adds them.

    Parameters
    ----------
    path : path-like
        The ``.athdf`` file (not its ``.xdmf`` companion).
    fields : str or sequence of str, optional
        Variables or grouped vectors to read, ``rho``, ``press``, ``vel`` or ``Bcc`` say.
        The default reads all. An empty sequence reads the mesh alone.
    vectors : mapping, optional
        Vector names and their component names. By default variables that end in 1, 2 and
        3, one after another, form a vector. An empty mapping keeps all components
        separate.
    dtype : Tack floating type, optional
        Precision of field values and local coordinates, f32 or f64. Defaults to the
        current Tack float type.
    device : Tack device or str, optional
        Device to hold the hierarchy. Defaults to the current device.
    world : tack.communication.World, optional
        All ranks in this world call together. Each reads and holds its own blocks, those
        near each other in space. Defaults to a serial world.
    threads : int, optional
        Pieces of the file read at once by each rank. By default 16 a node, shared among
        the node's ranks.

    Returns
    -------
    tack.dataset.AMRDataSet
        The hierarchy, level 0 the root grid's, with the file's time.

    Raises
    ------
    ImportError
        If h5py is not installed.
    KeyError
        If a field is not in the file.
    ValueError
        If the file is not Athena++'s, or is inconsistent.
    NotImplementedError
        If its cells are not uniform boxes along x, y and z (curvilinear coordinates, a
        stretched root grid), or it is a slice or a sum of the blocks.

    Notes
    -----
    Ghost zones in the file are left out. Values have no units: Athena++ writes them in the
    code's.
    """
    path = Path(path)
    world = World() if world is None else world
    threads = node_threads(world) if threads is None else thread_count(threads)
    header = agree(world, lambda: read_header(path) if world.rank == 0 else None)[0]
    made = []

    def load():                             # refused on every rank, not only this one
        target = tack.get_default_device() if device is None else tack.device(device)
        precision = tack.get_default_float() if dtype is None else dtype
        if precision not in (tack.f32, tack.f64):
            raise ValueError("read_athdf's dtype must be tack.f32 or tack.f64")
        selected = select_fields(list(header.names), fields, _vector_groups(header.names)
                                 if vectors is None else vectors)
        rows = np.argsort(header.levels, kind="stable")
        if world.size > 1:
            rows = rows[_owners(header, rows, world.size) == world.rank]
        made.extend((rows, _fields(path, header, rows, selected, precision, target, threads),
                     precision, target))

    agree(world, load)
    rows, arrays, precision, target = made
    size = np.array(header.block_size)
    lo = header.locations[rows] * size
    boxes, level = np.stack([lo, lo + size], axis=1), header.levels[rows]
    d, count = header.dimension, header.num_levels
    return AMRDataSet.from_arrays(
        [boxes[level == k] for k in range(count)], arrays, header.spacing, header.origin,
        ((2,) * d + (1,) * (3 - d),) * (count - 1), domain=((0,) * d, header.root_size),
        leaves=True, time=header.time, dtype=precision, device=target, world=world)
