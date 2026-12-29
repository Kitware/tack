# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""AMReX Header, VisMF box directories and cell-centred FAB payloads."""

import math
import operator
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_BOX = re.compile(r"\(\(([-\d,\s]+)\)\s*\(([-\d,\s]+)\)\s*\(([-\d,\s]+)\)\)")
_DESCRIPTOR = re.compile(rb"FAB\s*\(\((\d+),\s*\(([\d\s]+)\)\),\s*\((\d+),\s*\(([\d\s]+)\)\)\)")
_IEEE = {(32, 8, 23, 0, 1, 9, 0, 127): 4, (64, 11, 52, 0, 1, 12, 0, 1023): 8}


def _ints(text):
    return tuple(map(int, text.replace(",", " ").split()))


def _box(match, dimension):
    lo, hi, kind = map(_ints, match)
    if not (len(lo) == len(hi) == len(kind) == dimension) or any(h < l for l, h in zip(lo, hi)):
        raise ValueError(f"invalid {dimension}D AMReX box {match}")
    if any(kind):
        raise NotImplementedError("AMReX reader requires cell-centred boxes")
    return lo, hi


def _relative(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"expected a relative AMReX data path, got {name!r}")
    return path


@dataclass(frozen=True)
class PlotfileHeader:
    """Metadata from Header, including the time, raw component names and level domains.

    Box indices in `domains` are inclusive, as in the plotfile. `origin` is the
    physical lower corner of the domain.
    """

    names: tuple
    dimension: int
    time: float
    origin: tuple
    ratios: tuple
    domains: tuple
    spacings: tuple
    prefixes: tuple
    box_counts: tuple

    @property
    def fields(self):
        """Field names after grouping conventional vector components."""
        return tuple(select_fields(self.names, None, None))


def _refinement(coarse, fine, declared):
    # The scalar form of Header records only the x ratio. The level domains
    # retain the refinement along every axis, including for anisotropic grids.
    ratios = []
    for lo, hi, flo, fhi in zip(*coarse, *fine):
        ratio = (fhi - flo + 1) // (hi - lo + 1)
        if ratio < 1 or flo != lo * ratio or fhi + 1 != (hi + 1) * ratio:
            raise ValueError(f"AMReX level domain {fine} is not a refinement of {coarse}")
        ratios.append(ratio)
    if declared not in ((ratios[0],), tuple(ratios)):
        raise ValueError(f"AMReX refinement ratio {declared} disagrees with the level domains")
    return tuple(ratios)


def read_header(path, max_level=None):
    """Read a plotfile's Header without opening any field data."""
    path = Path(path) / "Header"
    with path.open() as stream:
        def line():
            text = stream.readline()
            if not text:
                raise ValueError(f"unexpected end of {path}")
            return text.strip()

        if not line().startswith("HyperCLaw"):
            raise ValueError(f"{path} is not a HyperCLaw AMReX plotfile")
        names = tuple(line() for _ in range(int(line())))
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate field names in {path}")
        d, time, finest = int(line()), float(line()), int(line())
        if d not in (2, 3):
            raise NotImplementedError(f"AMReX reader supports 2D and 3D, got {d}D")
        top = finest if max_level is None else min(finest, operator.index(max_level))
        if top < 0:
            raise ValueError("max_level must be nonnegative")
        origin = tuple(map(float, line().split()))
        line()  # physical upper corner
        given = line()
        declared = (tuple(map(_ints, re.findall(r"\(([^()]*)\)", given))) if "(" in given
                  else tuple((v,) for v in _ints(given)))
        domains = tuple(_box(m, d) for m in _BOX.findall(line()))
        line()  # step index on each level
        spacings = tuple(tuple(map(float, line().split())) for _ in range(finest + 1))
        if (len(origin) != d or len(domains) != finest + 1 or len(declared) < top
                or any(len(h) != d or min(h) <= 0 for h in spacings)):
            raise ValueError(f"inconsistent geometry in {path}")
        ratios = tuple(_refinement(domains[i], domains[i + 1], declared[i]) for i in range(top))
        coordinates = line().split()
        if not coordinates or coordinates[0] != "0":
            # RZ (1) and spherical (2) plotfiles (Castro's and PeleC's 2D axisymmetric
            # runs) would be read as Cartesian without a word: refused until supported.
            kind = {"1": "RZ", "2": "spherical"}.get(coordinates[0] if coordinates else "",
                                                   repr(" ".join(coordinates)))
            code = coordinates[0] if coordinates else "?"
            raise NotImplementedError(f"{path}: the plotfile's coordinate system is {kind} "
                                      f"(coord_sys {code}); the AMReX reader takes "
                                      "Cartesian plotfiles (0) only")
        line()  # boundary width
        prefixes, counts = [], []
        for level in range(top + 1):
            index, count, _ = line().split()
            if int(index) != level or int(count) < 0:
                raise ValueError(f"invalid level {index} in {path}")
            counts.append(int(count))
            line()  # step index
            for _ in range(int(count) * d):
                line()  # physical extent of a grid on one axis
            prefixes.append(_relative(line()))
    return PlotfileHeader(names, d, time, origin, ratios, domains[:top + 1],
                          spacings[:top + 1], tuple(prefixes), tuple(counts))


def vector_groups(names):
    """The conventional AMReX vectors whose x, y and z components are all present."""
    present = set(names)
    return {n[:-1]: tuple(n[:-1] + c for c in "xyz") for n in names
            if n.endswith("x") and n[:-1] and n[:-1] not in present
            and all(n[:-1] + c in present for c in "yz")}


def select_fields(names, fields, vectors):
    groups = vector_groups(names) if vectors is None else {k: tuple(v) for k, v in vectors.items()}
    for base, parts in groups.items():
        if base in names or len(parts) < 2 or any(p not in names for p in parts):
            raise ValueError(f"invalid vector {base!r}: {parts!r} from {names!r}")
    if fields is None:
        members = {p for parts in groups.values() for p in parts}
        fields = [n for n in names if n not in members] + list(groups)
    elif isinstance(fields, str):
        fields = [fields]
    selected = {}
    for name in fields:
        if name not in names and name not in groups:
            raise KeyError(f"unknown AMReX field {name!r}; available: {[*names, *groups]}")
        selected[name] = groups.get(name, (name,))
    return selected


@dataclass(frozen=True)
class Fab:
    level: int
    lo: tuple
    hi: tuple
    file: Path
    offset: int

    @property
    def shape(self):
        return tuple(h - l + 1 for l, h in zip(self.lo, self.hi))


def directory(path, header):
    """The boxes in plotfile order. A Cell_H gives each FAB's file and byte offset."""
    boxes = []
    for level, prefix in enumerate(header.prefixes):
        base = Path(path) / prefix
        with base.with_name(base.name + "_H").open() as stream:
            version, _, components, ghosts = (stream.readline().strip() for _ in range(4))
            width = _ints(ghosts.strip("()"))
            if version != "1" or len(width) not in (1, header.dimension) or any(width):
                raise NotImplementedError(f"{base}_H: expected VisMF version 1 without ghost cells")
            if int(components) != len(header.names):
                raise ValueError(f"{base}_H: component count disagrees with Header")
            count = int(stream.readline().lstrip("(").split()[0])
            if count != header.box_counts[level]:
                raise ValueError(f"{base}_H: box count disagrees with Header")
            bounds = []
            for _ in range(count):
                m = _BOX.fullmatch(stream.readline().strip())
                if not m:
                    raise ValueError(f"malformed box in {base}_H")
                bounds.append(_box(m.groups(), header.dimension))
            if stream.readline().strip() != ")" or int(stream.readline()) != count:
                raise ValueError(f"invalid FAB count in {base}_H")
            for lo, hi in bounds:
                tag, name, offset = stream.readline().split()
                if tag != "FabOnDisk:" or int(offset) < 0:
                    raise ValueError(f"invalid FAB location in {base}_H")
                boxes.append(Fab(level, lo, hi, base.parent / _relative(name), int(offset)))
    return boxes


def _fab_dtype(stream, box, components):
    head = stream.readline(4096)
    descriptor = _DESCRIPTOR.match(head)
    if not descriptor or not head.endswith(b"\n"):
        raise ValueError(f"invalid FAB header at {box.file}:{box.offset}")
    size, form, order_size, order = descriptor.groups()
    n = int(size)
    if _IEEE.get(tuple(map(int, form.split()))) != n or int(order_size) != n:
        raise NotImplementedError(f"unsupported FAB real descriptor {descriptor[0]!r}")
    order = tuple(map(int, order.split()))
    if order == tuple(range(1, n + 1)):
        endian = ">"
    elif order == tuple(range(n, 0, -1)):
        endian = "<"
    else:
        raise NotImplementedError(f"unsupported FAB byte order {order}")
    bounds, count = head[descriptor.end():].decode("ascii").rsplit(None, 1)
    match = _BOX.fullmatch(bounds.strip())
    if (not match or _box(match.groups(), len(box.lo)) != (box.lo, box.hi)
            or int(count) != components):
        raise ValueError(f"FAB header disagrees with {box.file} directory at {box.offset}")
    return np.dtype(f"{endian}f{n}")


def _padded(values, fill):
    return tuple(values) + (fill,) * (3 - len(values))


def space_owners(boxes, header, parts):
    """Each box's rank, dealt by space (``tack.dataset._kd.deal``): the kd-tree of
    whole boxes by cells over level 0's domain, each box to the region its centre is
    in. The renderer cuts its regions the same way from the same boxes
    (``tack.rendering._ranks``), so a rank already holds its region's boxes."""
    from tack.dataset._kd import deal, level0_extents

    nlevels = len(header.domains)
    by_level = [np.array([(_padded(b.lo, 0), _padded(tuple(h + 1 for h in b.hi), 1))
                          for b in boxes if b.level == level], np.int64).reshape(-1, 2, 3)
                for level in range(nlevels)]
    ratios = [_padded(header.ratios[level], 1) for level in range(nlevels - 1)]
    extents = level0_extents(by_level, ratios)
    cells = np.prod(np.concatenate(by_level)[:, 1] - np.concatenate(by_level)[:, 0], axis=1)
    lo, hi = header.domains[0]
    dealt = deal(_padded(lo, 0), _padded(tuple(x + 1 for x in hi), 1), extents, cells, parts)
    # deal() follows level order; boxes come level by level from directory().
    order = sorted(range(len(boxes)), key=lambda k: boxes[k].level)
    owner = np.empty(len(boxes), np.int64)
    owner[order] = dealt
    return owner


def cuts_owners(boxes, header, cuts, ranks):
    """Each box's rank by given ``cuts`` (a ``tack.dataset.Cuts``): the region its
    centre is in, in world coordinates (``Cuts.region_of``), the regions shared out
    to the ranks in order, as ``tack.dataset.redistribute`` deals a hierarchy's
    boxes."""
    nlevels = len(header.domains)
    by_level = [np.array([(_padded(b.lo, 0), _padded(tuple(h + 1 for h in b.hi), 1))
                          for b in boxes if b.level == level], np.int64).reshape(-1, 2, 3)
                for level in range(nlevels)]
    ratios = [_padded(header.ratios[level], 1) for level in range(nlevels - 1)]
    from tack.dataset._kd import level0_extents

    extents = level0_extents(by_level, ratios)
    spacing = np.asarray(_padded(tuple(header.spacings[0]), 1.0), np.float64)
    low = np.asarray(_padded(header.domains[0][0], 0), np.float64)
    origin = np.asarray(_padded(tuple(header.origin), 0.0), np.float64) - low * spacing
    region = np.asarray(cuts.region_of(origin + extents.mean(axis=1) * spacing), np.int64)
    if (region < 0).any():
        raise ValueError("a box's centre is in no region of the cuts given as partition")
    parts = len(cuts.regions)
    if parts < ranks:
        raise ValueError(f"partition's cuts have {parts} regions for {ranks} ranks; every "
                         f"rank needs one")
    rank_of = np.empty(parts, np.int64)
    for rank, share in enumerate(np.array_split(np.arange(parts), ranks)):
        rank_of[share] = rank
    dealt = rank_of[region]
    order = sorted(range(len(boxes)), key=lambda k: boxes[k].level)
    owner = np.empty(len(boxes), np.int64)
    owner[order] = dealt
    return owner


def local_boxes(boxes, world, partition, header):
    """This rank's boxes: dealt by space (the default; ``space_owners``), by given
    cuts (``cuts_owners``), or balancing cells in file-offset order, each rank reading
    one stretch of the files."""
    from tack.dataset.algorithms.redistribute import Cuts

    if isinstance(partition, Cuts):
        if not boxes:
            return []
        owner = cuts_owners(boxes, header, partition, world.size)
        return [box for box, r in zip(boxes, owner) if r == world.rank]
    if partition not in ("file", "space"):
        raise ValueError("partition must be 'file', 'space' or a tack.dataset.Cuts")
    if world.size == 1:
        return boxes
    if partition == "space":
        if not boxes:
            return []
        owner = space_owners(boxes, header, world.size)
        return [box for box, r in zip(boxes, owner) if r == world.rank]
    order = sorted(range(len(boxes)), key=lambda k: (boxes[k].file, boxes[k].offset))
    sizes = [math.prod(boxes[k].shape) for k in order]
    total = sum(sizes)
    start = 0
    mine = set()
    for k, size in zip(order, sizes):
        if (2 * start + size) * world.size // (2 * total) == world.rank:
            mine.add(k)
        start += size
    return [box for k, box in enumerate(boxes) if k in mine]


#: The data files read at once on a node, shared among its ranks: under MPI a rank
#: reads ``DEFAULT_THREADS // ranks on its node`` at once (at least 1), unless given
#: a number, which is then its own. 16 a rank was 1,024 concurrent reads a node at
#: 64 ranks a node, which a parallel file system's metadata server feels.
DEFAULT_THREADS = 16
# Bound temporary storage per worker when disk and output precisions differ.
READ_BUFFER_BYTES = 8 << 20


def node_threads(world):
    """``DEFAULT_THREADS`` shared among the ranks on this rank's node (collective): the
    ranks counted by host name, gathered over ``world``, at least 1 each."""
    import socket

    host = socket.gethostname()
    hosts = world._allgather(host) if world.size > 1 else [host]
    return max(1, DEFAULT_THREADS // sum(1 for h in hosts if h == host))


def thread_count(value):
    value = operator.index(value)
    if value < 1:
        raise ValueError("threads must be positive")
    return value


def read_files(worker, jobs, threads):
    """Run file jobs with independent file handles and disjoint output slices."""
    if threads == 1 or len(jobs) <= 1:
        for job in jobs:
            worker(job)
    else:
        with ThreadPoolExecutor(max_workers=min(threads, len(jobs))) as pool:
            for _ in pool.map(worker, jobs):
                pass


def _readinto(stream, buf):
    if stream.readinto(buf) != buf.nbytes:
        raise EOFError(f"short FAB component in {stream.name}")


def _read_run(stream, offset, targets, stored):
    """A run of adjacent disk components. Every target is one contiguous column."""
    count = targets[0].size
    column_bytes = count * stored.itemsize
    if len(targets) == 1 and (stored == targets[0].dtype or column_bytes <= READ_BUFFER_BYTES):
        target = targets[0]
        buf = target if stored == target.dtype else np.empty(count, stored)
        stream.seek(offset)
        _readinto(stream, buf)
        if buf is not target:
            target[:] = buf
        return
    # Split unusually large precision conversions along the component's rows.
    if stored != targets[0].dtype and column_bytes > READ_BUFFER_BYTES:
        stream.seek(offset)
        step = READ_BUFFER_BYTES // stored.itemsize
        scratch = np.empty(step, stored)
        for target in targets:
            for i in range(0, count, step):
                buf = scratch[:min(step, count - i)]
                _readinto(stream, buf)
                target[i:i + len(buf)] = buf
        return

    # POSIX guarantees readv can accept at least 16 buffers. The byte limit
    # also bounds the staging read on platforms without positional scatter I/O.
    batch = max(1, min(16, READ_BUFFER_BYTES // column_bytes))
    for i in range(0, len(targets), batch):
        part = targets[i:i + batch]
        at = offset + i * column_bytes
        native = stored == part[0].dtype
        if native and len(part) > 1 and hasattr(os, "preadv"):
            got = os.preadv(stream.fileno(), part, at)
            if got == len(part) * column_bytes:
                continue
            # A positional read can be short. Finish from its exact endpoint.
            stream.seek(at + got)
            first, skip = divmod(got, column_bytes)
            for target in part[first:]:
                _readinto(stream, memoryview(target).cast("B")[skip:])
                skip = 0
        else:
            stream.seek(at)
            if native and len(part) == 1:
                _readinto(stream, part[0])
            else:
                tmp = np.empty((len(part), count), stored)
                _readinto(stream, tmp)
                for src, dst in zip(tmp, part):
                    dst[:] = src


def read_columns(boxes, offsets, names, columns, dtype, threads):
    """Read selected component runs into rank-wide arrays, in file-offset order."""
    threads = thread_count(threads)
    arrays = {name: np.empty(offsets[-1], dtype) for name in columns}
    if not arrays or not boxes:
        return arrays
    by_file = defaultdict(list)
    for i, box in enumerate(boxes):
        by_file[box.file].append((box.offset, i))
    runs = []
    for col, name in enumerate(names):
        if name in arrays:
            if not runs or col != runs[-1][0] + len(runs[-1][1]):
                runs.append((col, []))
            runs[-1][1].append(arrays[name])

    def read_file(item):
        path, records = item
        # Sequential full-field reads reuse the buffer across FAB boundaries.
        buffering = 256 << 10 if len(arrays) == len(names) else -1
        with path.open("rb", buffering=buffering) as stream:
            for offset, i in sorted(records):
                stream.seek(offset)
                stored = _fab_dtype(stream, boxes[i], len(names))
                data_start = stream.tell()
                first, last = offsets[i:i + 2]
                column_bytes = (last - first) * stored.itemsize
                for col, columns in runs:
                    targets = [a[first:last] for a in columns]
                    _read_run(stream, data_start + col * column_bytes, targets, stored)

    read_files(read_file, by_file.items(), threads)
    return arrays
