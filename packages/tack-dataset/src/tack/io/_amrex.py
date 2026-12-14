# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""AMReX Header, VisMF box directories and cell-centred FAB payloads."""

import math
import operator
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
        line()  # coordinate system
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


def local_boxes(boxes, world, partition, header):
    """Balance cell counts in file order or along the longest spatial axis."""
    if partition not in ("file", "space"):
        raise ValueError("partition must be 'file' or 'space'")
    if world.size == 1:
        return boxes
    if partition == "space" and boxes:
        centres = np.array([[(l + (h - l + 1) / 2 - a) * dx
                             for l, h, a, dx in zip(b.lo, b.hi, header.domains[b.level][0],
                                                    header.spacings[b.level])] for b in boxes])
        order = np.argsort(centres[:, np.ptp(centres, axis=0).argmax()], kind="stable")
    else:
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


def read_columns(boxes, offsets, names, columns, dtype, threads):
    """Read selected components into flat arrays, with one worker per open file."""
    arrays = {name: np.empty(offsets[-1], dtype) for name in columns}
    if not arrays or not boxes:
        return arrays
    by_file = defaultdict(list)
    for i, box in enumerate(boxes):
        by_file[box.file].append((box.offset, i))
    wanted = [(k, arrays[name]) for k, name in enumerate(names) if name in arrays]

    def read_file(item):
        path, records = item
        with path.open("rb") as stream:
            for offset, i in sorted(records):
                stream.seek(offset)
                stored = _fab_dtype(stream, boxes[i], len(names))
                data_start = stream.tell()
                first, last = offsets[i:i + 2]
                count = last - first
                for column, array in wanted:
                    stream.seek(data_start + count * stored.itemsize * column)
                    dst = array[first:last]
                    buf = dst if dst.dtype == stored else np.empty(count, stored)
                    if stream.readinto(buf) != buf.nbytes:
                        raise EOFError(f"short FAB component in {path} at {offset}")
                    if buf is not dst:
                        dst[:] = buf

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for _ in pool.map(read_file, by_file.items()):
            pass
    return arrays
