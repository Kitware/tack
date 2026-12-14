# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""AMReX binary particle plotfiles and checkpoints."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tack.dataset.partitioned import agree
from tack.io._particles import clouds, selected


@dataclass
class Species:
    path: Path
    dimension: int
    precision: str
    packed_ids: bool
    ints: tuple
    reals: tuple
    chunks: list


def _header(path):
    with (path / "Header").open() as stream:
        version = stream.readline().strip()
        tokens = iter(stream.read().split())
    if version == "Version_One_Dot_Zero":
        precision = "f8"
    else:
        base, suffix = version.rsplit("_", 1)
        if base not in ("Version_One_Dot_One", "Version_Two_Dot_Zero", "Version_Two_Dot_One"):
            raise ValueError(f"unsupported AMReX particle version {version}")
        precision = {"single": "f4", "double": "f8"}[suffix]
    def integer():
        n = int(next(tokens))
        if n < 0:
            raise ValueError(f"negative particle count or offset in {path}")
        return n
    d = integer()
    if d not in (1, 2, 3):
        raise ValueError(f"invalid particle dimension {d}")
    reals = tuple(next(tokens) for _ in range(integer()))
    extra = tuple(next(tokens) for _ in range(integer()))
    ints = ("id", "cpu", *extra) if integer() else ()
    if len({*ints, *reals}) != len(ints) + len(reals):
        raise ValueError(f"duplicate particle field names in {path}")
    total = integer()
    integer()  # next particle ID
    counts = [integer() for _ in range(integer() + 1)]
    chunks = [(level, integer(), integer(), integer()) for level, n in enumerate(counts)
              for _ in range(n)]
    if sum(c[2] for c in chunks) != total:
        raise ValueError(f"particle counts disagree in {path}")
    return Species(path, d, precision, version.startswith("Version_Two_Dot_One"), ints, reals, chunks)


def _is_species(path):
    header = path / "Header"
    if not header.is_file():
        return False
    with header.open("rb") as stream:
        return stream.readline(128).startswith((b"Version_One_Dot_", b"Version_Two_Dot_"))


def catalog(path):
    path = Path(path)
    if _is_species(path):
        return {path.name: _header(path)}
    return {p.name: _header(p) for p in sorted(path.iterdir()) if p.is_dir() and _is_species(p)}


def plot_time(path):
    header = Path(path) / "Header"
    if header.is_file():
        with header.open() as stream:
            if stream.readline().startswith("HyperCLaw"):
                for _ in range(int(stream.readline()) + 1):
                    stream.readline()
                return float(stream.readline())
    return None


def _rows(stream, offset, width, dtype, first, count):
    stream.seek(offset + first * width * np.dtype(dtype).itemsize)
    values = np.fromfile(stream, dtype, count=count * width)
    if values.size != count * width:
        raise EOFError(f"short AMReX particle block in {stream.name}")
    return values.reshape(count, width)


def _read(info, names, max_level, world, dtype, device, time):
    chunks = [c for c in info.chunks if max_level is None or c[0] <= max_level]
    total = sum(c[2] for c in chunks)
    start, end = (total * k // world.size for k in (world.rank, world.rank + 1))
    positions = np.zeros((end - start, 3), info.precision)
    arrays = {n: np.empty(end - start, info.precision if n in info.reals else
                          "i8" if info.packed_ids and n == "id" else "i4") for n in names}
    files = {}
    base = 0
    for level, number, count, offset in chunks:
        a, b = max(start, base), min(end, base + count)
        first = a - base
        base += count
        if a >= b:
            continue
        if level not in files:
            folder = info.path / f"Level_{level}"
            files[level] = {int(p.name[5:]): p for p in folder.glob("DATA_*") if p.name[5:].isdigit()}
        target = slice(a - start, b - start)
        with files[level][number].open("rb") as stream:
            ni = len(info.ints)
            if any(n in arrays for n in info.ints):
                ints = _rows(stream, offset, ni, "i4", first, b - a)
                for k, n in enumerate(info.ints):
                    if n in arrays:
                        arrays[n][target] = ints[:, k]
                if info.packed_ids:
                    word = (ints[:, 0].astype("u4").astype("u8") << 32) | ints[:, 1].astype("u4")
                    if "id" in arrays:
                        mag = ((word >> 24) & 0x7fffffffff).astype("i8")
                        arrays["id"][target] = np.where(word >> 63, mag, -mag)
                    if "cpu" in arrays:
                        arrays["cpu"][target] = word & 0xffffff
            d = info.dimension
            real = _rows(stream, offset + count * ni * 4, d + len(info.reals), info.precision, first, b - a)
            positions[target, :d] = real[:, :d]
            for k, n in enumerate(info.reals):
                if n in arrays:
                    arrays[n][target] = real[:, d + k]
    return clouds(positions, arrays, time, world, dtype, device)


def read(path, fields, species, max_level, world, dtype, device):
    def local():
        if max_level is not None and max_level < 0:
            raise ValueError("max_level must be nonnegative")
        entries = catalog(path)
        chosen = [entries[n] for n in selected(species, entries, "species")]
        names = selected(fields, dict.fromkeys(n for sp in chosen for n in (*sp.ints, *sp.reals)),
                         "particle fields")
        time = plot_time(path)
        return {sp.path.name: _read(sp, [n for n in names if n in (*sp.ints, *sp.reals)],
                                    max_level, world, dtype, device, time) for sp in chosen}
    # Keep device data local. Only errors are agreed across ranks.
    result = {}
    agree(world, lambda: result.update(local()))
    return result
