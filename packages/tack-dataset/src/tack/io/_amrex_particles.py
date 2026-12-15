# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""AMReX binary particle plotfiles and checkpoints."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tack.dataset.partitioned import agree
from tack.io._amrex import READ_BUFFER_BYTES, read_files, thread_count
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


def _rows(stream, offset, width, dtype, first, target):
    """Read consecutive rows through bounded scratch, reused by this worker."""
    stride = width * np.dtype(dtype).itemsize
    stream.seek(offset + first * stride)
    step = max(1, min(target.stop - target.start, READ_BUFFER_BYTES // stride))
    scratch = np.empty((step, width), dtype)
    for start in range(target.start, target.stop, step):
        stop = min(start + step, target.stop)
        buf = scratch[:stop-start]
        if stream.readinto(buf) != buf.nbytes:
            raise EOFError(f"short AMReX particle block in {stream.name}")
        yield slice(start, stop), buf


def _plan(info, names, max_level, world, jobs):
    """Map this rank's particle rows to disjoint output slices before scheduling I/O."""
    chunks = [c for c in info.chunks if max_level is None or c[0] <= max_level]
    total = sum(c[2] for c in chunks)
    start, end = (total * k // world.size for k in (world.rank, world.rank + 1))
    positions = np.empty((end - start, 3), info.precision)
    positions[:, info.dimension:] = 0
    arrays = {n: np.empty(end - start, info.precision if n in info.reals else
                          "i8" if info.packed_ids and n == "id" else "i4") for n in names}
    files = {}
    by_file = defaultdict(list)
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
        by_file[files[level][number]].append((offset, count, first, target))
    jobs.extend((path, records, info, positions, arrays) for path, records in by_file.items())
    return positions, arrays


def _read_file(job):
    path, records, info, positions, arrays = job
    ni, d = len(info.ints), info.dimension
    ints = [(k, arrays[n]) for k, n in enumerate(info.ints) if n in arrays]
    reals = [(k, arrays[n]) for k, n in enumerate(info.reals, d) if n in arrays]
    unpack = info.packed_ids and ("id" in arrays or "cpu" in arrays)
    with path.open("rb") as stream:
        for offset, count, first, target in sorted(records, key=lambda r: r[0]):
            if ints:
                for sl, buf in _rows(stream, offset, ni, "i4", first, target):
                    for k, dst in ints:
                        if not (unpack and k < 2):
                            dst[sl] = buf[:, k]
                    if unpack:
                        word = (buf[:, 0].astype("u4").astype("u8") << 32) | buf[:, 1].astype("u4")
                        if "id" in arrays:
                            mag = ((word >> 24) & 0x7fffffffff).astype("i8")
                            arrays["id"][sl] = np.where(word >> 63, mag, -mag)
                        if "cpu" in arrays:
                            arrays["cpu"][sl] = word & 0xffffff
            at = offset + count * ni * 4
            for sl, buf in _rows(stream, at, d + len(info.reals), info.precision, first, target):
                positions[sl, :d] = buf[:, :d]
                for k, dst in reals:
                    dst[sl] = buf[:, k]


def read(path, fields, species, max_level, world, dtype, device, threads):
    def layout():
        if world.rank == 0:
            return catalog(path), plot_time(path)
        return None

    entries, time = agree(world, layout)[0]
    result = {}

    def local():
        workers = thread_count(threads)
        if max_level is not None and max_level < 0:
            raise ValueError("max_level must be nonnegative")
        chosen = selected(species, entries, "species")
        names = selected(fields, dict.fromkeys(n for s in chosen
                                               for n in (*entries[s].ints, *entries[s].reals)),
                         "particle fields")
        jobs, buffers = [], {}
        for name in chosen:
            sp = entries[name]
            wanted = [n for n in names if n in sp.ints or n in sp.reals]
            buffers[name] = _plan(sp, wanted, max_level, world, jobs)
        # One pool across species. Workers only fill host arrays; MPI calls and
        # construction on the current Tack device stay on the calling thread.
        read_files(_read_file, jobs, workers)
        jobs.clear()
        for name in chosen:
            result[name] = clouds(*buffers.pop(name), time, world, dtype, device)

    agree(world, local)
    return result
