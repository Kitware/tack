# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""VTK source for AMReX plotfiles read by Tack."""

from pathlib import Path

from tack.interop.vtk import world
from tack.interop.vtk._file_source import FileSource
from tack.io import amrex
from tack.io._amrex_particles import catalog, plot_time


class TackAMReXReader(FileSource):
    """Read a plotfile or time series in mesh (default) or particles mode."""

    def _world(self):
        return world()

    def _scan(self, path):
        root = Path(path)
        paths = [root] if (root / "Header").is_file() else sorted(
            p for p in root.iterdir() if (p / "Header").is_file())
        if self.mode == "particles" and not (root / "Header").exists() and catalog(root):
            paths = [root]
        if not paths:
            raise ValueError(f"no AMReX plotfiles in {root}")
        for p in paths:
            if self.mode == "mesh":
                header = amrex.read_header(p, max_level=0)
                yield header.time, p, header.fields, {}
            else:
                entries = catalog(p)
                names = {s: (*sp.ints, *sp.reals) for s, sp in entries.items()}
                yield plot_time(p) or 0., p, dict.fromkeys(n for ns in names.values() for n in ns), names

    def _read(self, path, fields, species):
        return amrex.read_plotfile(path, fields, mode=self.mode, species=species,
                                   max_level=self.max_level, world=self._world())
