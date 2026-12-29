# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Read openPMD meshes and particle species with the optional openPMD-api bindings."""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tack
from tack.communication import World
from tack.dataset import AMRDataSet, units
from tack.dataset.partitioned import agree
from tack.io._particles import clouds, selected


def _series(path):
    import openpmd_api as io

    path = Path(path).expanduser()
    if path.suffix == ".pmd":
        with path.open() as stream:
            pattern = stream.readline().strip()
        if not pattern:
            raise ValueError(f"empty openPMD series pattern in {path}")
        path = path.parent / pattern
    return io.Series(str(path), io.Access.read_random_access)


@dataclass(frozen=True)
class Step:
    """One iteration's index, SI time and available names."""

    iteration: int
    time: float
    meshes: tuple
    particles: dict
    collection: bool


def read_steps(path, mode="mesh"):
    """Inspect iteration metadata without loading mesh or particle arrays."""
    from tack.io._openpmd_mesh import needs_collection, split_level

    if mode not in ("mesh", "particles"):
        raise ValueError("mode must be 'mesh' or 'particles'")
    with closing(_series(path)) as series:
        steps = []
        for i, it in series.snapshots().items():
            meshes = tuple(n for n in it.meshes if split_level(n)[1] == 0) if mode == "mesh" else ()
            particles = ({s: tuple(n for n in sp if n not in ("position", "positionOffset"))
                          for s, sp in it.particles.items()} if mode == "particles" else {})
            steps.append(Step(i, it.time * it.time_unit_SI, meshes, particles,
                              bool(meshes) and needs_collection(it.meshes)))
        return steps


def _queue_record(record, start, end, total):
    pending = {}
    for key, component in record.items():
        if list(component.shape) != [total]:
            raise ValueError(f"inconsistent openPMD particle count for component {key!r}")
        values = (component.load_chunk([start], [end - start]) if end > start
                  else np.empty(0, component.dtype))
        pending[key] = values, component.unit_SI
    return pending


def _record_unit(record):
    """SI unit of values after applying each component's unit_SI scale."""
    bases = ("m", "kg", "s", "A", "K", "mol", "cd")
    return units.derived(*((base, power) for base, power in
                           zip(bases, record.unit_dimension, strict=True) if power))


def _particles(series, it, fields, species, world, dtype, device, coordinates):
    names = selected(species, list(it.particles), "species")
    records = {s: [n for n in it.particles[s] if n not in ("position", "positionOffset")]
               for s in names}
    chosen = selected(fields, dict.fromkeys(n for ns in records.values() for n in ns), "fields")
    result = {}
    for s in names:
        sp = it.particles[s]
        components = sp["position"]
        total = next(iter(components.items()))[1].shape[0]
        start, end = (total * k // world.size for k in (world.rank, world.rank + 1))
        position = _queue_record(components, start, end, total)
        offsets = _queue_record(sp["positionOffset"], start, end, total) if "positionOffset" in sp else {}
        data = {n: _queue_record(sp[n], start, end, total) for n in chosen if n in records[s]}
        angle_record = {}
        if coordinates is None and "r" in position and "theta" in sp and "theta" not in position:
            angle_record = data.get("theta") or _queue_record(sp["theta"], start, end, total)
        series.flush()
        coords = {k: a.astype(np.float64) * unit for k, (a, unit) in position.items()}
        for k, (a, unit) in offsets.items():
            if k in coords:
                coords[k] += a * unit
        if coordinates is not None:
            if len(coordinates) != 3:
                raise ValueError("coordinates must name the three output axes (None for zero)")
            coords = {axis: coords[key] for axis, key in zip("xyz", coordinates) if key is not None}
        elif "r" in coords and "x" not in coords:
            theta = coords.get("theta", coords.get("t"))
            if angle_record:
                angle, unit = next(iter(angle_record.values()))
                theta = angle * unit
            if theta is None:
                theta = 0.0  # An axisymmetric r-z particle diagnostic lies in the meridional plane.
            coords["x"], coords["y"] = coords["r"] * np.cos(theta), coords["r"] * np.sin(theta)
        if not set(coords).intersection("xyz"):
            raise ValueError(f"no spatial coordinates in {s}: {list(coords)}")
        xyz = np.zeros((end - start, 3))
        for j, axis in enumerate("xyz"):
            if axis in coords:
                xyz[:, j] = coords[axis]
        arrays = {}
        for n, rec in data.items():
            cols = [a if unit == 1 else a * unit for a, unit in rec.values()]
            arrays[n] = cols[0] if len(cols) == 1 else np.column_stack(cols)
        field_units = {n: _record_unit(sp[n]) for n in data}
        result[s] = clouds(xyz, arrays, it.time * it.time_unit_SI, world, dtype, device,
                           unit="m", time_unit="s", units=field_units)
    return result


def read_series(path, fields=None, *, iteration=None, mode="mesh", species=None, max_level=None,
                number_of_thetas=12, coordinates=None, world=None, dtype=None, device=None,
                partition="space"):
    """Read one iteration into an AMRDataSet or named partitions of particle point clouds.

    Parameters
    ----------
    path : path-like
        A data file, series pattern, or .pmd file containing the pattern.
    fields : str or sequence of str, optional
        Mesh records or particle records. Defaults to all available records.
    iteration : int, optional
        openPMD iteration index. Defaults to the first iteration.
    mode : {"mesh", "particles"}, optional
        Mesh mode is the default.
    species : str or sequence of str, optional
        Species to return in particle mode. Defaults to all species.
    max_level : int, optional
        Finest mesh refinement level to return, starting at zero.
    number_of_thetas : int, optional
        Azimuthal planes, including the closing plane, for thetaMode meshes.
    coordinates : tuple, optional
        Particle position component for each output axis. Use None for zero.
        By default spatial components map by name. Cylindrical positions use
        their azimuth when present and lie in the xz plane otherwise.
    world : tack.communication.World, optional
        All ranks call together. Each reads its local particles or mesh boxes:
        a refined mesh's chunks of every level dealt by space (a kd-tree of the
        domain balanced by cells, the volume renderer's regions), a single level
        cut into one block a rank by the same tree.
    dtype : Tack floating type, optional
        Floating precision. Defaults to Tack's configured floating type.
    device : Tack device or str, optional
        Device which holds the dataset. Defaults to the current device.
    partition : "space" or tack.dataset.Cuts, optional
        How ranks share a refined mesh's chunks. ``"space"`` (the default) deals
        them by a kd-tree of the domain balanced by cells, and the hierarchy
        carries those cuts (``cuts``); a ``Cuts`` (another hierarchy's, a mesh's
        ``kd_cuts``) deals each chunk to the rank of the region its centre is in,
        as ``tack.dataset.redistribute`` would move it, for a refined Cartesian
        mesh. A single level, or a thetaMode mesh, is cut into blocks by space.

    Returns
    -------
    AMRDataSet or dict of str to PartitionedDataSet
        Mesh hierarchy or point clouds keyed by species, with physical time in seconds.
        Mesh and particle fields carry the SI unit given by the record's dimensions.
    """
    from tack.dataset.algorithms.redistribute import Cuts
    from tack.io._openpmd_mesh import mesh_levels

    world = World() if world is None else world
    cuts = partition if isinstance(partition, Cuts) else None
    if cuts is None and partition != "space":
        raise ValueError("partition must be 'space' or a tack.dataset.Cuts")
    target = tack.get_default_device() if device is None else tack.device(device)
    dtype = tack.get_default_float() if dtype is None else dtype
    if dtype not in (tack.f32, tack.f64):
        raise ValueError("openPMD floating precision must be tack.f32 or tack.f64")
    result = []

    def load():
        with target, closing(_series(path)) as series:
            snaps = series.snapshots()
            key = next(iter(snaps)) if iteration is None else iteration
            it = snaps[key]
            if mode == "particles":
                result.append(_particles(series, it, fields, species, world, dtype, target, coordinates))
            elif mode == "mesh" and species is None and coordinates is None:
                result.append(mesh_levels(series, it, fields, max_level, number_of_thetas, world,
                                          dtype, cuts))
            else:
                raise ValueError("use mode='mesh' or mode='particles' (with optional species)")
    agree(world, load)
    if mode == "particles":
        return result[0]
    levels, ratios, domain, by_space = result[0]
    with target:
        amr = AMRDataSet(levels, ratios, domain=domain, world=world)
    amr.cuts = cuts if cuts is not None else _space_cuts(amr) if by_space else None
    return amr


def _space_cuts(amr):
    """A hierarchy's own ``kd_cuts``, the regions its chunks were dealt by, or None
    for a domain too small for a region a rank."""
    from tack.dataset.algorithms.redistribute import kd_cuts

    try:
        return kd_cuts(amr)
    except (ValueError, NotImplementedError):
        return None
