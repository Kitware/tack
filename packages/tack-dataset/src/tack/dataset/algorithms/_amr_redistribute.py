# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An AMR hierarchy's kd cuts and its boxes moved into them (plan #707, D1 and D2).

``kd_cuts`` and ``redistribute`` (``redistribute.py``) send an ``AMRDataSet`` here.

- ``amr_kd_cuts`` cuts level 0's domain into regions by ``tack.dataset._kd.kd_regions``,
  whole boxes by cells (the regions the readers deal boxes by, so a hierarchy read by
  space moves nothing), or by given weights spread over the boxes. The planes lie on
  level 0's cell faces, given in world coordinates as a ``Cuts``.
- ``amr_redistribute`` moves each box, whole, to the rank of the region its centre
  lies in (``Cuts.region_of``), whatever cut the regions. A box lives on one rank: an
  ``AMRDataSet``'s boxes of a level do not overlap and hold no ghost cells. The
  hierarchy the boxes make marks its refined cells again, and carries its ``cuts``.
"""

import numpy as np

import tack
from tack import arrays
from tack import communication as tc
from tack.arrays import UniformCoordinates
from tack.dataset import ids
from tack.dataset._kd import kd_regions, level0_extents
from tack.dataset.dataset import DataSet, Field
from tack.dataset.ghosts import Ghosts
from tack.dataset.spaces import H1, Constant
from tack.dataset.topology import StructuredTopology

__all__ = ["amr_kd_cuts", "amr_redistribute"]


def _lattice0(amr):
    """Level 0's lattice ``(spacing, origin)`` in world coordinates, three each:
    where its cell index 0 is. Image boxes only."""
    lattice = amr._image_lattice
    if lattice is None:
        raise NotImplementedError("kd_cuts and redistribute of an AMR hierarchy take image "
                                  "boxes (one lattice a level); this one's are not (#707)")
    spacing = np.ones(3)
    origin = np.zeros(3)
    spacing[:len(lattice[0])] = lattice[0]
    origin[:len(lattice[1])] = lattice[1]
    return spacing, origin


def _extents(amr):
    """Every box's ``(lo, hi)`` in level 0's cells, as floats, level by level in
    ``amr.boxes(level)``'s order."""
    return level0_extents([amr.boxes(level) for level in range(amr.num_levels)],
                          amr.ratios)


def amr_kd_cuts(amr, parts=None, weights=None):
    """``kd_cuts`` of a hierarchy: ``parts`` regions of level 0's domain, whole boxes
    by cells, or ``weights`` (one a box, level by level) spread over them."""
    from tack.dataset.algorithms.redistribute import Cuts

    parts = amr.world.size if parts is None else int(parts)
    if parts < 1:
        raise ValueError(f"kd_cuts makes at least one region, not {parts}")
    if amr.layers:
        raise NotImplementedError("kd_cuts of an AMR hierarchy with ghost layers: cut it "
                                  "before ghost_cells")
    spacing, origin = _lattice0(amr)
    extents = _extents(amr)
    if weights is None:
        every = np.concatenate([amr.boxes(level) for level in range(amr.num_levels)])
        weights = np.prod(every[:, 1] - every[:, 0], axis=1).astype(np.float64)
        whole = True
    else:
        weights = np.asarray(weights, np.float64).reshape(-1)
        if len(weights) != len(extents):
            raise ValueError(f"kd_cuts takes a weight a box, {len(extents)}, not "
                             f"{len(weights)}")
        whole = False
    lo, hi = (np.asarray(c, np.int64) for c in amr.domain)
    regions, tree = kd_regions(lo, hi, extents, weights, parts, whole=whole)

    def world(axis, index):
        return float(origin[axis] + index * spacing[axis])

    return Cuts(
        tree=[(int(axis), world(axis, c), int(below), int(above))
              for axis, c, below, above in tree],
        regions=[tuple(world(axis, corner[axis])
                       for axis in range(3) for corner in (rlo, rhi))
                 for rlo, rhi in ((np.asarray(a, np.float64), np.asarray(b, np.float64))
                                  for a, b in regions)])


def _owners(amr):
    """Every box's rank and this rank's boxes' global places, level by level."""
    counts = amr.world._allgather([len(list(level)) for level in amr.levels])
    owner = []
    for level in range(amr.num_levels):
        owner.append(np.repeat(np.arange(amr.world.size), [part[level] for part in counts]))
    return owner


def _targets(amr, cuts):
    """Every box's new rank: its region's (``Cuts.region_of`` of its centre in world
    coordinates), the regions shared out to the ranks in order (``array_split``)."""
    spacing, origin = _lattice0(amr)
    extents = _extents(amr)
    centres = origin + extents.mean(axis=1) * spacing
    region = np.asarray(cuts.region_of(centres), np.int64)
    if (region < 0).any():
        k = int(np.flatnonzero(region < 0)[0])
        raise ValueError(f"box {k}'s centre {tuple(centres[k])} is in no region of the cuts")
    parts = len(cuts.regions)
    if parts < amr.world.size:
        raise ValueError(f"redistribute: {parts} regions for {amr.world.size} ranks; every "
                         f"rank needs one")
    rank_of = np.empty(parts, np.int64)
    for rank, share in enumerate(np.array_split(np.arange(parts), amr.world.size)):
        rank_of[share] = rank
    return rank_of[region]


def _space_kind(field, box):
    space = field.space
    if isinstance(space, Constant):
        return "cells"
    if isinstance(space, H1) and getattr(space, "order", 1) == 1 \
            and space.size == box.num_points:
        return "points"
    raise NotImplementedError(f"redistribute of an AMR hierarchy carries cell and point "
                              f"fields; {type(space).__name__} is not one (#707)")


def _described(box, level, place, names):
    """What the receiver needs besides the arrays: a box's level, place, cell-index
    corner, lattice, units, time and fields' kinds and units."""
    coordinates = box.geometry.values
    image = isinstance(coordinates, UniformCoordinates) and not coordinates.ORIENTED
    lattice = None
    if image:
        lattice = (tuple(float(v) for v in coordinates._origin),
                   tuple(float(v) for v in coordinates._spacing),
                   str(coordinates.dtype))
    fields = [(name, _space_kind(box.fields[name], box), box.fields[name]._unit)
              for name in names]
    return {"level": level, "place": int(place),
            "dims": tuple(int(v) for v in box.topology.point_dims),
            "offset": tuple(int(v) for v in box.topology.offset),
            "lattice": lattice, "origin": tuple(float(v) for v in box.origin),
            "unit": box.geometry._unit, "time": box.time, "time_unit": box.time_unit,
            "fields": fields, "ghosts": box.ghosts is not None}


def _arrays(box, names, image):
    """A box's arrays to send: its fields' values, its geometry unless an image, its
    marks."""
    out = {}
    for name in names:
        out[f"f:{name}"] = arrays.materialize(box.fields[name].values)
    if not image:
        out["geometry"] = arrays.materialize(box.geometry.values)
    if box.ghosts is not None:
        if box.ghosts.cells is not None:
            out["ghost cells"] = arrays.materialize(box.ghosts.cells)
        if box.ghosts.points is not None:
            out["ghost points"] = arrays.materialize(box.ghosts.points)
    return out


def _rebuilt(about, message, device):
    """The box ``about`` (``_described``) describes from the arrays it came with."""
    dims = about["dims"]
    n = int(np.prod(dims))
    idt = ids.choose(None, max(n, 12 * int(np.prod([max(d - 1, 1) for d in dims]))))
    topology = StructuredTopology._assembled(dims, about["offset"], idt, device._backend)
    if about["lattice"] is not None:
        corner, step, dtype = about["lattice"]
        coordinates = UniformCoordinates._assembled(
            tuple(dims) + (1,) * (3 - len(dims)), corner, step,
            {"f32": tack.f32, "f64": tack.f64}.get(dtype, tack.f64), device)
        geometry = Field._assembled(H1(topology), coordinates, about["unit"])
    else:
        geometry = Field._assembled(H1(topology), message["geometry"], about["unit"])
    fields = []
    for name, kind, unit in about["fields"]:
        space = Constant(topology) if kind == "cells" else H1(topology)
        fields.append((name, Field._assembled(space, message[f"f:{name}"], unit)))
    ghosts = None
    if about["ghosts"]:
        ghosts = Ghosts(cells=message.get("ghost cells"), points=message.get("ghost points"))
    return DataSet._assembled(topology, geometry, fields, ghosts=ghosts,
                              origin=about["origin"], time=about["time"],
                              time_unit=about["time_unit"])


def amr_redistribute(amr, cuts=None, fields=None):
    """``redistribute`` of a hierarchy: each box, whole, to the rank of the region its
    centre lies in; the hierarchy those boxes make, carrying ``cuts``."""
    from tack.dataset.amr import AMRDataSet

    if amr.layers:
        raise NotImplementedError("redistribute of an AMR hierarchy with ghost layers: "
                                  "redistribute before ghost_cells")
    cuts = amr_kd_cuts(amr) if cuts is None else cuts
    world = amr.world
    target = _targets(amr, cuts)
    owner = _owners(amr)
    local = [list(level) for level in amr.levels]
    every_names = sorted({name for _, box in amr for name in box.fields.keys()})
    names = every_names if fields is None else list(fields)
    for _, box in amr:
        missing = [name for name in names if name not in box.fields.keys()]
        if missing:
            raise KeyError(f"redistribute: field {missing[0]!r} is not on every box")
    first = [int(np.flatnonzero(owner[level] == world.rank)[0])
             if (owner[level] == world.rank).any() else 0 for level in range(amr.num_levels)]
    starts = np.cumsum([0] + [len(amr.boxes(level)) for level in range(amr.num_levels)])
    device = next((box.device for _, box in amr), tack.get_default_device())
    blocks = tc.Blocks([device], world)
    me = blocks.local.start
    kept, outgoing, descriptions = [], {me: {}}, []
    for level, pieces in enumerate(local):
        for k, box in enumerate(pieces):
            place = first[level] + k
            rank = int(target[starts[level] + place])
            if rank == world.rank:
                kept.append((level, place, box))
                continue
            about = _described(box, level, place, names)
            descriptions.append((rank, about))
            message = outgoing[me].setdefault(rank, {})
            for name, values in _arrays(box, names, about["lattice"] is not None).items():
                message[f"{level}/{place}/{name}"] = values
    # What each rank receives, described: small, and every rank gathers it.
    described = [entry for part in world._allgather(descriptions) for entry in part]
    received = blocks.exchange(outgoing)[me]
    for rank, about in described:
        if rank != world.rank:
            continue
        sender = int(owner[about["level"]][about["place"]])
        prefix = f"{about['level']}/{about['place']}/"
        message = {name[len(prefix):]: values for name, values in received[sender].items()
                   if name.startswith(prefix)}
        with device:
            kept.append((about["level"], about["place"], _rebuilt(about, message, device)))
    levels = [[] for _ in range(amr.num_levels)]
    for level, _, box in sorted(kept, key=lambda entry: (entry[0], entry[1])):
        # The new hierarchy marks refined cells for where each box is now.
        levels[level].append(box)
    out = AMRDataSet(levels, amr.ratios, domain=amr.domain, world=world)
    out.cuts = cuts
    return out

