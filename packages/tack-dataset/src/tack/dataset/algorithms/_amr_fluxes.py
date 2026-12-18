# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Finite volumes of an AMR hierarchy across its boxes' faces and levels
(``docs/design/plans/amr-neighbour-filters.md``, #580 step 4): the box set's faces
(``_box_faces``, D5) carry fluxes that cross box faces and agree across levels.

- **Upwind fluxes across box faces (D6, ``hierarchy_upwind``).** A face's two cells are
  read in the box set grown by one ghost layer (``amr.box_set(layers=1)``): a cell
  inside the face's box, or a ghost, a sibling's value or the coarser level's cell's.
  So the two copies of a face two siblings share read the same two values and agree,
  and a face on the domain's boundary, outside which the box was not grown, takes its
  one cell's, as a mesh's boundary face does.
- **The reflux (D7, D8, ``refluxed``).** A coarse face with a visible cell of its level
  on one side and a cell the next level refines on the other is covered by ``r``
  fine faces in 2D, ``r * r`` in 3D (each a fine box's own). Its value becomes their
  sum (``net_flux``, ``divergence``: integrated fluxes, so mass leaving the fine region
  is what enters the coarse cell) or their mean (``perot``: normal components, the
  area-weighted mean on equal fine faces), found through the hierarchy's box table.
  Every other face keeps its value. The levels must be properly nested, as AMReX
  makes them (a level's boxes a cell inside the next coarser level's), so the fine
  faces are the finest there; and the fine boxes on the coarse cells' lattice.

One rank, and boxes without ghost layers: a fine face may be another rank's, and a grown
box's faces are not numbered as the box table's boxes are (both refused); a hierarchy
of one level has nothing to reflux."""

import numpy as np

import tack
from tack.dataset.ghosts import Ghosts

__all__ = ["hierarchy_upwind", "refluxed"]

#: ``Ghosts.HIDDENCELL``: a ghost no box filled.
_HIDDEN = tack.constant(int(Ghosts.HIDDENCELL), tack.i32)
#: ``Ghosts.REFINEDCELL``: a cell a finer level covers.
_REFINED = tack.constant(int(Ghosts.REFINEDCELL), tack.i32)


@tack.func
def _face_of(cells, c, a, up, lo):
    """``(face, b, q)``: the cell's lower face on axis ``a`` (its upper one if ``up``,
    which only a box's last cell along ``a`` handles), its box, and the face's index in
    its level, ``q``: the cell above it is ``q``, the one below ``q`` less one along
    ``a``; ``lo`` is each box's lower corner in its level."""
    b, i, j, k = cells.box_cell(c)
    f = cells.face_id(c, cells.local_face(a, up))
    return (f, b, lo[3 * b] + i + (up if a == 0 else 0),
            lo[3 * b + 1] + j + (up if a == 1 else 0),
            lo[3 * b + 2] + k + (up if a == 2 else 0))


@tack.func
def _handles(cells, c, a, up):
    """Whether the cell handles its face on axis ``a``: every cell its lower one, a
    box's last cell along ``a`` its upper one too, so each face is handled once."""
    b, i, j, k = cells.box_cell(c)
    m = i if a == 0 else (j if a == 1 else k)
    return up == 0 or m == cells.cells_along(a) - 1


@tack.func
def _area(spacing, b, a, d):
    """A face's area on axis ``a`` of box ``b`` (its length in 2D)."""
    sx = spacing[3 * b]
    sy = spacing[3 * b + 1]
    sz = spacing[3 * b + 2]
    out = sx
    if d == 3:
        out = sy * sz if a == 0 else (sx * sz if a == 1 else sx * sy)
    elif a == 0:
        out = sy
    return out


@tack.func
def _grown_cell(grown_lo, grown_cells, grown_start, b, q0, q1, q2, d):
    """The grown box set's cell of box ``b`` at level index ``q``, or -1 outside the
    grown box (beyond the domain)."""
    g0 = q0 - grown_lo[3 * b]
    g1 = q1 - grown_lo[3 * b + 1]
    g2 = q2 - grown_lo[3 * b + 2]
    nx = grown_cells[3 * b]
    ny = grown_cells[3 * b + 1]
    nz = grown_cells[3 * b + 2]
    out = -1 + 0 * q0
    if g0 >= 0 and g0 < nx and g1 >= 0 and g1 < ny and (d == 2 or (g2 >= 0 and g2 < nz)):
        out = grown_start[b] + g0 + nx * (g1 + ny * g2)
    return out


@tack.kernel
def _upwind(cells, lo, spacing, grown_lo, grown_cells, grown_start, marks, values,
            vx, vy, vz, d, out):
    # Each face: (v . n) * area * u, u the cell's the flow leaves, the one below the
    # face for a flow along +axis, else the one above; a face with one cell takes it.
    # The velocity is floating, as the dataset's upwind_flux takes it, whatever the
    # field's type.
    for c in cells:
        for a in range(d):
            for up in range(2):
                if _handles(cells, c, a, up):
                    f, b, q0, q1, q2 = _face_of(cells, c, a, up, lo)
                    vn = vx if a == 0 else (vy if a == 1 else vz)
                    below = _grown_cell(grown_lo, grown_cells, grown_start, b,
                                        q0 - (1 if a == 0 else 0), q1 - (1 if a == 1 else 0),
                                        q2 - (1 if a == 2 else 0), d)
                    above = _grown_cell(grown_lo, grown_cells, grown_start, b, q0, q1, q2, d)
                    if below >= 0 and (tack.i32(marks[below]) & _HIDDEN) != 0:
                        below = -1
                    if above >= 0 and (tack.i32(marks[above]) & _HIDDEN) != 0:
                        above = -1
                    cell = below
                    if (vn < 0.0 and above >= 0) or below < 0:
                        cell = above
                    if cell >= 0:
                        out[f] = vn * _area(spacing, b, a, d) * values[cell]
                    else:
                        out[f] = 0.0 * vn       # both cells hidden: nothing flows


@tack.func
def _at_level(table, b, level, q0, q1, q2):
    """Whether level ``level`` has the cell at index ``q``: in box ``b`` (its own
    level's) or another box of it."""
    found = table.holds(b, q0, q1, q2, 0) == 1
    if not found:
        found = table.find(level, q0, q1, q2, 0, -1, table.count) >= 0
    return found


def _near_finer(amr):
    """Each box's flag (the box set's order, one rank): whether a box of the next level
    meets it grown by one cell, so that some face of it may be against that level."""
    d = amr.dimension
    flags = []
    for level in range(amr.num_levels):
        coarse = np.asarray(amr._boxes[level], np.int64).reshape(-1, 2, 3)[:, :, :d]
        near = np.zeros(len(coarse), np.int64)
        if level + 1 < amr.num_levels and len(coarse):
            fine = np.asarray(amr._boxes[level + 1], np.int64).reshape(-1, 2, 3)[:, :, :d]
            r = np.asarray(amr.ratios[level], np.int64)[:d]
            low, high = (coarse[:, 0] - 1) * r, (coarse[:, 1] + 1) * r
            for start in range(0, len(coarse), 1024):       # pairs a chunk at a time
                lo, hi = low[start:start + 1024, None], high[start:start + 1024, None]
                meets = np.all((lo < fine[None, :, 1]) & (fine[None, :, 0] < hi), axis=2)
                near[start:start + 1024] = meets.any(axis=1)
        flags.append(near)
    return np.concatenate(flags) if flags else np.zeros(0, np.int64)


@tack.kernel
def _reflux(cells, at, lo, table, marks, ratio, levels, d, near, flux, mean, out):
    # Each face keeps its value, unless one of its cells is refined by the next level
    # and the other is not: then the fine faces over it, summed (or their mean). No
    # atomics: the hierarchy was checked once (``_reflux_problems``), and a kernel
    # with atomics whose cost varies as this one's does (a few faces against a finer
    # level dear, the rest cheap) ran whole and serial on the CPU, 3 s on AMR-Wind.
    for c in cells:
        for a in range(d):
            for up in range(2):
                if _handles(cells, c, a, up):
                    f, b, q0, q1, q2 = _face_of(cells, c, a, up, lo)
                    v = flux[f]
                    if near[b] == 1:                     # else no finer box is near
                        v, unaligned, unnested = _refluxed_face(cells, c, at, table, marks,
                                                                ratio, levels, flux, mean, f,
                                                                b, a, up, q0, q1, q2)
                    out[f] = v


@tack.kernel
def _reflux_problems(cells, at, lo, table, marks, ratio, levels, d, flux, problems):
    # Whether any coarse face against the next level is covered by part of a fine face
    # (problems[0]) or by fine cells a level finer refines (problems[1]).
    for c in cells:
        for a in range(d):
            for up in range(2):
                if _handles(cells, c, a, up):
                    f, b, q0, q1, q2 = _face_of(cells, c, a, up, lo)
                    v, unaligned, unnested = _refluxed_face(cells, c, at, table, marks,
                                                            ratio, levels, flux, 0, f, b, a,
                                                            up, q0, q1, q2)
                    if unaligned == 1 and problems[0] == 0:
                        tack.atomic_max(problems, 0, 1)
                    if unnested == 1 and problems[1] == 0:
                        tack.atomic_max(problems, 1, 1)


@tack.func
def _refluxed_face(cells, c, at, table, marks, ratio, levels, flux, mean, f, b, a, up, q0,
                   q1, q2):
    """Face ``f``'s value (``_reflux``'s comment), ``q`` its index in its level, and
    whether its fine faces were not whole (``unaligned``) or a level finer refines
    their cells (``unnested``): ``(value, unaligned, unnested)``."""
    unaligned = 0
    unnested = 0
    v = flux[f]
    level = table.level[b]
    if level + 1 < levels:
        r0 = ratio[3 * level]
        r1 = ratio[3 * level + 1]
        r2 = ratio[3 * level + 2]
        p0 = q0 - (1 if a == 0 else 0)
        p1 = q1 - (1 if a == 1 else 0)
        p2 = q2 - (1 if a == 2 else 0)
        fine = level + 1
        # A cell's lower face inside its box: both cells the box's own, refined where the
        # box set's marks say (a face between two leaves, most faces, stops here); one on
        # the box's surface: its outer cell found through the table.
        b2, i, j, k = cells.box_cell(c)
        m = i if a == 0 else (j if a == 1 else k)
        both = False
        up_refined = False
        down_refined = False
        if up == 0 and m > 0:
            here = cells.entity_id(c)
            stride = 1 if a == 0 else (cells.cx if a == 1 else cells.cx * cells.cy)
            up_refined = (tack.i32(marks[here]) & _REFINED) != 0
            down_refined = (tack.i32(marks[here - stride]) & _REFINED) != 0
            both = True
        elif _at_level(table, b, level, q0, q1, q2) and _at_level(table, b, level, p0, p1,
                                                                   p2):
            up_refined = table.find(fine, q0 * r0, q1 * r1, q2 * r2, 0, -1,
                                    table.count) >= 0
            down_refined = table.find(fine, p0 * r0, p1 * r1, p2 * r2, 0, -1,
                                      table.count) >= 0
            both = True
        down = down_refined
        if both:
            if up_refined != down_refined:
                # The fine cells against the face on the refined side: the plane's
                # first layer above it, or its last below.
                s0 = q0 * r0 - (1 if down and a == 0 else 0)
                s1 = q1 * r1 - (1 if down and a == 1 else 0)
                s2 = q2 * r2 - (1 if down and a == 2 else 0)
                # Across the face: the ratios on the two other axes (one in 2D).
                n1 = r1 if a == 0 else r0
                n2 = (r2 if a != 2 else r1) if table.d == 3 else 1
                total = v * 0.0
                count = 0
                for t in range(n1 * n2):
                    t1 = t % n1
                    t2 = t // n1
                    c0 = s0 + (0 if a == 0 else t1)
                    c1 = s1 + (t1 if a == 0 else (0 if a == 1 else t2))
                    c2 = s2 + (t2 if a != 2 else 0)
                    g = table.find(fine, c0, c1, c2, 0, -1, table.count)
                    if g >= 0 and fine + 1 < levels:
                        # A fine cell against a coarse one refined again: the
                        # levels are not properly nested.
                        if table.find(fine + 1, c0 * ratio[3 * fine],
                                      c1 * ratio[3 * fine + 1],
                                      c2 * ratio[3 * fine + 2], 0, -1,
                                      table.count) >= 0:
                            unnested = 1
                    if g >= 0:
                        # The face of the fine cell on the plane: its lower face
                        # above the plane, its upper one below.
                        e0 = c0 + (1 if down and a == 0 else 0) - table.lo[3 * g]
                        e1 = c1 + (1 if down and a == 1 else 0) - table.lo[3 * g + 1]
                        e2 = c2 + (1 if down and a == 2 else 0) - table.lo[3 * g + 2]
                        total += flux[at.number(g, a, e0, e1, e2)]
                        count += 1
                if count == n1 * n2:
                    v = total / count if mean == 1 else total
                else:
                    unaligned = 1
    return v, unaligned, unnested


def _corners(data):
    """Each of the box set ``data``'s boxes' lower corner in its level, three a box."""
    lo = np.asarray(data.topology.box_lo, np.int64).reshape(-1, 3)
    return tack.array(lo.reshape(-1) if len(lo) else np.zeros(3, np.int64), tack.i64)


def refluxed(amr, data, flux, mean):
    """``flux``'s values on the box set ``data``'s faces, each coarse face against the
    next level replaced by its fine faces' sum (their mean with ``mean``): the module's
    docstring."""
    from tack.dataset._box_table import box_table
    from tack.dataset.carry import _like

    if amr.num_levels < 2:
        return flux                                 # no coarse face against a finer level
    if amr.layers:
        # Its faces are numbered over the grown boxes, the box table's over the boxes.
        raise NotImplementedError(
            "the reflux takes a hierarchy without ghost layers: reflux the hierarchy "
            "ghost_cells was given, or pass reflux=False")
    if amr.world.size > 1:
        raise NotImplementedError("the reflux of a hierarchy over MPI ranks is not built: "
                                  "a coarse face's fine faces may be another rank's; "
                                  "pass reflux=False")
    faces = data.topology.faces()
    ratio = np.ones((max(amr.num_levels, 1), 3), np.int64)
    for level, r in enumerate(amr.ratios):
        ratio[level, :amr.dimension] = np.asarray(r, np.int64)[:amr.dimension]
    out = _like(flux, faces.num_faces)
    with data.device:
        table = box_table(amr, data.device)
        at = faces.locator(data.geometry.values)
        corners = _corners(data)
        ratios = tack.array(ratio.reshape(-1), tack.i64)
        args = (at, corners, table, data.ghosts.cells, ratios, amr.num_levels, amr.dimension)
        if "_reflux_near" not in amr.__dict__:
            amr._reflux_near = _near_finer(amr)
        near = tack.array(amr._reflux_near if len(amr._reflux_near)
                          else np.zeros(1, np.int64), tack.i64)
        kept = amr.__dict__.setdefault("_reflux_problems", {})
        if data.device not in kept:
            # The hierarchy's boxes do not change: checked once a device.
            problems = tack.zeros((2,), tack.i32)
            for group in data.launch_groups("cells", []):
                if group.count:
                    _reflux_problems(data.domain_view("cells", group, incidence="faces"),
                                     *args, flux, problems)
            kept[data.device] = tuple(int(p) for p in problems.numpy())
        unaligned, unnested = kept[data.device]
        if unaligned:
            raise NotImplementedError(
                "a coarse face against the next level is not covered by whole fine "
                "faces: the reflux takes fine boxes on the coarse cells' lattice; pass "
                "reflux=False")
        if unnested:
            raise NotImplementedError(
                "a level's boxes touch cells two levels coarser: the reflux takes "
                "properly nested levels, each a cell inside the next coarser level's "
                "boxes, as AMReX makes them; pass reflux=False")
        for group in data.launch_groups("cells", []):
            if group.count:
                _reflux(data.domain_view("cells", group, incidence="faces"), *args, near,
                        flux, 1 if mean else 0, out)
    return out


def hierarchy_upwind(amr, data, name, velocity):
    """The upwind fluxes of cell field ``name`` on the box set ``data``'s faces, each
    face's cells read in the box set grown by one ghost layer (the module's
    docstring)."""
    from tack.arrays import materialize
    from tack.dataset.carry import _like

    grown = amr.box_set(fields=[name], layers=1)
    faces = data.topology.faces()
    gtop = grown.topology
    cells = np.asarray(gtop.box_cells, np.int64).reshape(-1, 3)
    if len(cells) != len(data.topology.box_cells):
        raise AssertionError("the grown box set's boxes are not the box set's")
    lo = np.asarray(gtop.box_lo, np.int64).reshape(-1, 3)
    starts = np.concatenate([gtop.cell_start.numpy().astype(np.int64)[:len(cells)],
                             [grown.num_cells]])
    values = materialize(grown.fields[name].values)
    out = _like(values, faces.num_faces)
    with data.device:
        corners = _corners(data)
        grown_lo = tack.array(lo.reshape(-1), tack.i64)
        grown_cells = tack.array(cells.reshape(-1), tack.i64)
        grown_start = tack.array(starts, tack.i64)
        for group in data.launch_groups("cells", []):
            if group.count:
                _upwind(data.domain_view("cells", group, incidence="faces"), corners,
                        data.geometry.values.spacing, grown_lo, grown_cells, grown_start,
                        grown.ghosts.cells, values, *velocity, amr.dimension, out)
    return out
