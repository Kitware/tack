# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An AMR hierarchy's cell field as a sampler for the march: tent basis functions of
every active cell, across levels.

**The reconstruction.** Every *active* cell (one no finer box covers) is a tent,
``prod_a max(0, 1 - |p_a - x_a| / s_a)`` about its centre ``x`` with its level's
cell size ``s``; the value at ``p`` is the tents' weighted mean of their cells'
values. Within one level away from its boxes' edges that is trilinear interpolation
of the cell centres. Across a coarse/fine boundary both levels' tents overlap and
the value is continuous: a fine cell's tent reaches half a fine cell into the coarse
region, a coarse cell's half a coarse cell into the fine. At the domain's faces it
is the mean of the cells there.

**Two forms of it.**

- ``_Hierarchy`` evaluates the tents from the boxes themselves: per level a dense
  table of bricks (the greatest common divisor of the boxes' corners, so a brick
  lies in one box or none), each holding its box, and the refined cells one bit
  each. It is the reference, and what the other form is made from.
- ``Tents`` (the march's sampler) holds the values again as bricks of 8 cells a
  side, each with one more layer of cells on its far sides taken from whichever
  box holds them, and refined cells (or none) as the value ``REFINED``. The eight
  cells around a point are then always in the first's brick, at fixed offsets: one
  load from the level's table and eight reads side by side, with no box to find
  and no special case where boxes meet. All indices are 32-bit. The sample also
  gives the finest active cell's size there, which sets the march's step.
  ``CodedTents`` holds the values as 16-bit codes, half the memory a sample reads.

**Empty space.** The macrocells (``_macro_grid``) take each active cell's value
over every macrocell its tent meets, and the levels whose tents reach each one, so
a sample sums only those levels; ``_sub_grids`` divides the macrocells fine levels
reach again.
"""

import numpy as np

import tack
from tack import arrays

__all__ = ["CodedTents", "Tents", "amr_tents"]

#: A refined cell's value (or a cell in no box), and what an active cell's value is
#: above.
REFINED = tack.constant(-3.0e38)
ACTIVE = tack.constant(-1.0e38)
#: A brick's width in cells is ``1 << BRICK``; with its border it holds ``PADDED`` cells
#: along each axis.
BRICK = tack.constant(3)
PADDED = tack.constant(9)


# -- the reference: tents from the boxes --------------------------------------------------


@tack.device_class
class _Hierarchy:
    """Cell-centred values on the boxes of a hierarchy, sampled by tents (the module's
    docstring); made by ``_hierarchy``."""

    def __init__(self, tables, origin, levels, boxes):
        for name, array in tables.items():
            setattr(self, name, array)
        self.ox, self.oy, self.oz = (float(o) for o in origin)
        self.nlevels = int(levels)
        self.nboxes = int(boxes)
        # The levels whose tents reach each macrocell (``attach_levels``); until then one
        # macrocell, every level.
        self.attach_levels({"origin": origin, "size": (3.0e38,) * 3, "dims": (1, 1, 1)},
                           tack.array(np.zeros(1, np.int32)),
                           tack.array(np.full(1, levels - 1, np.int32)))

    def attach_levels(self, grid, firsts, lasts):
        """Per macrocell of ``grid`` the coarsest (``firsts``) and finest (``lasts``)
        level whose active cells' tents reach into it."""
        self.mgx, self.mgy, self.mgz = (int(d) for d in grid["dims"])
        self.mox, self.moy, self.moz = (float(v) for v in grid["origin"])
        self.msx, self.msy, self.msz = (float(v) for v in grid["size"])
        self.macro_first = firsts
        self.macro_last = lasts

    @tack.func
    def levels_at(self, p):
        """The coarsest and finest level whose tents can reach ``p``."""
        i = min(max(int(floor((p[0] - self.mox) / self.msx)), 0), self.mgx - 1)
        j = min(max(int(floor((p[1] - self.moy) / self.msy)), 0), self.mgy - 1)
        k = min(max(int(floor((p[2] - self.moz) / self.msz)), 0), self.mgz - 1)
        m = i + self.mgx * (j + self.mgy * k)
        return self.macro_first[m], self.macro_last[m]

    @tack.func
    def bin_slot(self, level, i, j, k):
        """The brick of ``level`` holding cell ``(i, j, k)``, or -1 outside them."""
        b = self.bin_size[level]
        bi = (i - self.bin_origin[3 * level]) // b
        bj = (j - self.bin_origin[3 * level + 1]) // b
        bk = (k - self.bin_origin[3 * level + 2]) // b
        nx = self.bin_dims[3 * level]
        ny = self.bin_dims[3 * level + 1]
        nz = self.bin_dims[3 * level + 2]
        slot = -1
        if bi >= 0 and bi < nx and bj >= 0 and bj < ny and bk >= 0 and bk < nz:
            slot = self.bin_base[level] + bi + nx * (bj + ny * bk)
        return slot

    @tack.func
    def find(self, level, i, j, k):
        """The box of ``level`` holding cell ``(i, j, k)``, or -1."""
        out = -1
        slot = self.bin_slot(level, i, j, k)
        if slot >= 0:
            out = self.brick_box[slot]
        return out

    @tack.func
    def read(self, box, i, j, k):
        """Cell ``(i, j, k)`` of ``box`` (which holds it): its value, and whether a finer
        box covers it (0 or 1)."""
        dx = self.box_dims[3 * box]
        dy = self.box_dims[3 * box + 1]
        n = (i - self.box_lo[3 * box]) + dx * ((j - self.box_lo[3 * box + 1])
                                               + dy * (k - self.box_lo[3 * box + 2]))
        word = self.refined[self.box_refined[box] + n // 32]
        return self.values[self.box_values[box] + n], (word >> (n % 32)) & 1

    @tack.func
    def cell(self, level, i, j, k):
        """Cell ``(i, j, k)`` of ``level``: its value, whether it is in a box (0 or 1),
        and whether a finer box covers it (0 or 1)."""
        value = 0.0
        found = 0
        refined = 0
        box = self.find(level, i, j, k)
        if box >= 0:
            value, refined = self.read(box, i, j, k)
            found = 1
        return value, found, refined

    @tack.func
    def level_sum(self, level, p):
        """The tents of ``level`` at ``p``: the sums of weight times value and of weight
        over its active cells around ``p``, and whether the cell holding ``p`` is one."""
        ux = (p[0] - self.ox) / self.spacing[3 * level] - 0.5
        uy = (p[1] - self.oy) / self.spacing[3 * level + 1] - 0.5
        uz = (p[2] - self.oz) / self.spacing[3 * level + 2] - 0.5
        fx = ux - floor(ux)
        fy = uy - floor(uy)
        fz = uz - floor(uz)
        ix = int(floor(ux))
        iy = int(floor(uy))
        iz = int(floor(uz))
        num = 0.0
        den = 0.0
        holds = 0
        for corner in range(8):
            cx = corner & 1
            cy = (corner >> 1) & 1
            cz = corner >> 2
            w = ((tack.f32(cx) * fx + tack.f32(1 - cx) * (1.0 - fx))
                 * (tack.f32(cy) * fy + tack.f32(1 - cy) * (1.0 - fy))
                 * (tack.f32(cz) * fz + tack.f32(1 - cz) * (1.0 - fz)))
            v, found, refined = self.cell(level, ix + cx, iy + cy, iz + cz)
            if found == 1 and refined == 0:
                num += w * v
                den += w
                # The cell holding p is the nearest of the eight.
                if (cx == 1) == (fx >= 0.5) and (cy == 1) == (fy >= 0.5) \
                        and (cz == 1) == (fz >= 0.5):
                    holds = 1
        return num, den, holds

    @tack.func
    def sample(self, p):
        """The tents' value at ``p``, the finest active cell's size there (level 0's
        where none holds ``p``), and 1 where any tent reaches ``p`` (0 in empty space)."""
        num = 0.0
        den = 0.0
        size = min(self.spacing[0], self.spacing[1], self.spacing[2])
        first, last = self.levels_at(p)
        for level in range(first, last + 1):
            n, d, holds = self.level_sum(level, p)
            num += n
            den += d
            if holds == 1:
                size = min(self.spacing[3 * level], self.spacing[3 * level + 1],
                           self.spacing[3 * level + 2])
        out = 0.0
        reached = 0
        if den > 0.0:
            out = num / den
            reached = 1
        return out, size, reached

    @tack.func
    def cell_info(self, n):
        """Cell ``n`` of the values (the boxes' cells one after another): its value,
        whether it is active (1), its centre, its level's cell size and its level."""
        first = 0
        last = self.nboxes
        while last - first > 1:
            middle = (first + last) // 2
            if self.box_values[middle] <= n:
                first = middle
            else:
                last = middle
        box = first
        local = n - self.box_values[box]
        dx = self.box_dims[3 * box]
        dy = self.box_dims[3 * box + 1]
        i = local % dx
        j = (local // dx) % dy
        k = local // (dx * dy)
        level = self.box_level[box]
        sx = self.spacing[3 * level]
        sy = self.spacing[3 * level + 1]
        sz = self.spacing[3 * level + 2]
        word = self.refined[self.box_refined[box] + local // 32]
        return (self.values[n], 1 - ((word >> (local % 32)) & 1),
                self.ox + (tack.f32(self.box_lo[3 * box] + i) + 0.5) * sx,
                self.oy + (tack.f32(self.box_lo[3 * box + 1] + j) + 0.5) * sy,
                self.oz + (tack.f32(self.box_lo[3 * box + 2] + k) + 0.5) * sz, sx, sy, sz, level)


def _masked_cells(box, lo, hi, children, ratio):
    """Cells covered by the selected children or hidden by the input."""
    from tack.dataset.ghosts import Ghosts

    mask = _refined_by(lo, hi, children, ratio).reshape(-1)
    marks = getattr(box.ghosts, "cells", None)
    if marks is not None:
        mask |= (marks.numpy().reshape(-1) & int(Ghosts.HIDDENCELL)) != 0
    return mask


def _refined_by(lo, hi, children, ratio):
    """Which cells of the box ``[lo, hi)`` the boxes ``children`` (``(n, 2, 3)``, the
    next level's) cover: a bool array shaped z, y, x."""
    out = np.zeros(tuple(int(v) for v in (hi - lo)[::-1]), bool)
    if len(children):
        clo = children[:, 0] // ratio
        chi = -(-children[:, 1] // ratio)
        meet = np.all((clo < hi) & (chi > lo), axis=1)
        for a, b in zip(np.maximum(clo[meet], lo), np.minimum(chi[meet], hi)):
            a, b = a - lo, b - lo
            out[a[2]:b[2], a[1]:b[1], a[0]:b[0]] = True
    return out


def _lattices(amr, held, base):
    """Each held level's cell size (three per level) and the origin of level 0's index
    0, from the boxes ``held`` (per level their indices), each checked: an image, of
    finite positive cell size, its level's cell size, its lattice where level 0's is
    (a box moved off it sampled its data at the wrong place), and each level's cells
    the coarser level's over the ratio. Levels are compared at ``base``, the first
    cell of the level-0 boxes held, refined level by level."""
    from tack.dataset.amr import _lattice

    spacings, origin, start = [], None, None
    for level, chosen in enumerate(held):
        boxes = list(amr.levels[level])
        lattices = []
        for index in chosen:
            lattice = _lattice(boxes[index], 3)
            if lattice is None:
                raise TypeError(f"the AMR volume renderer takes image boxes; box {index} "
                                f"of level {level} is not one")
            lattices.append(lattice)
        # One array a level: per box its cell size and its lattice's index 0.
        spacing = np.array([s for s, _ in lattices], np.float64)
        corner = np.array([c for _, c in lattices], np.float64)
        bad = ~(np.isfinite(spacing).all(axis=1) & (spacing > 0).all(axis=1))
        if bad.any():
            index = chosen[int(np.argmax(bad))]
            raise ValueError(f"box {index} of level {level} has a cell size of "
                             f"{tuple(spacing[int(np.argmax(bad))])}")
        size = spacing[0]
        off = ~np.isclose(spacing, size, rtol=1e-6, atol=0.0).all(axis=1)
        if off.any():
            index = chosen[int(np.argmax(off))]
            raise ValueError(f"box {index} of level {level} has cells of "
                             f"{tuple(spacing[int(np.argmax(off))])}, its level "
                             f"{tuple(size)}")
        # Compared where the data starts, not at index 0 or the domain's corner:
        # extrapolated there, a fine spacing's rounding (f32 1/24) times an offset of
        # 48,000 cells, or of 16,000 empty coarse cells padding the domain, moved a box
        # on the lattice off it.
        if level:
            base = base * np.asarray(amr.ratios[level - 1], np.int64)
        at = corner + np.asarray(base, np.float64) * spacing
        if origin is None:
            origin, start = corner[0], at[0]
        moved = (np.abs(at - start) > 1e-3 * spacing).any(axis=1)
        if moved.any():
            k = int(np.argmax(moved))
            raise ValueError(f"box {chosen[k]} of level {level} is off the hierarchy's "
                             f"lattice: the data's first cell is at {tuple(at[k])} on it, "
                             f"at {tuple(start)} on level 0's")
        if spacings:
            ratio = np.asarray(amr.ratios[level - 1], np.float64)
            if not np.allclose(size * ratio, spacings[-1], rtol=1e-6, atol=0.0):
                raise ValueError(f"level {level}'s cells {tuple(size)} are not level "
                                 f"{level - 1}'s {tuple(spacings[-1])} over the ratio "
                                 f"{tuple(ratio)}")
        spacings.append(size)
    return np.array(spacings, np.float64), origin


def _hierarchy(amr, field, keep=None):
    """A ``_Hierarchy`` of ``amr``'s cell field ``field``, and on the host what it holds:
    its cells, levels, value range, cell sizes, bounds and the extent marched.

    ``keep`` says which boxes it holds: per level the indices of its boxes
    (``amr.boxes(level)``'s order), all where None; a level with none ends the
    hierarchy. A cell is refined where a finer box *held* covers it, so a coarse cell
    stands in for a finer box left out; the finer boxes held must be properly nested
    in the coarser ones held."""
    if amr.dimension != 3:
        raise ValueError("the AMR volume renderer takes a 3D hierarchy")
    if amr.world.size > 1:
        raise NotImplementedError("the AMR volume renderer takes a hierarchy in one process")
    if amr.layers:
        raise ValueError("the AMR volume renderer takes boxes without ghost layers")
    pieces = [list(level) for level in amr.levels]
    held = []
    for level in range(amr.num_levels):
        count = len(amr.boxes(level))
        chosen = np.arange(count) if keep is None else np.asarray(sorted(keep[level]), int)
        if len(chosen) == 0:
            break
        held.append(chosen)
    roots = amr.boxes(0)[held[0]] if held else np.zeros((1, 2, 3), np.int64)
    spacings, origin = _lattices(amr, held, roots[:, 0].min(axis=0).astype(np.int64))
    levels = []
    for level, chosen in enumerate(held):
        boxes = amr.boxes(level)[chosen]
        children = amr.boxes(level + 1)[held[level + 1]] if level + 1 < len(held) else ()
        ratio = amr.ratios[level] if len(children) else 1
        levels.append((boxes[:, 0], boxes[:, 1],
                       [_cell_values(pieces[level][index], field) for index in chosen],
                       [_masked_cells(pieces[level][index], *box, children, ratio)
                        for index, box in zip(chosen, boxes, strict=True)]))
    return _hierarchy_of(levels, amr.ratios, spacings, origin, amr.domain)


def _cell_scalars(box, field):
    """The scalar cell array, in box order, validated before any sampling or balancing."""
    from tack.dataset.spaces import Constant, Values

    data = box.fields[field]
    space = data.space
    if not (isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells")):
        raise TypeError(f"the AMR volume renderer takes cell data; {field!r} is not")
    if arrays.width_of(data.values) not in (None, 1):
        raise TypeError(f"the AMR volume renderer takes a scalar field; {field!r} "
                        "has components")
    values = arrays.materialize(data.values)
    if arrays.width_of(values) == 1:
        return values.components[0] if values.layout == "soa" else values._scalar_view()
    return values


def _cell_values(box, field):
    """The scalar cell field as f32 on the host, cells x fastest."""
    return np.asarray(_cell_scalars(box, field).numpy(), dtype=np.float32).reshape(-1)


def _hierarchy_of(levels, ratios, spacings, origin, domain):
    """``_hierarchy``'s result from what it reads of a hierarchy: per level its boxes'
    ``(lo, hi, values, masked)`` (cell-index corners, ``(n, 3)`` each; each box's cell
    values, f32 x fastest; and a boolean mask of hidden or refined cells, or None), the
    ratios between levels, each level's cell size, the origin of level 0's index 0 and
    the domain's ``(lo, hi)`` in level 0's cells (the bounds). Masks include cells
    refined by children outside the local halo."""
    levels = [(np.asarray(lo, np.int64).reshape(-1, 3), np.asarray(hi, np.int64).reshape(-1, 3),
               held, masked) for lo, hi, held, masked in levels]
    nlevels = len(levels)
    # The tables measure the boxes from the first cell of the level-0 boxes given, each
    # level's from that cell refined: from logical index 0, a hierarchy whose indices
    # start at 16 million sampled coordinates far from its data, and from the domain's
    # corner one 2^23 empty cells before its data did, and lost them in f32.
    roots_lo, roots_hi = levels[0][:2] if nlevels else (np.zeros((1, 3), np.int64),) * 2
    base = roots_lo.min(axis=0)
    shift = base
    box_lo, box_dims, box_values, box_refined, box_level = [], [], [], [], []
    values, refined, shown = [], [], []
    bin_origin, bin_size, bin_dims, bin_base, brick_box = [], [], [], [], []
    at_value = at_word = first = 0
    for level, (lo, hi, held, masked) in enumerate(levels):
        ratio = np.asarray(ratios[level] if level < len(ratios) else 1, np.int64)
        lo, hi = lo - shift, hi - shift
        shift = shift * ratio
        for blo, bhi, data, gone in zip(lo, hi, held, masked, strict=True):
            cells = int(np.prod(bhi - blo))
            box_lo.extend(int(v) for v in blo)
            box_dims.extend(int(v) for v in bhi - blo)
            box_values.append(at_value)
            box_refined.append(at_word)
            box_level.append(level)
            values.append(np.asarray(data, np.float32).reshape(-1))
            bits = np.zeros(cells, bool) if gone is None else gone
            # The range (the default table span, and the 16-bit codes' scale) from the
            # cells that can be sampled: refined and hidden ones cannot.
            shown.append(values[-1][~bits])
            words = -(-cells // 32)
            packed = np.zeros(words * 32, bool)
            packed[:cells] = bits
            refined.append(np.packbits(packed, bitorder="little").view(np.int32))
            at_value += cells
            at_word += words
        # The level's bricks: the corners' greatest common divisor, so that a brick lies
        # in one box or none; a dense table of each brick's box over the level's boxes.
        # In the frame the table is indexed in, from its first corner: from anywhere
        # else a domain padded by a cell took the divisor to 1 (65,536 entries for two
        # 32^3 boxes, where 2 do).
        start = lo.min(axis=0)
        size = max(int(np.gcd.reduce(np.concatenate([lo - start, hi - start])
                                     .astype(np.int64), axis=None)), 1)
        dims = (hi.max(axis=0) - start) // size
        table = np.full(tuple(int(d) for d in dims[::-1]), -1, np.int32)
        for b, (blo, bhi) in enumerate(zip(lo, hi)):
            a, z = (blo - start) // size, (bhi - start) // size
            table[a[2]:z[2], a[1]:z[1], a[0]:z[0]] = first + b
        bin_origin.extend(int(v) for v in start)
        bin_size.append(size)
        bin_dims.extend(int(v) for v in dims)
        bin_base.append(sum(len(t) for t in brick_box))
        brick_box.append(table.reshape(-1))
        first += len(lo)

    def ints(v):
        return tack.array(np.asarray(v, np.int32))

    flat = np.concatenate(values)
    spacings = np.asarray(spacings, np.float64)
    tables = {
        "spacing": tack.array(spacings[:nlevels].astype(np.float32).reshape(-1)),
        "bin_origin": ints(bin_origin), "bin_size": ints(bin_size), "bin_dims": ints(bin_dims),
        "bin_base": ints(bin_base), "brick_box": ints(np.concatenate(brick_box)),
        "box_lo": ints(box_lo), "box_dims": ints(box_dims), "box_values": ints(box_values),
        "box_refined": ints(box_refined), "box_level": ints(box_level),
        "refined": tack.array(np.concatenate(refined)), "values": tack.array(flat),
    }
    out = _Hierarchy(tables, origin + base * spacings[0], nlevels, len(box_level))
    lo, hi = (np.asarray(c, np.float64) for c in domain)
    bounds = np.empty(6)
    bounds[0::2] = origin + lo * spacings[0]
    bounds[1::2] = origin + hi * spacings[0]
    # What the march covers: the level-0 boxes given and a cell around them (their
    # outer tents reach half a cell beyond), within the domain; its empty rest shows
    # nothing.
    extent = np.empty(6)
    extent[0::2] = np.maximum(origin + (roots_lo.min(axis=0) - 1) * spacings[0], bounds[0::2])
    extent[1::2] = np.minimum(origin + (roots_hi.max(axis=0) + 1) * spacings[0], bounds[1::2])
    seen = np.concatenate(shown) if shown else flat
    if not len(seen):
        seen = np.zeros(1, np.float32)          # no cell sampled: nothing to range
    host = {"cells": len(flat), "levels": nlevels,
            "range": (float(seen.min()), float(seen.max())),
            "spacings": spacings[:nlevels], "bounds": tuple(float(v) for v in bounds),
            "extent": tuple(float(v) for v in extent)}
    return out, host


# -- the march's form: bricks with a border -------------------------------------------------


@tack.kernel
def _fill_bricks(hierarchy, slots, out):
    """Each brick's cells with its border, x fastest: the cell's value where it is in a
    box and active, else ``REFINED``. ``slots`` holds a brick's level and first cell."""
    for n in range(out.shape[0]):
        m = tack.i32(n)
        s = m // (PADDED * PADDED * PADDED)
        local = m - s * (PADDED * PADDED * PADDED)
        value, found, refined = hierarchy.cell(
            slots[4 * s], slots[4 * s + 1] + local % PADDED,
            slots[4 * s + 2] + (local // PADDED) % PADDED,
            slots[4 * s + 3] + local // (PADDED * PADDED))
        out[n] = value if found == 1 and refined == 0 else REFINED


@tack.device_class
class Tents:
    """Lays out an AMR hierarchy's cells for the march; ``sample(p, first, stop, hint)`` is the sampler.

    Its arrays are ``values``, every brick's cells with its border, one brick
    after another, ``REFINED`` where refined or in no box; ``levels``, 8 ints
    a level: its bricks' first cell, the bricks along each axis, and where its
    bricks start in ``bricks``; ``sizes``, 4 floats a level: one over the cell
    size per axis, and the smallest; ``bricks``, each brick's place in
    ``values``, or -1 where no box meets it.

    Parameters
    ----------
    hierarchy : object
        The hierarchy's boxes and spacings, as ``amr_tents`` gathers them.
    """

    def __init__(self, hierarchy):
        host = {name: getattr(hierarchy, name).numpy() for name in
                ("box_lo", "box_dims", "box_level", "spacing")}
        lo = host["box_lo"].reshape(-1, 3).astype(np.int64)
        hi = lo + host["box_dims"].reshape(-1, 3)
        shift = int(BRICK)
        levels = np.zeros((hierarchy.nlevels, 8), np.int32)
        sizes = np.zeros((hierarchy.nlevels, 4), np.float32)
        spacing = host["spacing"].reshape(-1, 3).astype(np.float64)
        bricks, slots = [], []
        at = made = 0
        for level in range(hierarchy.nlevels):
            ids = np.flatnonzero(host["box_level"] == level)
            llo, lhi = lo[ids], hi[ids]
            start = (llo.min(axis=0) >> shift) << shift
            dims = (lhi.max(axis=0) - start + (1 << shift) - 1) >> shift
            met = np.zeros(tuple(int(d) for d in dims[::-1]), bool)
            for blo, bhi in zip(llo, lhi):
                a = (blo - start) >> shift
                z = (bhi - start + (1 << shift) - 1) >> shift
                met[a[2]:z[2], a[1]:z[1], a[0]:z[0]] = True
            table = np.full(met.shape, -1, np.int32)
            count = int(met.sum())
            table[met] = made + np.arange(count, dtype=np.int32)
            k, j, i = np.nonzero(met)
            first = start + (np.stack([i, j, k], axis=1) << shift)
            slots.append(np.concatenate([np.full((count, 1), level), first], axis=1))
            levels[level] = (*start, *dims, at, 0)
            sizes[level] = (*(1.0 / spacing[level]), spacing[level].min())
            bricks.append(table.reshape(-1))
            at += table.size
            made += count
        values = tack.empty((made * int(PADDED) ** 3,), tack.f32)
        slots = tack.array(np.concatenate(slots).astype(np.int32).reshape(-1))
        _fill_bricks(hierarchy, slots, values)
        self._bricks_filled(hierarchy, slots, len(values))
        self.values = values
        self.levels = tack.array(levels.reshape(-1))
        self.sizes = tack.array(sizes.reshape(-1))
        self.bricks = tack.array(np.concatenate(bricks))
        self.ox, self.oy, self.oz = hierarchy.ox, hierarchy.oy, hierarchy.oz
        self.coarse = float(spacing[0].min())
        self.nlevels = int(hierarchy.nlevels)

    def _bricks_filled(self, hierarchy, slots, count):
        """Called once the bricks' ``count`` cells are laid out by ``slots`` (each
        brick's level and first cell): ``_Owned`` keeps a flag a cell."""

    @tack.func
    def value(self, n):
        """Reads value ``n`` of the bricks' cells.

        Parameters
        ----------
        n : int
            Index in ``values``.

        Returns
        -------
        float
            The value.
        """
        return self.values[n]

    @tack.func
    def brick_of(self, level, i, j, k):
        """Finds where the brick of a level holding a cell starts in ``values``.

        Parameters
        ----------
        level : int
            The level.
        i : int
            The cell's index along x, on the level.
        j : int
            The cell's index along y.
        k : int
            The cell's index along z.

        Returns
        -------
        int
            The brick's first index in ``values``, or -1 where there is none.
        """
        r = 8 * level
        nx = self.levels[r + 3]
        ny = self.levels[r + 4]
        bi = (i - self.levels[r]) >> BRICK
        bj = (j - self.levels[r + 1]) >> BRICK
        bk = (k - self.levels[r + 2]) >> BRICK
        at = -1
        if bi >= 0 and bi < nx and bj >= 0 and bj < ny and bk >= 0 and bk < self.levels[r + 5]:
            slot = self.bricks[self.levels[r + 6] + bi + nx * (bj + ny * bk)]
            if slot >= 0:
                at = slot * (PADDED * PADDED * PADDED)
        return at

    @tack.func
    def within(self, level, i, j, k):
        """Gives a cell's place in its brick of a level.

        Parameters
        ----------
        level : int
            The level.
        i : int
            The cell's index along x, on the level.
        j : int
            The cell's index along y.
        k : int
            The cell's index along z.

        Returns
        -------
        int
            The cell's offset in its brick.
        """
        r = 8 * level
        last = (1 << BRICK) - 1
        return (((i - self.levels[r]) & last)
                + PADDED * (((j - self.levels[r + 1]) & last)
                            + PADDED * ((k - self.levels[r + 2]) & last)))

    @tack.func
    def cell(self, level, i, j, k):
        """Reads a cell of a level.

        Parameters
        ----------
        level : int
            The level.
        i : int
            The cell's index along x, on the level.
        j : int
            The cell's index along y.
        k : int
            The cell's index along z.

        Returns
        -------
        float
            The cell's value, ``REFINED`` where it is refined or in no box.
        """
        out = REFINED
        at = self.brick_of(level, i, j, k)
        if at >= 0:
            out = self.value(at + self.within(level, i, j, k))
        return out

    @tack.func
    def level_sum(self, level, p):
        """Sums the tents of a level at a point.

        Parameters
        ----------
        level : int
            The level.
        p : vec3
            The point.

        Returns
        -------
        weighted : float
            The sum of weight times value over the level's active cells around
            ``p``.
        weight : float
            The sum of weight over those cells.
        holds : int
            1 if the cell holding ``p`` is one of them, else 0.
        """
        s = 4 * level
        ux = (p[0] - self.ox) * self.sizes[s] - 0.5
        uy = (p[1] - self.oy) * self.sizes[s + 1] - 0.5
        uz = (p[2] - self.oz) * self.sizes[s + 2] - 0.5
        lx = floor(ux)
        ly = floor(uy)
        lz = floor(uz)
        x1 = ux - lx
        y1 = uy - ly
        z1 = uz - lz
        x0 = 1.0 - x1
        y0 = 1.0 - y1
        z0 = 1.0 - z1
        ix = int(lx)
        iy = int(ly)
        iz = int(lz)
        v000 = REFINED
        v100 = REFINED
        v010 = REFINED
        v110 = REFINED
        v001 = REFINED
        v101 = REFINED
        v011 = REFINED
        v111 = REFINED
        at = self.brick_of(level, ix, iy, iz)
        if at >= 0:
            # All eight are in the first's brick, with its border.
            n = at + self.within(level, ix, iy, iz)
            v000 = self.value(n)
            v100 = self.value(n + 1)
            v010 = self.value(n + PADDED)
            v110 = self.value(n + PADDED + 1)
            v001 = self.value(n + PADDED * PADDED)
            v101 = self.value(n + PADDED * PADDED + 1)
            v011 = self.value(n + PADDED * PADDED + PADDED)
            v111 = self.value(n + PADDED * PADDED + PADDED + 1)
        else:
            # No brick at the first: the others are in it too (and there are none)
            # unless a brick's face lies between them.
            r = 8 * level
            last = (1 << BRICK) - 1
            if (((ix - self.levels[r]) & last) == last
                    or ((iy - self.levels[r + 1]) & last) == last
                    or ((iz - self.levels[r + 2]) & last) == last):
                v100 = self.cell(level, ix + 1, iy, iz)
                v010 = self.cell(level, ix, iy + 1, iz)
                v110 = self.cell(level, ix + 1, iy + 1, iz)
                v001 = self.cell(level, ix, iy, iz + 1)
                v101 = self.cell(level, ix + 1, iy, iz + 1)
                v011 = self.cell(level, ix, iy + 1, iz + 1)
                v111 = self.cell(level, ix + 1, iy + 1, iz + 1)
        num = 0.0
        den = 0.0
        if v000 > ACTIVE:
            num += x0 * y0 * z0 * v000
            den += x0 * y0 * z0
        if v100 > ACTIVE:
            num += x1 * y0 * z0 * v100
            den += x1 * y0 * z0
        if v010 > ACTIVE:
            num += x0 * y1 * z0 * v010
            den += x0 * y1 * z0
        if v110 > ACTIVE:
            num += x1 * y1 * z0 * v110
            den += x1 * y1 * z0
        if v001 > ACTIVE:
            num += x0 * y0 * z1 * v001
            den += x0 * y0 * z1
        if v101 > ACTIVE:
            num += x1 * y0 * z1 * v101
            den += x1 * y0 * z1
        if v011 > ACTIVE:
            num += x0 * y1 * z1 * v011
            den += x0 * y1 * z1
        if v111 > ACTIVE:
            num += x1 * y1 * z1 * v111
            den += x1 * y1 * z1
        # The cell holding p is the nearest of the eight.
        a0 = v000 if x1 < 0.5 else v100
        a1 = v010 if x1 < 0.5 else v110
        a2 = v001 if x1 < 0.5 else v101
        a3 = v011 if x1 < 0.5 else v111
        b0 = a0 if y1 < 0.5 else a1
        b1 = a2 if y1 < 0.5 else a3
        holding = b0 if z1 < 0.5 else b1
        return num, den, 1 if holding > ACTIVE else 0

    @tack.func
    def sample(self, p, first, stop, hint):
        """Samples the levels whose tents reach a point.

        Parameters
        ----------
        p : vec3
            The point.
        first : int
            The first level to sample.
        stop : int
            One past the last level to sample (the levels whose tents reach
            ``p``'s macrocell).
        hint : int
            The ray's hint, which tents do not use.

        Returns
        -------
        value : float
            The value at ``p``.
        size : float
            The cell size of the finest level with an active cell holding ``p``
            (level 0's where none does).
        valid : int
            1 where any tent reaches ``p``; 0 in empty space (between boxes, or
            where every cell is hidden), whose value of 0 is no sample.
        hint : int
            ``hint``, unchanged.
        """
        num = 0.0
        den = 0.0
        size = self.coarse
        for wide in range(first, stop):
            level = tack.i32(wide)
            n, d, holds = self.level_sum(level, p)
            num += n
            den += d
            if holds == 1:
                size = self.sizes[4 * level + 3]
        out = 0.0
        reached = 0
        if den > 0.0:
            out = num / den
            reached = 1
        return out, size, reached, hint


@tack.kernel
def _fill_owned(hierarchy, slots, count, out):
    """Each brick cell's box's ``box_owned`` (1 for this rank's own box), 0 in none: a
    bit a cell, 32 a word, cell ``n`` bit ``n % 32`` of word ``n // 32``."""
    for w in range(out.shape[0]):
        word = 0
        for b in range(32):
            m = tack.i32(w * 32 + b)
            if m < count:
                s = m // (PADDED * PADDED * PADDED)
                local = m - s * (PADDED * PADDED * PADDED)
                box = hierarchy.find(slots[4 * s], slots[4 * s + 1] + local % PADDED,
                                     slots[4 * s + 2] + (local // PADDED) % PADDED,
                                     slots[4 * s + 3] + local // (PADDED * PADDED))
                if box >= 0:
                    if hierarchy.box_owned[box] == 1:
                        word = word | (1 << b)
        out[w] = word


class _Owned:
    """Tents of one rank's own boxes and a ring of other ranks' around them
    (``AMRRenderer(mode="fragments")`` over ranks): the ring's cells take part in the
    tents, but a sample is data only where the finest active cell holding it is in
    one of this rank's own boxes, so every rank's samples partition the hierarchy.
    ``owned`` holds a bit a brick cell, from ``hierarchy.box_owned``: an eighth of a
    byte a cell."""

    def _bricks_filled(self, hierarchy, slots, count):
        owned = tack.empty((max(-(-count // 32), 1),), tack.i32)
        _fill_owned(hierarchy, slots, count, owned)
        self.owned = owned

    @tack.func
    def owned_at(self, level, p):
        """1 where the cell of ``level`` holding ``p`` is in one of this rank's own
        boxes, else 0."""
        s = 4 * level
        i = int(floor((p[0] - self.ox) * self.sizes[s]))
        j = int(floor((p[1] - self.oy) * self.sizes[s + 1]))
        k = int(floor((p[2] - self.oz) * self.sizes[s + 2]))
        out = 0
        at = self.brick_of(level, i, j, k)
        if at >= 0:
            n = at + self.within(level, i, j, k)
            out = (self.owned[n // 32] >> (n % 32)) & 1
        return out

    @tack.func
    def sample(self, p, first, stop, hint):
        """As ``Tents.sample``, valid only where the finest active cell holding ``p``
        is this rank's own."""
        num = 0.0
        den = 0.0
        size = self.coarse
        own = 0
        for wide in range(first, stop):
            level = tack.i32(wide)
            n, d, holds = self.level_sum(level, p)
            num += n
            den += d
            if holds == 1:
                size = self.sizes[4 * level + 3]
                own = self.owned_at(level, p)
        out = 0.0
        reached = 0
        if den > 0.0 and own == 1:
            out = num / den
            reached = 1
        return out, size, reached, hint


@tack.kernel
def _encode(values, lo, step, codes):
    for n in range(values.shape[0]):
        v = values[n]
        codes[n] = tack.u16(0)
        if v > ACTIVE:
            codes[n] = tack.u16(1 + int(floor((v - lo) / step + 0.5)))


@tack.device_class
class CodedTents(Tents):
    """Holds ``Tents`` with the values as 16-bit codes, for half the memory a sample reads.

    ``codes`` holds 0 for a refined cell, else one more than the value's
    place among 65,535 evenly over ``value_range``; values come back within
    half a step (``qstep``) of ``Tents``'.

    Parameters
    ----------
    hierarchy : object
        The hierarchy's boxes and spacings, as for ``Tents``.
    value_range : tuple of (float, float)
        The range the codes divide.
    """

    def __init__(self, hierarchy, value_range):
        Tents.__init__(self, hierarchy)
        lo, hi = (float(v) for v in value_range)
        self.qlo = lo
        self.qstep = max(hi - lo, 1e-30) / 65534.0
        codes = tack.empty((len(self.values),), tack.u16)
        _encode(self.values, self.qlo, self.qstep, codes)
        self.codes = codes
        # Tents' methods still name ``values``; one element stands in.
        self.values = tack.empty((1,), tack.f32)

    @tack.func
    def value(self, n):
        code = tack.i32(self.codes[n])
        return REFINED if code == 0 else self.qlo + tack.f32(code - 1) * self.qstep


# -- empty space ----------------------------------------------------------------------------


@tack.kernel
def _macro_ranges(hierarchy, cells, gx, gy, gz, ox, oy, oz, mx, my, mz, lows, highs, firsts,
                  lasts):
    for n in range(cells):
        v, active, cx, cy, cz, sx, sy, sz, level = hierarchy.cell_info(n)
        if active == 1:
            # The cell's tent reaches one cell from its centre: every macrocell it meets
            # can take its value.
            i0 = max(int(floor((cx - sx - ox) / mx)), 0)
            i1 = min(int(floor((cx + sx - ox) / mx)), gx - 1)
            j0 = max(int(floor((cy - sy - oy) / my)), 0)
            j1 = min(int(floor((cy + sy - oy) / my)), gy - 1)
            k0 = max(int(floor((cz - sz - oz) / mz)), 0)
            k1 = min(int(floor((cz + sz - oz) / mz)), gz - 1)
            for k in range(k0, k1 + 1):
                for j in range(j0, j1 + 1):
                    for i in range(i0, i1 + 1):
                        m = i + gx * (j + gy * k)
                        tack.atomic_min(lows, m, v)
                        tack.atomic_max(highs, m, v)
                        tack.atomic_min(firsts, m, level)
                        tack.atomic_max(lasts, m, level)


def _macro_grid(hierarchy, cells, bounds, coarse, most=64):
    """The macrocells over ``bounds``: each ``coarse`` (level 0's cell size, per axis)
    times a whole number, at most ``most`` along the longest axis; per macrocell the
    least and greatest value of the active cells whose tents meet it (greatest below
    least where none does), and the coarsest and finest level of those cells, which
    the hierarchy is also given (``attach_levels``)."""
    lo, hi = np.array(bounds[::2]), np.array(bounds[1::2])
    across = (hi - lo) / np.asarray(coarse)
    factor = max(1, int(np.ceil(across.max() / most)))
    size = np.asarray(coarse, np.float64) * factor
    dims = np.maximum(np.ceil((hi - lo) / size - 1e-9).astype(int), 1)
    count = int(np.prod(dims))
    lows = tack.full((count,), 3.0e38, tack.f32)
    highs = tack.full((count,), -3.0e38, tack.f32)
    firsts = tack.full((count,), 1 << 20, tack.i32)
    lasts = tack.full((count,), -1, tack.i32)
    _macro_ranges(hierarchy, int(cells), *(int(d) for d in dims), *(float(v) for v in lo),
                  *(float(v) for v in size), lows, highs, firsts, lasts)
    grid = {"origin": tuple(float(v) for v in lo), "size": tuple(float(v) for v in size),
            "dims": tuple(int(d) for d in dims)}
    hierarchy.attach_levels(grid, firsts, lasts)
    return grid, lows, highs, firsts, lasts


@tack.kernel
def _sub_ranges(tents, sub_macro, firsts, lasts, gx, gy, ox, oy, oz, mx, my, mz, shift, lows,
                highs):
    """Per cell of each divided macrocell (``sub_macro`` its macrocell, ``1 << shift``
    cells along each axis, x fastest) the least and greatest value of the tents that
    reach it: the active cells, of the levels reaching the macrocell, within a cell
    of it (and a hundredth, for rounding). Only the cells within a level's bricks are
    read, which are all a level holds: a volume whose empty extent reached 2^20 had
    divided cells 2048 wide, and read every one of their 10^13 finest cells."""
    for n in range(lows.shape[0]):
        local = tack.i32(n)
        across = 1 << shift
        m = sub_macro[local >> (3 * shift)]
        wx = mx / tack.f32(across)
        wy = my / tack.f32(across)
        wz = mz / tack.f32(across)
        x0 = ox + tack.f32(m % gx) * mx + tack.f32(local & (across - 1)) * wx - tents.ox
        y0 = (oy + tack.f32((m // gx) % gy) * my
              + tack.f32((local >> shift) & (across - 1)) * wy - tents.oy)
        z0 = (oz + tack.f32(m // (gx * gy)) * mz
              + tack.f32((local >> (2 * shift)) & (across - 1)) * wz - tents.oz)
        low = 3.0e38
        high = -3.0e38
        for other in range(firsts[m], lasts[m] + 1):
            c = tack.i32(other)
            i0 = int(floor(x0 * tents.sizes[4 * c] - 1.51)) + 1
            i1 = int(ceil((x0 + wx) * tents.sizes[4 * c] + 0.51))
            j0 = int(floor(y0 * tents.sizes[4 * c + 1] - 1.51)) + 1
            j1 = int(ceil((y0 + wy) * tents.sizes[4 * c + 1] + 0.51))
            k0 = int(floor(z0 * tents.sizes[4 * c + 2] - 1.51)) + 1
            k1 = int(ceil((z0 + wz) * tents.sizes[4 * c + 2] + 0.51))
            # Within the level's bricks (``levels``: the first cell, the bricks along
            # each axis); beyond them no box holds a cell.
            r = 8 * c
            i0 = max(i0, tents.levels[r])
            i1 = min(i1, tents.levels[r] + (tents.levels[r + 3] << BRICK))
            j0 = max(j0, tents.levels[r + 1])
            j1 = min(j1, tents.levels[r + 1] + (tents.levels[r + 4] << BRICK))
            k0 = max(k0, tents.levels[r + 2])
            k1 = min(k1, tents.levels[r + 2] + (tents.levels[r + 5] << BRICK))
            for k in range(k0, k1):
                for j in range(j0, j1):
                    for i in range(i0, i1):
                        v = tents.cell(c, tack.i32(i), tack.i32(j), tack.i32(k))
                        if v > ACTIVE:
                            low = min(low, v)
                            high = max(high, v)
        lows[n] = low
        highs[n] = high


def _sub_grids(tents, grid, firsts, lasts, shift=3):
    """The macrocells of ``grid`` divided again, ``1 << shift`` cells along each axis:
    those a level reaches (``lasts``) whose cells are at most half such a cell. Gives
    per macrocell its place among the divided ones or -1 (``index``, on the host), and
    per cell of those the range of the tents reaching it (``lows``, ``highs``)."""
    sizes = tents.sizes.numpy().reshape(-1, 4)[:, 3]
    finest = lasts.numpy()
    width = min(grid["size"]) / (1 << shift)
    divided = np.flatnonzero((finest >= 0) & (sizes[np.maximum(finest, 0)] * 2
                                              <= width * (1 + 1e-6)))
    # The word (``_pack``) holds the place plus one in the 17 bits under its sign:
    # macrocells past that stay whole, which costs steps and changes no picture.
    divided = divided[:(1 << 17) - 1]
    index = np.full(len(finest), -1, np.int32)
    index[divided] = np.arange(len(divided), dtype=np.int32)
    count = max(len(divided), 1) << (3 * shift)
    lows, highs = tack.empty((count,), tack.f32), tack.empty((count,), tack.f32)
    macros = tack.array(divided.astype(np.int32) if len(divided) else np.zeros(1, np.int32))
    _sub_ranges(tents, macros, firsts, lasts, grid["dims"][0], grid["dims"][1],
                *(float(v) for v in grid["origin"]), *(float(v) for v in grid["size"]),
                int(shift), lows, highs)
    return {"index": index, "lows": lows, "highs": highs, "shift": int(shift),
            "count": len(divided)}


def amr_tents(amr, field, keep=None, bits=32):
    """``Tents`` (``CodedTents`` with ``bits`` 16) of ``amr``'s cell field ``field``,
    and the ``_Hierarchy`` they were made from, with its host facts
    (``_hierarchy``)."""
    if bits not in (16, 32):
        raise ValueError(f"bits is 16 or 32, not {bits}")
    hierarchy, host = _hierarchy(amr, field, keep)
    tents = Tents(hierarchy) if bits == 32 else CodedTents(hierarchy, host["range"])
    return tents, hierarchy, host


@tack.kernel
def _tents_at(tents, ps, first, stop, values, sizes):
    for n in range(ps.shape[0]):
        value, size, _, _ = tents.sample(ps[n], first, stop, -1)
        values[n] = value
        sizes[n] = size


@tack.kernel
def _hierarchy_at(hierarchy, ps, values, sizes):
    for n in range(ps.shape[0]):
        value, size, _ = hierarchy.sample(ps[n])
        values[n] = value
        sizes[n] = size


@tack.device_class
class OwnedTents(_Owned, Tents):
    """``Tents`` of one rank's own boxes and a ring (``_Owned``)."""


@tack.device_class
class OwnedCodedTents(_Owned, CodedTents):
    """``CodedTents`` of one rank's own boxes and a ring (``_Owned``)."""
