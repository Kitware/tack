# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``extract_surface`` of a 3D AMR hierarchy: the faces of its visible cells on the
hierarchy's boundary, from its box set, made with little more than the output
(``docs/design/plans/amr-filters-memory.md``, D13).

- **Classified first.** A visible cell's face is on the boundary where the cell beyond
  it is in no box of its level or a coarser one (``BoxTable.find``, every rank's
  boxes), or is hidden in its own box (`_kept`). That is decided from the boxes'
  extents and the cells' marks alone, before any field is read: no face between
  sibling boxes or against another level is made only to be discarded.
- **Only the cells that can have one.** In a box with no hidden cell, a face on the
  boundary is on the box's outside, so only the cells and points of its outside are
  visited (`_lattice_at`, in their order); a box with a hidden cell is visited whole.
- **Counted by chunks, then written.** One thread counts a chunk of ``_CHUNK`` items'
  kept faces (`_count_faces`), an item a cell or a point (below); the chunks' counts
  are scanned, and each chunk writes its faces in order at its offset
  (`_write_faces`): a count a chunk is stored, not a slot a cell.
- **Points found from the cells around them.** A point is a corner of a kept face
  of a visible cell around it (`_used`), so the points are counted and written by
  chunks the same way, sized by the output and never flagged a point of the box
  set; each corner is renumbered by a search within its chunk's (``_rank``).
- **Fields gathered once,** for the faces kept and their points, from the box set's
  fields where they are (views of the boxes' buffers, or tables of them: ``carry``).

The output is the one the box set's groups stacked into grids (``box_set.stacked``)
gave, their surfaces appended and the faces inside the hierarchy then left out, bit
for bit. Its faces go by the groups' order of boxes (each box a place), each going
round outward as ``_face_row`` walks a hexahedron's, and its points are those the
faces use, in the same order of boxes, then each box's own order. Within a box the
faces went one of two ways, which are kept:

- **A masked box** -- one of a group of several (stacked, with hidden layers between
  them), or with a hidden or refined cell -- took ``_masked_grid_surface``'s order:
  its cells in order (an item a cell), each cell's faces -x, +x, -y, +y, -z, +z.
- **Any other box** took the derived faces' order (``Faces._derive_structured``, as
  the general derivation numbers them): by their lowest point (an item a point),
  then a point's -z or +z face, -y or +y, -x or +x."""

import numpy as np

import tack
from tack.algorithms.scan import exclusive_scan
from tack.dataset import ids as id_types
from tack.dataset import shapes
from tack.dataset.algorithms._extract import _CHUNK
from tack.dataset.carry import Take, carry
from tack.dataset.ghosts import Ghosts
from tack.dataset.topology import UnstructuredTopology, uniform_cells

#: A cell's marks that leave it out: hidden or refined.
_LEFT_OUT = tack.constant(int(Ghosts.HIDDENCELL) | int(Ghosts.REFINEDCELL), tack.i32)
#: The mark of a cell whose faces beside it are on the boundary: hidden.
_HIDDEN = tack.constant(int(Ghosts.HIDDENCELL), tack.i32)
_REFINED = tack.constant(int(Ghosts.REFINEDCELL), tack.i32)

#: How a place's faces are visited (``_Places.kind``): every cell, in order; the
#: cells of the box's outside, in order; the points of its outside, in order.
_EVERY_CELL = tack.constant(0, tack.i32)
_OUTER_CELLS = tack.constant(1, tack.i32)
_OUTER_POINTS = tack.constant(2, tack.i32)


def _outside(a, b, c):
    """How many elements of an ``a`` x ``b`` x ``c`` lattice are on its outside (all of
    them where an axis has two or fewer). Host arrays of each."""
    whole = a * b * c
    thick = (a > 2) & (b > 2) & (c > 2)
    return np.where(thick, 2 * a * b + (c - 2) * (2 * a + 2 * (b - 2)), whole)


@tack.func
def _lattice_at(t, a, b, c, outer):
    """Element ``t`` of an ``a`` x ``b`` x ``c`` lattice, x fastest, as ``[i, j, k]``:
    of all of them, or with ``outer`` of those on its outside alone (every element
    where an axis has two or fewer), in the same order."""
    i = t % a
    j = (t // a) % b
    k = t // (a * b)
    if outer == 1 and a > 2 and b > 2 and c > 2:
        layer = a * b
        rim = 2 * a + 2 * (b - 2)
        if t < layer:
            k = 0 * t
        elif t < layer + (c - 2) * rim:
            u = t - layer
            k = 1 + u // rim
            s = u % rim
            if s < a:                               # the row j = 0
                i = s
                j = 0 * t
            elif s < a + 2 * (b - 2):               # a row's two ends
                j = 1 + (s - a) // 2
                i = 0 if (s - a) % 2 == 0 else a - 1
            else:                                   # the row j = b - 1
                i = s - a - 2 * (b - 2)
                j = b - 1
        else:
            u = t - layer - (c - 2) * rim
            i = u % a
            j = u // a
            k = c - 1
    return [i, j, k]


@tack.device_class
class _Places:
    """The box set's boxes in its groups' order (``by_groups``' stacking), each a place:
    ``order`` the box at each place; ``kind`` how its faces are visited
    (``_EVERY_CELL``, ``_OUTER_CELLS``, ``_OUTER_POINTS``) and ``hidden`` whether it
    has a hidden cell (its points visited whole, else those of its outside);
    ``items``, ``corners`` and ``points`` each place's first item, point visited and
    point in that order (and the totals after the last); ``dims`` three cells a box,
    and ``cell_start`` each box's first cell in the box set (its own order)."""

    def __init__(self, order, kind, hidden, items, corners, points, dims, cell_start,
                 count):
        self.order = order
        self.kind = kind
        self.hidden = hidden
        self.items = items
        self.corners = corners
        self.points = points
        self.dims = dims
        self.cell_start = cell_start
        self.count = count

    @tack.func
    def place_of(self, starts, v):
        """The place whose stretch of ``starts`` holds ``v`` (none is empty)."""
        low = 0 * v
        high = low + self.count
        while high - low > 1:
            mid = (low + high) // 2
            if starts[mid] <= v:
                low = mid
            else:
                high = mid
        return low


@tack.func
def _kept(places, marks, table, global_of, ratios, b, i, j, k, f, hint):
    """``(kept, hint)``: 1 where face ``f`` (-x, +x, -y, +y, -z, +z) of the visible cell
    ``(i, j, k)`` of box ``b`` is on the hierarchy's boundary -- the cell beyond it is
    hidden in the box, or outside the box and in no box of its level or a coarser one
    -- and the box last found holding a cell beyond (a global id, or -1). That box is
    tried first: the cells beyond a box's faces one after another are mostly in one
    box (a level's boxes do not overlap, so it is the one ``find`` would give)."""
    cx = places.dims[3 * b]
    cy = places.dims[3 * b + 1]
    cz = places.dims[3 * b + 2]
    a = f // 2
    step = 2 * (f % 2) - 1
    ni = i + (step if a == 0 else 0)
    nj = j + (step if a == 1 else 0)
    nk = k + (step if a == 2 else 0)
    out = 1
    if ni >= 0 and ni < cx and nj >= 0 and nj < cy and nk >= 0 and nk < cz:
        # In its own box: on the boundary only beside a hidden cell (a refined one is
        # inside, against the finer level).
        if (tack.i32(marks[places.cell_start[b] + ni + cx * (nj + cy * nk)]) & _HIDDEN) == 0:
            out = 0
    else:
        g = global_of[b]
        level = table.level[g]
        q0 = table.lo[3 * g] + ni
        q1 = table.lo[3 * g + 1] + nj
        q2 = table.lo[3 * g + 2] + nk
        while level >= 0 and out == 1:
            found = hint
            if not (found >= 0 and table.level[found] == level
                    and table.holds(found, q0, q1, q2, 0) == 1):
                found = table.find(level, q0, q1, q2, 0, -1, table.count)
            if found >= 0:
                out = 0
                hint = found
            elif level > 0:
                q0 = q0 // ratios[3 * (level - 1)]
                q1 = q1 // ratios[3 * (level - 1) + 1]
                q2 = q2 // ratios[3 * (level - 1) + 2]
            level -= 1
    return out, hint


@tack.func
def _item(places, marks, r, b, t):
    """Item ``t`` of the place ``r`` (box ``b``): ``[i, j, k, n]``, a cell and how many
    faces to try (``_item_face``), or for a place visited by points a point and 3; 0
    for a cell left out."""
    cx = places.dims[3 * b]
    cy = places.dims[3 * b + 1]
    cz = places.dims[3 * b + 2]
    kind = places.kind[r]
    out = [0 * t, 0 * t, 0 * t, 0 * t]
    if kind == _OUTER_POINTS:
        p = _lattice_at(t, cx + 1, cy + 1, cz + 1, 1)
        out = [p[0], p[1], p[2], 3 + 0 * t]
    else:
        c = _lattice_at(t, cx, cy, cz, 1 if kind == _OUTER_CELLS else 0)
        e = places.cell_start[b] + c[0] + cx * (c[1] + cy * c[2])
        n = 6 if (tack.i32(marks[e]) & _LEFT_OUT) == 0 else 0
        out = [c[0], c[1], c[2], n + 0 * t]
    return out


@tack.func
def _item_face(places, r, b, q, s):
    """Face ``s`` of item ``q`` (``_item``) before it is tested: ``[i, j, k, f]``, the
    cell and its face, ``f`` -1 for none. A cell's faces in turn; a point's the -z or
    +z, -y or +y and -x or +x face of the box's outside whose lowest point it is."""
    i = q[0]
    j = q[1]
    k = q[2]
    f = s
    if places.kind[r] == _OUTER_POINTS:
        cx = places.dims[3 * b]
        cy = places.dims[3 * b + 1]
        cz = places.dims[3 * b + 2]
        pi = q[0]
        pj = q[1]
        pk = q[2]
        a = 2 - s                                   # the axis across the face: z, y, x
        on = pk if a == 2 else (pj if a == 1 else pi)
        top = cz if a == 2 else (cy if a == 1 else cx)
        f = -1
        if ((a == 0 or pi < cx) and (a == 1 or pj < cy) and (a == 2 or pk < cz)
                and (on == 0 or on == top)):
            i = pi - (1 if a == 0 and on == top else 0)
            j = pj - (1 if a == 1 and on == top else 0)
            k = pk - (1 if a == 2 and on == top else 0)
            f = 2 * a + (1 if on == top else 0)
    return [i, j, k, f]


@tack.kernel
def _count_faces(places, marks, table, global_of, ratios, n, nchunks, counts):
    # Each chunk of _CHUNK items' boundary faces, the items in the places' order.
    for ch in range(nchunks):
        start = ch * _CHUNK
        r = places.place_of(places.items, start)
        kept = 0
        hint = tack.i64(-1)
        for v in range(start, min(start + _CHUNK, n)):
            while places.items[r + 1] <= v:
                r += 1
            b = places.order[r]
            q = _item(places, marks, r, b, v - places.items[r])
            for s in range(q[3]):
                g = _item_face(places, r, b, q, s)
                if g[3] >= 0:
                    one, hint = _kept(places, marks, table, global_of, ratios, b, g[0], g[1],
                                      g[2], g[3], hint)
                    kept += one
        counts[ch] = kept


@tack.kernel
def _write_faces(places, marks, table, global_of, ratios, n, nchunks, at, connectivity,
                 owners):
    # Each chunk's boundary faces in order from its offset: the four corners of each
    # (as _face_row walks a hexahedron's face, by their place's point numbers) and
    # its cell in the box set.
    for ch in range(nchunks):
        slot = at[ch]
        start = ch * _CHUNK
        r = places.place_of(places.items, start)
        hint = tack.i64(-1)
        for v in range(start, min(start + _CHUNK, n)):
            while places.items[r + 1] <= v:
                r += 1
            b = places.order[r]
            cx = places.dims[3 * b]
            cy = places.dims[3 * b + 1]
            base = places.points[r]
            q = _item(places, marks, r, b, v - places.items[r])
            for s in range(q[3]):
                g = _item_face(places, r, b, q, s)
                i = g[0]
                j = g[1]
                k = g[2]
                f = g[3]
                one = 0
                if f >= 0:
                    one, hint = _kept(places, marks, table, global_of, ratios, b, i, j, k, f,
                                      hint)
                if one == 1:
                    for m in range(4):
                        c = shapes._HEXAHEDRON_FACES[4 * f + m]
                        p = ((i + ((c ^ (c >> 1)) & 1))
                             + ((j + ((c >> 1) & 1)) + (k + ((c >> 2) & 1)) * (cy + 1))
                             * (cx + 1))
                        connectivity[4 * slot + m] = base + p
                    owners[slot] = places.cell_start[b] + i + cx * (j + cy * k)
                    slot += 1


@tack.kernel
def _box_marks(boxes, dims, cell_start, marks, out):
    # Each box's marks: bit 0 where it has a hidden cell, bit 1 a refined one.
    for t in range(boxes.shape[0]):
        b = boxes[t]
        start = cell_start[b]
        n = dims[3 * b] * dims[3 * b + 1] * dims[3 * b + 2]
        found = 0
        e = 0 * n
        while e < n and found != 3:
            m = tack.i32(marks[start + e])
            if (m & _HIDDEN) != 0:
                found = found | 1
            if (m & _REFINED) != 0:
                found = found | 2
            e += 1
        out[t] = found


@tack.func
def _used(places, marks, table, global_of, ratios, r, b, pi, pj, pk, hint):
    """``(used, hint)``: 1 where point ``(pi, pj, pk)`` of the box ``b`` (at place ``r``) is a corner of a
    boundary face: of a face through it of a visible cell around it. A point inside
    the box with no hidden cell around it is a corner of none (its faces are between
    the cells around it, on the boundary only beside a hidden one)."""
    cx = places.dims[3 * b]
    cy = places.dims[3 * b + 1]
    cz = places.dims[3 * b + 2]
    start = places.cell_start[b]
    look = 1
    if pi > 0 and pi < cx and pj > 0 and pj < cy and pk > 0 and pk < cz:
        look = 0
        if places.hidden[r] == 1:
            for t in range(8):
                ci = pi - 1 + (t & 1)
                cj = pj - 1 + ((t >> 1) & 1)
                ck = pk - 1 + ((t >> 2) & 1)
                if (tack.i32(marks[start + ci + cx * (cj + cy * ck)]) & _HIDDEN) != 0:
                    look = 1
    used = 0
    if look == 1:
        for t in range(8):
            di = t & 1
            dj = (t >> 1) & 1
            dk = (t >> 2) & 1
            ci = pi - 1 + di
            cj = pj - 1 + dj
            ck = pk - 1 + dk
            if (used == 0 and ci >= 0 and ci < cx and cj >= 0 and cj < cy and ck >= 0
                    and ck < cz):
                if (tack.i32(marks[start + ci + cx * (cj + cy * ck)]) & _LEFT_OUT) == 0:
                    # The cell's three faces through the point: its -a face where the
                    # point is on its low side along a, else its +a face.
                    for a in range(3):
                        if used == 0:
                            d = di if a == 0 else (dj if a == 1 else dk)
                            used, hint = _kept(places, marks, table, global_of, ratios, b,
                                               ci, cj, ck, 2 * a + 1 - d, hint)
    return used, hint


@tack.func
def _corner(places, r, b, t):
    """Point ``t`` visited of the place ``r`` (box ``b``): every point of a box with a
    hidden cell, else those of its outside, in order. ``[i, j, k]``."""
    return _lattice_at(t, places.dims[3 * b] + 1, places.dims[3 * b + 1] + 1,
                       places.dims[3 * b + 2] + 1, 1 - places.hidden[r])


@tack.kernel
def _count_points(places, marks, table, global_of, ratios, n, nchunks, counts):
    # Each chunk of _CHUNK points' corners of boundary faces, the points visited in
    # the places' order.
    for ch in range(nchunks):
        start = ch * _CHUNK
        r = places.place_of(places.corners, start)
        kept = 0
        hint = tack.i64(-1)
        for u in range(start, min(start + _CHUNK, n)):
            while places.corners[r + 1] <= u:
                r += 1
            b = places.order[r]
            p = _corner(places, r, b, u - places.corners[r])
            one, hint = _used(places, marks, table, global_of, ratios, r, b, p[0], p[1], p[2],
                              hint)
            kept += one
        counts[ch] = kept


@tack.kernel
def _write_points(places, marks, table, global_of, ratios, point_start, n, nchunks, at,
                  used, points):
    # Each chunk's corners in order from its offset: each one's number in the places'
    # order (``used``), which the faces' corners are renumbered by, and in the box set.
    for ch in range(nchunks):
        slot = at[ch]
        start = ch * _CHUNK
        r = places.place_of(places.corners, start)
        hint = tack.i64(-1)
        for u in range(start, min(start + _CHUNK, n)):
            while places.corners[r + 1] <= u:
                r += 1
            b = places.order[r]
            p = _corner(places, r, b, u - places.corners[r])
            one, hint = _used(places, marks, table, global_of, ratios, r, b, p[0], p[1], p[2],
                              hint)
            if one == 1:
                local = p[0] + (places.dims[3 * b] + 1) * (p[1] + (places.dims[3 * b + 1] + 1)
                                                           * p[2])
                used[slot] = places.points[r] + local
                points[slot] = point_start[b] + local
                slot += 1


@tack.kernel
def _place_starts(used, points, out):
    # Where each place's points start among those used (sorted), and the count.
    for r in range(out.shape[0]):
        x = points[r]
        lo = 0 * r
        hi = lo + used.shape[0]
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if used[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        out[r] = lo


@tack.kernel
def _renumber_corners(connectivity, used, starts, places):
    # Each face corner's place among the points used: a search within the stretch of
    # its chunk of points visited.
    for e in range(connectivity.shape[0]):
        x = connectivity[e]
        r = places.place_of(places.points, x)
        lo = starts[r]
        hi = starts[r + 1]
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if used[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        connectivity[e] = lo


def _hierarchy_boundary(amr, data, fields):
    """``extract_surface`` of the box set ``data`` of the hierarchy ``amr`` (3D): the
    faces of its visible cells on the hierarchy's boundary, not between sibling boxes
    or against another level; any rank's boxes count, every rank holding the whole
    table of boxes (``box_table``). The module's docstring has how."""
    from tack.dataset._box_table import box_table
    from tack.dataset.box_set import _nothing_cut

    topology = data.topology
    names = list(data.fields) if fields is None else list(fields)
    if topology.num_cells == 0:
        return _nothing_cut(data, names)            # a rank without boxes
    dims = np.asarray(topology.box_cells, np.int64).reshape(-1, 3)
    levels = np.asarray(topology.box_levels, np.int64)
    within = np.zeros(len(levels), np.int64)            # each box's place in its level
    for level in np.unique(levels):
        mine = levels == level
        within[mine] = np.arange(int(mine.sum()))
    table = box_table(amr, data.device)
    global_of = table.starts[levels] + np.asarray(amr._first, np.int64)[levels] + within
    ratios = np.ones((max(amr.num_levels - 1, 1), 3), np.int64)
    for level, r in enumerate(amr.ratios):
        ratios[level, :len(np.atleast_1d(r))] = np.atleast_1d(r)
    idt = data.id_dtype
    marks = data.ghosts.cells

    def i64(a):
        return tack.array(np.ascontiguousarray(np.asarray(a, np.int64).reshape(-1)), tack.i64)

    with data.device:
        # The boxes in the groups' order, and what their marks hold: how each one's
        # faces are visited, and where its items, points visited and points start.
        members = [g.args[3].numpy().astype(np.int64) for g in topology.groups()]
        order = np.concatenate(members)
        alone = np.concatenate([np.full(len(m), len(m) == 1) for m in members])
        found = tack.empty((len(order),), tack.i32)
        _box_marks(i64(order), i64(dims), topology.cell_start, marks, found)
        found = found.numpy()
        hidden = (found & 1).astype(np.int32)
        kind = np.where(alone & (found == 0), _OUTER_POINTS,
                        np.where(hidden == 1, _EVERY_CELL, _OUTER_CELLS)).astype(np.int32)
        c = dims[order].T
        items = np.where(kind == _OUTER_POINTS, _outside(c[0] + 1, c[1] + 1, c[2] + 1),
                         np.where(kind == _EVERY_CELL, c[0] * c[1] * c[2],
                                  _outside(c[0], c[1], c[2])))
        per_box = (c[0] + 1) * (c[1] + 1) * (c[2] + 1)
        visited = np.where(hidden == 1, per_box, _outside(c[0] + 1, c[1] + 1, c[2] + 1))

        def starts(counts):
            return i64(np.concatenate([[0], np.cumsum(counts)]))

        item_at, corner_at, point_at = starts(items), starts(visited), starts(per_box)
        places = _Places(i64(order), tack.array(kind, tack.i32), tack.array(hidden, tack.i32),
                         item_at, corner_at, point_at, i64(dims), topology.cell_start,
                         len(order))
        global_of, ratios = i64(global_of), i64(ratios)
        n = int(np.sum(items))
        nchunks = -(-n // int(_CHUNK))
        at = tack.empty((nchunks + 1,), tack.i64)
        _count_faces(places, marks, table, global_of, ratios, n, nchunks, at)
        count = int(exclusive_scan(at, at, nchunks, close=True))
        # The corners by their places' point numbers, which order them as the output
        # numbers its points; then the points they use, and each corner's among them.
        corners = tack.empty((4 * count,), idt)
        owners = tack.empty((count,), idt)
        if count:
            _write_faces(places, marks, table, global_of, ratios, n, nchunks, at, corners,
                         owners)
        del at
        # The points the faces use, counted and written by chunks of the points visited
        # the same way, each found a corner from the cells around it; a corner is
        # renumbered by a search among its box's alone (``_place_starts``).
        m = int(np.sum(visited))
        pchunks = -(-m // int(_CHUNK))
        at = tack.empty((pchunks + 1,), tack.i64)
        _count_points(places, marks, table, global_of, ratios, m, pchunks, at)
        npoints = int(exclusive_scan(at, at, pchunks, close=True))
        used = tack.empty((npoints,), idt)
        points = tack.empty((npoints,), idt)
        if npoints:
            _write_points(places, marks, table, global_of, ratios, topology.point_start, m,
                          pchunks, at, used, points)
        if count:
            first = tack.empty((len(order) + 1,), tack.i64)
            _place_starts(used, point_at, first)
            _renumber_corners(corners, used, first, places)
        del at, used
        odt = id_types.choose(None, max(npoints, 4 * count))
        connectivity = corners if odt == idt else id_types.as_ids(corners, odt, check=False)
        del corners
        types, offsets = uniform_cells(int(shapes.QUAD), count, odt)
        surface = UnstructuredTopology(types, offsets, connectivity, num_points=npoints)
        # The cells' marks alone, as the groups stacked had them: a face takes its
        # cell's, a point none.
        source = data._with_ghosts(Ghosts(cells=marks), check=False)
        return carry(source, surface, points=Take(points), cells=Take(owners), fields=names)
