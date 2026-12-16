# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An octree's dual grid (``td.dual_grid`` of an ``OctreeDataSet``; plan
``octrees.md``, D6): its points the leaves' centres with the cells' values as
point data, exactly as given, and a cell for every corner of the leaves inside
the domain, made of the 2^d leaves around it -- a hexahedron (a quad in 2D) whose
corners repeat where a coarse leaf is around the corner more than once, at a
corner that hangs on a coarse leaf's face or edge. A corner on the domain's
boundary has a side outside, so no cell: the dual grid covers the domain less a
half-leaf layer, as VTK's does. A cell around a hidden leaf is left out.

Every algorithm on hexahedra with point data then runs on it (``contour``,
``slice``, ``probe`` with interpolation, ``streamlines``).

Built on the device from every node's carried neighbourhood, no search: each
leaf makes the cells of the corners it owns (the finest leaf around a corner,
the lowest slot on a tie) from its row, as the contour makes the cells it needs.
(The study's first device form sorted the leaves' corners and searched the keys
for the leaves around each: 199 ms of 8 threads at 1M leaves; a host form 0.48 s
at 77,000.)
"""

import numpy as np

import tack
from tack.dataset.algorithms._octree_contour import _slot_offset
from tack.dataset.ghosts import Ghosts

# -- on the device -------------------------------------------------------------------


@tack.kernel
def _leaf_flags(marks, refined, out):
    for n in range(out.shape[0]):
        out[n] = 1 if (marks[n] & refined) == 0 else 0


@tack.kernel
def _leaf_centres(leaf, lo, size, out):
    for c in range(leaf.shape[0]):
        n = leaf[c]
        out[c] = lo[n] + size[n] * 0.5


@tack.kernel
def _dual_cells(leaf, rows, span, dimension, level, marks, refined, hidden, ghost, cells, keep):
    # Corner e (leaf e // corners, corner e % corners): its cell's leaves in a
    # hexahedron's order from the leaf's row (as the contour's _owned_cells),
    # kept when the leaf owns the corner (the finest leaf around: none refined,
    # none as fine in a lower slot) and every leaf around is inside and visible --
    # and the leaf is this rank's: a ghost's corners are its owner's to make.
    for e in range(keep.shape[0]):
        corners = 1 << dimension
        n = leaf[e // corners]
        base = n * span
        v = e % corners
        lv = level[n]
        ok = 1
        if (marks[n] & ghost) != 0:
            ok = 0
        seen = 0
        for s in range(corners):
            q = rows[base + _slot_offset(v, s, dimension)]
            cells[e * corners + s] = tack.i64(q)
            if q < 0:
                ok = 0
            elif (marks[q] & refined) != 0:
                ok = 0
            elif (marks[q] & hidden) != 0:
                ok = 0
            elif level[q] == lv:
                if q == n:
                    seen = 1
                elif seen == 0:
                    ok = 0
        keep[e] = ok


def octree_dual_grid(octree, names):
    """The dual grid of ``octree``'s visible leaves: a ``DataSet`` of hexahedra
    (quads in 2D), point ``c`` the ``c``-th leaf's centre (as ``leaves()`` numbers
    them), the fields ``names`` as point data."""
    from tack.algorithms import gather, inclusive_scan
    from tack.dataset import ids, shapes
    from tack.dataset._octree_topology import neighbourhoods
    from tack.dataset.algorithms._octree_contour import _cell_rows, _renumber
    from tack.dataset.dataset import DataSet, Field
    from tack.dataset.spaces import H1
    from tack.dataset.topology import UnstructuredTopology, uniform_cells

    d = octree.dimension
    corners = 1 << d
    span = 3 ** d
    leaf = np.flatnonzero(octree.is_leaf)
    count = len(leaf)
    dtype = octree.roots.dtype
    with octree.device:
        leaf = tack.array(leaf.astype(np.int64), tack.i64)
        entries = count * corners
        cells = tack.empty((entries * corners,), tack.i64)
        keep = tack.empty((entries,), tack.i32)
        kept = 0
        if entries:
            rows = neighbourhoods(octree)
            _dual_cells(leaf, rows, span, d, octree.level, octree.marks, int(Ghosts.REFINEDCELL),
                        int(Ghosts.HIDDENCELL), int(Ghosts.DUPLICATECELL), cells, keep)
            del rows
            numbers = tack.empty((entries,), tack.i64)
            kept = int(inclusive_scan(keep, numbers, entries))
        idt = ids.choose(None, max(count, kept * corners))
        connectivity = tack.empty((kept * corners,), idt)
        if kept:
            cell_nodes = tack.empty((kept * corners,), tack.i64)
            _cell_rows(cells, keep, numbers, corners, cell_nodes)
            is_leaf = tack.empty((octree.num_nodes,), tack.i64)
            _leaf_flags(octree.marks, int(Ghosts.REFINEDCELL), is_leaf)
            number = tack.empty((octree.num_nodes,), tack.i64)
            inclusive_scan(is_leaf, number, octree.num_nodes)
            _renumber(cell_nodes, number, connectivity)
        types, offsets = uniform_cells(shapes.HEXAHEDRON if d == 3 else shapes.QUAD, kept, idt)
        topology = UnstructuredTopology(types, offsets, connectivity, num_points=count)
        lo, size = octree.geometry()
        positions = tack.empty((count,), tack.vec3(dtype))
        if count:
            _leaf_centres(leaf, lo, size, positions)
        data = DataSet(topology, positions, dtype=dtype, **octree._frame())
        for name in names:
            data.fields[name] = Field(H1(data), gather(octree.fields[name], leaf),
                                      octree.units.get(name))
    return data
