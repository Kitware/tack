# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The one-leaf ghost ring of a rank's local forest (``td.ghost_cells`` of an
``OctreeDataSet``; plan ``octrees.md``, D9): every leaf of another rank that a
leaf of this rank's touches, by a face, an edge or a corner, fetched from its
owner and joined to the forest as a ``DUPLICATECELL`` leaf.

- **Edge leaves:** this rank's leaves whose neighbourhood (``neighbourhoods``) holds
  another rank's placeholder (``REMOTECELL``), or a place inside the domain where
  this rank has no tree.
- **Probes:** each edge leaf of level ``l`` names the cells of level ``l + 1`` in the
  shell around it (4^d less its own 2^d), those inside the domain; with 2:1
  balance every leaf it touches holds one. They are made on the device, kept where
  this rank's own forest does not hold them (an integer lookup of their lattice
  cell, no floating point), and made unique by three stable sorts.
- **Owners:** ``tack.communication``'s ``Routing`` sends each probe's centre to the
  ranks whose boxes hold it; the rank whose own leaf holds it answers with the
  leaf's tree, level, key, values and whether it is hidden -- a hidden leaf answers
  too, or a probe landing on one (a cell's centre is its children's shared corner)
  would hide its refined cell's visible leaves. A leaf finer than the probe (no 2:1
  balance there) has its probe's cell probed again a level finer, until none is. A
  hidden leaf joins the ring hidden.
- **The forest:** this rank's own nodes and the ghost leaves, made whole as a local
  forest is (``partial``): the ghosts' ancestors added, and the children no rank
  sent left placeholders.
"""

import numpy as np

import tack
from tack import arrays
from tack.dataset import _octree_topology as ot
from tack.dataset.ghosts import Ghosts
from tack.dataset.octree import _run_starts, _unkey

_REFINED = int(Ghosts.REFINEDCELL)
_HIDDEN = int(Ghosts.HIDDENCELL)
_REMOTE = int(Ghosts.REMOTECELL)
_DUPLICATE = int(Ghosts.DUPLICATECELL)


@tack.func
def _cell(tree, lv, key, nx, ny, dimension):
    # A node's cell on its level's lattice over the whole root grid.
    i, j, m = _unkey(key, lv, dimension)
    return (((tree % nx) << tack.i64(lv)) + tack.i64(i),
            (((tree // nx) % ny) << tack.i64(lv)) + tack.i64(j),
            ((tree // (nx * ny)) << tack.i64(lv)) + tack.i64(m))


@tack.func
def _inside(i, j, k, lv, nx, ny, nz, dimension):
    # Whether lattice cell (i, j, k) of level lv lies in the domain.
    ok = i >= 0 and j >= 0 and i < (tack.i64(nx) << tack.i64(lv)) and \
        j < (tack.i64(ny) << tack.i64(lv))
    if dimension == 3:
        ok = ok and k >= 0 and k < (tack.i64(nz) << tack.i64(lv))
    return ok


@tack.func
def _interleave(i, j, m, bits, dimension):
    code = tack.u64(0)
    for b in range(bits):
        code = code | (((i >> tack.u64(b)) & tack.u64(1)) << tack.u64(dimension * b))
        code = code | (((j >> tack.u64(b)) & tack.u64(1)) << tack.u64(dimension * b + 1))
        if dimension == 3:
            code = code | (((m >> tack.u64(b)) & tack.u64(1)) << tack.u64(dimension * b + 2))
    return code


@tack.kernel
def _edge_leaves(rows, span, tree, level, key, marks, not_own, remote, nx, ny, nz, dimension,
                 flags):
    # A leaf of this rank's (not refined, remote or a ghost) at the edge of its region:
    # a neighbour that is another rank's placeholder, or a place inside the domain
    # where this rank has no tree.
    for n in range(flags.shape[0]):
        edge = 0
        if (marks[n] & not_own) == 0:
            lv = level[n]
            ci, cj, ck = _cell(tree[n], lv, key[n], nx, ny, dimension)
            for o in range(span):
                q = rows[n * span + o]
                if q >= 0:
                    if (marks[q] & remote) != 0:
                        edge = 1
                else:
                    di = tack.i64(o % 3 - 1)
                    dj = tack.i64((o // 3) % 3 - 1)
                    dk = tack.i64(0)
                    if dimension == 3:
                        dk = tack.i64(o // 9 - 1)
                    if _inside(ci + di, cj + dj, ck + dk, lv, nx, ny, nz, dimension):
                        edge = 1
        flags[n] = edge


@tack.kernel
def _shell(edge, tree, level, key, nx, ny, nz, dimension, write, counts, numbers, out_tree,
           out_level, out_key):
    # An edge leaf's probes: the cells of the next level in the shell around it
    # (offsets -1 .. 2 along each axis, less its own 0 .. 1), inside the domain, as
    # (tree, level, key). Run twice: counting (``write`` 0), and writing after a scan.
    for c in range(edge.shape[0]):
        n = edge[c]
        lv = level[n]
        fine = lv + 1
        ci, cj, ck = _cell(tree[n], lv, key[n], nx, ny, dimension)
        at = tack.i64(0)
        if write == 1:
            at = numbers[c] - counts[c]
        k = tack.i64(0)
        cells = 16 if dimension == 2 else 64
        for s in range(cells):
            di = tack.i64(s % 4 - 1)
            dj = tack.i64((s // 4) % 4 - 1)
            dk = tack.i64(0)
            if dimension == 3:
                dk = tack.i64(s // 16 - 1)
            own = di >= 0 and di <= 1 and dj >= 0 and dj <= 1 and dk >= 0 and dk <= 1
            fi = 2 * ci + di
            fj = 2 * cj + dj
            fk = 2 * ck + dk
            if dimension == 2:
                fk = tack.i64(0)
            if not own and _inside(fi, fj, fk, fine, nx, ny, nz, dimension):
                if write == 1:
                    t = (fi >> tack.i64(fine)) + nx * ((fj >> tack.i64(fine)) +
                                                       ny * (fk >> tack.i64(fine)))
                    mask = (tack.i64(1) << tack.i64(fine)) - 1
                    out_tree[at + k] = t
                    out_level[at + k] = tack.i64(fine)
                    out_key[at + k] = _interleave(tack.u64(fi & mask), tack.u64(fj & mask),
                                                  tack.u64(fk & mask), fine, dimension)
                k += 1
        if write == 0:
            counts[c] = tack.i32(k)


@tack.kernel
def _uniques(flags, numbers, st, sl, sk, out_tree, out_level, out_key):
    for s in range(flags.shape[0]):
        if flags[s] == 1:
            k = numbers[s] - 1
            out_tree[k] = st[s]
            out_level[k] = sl[s]
            out_key[k] = sk[s]


@tack.kernel
def _elsewhere(ptree, plevel, pkey, tree, level, key, carried, count, finest, dimension, marks,
               remote, out):
    # Whether each probe's cell lies outside this rank's own forest: no tree here, or
    # the node holding it is another rank's placeholder. The holder is the last node
    # whose (tree, key carried to the finest level) is at most the cell's, checked to
    # hold it: a node of the cell's level or coarser whose key is the cell's prefix.
    for p in range(out.shape[0]):
        t = ptree[p]
        lv = plevel[p]
        code = pkey[p] << tack.u64(dimension * (finest - lv)) if lv <= finest \
            else pkey[p] >> tack.u64(dimension * (lv - finest))
        lo = tack.i64(0)
        hi = tack.i64(count)
        while lo < hi:
            mid = (lo + hi) // 2
            if tree[mid] < t or (tree[mid] == t and carried[mid] <= code):
                lo = mid + 1
            else:
                hi = mid
        n = lo - 1
        away = 1
        if n >= 0 and tree[n] == t and level[n] <= lv:
            if (pkey[p] >> tack.u64(dimension * (lv - level[n]))) == key[n]:
                if (marks[n] & remote) == 0:
                    away = 0
        out[p] = away


@tack.kernel
def _centres(ptree, plevel, pkey, root_lo, root_size, dimension, one, out):
    # Each probe's centre, relative to the octree's origin.
    for p in range(out.shape[0]):
        t = ptree[p]
        lv = plevel[p]
        i, j, m = _unkey(pkey[p], lv, dimension)
        scale = 1.0 / ((tack.u64(1) << tack.u64(lv)) * one)
        r = root_size[t]
        base = root_lo[t]
        x = base[0] + ((i * one) + 0.5) * r[0] * scale
        y = base[1] + ((j * one) + 0.5) * r[1] * scale
        z = base[2] + 0.5 * r[2]
        if dimension == 3:
            z = base[2] + ((m * one) + 0.5) * r[2] * scale
        out[p] = [x, y, z]


@tack.kernel
def _compacted(keep, numbers, a, b, c, out_a, out_b, out_c):
    for s in range(keep.shape[0]):
        if keep[s] == 1:
            k = numbers[s] - 1
            out_a[k] = a[s]
            out_b[k] = b[s]
            out_c[k] = c[s]


def _flagged(flags):
    from tack.dataset.algorithms.octrees import _flagged as flagged

    return flagged(flags)


def _probes(octree):
    """This rank's probes, unique: (tree, level, key) device arrays of the cells of
    the next level in the shell of each of its edge leaves that its own forest does
    not hold."""
    from tack.algorithms import argsort, gather, inclusive_scan

    d = octree.dimension
    span = 3 ** d
    nx, ny, nz = ([m - 1 for m in octree.roots.topology.point_dims] + [1])[:3]
    n = octree.num_nodes
    empty = tuple(tack.empty((0,), t) for t in (tack.i64, tack.i64, tack.u64))
    with octree.device:
        if not n:
            return empty
        rows = ot.neighbourhoods(octree)
        flags = tack.empty((n,), tack.i32)
        _edge_leaves(rows, span, octree.tree, octree.level, octree.key, octree.marks,
                     _REFINED | _REMOTE | _DUPLICATE, _REMOTE, nx, ny, nz, d, flags)
        del rows
        edge = _flagged(flags)
        if not len(edge):
            return empty
        counts = tack.empty((len(edge),), tack.i32)
        numbers = tack.empty((len(edge),), tack.i64)
        _shell(edge, octree.tree, octree.level, octree.key, nx, ny, nz, d, 0, counts, numbers,
               numbers, numbers, numbers)
        total = int(inclusive_scan(counts, numbers, len(edge)))
        if not total:
            return empty
        ptree, plevel, pkey = (tack.empty((total,), t) for t in (tack.i64, tack.i64, tack.u64))
        _shell(edge, octree.tree, octree.level, octree.key, nx, ny, nz, d, 1, counts, numbers,
               ptree, plevel, pkey)
        # Unique by (tree, level, key): stable sorts, least significant first.
        order = argsort(pkey, index_dtype=tack.i64)
        order = gather(order, argsort(gather(plevel, order), index_dtype=tack.i64))
        order = gather(order, argsort(gather(ptree, order), index_dtype=tack.i64))
        st, sl, sk = (gather(c, order) for c in (ptree, plevel, pkey))
        starts = tack.empty((total,), tack.i32)
        _run_starts(st, sl, sk, starts)
        firsts = tack.empty((total,), tack.i64)
        count = int(inclusive_scan(starts, firsts, total))
        ut, ul, uk = (tack.empty((count,), t) for t in (tack.i64, tack.i64, tack.u64))
        _uniques(starts, firsts, st, sl, sk, ut, ul, uk)
        return _elsewhere_of(octree, ut, ul, uk)


def _elsewhere_of(octree, ptree, plevel, pkey):
    """The probes (device arrays) whose cells this rank's own forest does not hold."""
    from tack.algorithms import inclusive_scan

    count = len(ptree)
    with octree.device:
        away = tack.empty((count,), tack.i32)
        if count:
            _elsewhere(ptree, plevel, pkey, octree.tree, octree.level, octree.key,
                       octree._carried(), octree.num_nodes, octree.finest, octree.dimension,
                       octree.marks, _REMOTE, away)
        numbers = tack.empty((count,), tack.i64)
        kept = int(inclusive_scan(away, numbers, count)) if count else 0
        out = tuple(tack.empty((kept,), t) for t in (tack.i64, tack.i64, tack.u64))
        if kept:
            _compacted(away, numbers, ptree, plevel, pkey, *out)
    return out


def _children_of(tree, level, key, d):
    """Host: each cell's 2^d children, a level finer."""
    children = np.arange(2 ** d, dtype=np.uint64)
    return (np.repeat(tree, 2 ** d), np.repeat(level + 1, 2 ** d),
            ((key.astype(np.uint64)[:, None] << np.uint64(d)) | children).reshape(-1))


def octree_ghost_cells(octree, names):
    """``octree`` (a rank's local forest) with its one-leaf ghost ring, the fields
    ``names`` carried; collective over ``octree.world``."""
    from tack import communication as tc
    from tack.dataset.octree import OctreeDataSet, _compute_type, _root_cells

    if ((octree.marks.numpy() & _DUPLICATE) != 0).any():
        raise ValueError("ghost_cells of an octree that has ghost cells already")
    world = octree.world
    d = octree.dimension
    dtype = _compute_type(octree.device, octree.roots.dtype)
    blocks = tc.Blocks([octree.device], world)
    g = blocks.local.start
    box = octree._box()
    lo, size = _root_cells(octree.roots)
    with octree.device:
        root_lo = tack.array(lo.astype(dtype.numpy_dtype), tack.vec3(dtype))
        root_size = tack.array(size.astype(dtype.numpy_dtype), tack.vec3(dtype))
    values = {name: octree._field_values(name) for name in names}
    like = {"valid": tack.i32, "hidden": tack.i32, "tree": tack.i64, "level": tack.i64,
            "key": tack.u64,
            **{name: arrays.dtype_of(v) if not arrays.width_of(v) else
               tack.vec(arrays.width_of(v), arrays.dtype_of(v)) for name, v in values.items()}}

    # An own leaf answers, hidden or not; never another rank's placeholder or ghost.
    others = Ghosts.REMOTECELL | Ghosts.DUPLICATECELL

    def holds(gid, y):
        return (arrays.to_host(octree._found(y, others)) >= 0).astype(np.int64)

    def answer(y):
        """The own leaf holding each point of ``y``: its tree, level, key, values."""
        from tack.algorithms import gather

        with octree.device:
            found = octree._found(y, others)
            hit = arrays.to_host(found)
            safe = tack.array(np.maximum(hit, 0).astype(np.int64), tack.i64)
            hidden = (octree.marks.numpy()[np.maximum(hit, 0)] & _HIDDEN) != 0
            out = {"valid": tack.array((hit >= 0).astype(np.int32), tack.i32),
                   "hidden": tack.array(hidden.astype(np.int32), tack.i32),
                   "tree": gather(octree.tree, safe),
                   "level": gather(octree.level, safe).astype(tack.i64),
                   "key": gather(octree.key, safe)}
            for name, v in values.items():
                out[name] = gather(v, safe)
        return out

    ptree, plevel, pkey = (arrays.to_host(a) for a in _probes(octree))
    ghosts = {"tree": [], "level": [], "key": [], "hidden": [], **{name: [] for name in names}}
    while True:
        # Every rank routes in every round, with or without probes (collective).
        pending = sum(world._allgather(len(ptree)))
        if not pending:
            break
        with octree.device:
            positions = tack.empty((len(ptree),), tack.vec3(dtype))
            if len(ptree):
                _centres(tack.array(ptree, tack.i64), tack.array(plevel, tack.i64),
                         tack.array(pkey, tack.u64), root_lo, root_size, d, 1.0, positions)
            x = np.asarray(arrays.to_host(positions), np.float64).reshape(-1, 3)
        routing = tc.Routing(blocks, {g: x}, {g: box}, holds)
        y, _ = routing.send()[g]
        answers = {g: answer(np.asarray(y, np.float64))} if len(y) else {}
        got = routing.reply(answers, like)[g]
        valid = np.asarray(arrays.to_host(got["valid"])) != 0 if len(ptree) else np.zeros(0, bool)
        rlevel = np.asarray(arrays.to_host(got["level"]), np.int64) if len(ptree) else plevel
        # A leaf finer than its probe: that cell is refined further there, probed again.
        deeper = valid & (rlevel > plevel)
        leaf = valid & ~deeper
        for name in ("tree", "level", "key", "hidden", *names):
            if len(ptree):
                ghosts[name].append(np.asarray(arrays.to_host(got[name]))[leaf])
        if deeper.any():
            ct, cl, ck = _children_of(ptree[deeper], plevel[deeper], pkey[deeper], d)
            with octree.device:
                nt, nl, nk = _elsewhere_of(octree, tack.array(ct, tack.i64),
                                           tack.array(cl, tack.i64), tack.array(ck, tack.u64))
            ptree, plevel, pkey = (arrays.to_host(a) for a in (nt, nl, nk))
        else:
            ptree, plevel, pkey = (np.zeros(0, np.int64), np.zeros(0, np.int64),
                                   np.zeros(0, np.uint64))
    gt, gl, gk = (np.concatenate(ghosts[c]) if ghosts[c] else np.zeros(0, t)
                  for c, t in (("tree", np.int64), ("level", np.int64), ("key", np.uint64)))
    # Each ghost leaf once (several probes find one leaf).
    rows = np.stack([gt, gl, gk.astype(np.int64)], axis=1)
    _, first = np.unique(rows, axis=0, return_index=True) if len(rows) else (None, np.zeros(0,
                                                                                         np.int64))
    first = np.sort(first)
    gt, gl, gk = gt[first], gl[first], gk[first]
    # This rank's own nodes (not placeholders), then the ghost leaves.
    marks = octree.marks.numpy()
    own = (marks & _REMOTE) == 0
    tree = np.concatenate([octree._tree[own], gt])
    level = np.concatenate([octree._level[own], gl])
    key = np.concatenate([octree._key[own], gk])
    fields = {}
    for name in names:
        mine = np.asarray(arrays.to_host(values[name]))[own]
        theirs = np.concatenate(ghosts[name])[first] if ghosts[name] else \
            np.zeros((0, *mine.shape[1:]), mine.dtype)
        fields[name] = np.concatenate([mine, theirs.astype(mine.dtype)])
    theirs_hidden = (np.concatenate(ghosts["hidden"])[first] != 0) if ghosts["hidden"] else \
        np.zeros(0, bool)
    hidden = np.concatenate([(marks[own] & _HIDDEN) != 0, theirs_hidden])
    duplicate = np.concatenate([np.zeros(int(own.sum()), bool), np.ones(len(gt), bool)])
    return OctreeDataSet(octree.roots, tree, level, key, fields=fields, mask=hidden,
                         world=world, units={k: u for k, u in octree.units.items() if k in names},
                         partial=True, _duplicate=duplicate)
