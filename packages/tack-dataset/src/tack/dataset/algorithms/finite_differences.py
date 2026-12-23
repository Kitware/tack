# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``finite_differences``: the gradient (or the second derivatives) of a point or cell field on a structured grid -- an image, a rectilinear or a curvilinear grid -- by finite differences in index space of order 2, 4 or 6, taken to world axes through the grid's own differences (VTK's vtkGradientFilter on structured data, at order 2)."""

from fractions import Fraction
from math import factorial

import numpy as np

import tack
from tack import arrays
from tack.arrays import materialize, size_of, width_of
from tack.dataset import units
from tack.dataset.algorithms._common import _field, _with_basis
from tack.dataset.dataset import Field
from tack.dataset.ghosts import Ghosts, _has
from tack.dataset.spaces import H1, Constant, Values
from tack.dataset.topology import StructuredTopology
from tack.lang.array import SoaArray
from tack.runtime.dispatch import on_inputs_device

__all__ = ['finite_differences']

_ORDERS = (2, 4, 6)


def _weights(offsets, derivative):
    """The weights of the values at ``offsets`` (integers, in index steps) that give
    the ``derivative``-th derivative at offset 0, exact for every polynomial of
    degree below ``len(offsets)``: the Vandermonde system solved in rationals, so
    (-1/2, 0, 1/2) is exactly that. Zero where there are too few points."""
    n = len(offsets)
    if derivative >= n:
        return [0.0] * n
    rows = [[Fraction(o) ** k for o in offsets] + [Fraction(factorial(k) if k == derivative
                                                            else 0)]
            for k in range(n)]
    for col in range(n):                    # Gauss-Jordan; the offsets are distinct
        pivot = next(r for r in range(col, n) if rows[r][col] != 0)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [v / rows[col][col] for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [float(rows[k][n]) for k in range(n)]


def _windows(order, derivative):
    """The points a stencil spans, inside and at the edges: ``(centered, edge)``. Order
    2 takes VTK's narrowest stencils at the edges -- a first derivative from two
    points, a second from three -- so its gradient is VTK's; orders 4 and 6 take
    one-sided stencils of their own order there."""
    centered = order + 1
    if order == 2:
        return centered, derivative + 1
    return centered, order + derivative


def _table(order, derivative, dtype):
    """The stencils of one derivative, by the visible points a position has on each
    side along its axis, up to ``cap`` each (``left * (cap + 1) + right``): each
    stencil's first offset, its length and its weights (``width`` of them, padded
    with zeros). The end of an axis and a hidden point bound a stencil alike, so
    one table serves every axis: the centered stencil where it fits, else the edge
    stencil as far as there are points, none where there is only the one."""
    centered, edge = _windows(order, derivative)
    width = max(centered, edge)
    cap = width - 1
    e = order // 2
    starts, lengths, weights = [], [], []
    for left in range(cap + 1):
        for right in range(cap + 1):
            reach = left + right + 1
            m = min(centered if left >= e and right >= e else edge, reach)
            first = min(max(-e, -left), right - m + 1)
            starts.append(first)
            lengths.append(m if reach > 1 else 0)
            weights.extend(_weights(list(range(first, first + m)), derivative)
                           + [0.0] * (width - m))
    return (tack.array(np.array(starts, np.int32), tack.i32),
            tack.array(np.array(lengths, np.int32), tack.i32),
            tack.array(np.array(weights, dtype.numpy_dtype), dtype), cap, width)


@tack.device_class
class _Grid:
    """A structured grid's values, positions and marks, x fastest, ``(nx, ny)`` points
    (or cells) along x and y: what the stencils read of it, at ``q = (i, j, k)``
    (``b``, a box, is the hierarchy's; a grid is one). A component of the field is
    ``values[p * vs + vo]`` at point ``p``; ``masked``, whether any is hidden (by
    ``bit`` of ``marks``)."""

    def __init__(self, values, vs, vo, positions, marks, bit, masked, nx, ny):
        self.values, self.vs, self.vo = values, int(vs), int(vo)
        self.positions, self.marks = positions, marks
        self.bit, self.masked = int(bit), int(masked)
        self.nx, self.ny = int(nx), int(ny)

    @tack.func
    def at(self, q):
        return q[0] + self.nx * (q[1] + self.ny * q[2])

    @tack.func
    def any_hidden(self, b):
        return self.masked

    @tack.func
    def hidden(self, b, q):
        return (self.marks[self.at(q)] & self.bit) != 0

    @tack.func
    def value(self, b, q):
        return self.values[self.at(q) * self.vs + self.vo]

    @tack.func
    def position(self, b, q):
        return self.positions[self.at(q)]


@tack.func
def _reach(grid, b, p, axis, i, n, cap):
    """The points on each side of point `p` (`(i, j, k)` of box `b` of `grid`; position
    `i` of `n` along `axis`) a stencil may take, up to `cap`: to the axis' end, or to
    the first hidden point where any is."""
    left = min(i, cap)
    right = min(n - 1 - i, cap)
    if grid.any_hidden(b) != 0:
        # Each side in turn, one read of the marks (a hierarchy's reads its
        # neighbours: one copy of that code, not two).
        for side in range(2):
            most = left if side == 0 else right
            step = 2 * side - 1
            seen = 0
            while seen < most and grid.hidden(b, p + (step * (seen + 1)) * axis) == 0:
                seen += 1
            if side == 0:
                left = seen
            else:
                right = seen
    return left, right


@tack.func
def _apply(grid, b, p, axis, left, right, cap, starts, lengths, weights, span):
    """The derivative along `axis` at point `p` of box `b` of `grid`, with `left` and
    `right` points to take on either side, of a component of the field and of the
    positions: `(du, dx)`."""
    c = min(left, cap) * (cap + 1) + min(right, cap)
    s = starts[c]
    du = weights[0] * 0.0
    dx = tack.vec3(du)
    for m in range(lengths[c]):
        w = weights[c * span + m]
        q = p + (s + m) * axis
        du += w * grid.value(b, q)
        dx += w * grid.position(b, q)
    return du, dx


@tack.func
def _mixed(grid, b, p, axa, la, ra, jb, nb, axb, cap, starts, lengths, weights, span):
    """The mixed second derivative along index axes `axa` (with `la` and `ra` points
    on either side of `p`) and `axb` (along which `p` is at `jb` of `nb`), of a
    component of the field (as `_apply` reads it) and of the positions: the
    derivative along `a` of the derivatives along `b`, each of those with the points
    it has itself, so that no stencil reaches a hidden point. Without marks it is
    the product of the two stencils."""
    ca = min(la, cap) * (cap + 1) + min(ra, cap)
    duv = weights[0] * 0.0
    dxv = tack.vec3(duv)
    for m in range(lengths[ca]):
        q = p + (starts[ca] + m) * axa
        lb, rb = _reach(grid, b, q, axb, jb, nb, cap)
        du, dx = _apply(grid, b, q, axb, lb, rb, cap, starts, lengths, weights, span)
        w = weights[ca * span + m]
        duv += w * du
        dxv += w * dx
    return duv, dxv


@tack.func
def _unit(v):
    """`v` normalized, or `v` itself (zero) where it has no length: a collapsed axis
    leaves the frame singular, so `_metrics` gives zero, not NaN."""
    n = v.norm()
    s = n * 0.0
    if n != 0.0:
        s = 1.0 / n
    return v * s


@tack.func
def _completed(ja, jb, jc, fa, fb, fc):
    """The index axes' world derivatives, an axis with no derivative at the point
    (`f` 1: an axis of one point, or both neighbours hidden) replaced by unit
    normals to the others, so that the inverse gives gradients in the grid's plane
    or along its line: VTK takes the world axis of the same number instead, which
    is the same where the grid lies in a plane of world axes."""
    flat = fa + fb + fc
    if flat == 1:
        if fa != 0:
            ja = _unit(jb.cross(jc))
        elif fb != 0:
            jb = _unit(jc.cross(ja))
        else:
            jc = _unit(ja.cross(jb))
    elif flat == 2:
        line = ja
        if fb == 0:
            line = jb
        if fc == 0:
            line = jc
        t = _unit(line)
        # In the positions' type: literals alone would take the kernel's widest
        # (f64 where any array is, as a hierarchy's f64 field is read in place).
        zero = t * 0.0
        other = zero + tack.vec3(1.0, 0.0, 0.0)
        if abs(t[0]) > 0.5:
            other = zero + tack.vec3(0.0, 1.0, 0.0)
        u = _unit(t.cross(other))
        v = t.cross(u)
        if fa == 0:
            jb = u
            jc = v
        elif fb == 0:
            jc = u
            ja = v
        else:
            ja = u
            jb = v
    return ja, jb, jc


@tack.func
def _metrics(ja, jb, jc):
    """The rows of the inverse of the matrix of columns `ja`, `jb`, `jc` (each index's
    gradient in the world), by VTK's cofactors; zero where it is singular, as VTK
    leaves the derivative there."""
    det = (ja[0] * jb[1] * jc[2] + ja[1] * jb[2] * jc[0] + ja[2] * jb[0] * jc[1]
           - ja[2] * jb[1] * jc[0] - ja[1] * jb[0] * jc[2] - ja[0] * jb[2] * jc[1])
    inv = det * 0.0
    if det != 0.0:
        inv = 1.0 / det
    ra = tack.vec3(inv * (jb[1] * jc[2] - jb[2] * jc[1]),
                   -inv * (jb[0] * jc[2] - jb[2] * jc[0]),
                   inv * (jb[0] * jc[1] - jb[1] * jc[0]))
    rb = tack.vec3(-inv * (ja[1] * jc[2] - ja[2] * jc[1]),
                   inv * (ja[0] * jc[2] - ja[2] * jc[0]),
                   -inv * (ja[0] * jc[1] - ja[1] * jc[0]))
    rc = tack.vec3(inv * (ja[1] * jb[2] - ja[2] * jb[1]),
                   -inv * (ja[0] * jb[2] - ja[2] * jb[0]),
                   inv * (ja[0] * jb[1] - ja[1] * jb[0]))
    return ra, rb, rc


@tack.func
def _gradient_at(grid, b, i, j, k, nx, ny, nz, cap, starts, lengths, weights, span):
    """The gradient at point ``(i, j, k)`` of box ``b`` of ``grid``, a grid of ``(nx,
    ny, nz)`` points."""
    p = [i, j, k]
    la, ra = _reach(grid, b, p, [1, 0, 0], i, nx, cap)
    lb, rb = _reach(grid, b, p, [0, 1, 0], j, ny, cap)
    lc, rc = _reach(grid, b, p, [0, 0, 1], k, nz, cap)
    ua, ja = _apply(grid, b, p, [1, 0, 0], la, ra, cap, starts, lengths, weights, span)
    ub, jb = _apply(grid, b, p, [0, 1, 0], lb, rb, cap, starts, lengths, weights, span)
    uc, jc = _apply(grid, b, p, [0, 0, 1], lc, rc, cap, starts, lengths, weights, span)
    ja, jb, jc = _completed(ja, jb, jc, la + ra == 0, lb + rb == 0, lc + rc == 0)
    da, db, dc = _metrics(ja, jb, jc)
    return da * ua + db * ub + dc * uc


@tack.func
def _write_gradient(grid, b, i, j, k, nx, ny, nz, base, nan, cap, starts, lengths, weights,
                    span, out):
    """The gradient at ``(i, j, k)`` of box ``b`` written at ``out[base]``; NaN at a
    hidden point."""
    if grid.any_hidden(b) != 0 and grid.hidden(b, [i, j, k]) != 0:
        out[base] = nan
        out[base + 1] = nan
        out[base + 2] = nan
    else:
        g = _gradient_at(grid, b, i, j, k, nx, ny, nz, cap, starts, lengths, weights, span)
        out[base] = g[0]
        out[base + 1] = g[1]
        out[base + 2] = g[2]


@tack.kernel
def _gradient(grid, width, comp, nan, nx, ny, nz, cap, starts, lengths, weights, span, count,
              out):
    for p in range(count):
        _write_gradient(grid, 0, p % nx, (p // nx) % ny, p // (nx * ny), nx, ny, nz,
                        (p * width + comp) * 3, nan, cap, starts, lengths, weights, span, out)


@tack.func
def _hessian_at(grid, b, i, j, k, nx, ny, nz, cap, starts, lengths, weights, span, cap2,
                starts2, lengths2, weights2, span2):
    """The second derivatives at point ``(i, j, k)`` of box ``b`` of ``grid``, a grid of
    ``(nx, ny, nz)`` points: a symmetric 3x3 matrix."""
    p = [i, j, k]
    # The reach of the wider stencils; the first derivatives' is within it.
    la, ra = _reach(grid, b, p, [1, 0, 0], i, nx, cap2)
    lb, rb = _reach(grid, b, p, [0, 1, 0], j, ny, cap2)
    lc, rc = _reach(grid, b, p, [0, 0, 1], k, nz, cap2)
    ua, ja = _apply(grid, b, p, [1, 0, 0], la, ra, cap, starts, lengths, weights, span)
    ub, jb = _apply(grid, b, p, [0, 1, 0], lb, rb, cap, starts, lengths, weights, span)
    uc, jc = _apply(grid, b, p, [0, 0, 1], lc, rc, cap, starts, lengths, weights, span)
    uaa, xaa = _apply(grid, b, p, [1, 0, 0], la, ra, cap2, starts2, lengths2, weights2, span2)
    ubb, xbb = _apply(grid, b, p, [0, 1, 0], lb, rb, cap2, starts2, lengths2, weights2, span2)
    ucc, xcc = _apply(grid, b, p, [0, 0, 1], lc, rc, cap2, starts2, lengths2, weights2, span2)
    uab, xab = _mixed(grid, b, p, [1, 0, 0], la, ra, j, ny, [0, 1, 0], cap, starts, lengths,
                      weights, span)
    uac, xac = _mixed(grid, b, p, [1, 0, 0], la, ra, k, nz, [0, 0, 1], cap, starts, lengths,
                      weights, span)
    ubc, xbc = _mixed(grid, b, p, [0, 1, 0], lb, rb, k, nz, [0, 0, 1], cap, starts, lengths,
                      weights, span)
    ja, jb, jc = _completed(ja, jb, jc, la + ra == 0, lb + rb == 0, lc + rc == 0)
    da, db, dc = _metrics(ja, jb, jc)
    g = da * ua + db * ub + dc * uc
    # The chain rule: the index-space second derivatives less the grid's own
    # curvature along the gradient, then to world axes on both sides.
    m = tack.mat3([uaa - g.dot(xaa), uab - g.dot(xab), uac - g.dot(xac)],
                  [uab - g.dot(xab), ubb - g.dot(xbb), ubc - g.dot(xbc)],
                  [uac - g.dot(xac), ubc - g.dot(xbc), ucc - g.dot(xcc)])
    r = tack.mat3(da, db, dc)
    return r.transpose() @ m @ r


@tack.func
def _write_hessian(grid, b, i, j, k, nx, ny, nz, base, nan, cap, starts, lengths, weights,
                   span, cap2, starts2, lengths2, weights2, span2, out):
    """The second derivatives at ``(i, j, k)`` of box ``b`` written at ``out[base]``;
    NaN at a hidden point."""
    if grid.any_hidden(b) != 0 and grid.hidden(b, [i, j, k]) != 0:
        for c in range(9):
            out[base + c] = nan
    else:
        h = _hessian_at(grid, b, i, j, k, nx, ny, nz, cap, starts, lengths, weights, span,
                        cap2, starts2, lengths2, weights2, span2)
        out[base] = h[0, 0]
        out[base + 1] = h[0, 1]
        out[base + 2] = h[0, 2]
        out[base + 3] = h[1, 0]
        out[base + 4] = h[1, 1]
        out[base + 5] = h[1, 2]
        out[base + 6] = h[2, 0]
        out[base + 7] = h[2, 1]
        out[base + 8] = h[2, 2]


@tack.kernel
def _hessian(grid, width, comp, nan, nx, ny, nz, cap, starts, lengths, weights, span, cap2,
             starts2, lengths2, weights2, span2, count, out):
    for p in range(count):
        _write_hessian(grid, 0, p % nx, (p // nx) % ny, p // (nx * ny), nx, ny, nz,
                       (p * width + comp) * 9, nan, cap, starts, lengths, weights, span, cap2,
                       starts2, lengths2, weights2, span2, out)


@tack.func
def _to_f32(v):
    return tack.f32(v)


@tack.func
def _to_f64(v):
    return tack.f64(v)


@tack.device_class
class _Boxes:
    """A hierarchy's box set as the stencils go over it (``_Grid``'s methods but the
    values' and marks', a subclass's), each box ``b`` its grid grown by ghost layers
    (``ghost_cells``'). Own entry ``e``'s box by a table of buckets of ``2**shift``
    entries (``starts`` each box's first, then the total; ``first`` each bucket's
    first box; ``box_set._buckets``), as ``_BoxSetPoints`` finds a point's; three a
    box: ``own`` its entries along each axis, ``grown`` its grown grid's, ``offset``
    its own first entry's place in that grid. ``masked`` whether its grid may hide an
    entry. Positions: a point's from the grown boxes' images (``positions``, a
    ``_BoxSetPoints``), a cell centre's components from ``centres`` (box ``b``'s along
    each axis from ``cstart[b]``: the centre of its grown cell ``(i, i, i)``), so each
    is what ``cell_centers`` gives the grown box set, bit for bit."""

    #: Points (1) or cells (0): compiled in, the instance's.
    points = 0

    def __init__(self, starts, first, shift, own, grown, offset, masked, positions, centres,
                 cstart, points):
        self.starts, self.first, self.shift = starts, first, int(shift)
        self.own, self.grown, self.offset = own, grown, offset
        self.masked = masked
        self.positions, self.centres, self.cstart = positions, centres, cstart
        self.points = int(points)

    @tack.func
    def place(self, e):
        """Own entry ``e``'s box, its ``(i, j, k)`` in the box's grown grid, and that
        grid's size."""
        b = self.first[e >> self.shift]
        while self.starts[b + 1] <= e:
            b += 1
        local = e - self.starts[b]
        ox = self.own[3 * b]
        oy = self.own[3 * b + 1]
        i = local % ox + self.offset[3 * b]
        j = (local // ox) % oy + self.offset[3 * b + 1]
        k = local // (ox * oy) + self.offset[3 * b + 2]
        return b, i, j, k, self.grown[3 * b], self.grown[3 * b + 1], self.grown[3 * b + 2]

    @tack.func
    def any_hidden(self, b):
        return self.masked[b]

    @tack.func
    def position(self, b, q):
        if self.points == 1:
            x = self.positions.get_box_ijk(b, q)
        else:
            at = self.cstart[b]
            x = [self.centres[at + q[0]][0], self.centres[at + q[1]][1],
                 self.centres[at + q[2]][2]]
        return x


@tack.device_class
class _InPlace(_Boxes):
    """``_Boxes`` read in place: ``(i, j, k)`` of a box's grown grid is its own entry
    where the box holds it (off its surface, for points, which a lower sibling may
    hold too), else what the box's ghost there would hold, read through the
    hierarchy's ``Neighbours`` (``reader``): a sibling's, the coarser level's, or
    hidden. Beside ``_Boxes``': three a box, ``lo`` its grown grid's first index in
    its level; ``gid`` its global id; ``faces`` the faces a lower sibling meets (a
    bit a face, 2 a the lower along axis a), on which its points may be that
    sibling's."""

    def __init__(self, reader, lo, gid, faces, cast, d, *boxes):
        _Boxes.__init__(self, *boxes)
        self.reader = reader
        self.lo, self.gid, self.faces = lo, gid, faces
        self.cast = cast
        self.d = int(d)

    @tack.func
    def entry(self, b, q):
        """Box ``b``'s own entry at ``q`` of its grown grid, or -1 where it does not
        hold it alone (outside it, or a point on its surface)."""
        i = q[0] - self.offset[3 * b]
        j = q[1] - self.offset[3 * b + 1]
        k = q[2] - self.offset[3 * b + 2]
        nx = self.own[3 * b]
        ny = self.own[3 * b + 1]
        nz = self.own[3 * b + 2]
        g = 0 * i - 1
        if i >= 0 and i < nx and j >= 0 and j < ny and k >= 0 and k < nz:
            inside = 1
            if self.points == 1 and (i == 0 or i == nx - 1
                                     or (self.d > 1 and (j == 0 or j == ny - 1))
                                     or (self.d > 2 and (k == 0 or k == nz - 1))):
                # A point on the box's surface is a lower sibling's where one holds it,
                # which only one meeting every face the point is on can: it is the
                # box's own where some such face meets none.
                inside = 0
                faces = self.faces[b]
                for a in range(self.d):
                    at = i if a == 0 else (j if a == 1 else k)
                    last = nx if a == 0 else (ny if a == 1 else nz)
                    if ((at == 0 and (faces >> (2 * a)) & 1 == 0)
                            or (at == last - 1 and (faces >> (2 * a + 1)) & 1 == 0)):
                        inside = 1
            if inside == 1:
                g = self.starts[b] + i + nx * (j + ny * k)
        return g

    @tack.func
    def hidden(self, b, q):
        g = self.entry(b, q)
        h = 0
        if g >= 0:
            h = self.reader.hidden(g)
        else:
            v, h = self.reader.read(self.gid[b], self.lo[3 * b] + q[0],
                                    self.lo[3 * b + 1] + q[1], self.lo[3 * b + 2] + q[2])
        return h

    @tack.func
    def value(self, b, q):
        g = self.entry(b, q)
        if g >= 0:
            v = self.reader.value(g)
        else:
            v, h = self.reader.read(self.gid[b], self.lo[3 * b] + q[0],
                                    self.lo[3 * b + 1] + q[1], self.lo[3 * b + 2] + q[2])
        return self.cast(v)

    @tack.func
    def both(self, b, q):
        """``value`` and ``hidden`` at ``q``, found once; the marks read only where the
        box's grid may hide an entry."""
        g = self.entry(b, q)
        h = 0
        if g >= 0:
            v = self.reader.value(g)
            if self.masked[b] != 0:
                h = self.reader.hidden(g)
        else:
            v, h = self.reader.read(self.gid[b], self.lo[3 * b] + q[0],
                                    self.lo[3 * b + 1] + q[1], self.lo[3 * b + 2] + q[2])
        return self.cast(v), h


@tack.device_class
class _InWindow(_Boxes):
    """``_Boxes`` whose values and marks are a window's (`_fill_window`): entry ``g`` of
    the grown boxes laid end to end (box ``b``'s from ``gstart[b]``) is at ``g -
    base`` of ``values`` and ``marks`` (1 where hidden)."""

    def __init__(self, values, marks, gstart, *boxes):
        _Boxes.__init__(self, *boxes)
        self.values, self.marks, self.gstart = values, marks, gstart
        self.base = 0

    @tack.func
    def at(self, b, q):
        return (self.gstart[b] - self.base + q[0]
                + self.grown[3 * b] * (q[1] + self.grown[3 * b + 1] * q[2]))

    @tack.func
    def hidden(self, b, q):
        return self.marks[self.at(b, q)]

    @tack.func
    def value(self, b, q):
        return self.values[self.at(b, q)]


@tack.kernel
def _fill_window(where, gstart, gfirst, gshift, base, count, values, marks):
    # Entries base .. base + count of the grown boxes laid end to end, read in place.
    for s in range(count):
        g = base + s
        b = gfirst[g >> gshift]
        while gstart[b + 1] <= g:
            b += 1
        local = g - gstart[b]
        nx = where.grown[3 * b]
        ny = where.grown[3 * b + 1]
        v, h = where.both(b, [local % nx, (local // nx) % ny, local // (nx * ny)])
        values[s] = v
        if where.masked[b] != 0:
            marks[s] = h


#: The ``(order, derivative)`` whose stencils read their neighbours in place, each read
#: through the reader. The others read many more outside their box (a mixed second
#: derivative squares the stencil), and more often than there are ghosts: they read
#: them from a window, where each ghost is found once.
_READ_IN_PLACE = {(2, 1)}

#: The entries of grown boxes a window holds: whole boxes up to this many, or a slab
#: of a box that has more (`_windows_of`).
_WINDOW = 1 << 21


def _windows_of(own, grown, offset, cap, d):
    """The windows (`_fill_window`) that together cover every own entry's stencils:
    ``(first own entry, own entries, first grown entry, grown entries)`` each. A
    window is as many whole boxes as ``_WINDOW`` grown entries hold; a larger box goes
    by slabs along its last axis, each with the ``cap`` layers a stencil may reach on
    either side and at least ``2 * cap`` of its own (but the last), so that half of
    what it fills is its own: at most ``4 * cap`` layers where those alone pass
    ``_WINDOW``."""
    counts = np.prod(own, axis=1)
    sizes = np.prod(grown, axis=1)
    starts = np.concatenate([[0], np.cumsum(counts)])
    gstart = np.concatenate([[0], np.cumsum(sizes)])
    out = []
    b, n = 0, len(own)
    while b < n:
        if sizes[b] <= _WINDOW:
            end = int(np.searchsorted(gstart, gstart[b] + _WINDOW, side="right")) - 1
            out.append((starts[b], starts[end] - starts[b], gstart[b], gstart[end] - gstart[b]))
            b = end
            continue
        layers, all_layers = int(own[b, d - 1]), int(grown[b, d - 1])
        plane, grown_plane = int(counts[b]) // layers, int(sizes[b]) // all_layers
        thick = max(_WINDOW // grown_plane - 2 * cap, 2 * cap, 1)
        for k in range(0, layers, thick):
            m = min(thick, layers - k)
            low = max(int(offset[b, d - 1]) + k - cap, 0)
            high = min(int(offset[b, d - 1]) + k + m + cap, all_layers)
            out.append((starts[b] + k * plane, m * plane, gstart[b] + low * grown_plane,
                        (high - low) * grown_plane))
        b += 1
    return [tuple(int(v) for v in w) for w in out]


@tack.kernel
def _box_gradient(where, width, comp, nan, cap, starts, lengths, weights, span, begin, count,
                  out):
    # _gradient at a hierarchy's own points (cells), each in its box's grown grid.
    for e in range(begin, begin + count):
        b, i, j, k, nx, ny, nz = where.place(e)
        _write_gradient(where, b, i, j, k, nx, ny, nz, (e * width + comp) * 3, nan, cap,
                        starts, lengths, weights, span, out)


@tack.kernel
def _box_hessian(where, width, comp, nan, cap, starts, lengths, weights, span, cap2, starts2,
                 lengths2, weights2, span2, begin, count, out):
    # _hessian at a hierarchy's own points (cells), each in its box's grown grid.
    for e in range(begin, begin + count):
        b, i, j, k, nx, ny, nz = where.place(e)
        _write_hessian(where, b, i, j, k, nx, ny, nz, (e * width + comp) * 9, nan, cap,
                       starts, lengths, weights, span, cap2, starts2, lengths2, weights2,
                       span2, out)


@tack.kernel
def _centres_along(points, shape, d, starts, boxes, out):
    # The centre of each box's grown cell (i, i, i), for i along its longest axis: each
    # component is the centre's along that axis wherever the others are, as
    # cell_centers sums it (`_Geometry.position`).
    for e in range(out.shape[0]):
        b = boxes[e]
        i = e - starts[b]
        pc = shape.parametric_center()
        x = tack.vec3(0.0, 0.0, 0.0)
        for m in range(shape.NUM_POINTS):
            a0 = i + ((m ^ (m >> 1)) & 1)
            a1 = i + ((m >> 1) & 1) if d > 1 else 0 * i
            a2 = i + ((m >> 2) & 1) if d > 2 else 0 * i
            x += shape.shape_function(m, pc) * points.get_box_ijk(b, [a0, a1, a2])
        out[e] = x


def _grown_images(boxes, lows, extents, d, dtype, device):
    """The images of this rank's boxes (``(level, box)``, their lower corners in their
    levels ``lows``) grown to ``extents`` (``(n, 2, 3)``), as
    ``amr.box_set(layers=n)`` makes them (`amr_ghosts.amr_ghost_box_set`): a
    ``_BoxSetPoints`` and each grown box's cells along each axis."""
    from tack.dataset.box_set import _BoxSetPoints, _bucket_shift, _buckets

    rows, cells = [], []
    for (_, box), own, ext in zip(boxes, lows.tolist(), extents):
        c = box.geometry.values
        low, high = ext.tolist()
        origin = [o - (own[a] - low[a]) * c._spacing[a] if a < d else o - 0.0
                  for a, o in enumerate(c._origin)]
        dims = [high[a] - low[a] + 1 if a < d else 1 for a in range(3)]
        rows.append((*origin, *c._spacing, *dims))
        cells.append([max(n - 1, 1) if a < d else 1 for a, n in enumerate(dims)])
    rows = np.asarray(rows, np.float64).reshape(-1, 9)
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    live = np.arange(3) < d
    points = np.prod(np.where(live, cells + 1, 1), axis=1)
    starts = np.concatenate([[0], np.cumsum(points)]).astype(np.int64)
    shift = _bucket_shift(starts)
    with device:
        positions = _BoxSetPoints(
            tack.array(starts, tack.i64),
            tack.array(rows[:, 0:3].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 3:6].reshape(-1).astype(dtype.numpy_dtype), dtype),
            tack.array(rows[:, 6:9].reshape(-1).astype(np.int64), tack.i64),
            tack.array(_buckets(starts, shift), tack.i64), shift, dtype)
    return positions, cells


def _centre_tables(positions, cells, d, dtype, device):
    """Each grown box's cell centres' components along each axis (`_centres_along`):
    one table, box ``b``'s from ``cstart[b]``, as many entries as its longest axis
    has cells."""
    from tack.dataset import shapes

    longest = cells.max(axis=1) if len(cells) else np.zeros(0, np.int64)
    cstart = np.concatenate([[0], np.cumsum(longest)]).astype(np.int64)
    boxes = np.repeat(np.arange(len(cells), dtype=np.int64), longest)
    shape = (shapes.Hexahedron() if d == 3 else shapes.Quad() if d == 2 else shapes.Line())
    with device:
        out = tack.empty((max(int(cstart[-1]), 1),), tack.vec3(dtype))
        if cstart[-1]:
            _centres_along(positions, shape, d, tack.array(cstart, tack.i64),
                           tack.array(boxes, tack.i64), out[:int(cstart[-1])])
        return out, tack.array(cstart, tack.i64)


def _hierarchy_reading(amr, own, name, kind, layers, dtype):
    """The stencils' view of the box set ``own``'s field ``name`` (its ``kind``), each
    box grown by ``layers`` ghost layers, read in place (`_InPlace`), one a
    component; collective (the neighbours' halo, `_neighbours.neighbours`)."""
    from tack.dataset._neighbours import components, neighbours
    from tack.dataset.box_set import _bucket_shift, _buckets

    points = kind == "points"
    field = _field(own, name)
    marks = None if own.ghosts is None else own.ghosts.points if points else own.ghosts.cells
    if marks is None:
        with own.device:
            marks = tack.zeros((max(own.num_points if points else own.num_cells, 1),), tack.u8)
    reading = neighbours(amr, own, name, marks, kind, layers)
    d = amr.dimension
    live = np.arange(3) < d
    extra = 1 if points else 0
    boxes = list(amr)
    lo = np.asarray(own.topology.box_lo, np.int64).reshape(-1, 3)
    own_dims = np.where(live, np.asarray(own.topology.box_cells).reshape(-1, 3) + extra,
                        1).astype(np.int64)
    ext = reading.extent
    grown_dims = np.where(live, ext[:, 1] - ext[:, 0] + extra, 1).astype(np.int64)
    offset = lo - ext[:, 0]
    offset[:, d:] = 0
    starts = np.concatenate([[0], np.cumsum(np.prod(own_dims, axis=1))]).astype(np.int64)
    masked = (reading.open | reading.any_hidden).astype(np.int64)
    device = own.device
    positions, cells = _grown_images(boxes, lo, ext, d, dtype, device)
    if points:
        with device:
            centres, cstart = tack.zeros((1,), tack.vec3(dtype)), tack.zeros((1,), tack.i64)
    else:
        centres, cstart = _centre_tables(positions, cells, d, dtype, device)

    def i64(a):
        a = np.ascontiguousarray(np.asarray(a, np.int64).reshape(-1))
        return tack.array(a if len(a) else np.zeros(1, np.int64), tack.i64)

    shift = _bucket_shift(starts)
    cast = _to_f64 if dtype == tack.f64 else _to_f32
    width = width_of(field.values) or 1
    with device:
        common = (i64(ext[:, 0]), i64(reading.gid), i64(reading.faces), cast, d, i64(starts),
                  i64(_buckets(starts, shift)), shift, i64(own_dims), i64(grown_dims),
                  i64(offset), i64(masked), positions, centres, cstart, points)
        return [_InPlace(reading.reader(values, vs, vo, comp), *common)
                for comp, (values, vs, vo) in enumerate(components(field.values))], width


def _in_windows(views, cap, dtype):
    """The boxes of ``views`` (`_hierarchy_reading`'s, one a component) a window at a
    time (`_windows_of`): for each and each component, the component, the
    `_InWindow` holding its values and marks, read through its view into the one
    scratch every window reuses, and the window's first own entry and their number."""
    from tack.dataset.box_set import _bucket_shift, _buckets

    boxes = views[0]
    own, grown, offset = (a.numpy().reshape(-1, 3) for a in (boxes.own, boxes.grown,
                                                             boxes.offset))
    windows = _windows_of(own, grown, offset, cap, boxes.d)
    gstart = np.concatenate([[0], np.cumsum(np.prod(grown, axis=1))]).astype(np.int64)
    shift = _bucket_shift(gstart)
    most = max(size for *_, size in windows)
    values = tack.empty((most,), dtype)
    marks = tack.empty((most if boxes.masked.numpy().any() else 1,), tack.u8)
    gfirst = tack.array(_buckets(gstart, shift), tack.i64)
    gstart = tack.array(gstart, tack.i64)
    window = _InWindow(values, marks, gstart, boxes.starts, boxes.first, boxes.shift, boxes.own,
                       boxes.grown, boxes.offset, boxes.masked, boxes.positions, boxes.centres,
                       boxes.cstart, boxes.points)
    for begin, count, base, size in windows:
        window.base = base
        for comp, view in enumerate(views):
            _fill_window(view, gstart, gfirst, shift, base, size, values, marks)
            yield comp, window, begin, count


def _of_hierarchy(amr, name, order, derivative):
    """``finite_differences`` of a hierarchy's field ``name``: each own point (cell) as
    its box grown by ``order // 2`` ghost cells (the centered stencils' reach, as
    ``ghost_cells`` grows it) alone gives it, the ghosts read where they are
    (`_InPlace`: the box's own entries, a sibling's, the coarser level's, through
    the hierarchy's neighbour reader), by the stencils themselves or, for all but
    order 2's gradient, into a window of the grown boxes that the stencils read
    (`_in_windows`); a field on the box set (``amr.box_set()``),
    which ``with_field`` puts on the boxes."""
    if not isinstance(name, str):
        raise TypeError("finite_differences of an AMRDataSet takes a field by name")
    own = amr.box_set([name])
    dtype = own.dtype
    field = _with_basis(own, _field(own, name))
    if not isinstance(field.space, (H1, Constant)) or (
            isinstance(field.space, H1) and field.space.order != 1):
        raise NotImplementedError(f"finite_differences of a field on {field.space!r}: point "
                                  "data (order 1) or cell data only")
    points = isinstance(field.space, H1)
    # A stencil is centered where a point has order // 2 others on each side: that
    # many ghost cells give every own point its centered stencil across box faces.
    # (The edge stencils, which reach further, are for the domain's edges, which
    # have no ghost cells.)
    where, width = _hierarchy_reading(amr, own, name, "points" if points else "cells",
                                      order // 2, dtype)
    per = 3 if derivative == 1 else 9
    n = own.num_points if points else own.num_cells
    out = tack.empty((n,), tack.vec(per * width, dtype))
    unit = units.derived(units.delta(field.unit), (own.unit, -derivative))
    space = Values(own, "points" if points else "cells")
    if not n:
        return Field(space, out, unit)
    starts1, lengths1, weights1, cap1, span1 = _table(order, 1, dtype)
    target = out._scalar_view()
    nan = float("nan")
    with own.device:
        if derivative == 2:
            starts2, lengths2, weights2, cap2, span2 = _table(order, 2, dtype)
        if (order, derivative) in _READ_IN_PLACE:
            parts = [(comp, view, 0, n) for comp, view in enumerate(where)]
        else:
            parts = _in_windows(where, cap1 if derivative == 1 else cap2, dtype)
        for comp, grid, begin, count in parts:
            if derivative == 1:
                _box_gradient(grid, width, comp, nan, cap1, starts1, lengths1, weights1, span1,
                              begin, count, target)
            else:
                _box_hessian(grid, width, comp, nan, cap1, starts1, lengths1, weights1, span1,
                             cap2, starts2, lengths2, weights2, span2, begin, count, target)
    return Field(space, out, unit)


def _grid(data, field):
    """Where ``field``'s values lie on ``data``'s structured grid: ``(sizes,
    positions, space)``, the sizes padded to three with ones."""
    topology = data.topology
    dims = tuple(topology.point_dims) + (1,) * (3 - len(topology.point_dims))
    if isinstance(field.space, H1):
        if field.space.order != 1:
            raise NotImplementedError(f"finite_differences of a field on {field.space!r}: "
                                      "point data (order 1) or cell data only")
        return dims, data.geometry.values, Values(data, "points")
    from tack.dataset.algorithms.cell_centers import cell_centers

    centers = cell_centers(data).values
    return tuple(max(n - 1, 1) for n in dims), centers, Values(data, "cells")


def _hidden(data, field):
    """The marks that hide values from the differences, the bit that does, and
    whether any value is hidden: hidden points for point data, hidden cells for cell
    data, as VTK's vtkGradientFilter reads them."""
    ghosts = data.ghosts
    point_data = isinstance(field.space, H1)
    bit = Ghosts.HIDDENPOINT if point_data else Ghosts.HIDDENCELL
    marks = None if ghosts is None else ghosts.points if point_data else ghosts.cells
    if not _has(marks, bit):
        return tack.zeros((1,), tack.u8), bit, 0
    return marks, bit, 1


@on_inputs_device
def finite_differences(data, field, order=2, derivative=1):
    """Computes a field's gradient or second derivatives on a structured grid by finite differences.

    Each is taken by finite differences along the grid's index axes, of the
    field and of the positions alike, and turned to world axes by the inverse
    of the positions' derivatives, so one rule serves images, rectilinear and
    curvilinear grids; cell data is differenced over the cells' centers. On a
    smooth field the error falls as the spacing to the power ``order``. At
    order 2 the edges take the narrowest stencils, a first derivative from two
    points, as VTK's vtkGradientFilter does, so that the gradient is VTK's
    (and first order at the edges); orders 4 and 6 take one-sided stencils of
    their own order there. Mixed second derivatives take the derivative along
    one axis of the derivatives along the other.

    This differs from ``gradients(at="points")``, which averages each cell's
    derivative of the field's interpolant at the point: that is right for
    finite element data, these for data sampled on a grid.

    Of an ``AMRDataSet``, each own point (cell) is as its box grown by
    ``order // 2`` ghost cells, the centered stencils' reach, gives it
    (``ghost_cells``: the siblings' values or the coarser level's), so
    stencils cross box faces instead of turning one-sided there. The
    neighbours outside a box are read where they are, by the rules
    ``ghost_cells`` fills ghosts with, with no grown copy of the hierarchy
    (at most a few of its boxes grown at a time, in a small scratch); over
    MPI ranks, from a halo of the field. ``amr.with_field`` puts the
    result on the boxes.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        A structured grid: an image, a rectilinear or a curvilinear grid; or
        a hierarchy of image boxes.
    field : Field or str or tuple
        Point or cell data, scalar or vector, or its key; of an
        ``AMRDataSet``, its name.
    order : int, optional
        The differences' order of accuracy: 2 (three points along each axis;
        the default), 4 (five) or 6 (seven).
    derivative : int, optional
        1 for the gradient (the default), 2 for the second derivatives.

    Returns
    -------
    Field
        In the field's space; of an ``AMRDataSet``, a field on its box set
        (``amr.box_set()``). The gradient of a scalar is a 3-vector per point
        (or cell); of a vector of ``k`` components ``3k`` values,
        ``d(u_i)/d(x_j)`` at ``3 * i + j``, the layout of ``gradients``, so
        ``flow_quantities`` takes it. The second derivatives are ``9`` values
        per component, ``d2(u_i)/(d(x_j) d(x_k))`` at ``9 * i + 3 * j + k``:
        the Hessian, symmetric.

    Raises
    ------
    ValueError
        If ``order`` or ``derivative`` is none of its values.
    TypeError
        If ``data`` is not a structured grid, or the field of an
        ``AMRDataSet`` is not given by name.
    NotImplementedError
        If the field is not point or cell data.

    Notes
    -----
    Hidden points (``Ghosts.HIDDENPOINT``, for point data) and hidden cells
    (``HIDDENCELL``, for cell data) hold no values: they bound the stencils as
    the grid's edges do, so a point beside one takes a one-sided stencil and a
    point between two along an axis has no derivative along it, as in VTK;
    their own derivatives are NaN (VTK writes 0). Other marks hide nothing:
    ghost layers widen the stencils at a piece's boundary, and the cells of an
    AMR box that a finer level covers (``REFINEDCELL``) hold values and are
    differenced like the rest. An axis shorter than a stencil takes every
    point it has.

    On a curvilinear grid the second derivatives include the grid's curvature
    (the chain rule's second term), so they are those of the field in the
    world, not along the grid's lines. A grid of two dimensions (or one)
    gives derivatives in its plane (along its line). Where the positions'
    derivatives are singular the derivatives are zero, as VTK leaves them.
    """
    if order not in _ORDERS:
        raise ValueError(f"finite_differences' order is 2, 4 or 6, not {order!r}")
    if derivative not in (1, 2):
        raise ValueError(f"finite_differences' derivative is 1 or 2, not {derivative!r}")
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        return _of_hierarchy(data, field, order, derivative)
    if not isinstance(data.topology, StructuredTopology):
        raise TypeError("finite_differences takes a structured grid (an image, a rectilinear "
                        f"or a curvilinear grid), not {type(data.topology).__name__}")
    field = _with_basis(data, _field(data, field))
    if not isinstance(field.space, (H1, Constant)):
        raise NotImplementedError(f"finite_differences of a field on {field.space!r}: point "
                                  "data or cell data only")
    sizes, positions, space = _grid(data, field)
    width = width_of(field.values) or 1
    n = size_of(field.values)
    per = 3 if derivative == 1 else 9
    dtype = data.dtype
    out = tack.empty((n,), tack.vec(per * width, dtype))
    unit = units.derived(units.delta(field.unit), (data.unit, -derivative))
    if not n:
        return Field(space, out, unit)
    values = materialize(field.values)
    if isinstance(values, SoaArray):
        # Each component its own array: read it at stride 1.
        reads = [(c, 1, 0) for c in values.components]
    else:
        flat = values._scalar_view() if width_of(field.values) else values
        reads = [(flat, width, comp) for comp in range(width)]
    if arrays.dtype_of(field.values) != dtype:
        reads = [(v.astype(dtype), vs, vo) for v, vs, vo in reads]
    marks, bit, masked = _hidden(data, field)
    starts, lengths, weights, cap, span = _table(order, 1, dtype)
    nx, ny, nz = sizes
    target = out._scalar_view()
    nan = float("nan")
    if derivative == 2:
        starts2, lengths2, weights2, cap2, span2 = _table(order, 2, dtype)
    for comp, (flat, vs, vo) in enumerate(reads):
        grid = _Grid(flat, vs, vo, positions, marks, bit, masked, nx, ny)
        if derivative == 1:
            _gradient(grid, width, comp, nan, nx, ny, nz, cap, starts, lengths, weights, span,
                      n, target)
        else:
            _hessian(grid, width, comp, nan, nx, ny, nz, cap, starts, lengths, weights, span,
                     cap2, starts2, lengths2, weights2, span2, n, target)
    return Field(space, out, unit)
