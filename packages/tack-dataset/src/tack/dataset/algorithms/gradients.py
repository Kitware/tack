# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``gradients``: the gradient of ``field`` -- ``H1``, ``L2`` or ``Constant``, scalar or vector -- at each cell's parametric center (``at="cells"``) or at the points (``at="points"``: each cell's gradient at the point, averaged over the cells around it, as VTK's vtkGradientFilter and Viskores' point gradients do). On polyhedra, which have no reference element, each cell's gradient is Green–Gauss over its faces fanned from their points' means."""

import numpy as np

import tack
from tack import arrays
from tack.algorithms import exclusive_scan, segmented
from tack.arrays import materialize, width_of
from tack.dataset import shapes, units
from tack.dataset._structured_incidence import _LinkEntries
from tack.dataset.algorithms._common import _field, _vectors, _with_basis
from tack.dataset.algorithms._links import (
    _average_links,
    _cell_values_at_corners,
    _CellCorners,
    _EntryOwners,
    _handle,
    chained,
    corner_values,
    group_corners,
)
from tack.dataset.dataset import Field, for_each
from tack.dataset.spaces import H1, L2, Constant, Values
from tack.dataset.topology import corner_layout, polyhedral_corners
from tack.runtime.dispatch import on_inputs_device

__all__ = ['gradients', 'world_gradient', 'world_hessian', 'world_jet']


@tack.func
def world_gradient(cells, u, c, pc):
    """Gives a field's gradient in the world at a parametric position of a cell.

    It is from the field's basis by default (``_BasisGradient``), the
    gradient it was given (``Field(..., gradient=)``), or a space's own; for
    kernels that need a field's gradient where ``gradients`` does not put it.

    Parameters
    ----------
    cells : device class
        The cells' view, as a kernel over a dataset's cells receives it.
    u : device class
        The field's view.
    c : int
        The cell.
    pc : vec3
        The parametric position in the cell.

    Returns
    -------
    vec3 or vector
        The gradient.
    """
    return u.world_gradient(cells, c, pc)


@tack.func
def world_hessian(cells, u, c, pc):
    """Gives a field's world second derivatives at a parametric position of a solid cell.

    They are a symmetric 3x3 matrix, as the field's view gives them
    (``world_jet``). From the basis: by the chain rule through the geometry,
    the parametric Hessian less the geometry's curvature along the world
    gradient, taken to world axes on both sides by the inverse Jacobian;
    analytic on every shape at orders 1 and 2, and at any order on tensor
    shapes, simplices and wedges; zero on surfaces, lines and vertices; NaN
    for a field given only its gradient.

    Parameters
    ----------
    cells : device class
        The cells' view, as a kernel over a dataset's cells receives it.
    u : device class
        The field's view.
    c : int
        The cell.
    pc : vec3
        The parametric position in the cell.

    Returns
    -------
    mat3
        The Hessian.
    """
    _, _, h = world_jet(cells, u, c, pc)
    return h


@tack.func
def world_jet(cells, u, c, pc):
    """Gives a scalar field's value, world gradient and world Hessian in a cell.

    They come from one pass over the cell's values where the view can: what a
    kernel needing several of them reads once. The gradient is
    ``world_gradient``'s, and the Hessian ``world_hessian``'s.

    Parameters
    ----------
    cells : device class
        The cells' view, as a kernel over a dataset's cells receives it.
    u : device class
        The field's view.
    c : int
        The cell.
    pc : vec3
        The parametric position in the cell.

    Returns
    -------
    tuple
        ``(value, gradient, hessian)``.
    """
    return u.world_jet(cells, c, pc)


@tack.func
def _in_plane(m, d):
    """The world vector in the plane of `m`'s first two columns whose dots with them
    are `d[0]` and `d[1]`."""
    a = tack.vec3(m[0, 0], m[1, 0], m[2, 0])
    b = tack.vec3(m[0, 1], m[1, 1], m[2, 1])
    aa = a.dot(a)
    ab = a.dot(b)
    bb = b.dot(b)
    det = aa * bb - ab * ab
    return ((bb * d[0] - ab * d[1]) * a + (aa * d[1] - ab * d[0]) * b) / det


class _BasisGradient:
    """A field view's world gradient from its basis: on every field view with a
    ``parametric_gradient`` and no other source (``_derivative_mixins``)."""

    @tack.func
    def world_gradient(self, cells, c, pc):
        # d(u)/d(x) from d(u)/d(pc), through the geometry's Jacobian J. A solid's is
        # J^-T d(u)/d(pc). A 2D cell's lies in its tangent plane, spanned by J's
        # columns a and b: g = alpha a + beta b with g . a and g . b the parametric
        # derivatives, VTK's and Viskores' in-plane gradient (no area: NaN, as a
        # solid of no volume). Lines and vertices: zero.
        g = tack.vec3(0.0, 0.0, 0.0)
        if cells.DIMENSION == 3:
            g = cells.geometry_jacobian(c, pc).inverse().transpose() @ self.parametric_gradient(c, pc)
        elif cells.DIMENSION == 2:
            g = _in_plane(cells.geometry_jacobian(c, pc), self.parametric_gradient(c, pc))
        return g


class _BasisJet:
    """A field view's value, world gradient and world Hessian from its basis, in one
    pass: on every field view with a ``parametric_jet``."""

    @tack.func
    def world_jet(self, cells, c, pc):
        v, pg, ph = self.parametric_jet(c, pc)
        g = tack.vec3(0.0, 0.0, 0.0)
        h = tack.mat3([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        if cells.DIMENSION == 3:
            inverse = cells.geometry_jacobian(c, pc).inverse()
            g = inverse.transpose() @ pg
            h = inverse.transpose() @ (ph - cells.geometry_curvature(c, pc, g)) @ inverse
        elif cells.DIMENSION == 2:
            g = _in_plane(cells.geometry_jacobian(c, pc), pg)
        return v, g, h


class _GivenGradient:
    """A field given its gradient (``Field(..., gradient=)``): ``world_gradient`` is that
    field's value at ``pc`` of cell ``c``, and ``world_jet`` pairs it with the field's
    value and a Hessian of NaN, which a gradient alone does not determine."""

    @tack.func
    def world_gradient(self, cells, c, pc):
        return self.given_gradient.value(c, pc)

    @tack.func
    def world_jet(self, cells, c, pc):
        n = self.no_hessian
        return (self.value(c, pc), self.given_gradient.value(c, pc),
                tack.mat3([n, n, n], [n, n, n], [n, n, n]))


@tack.kernel
def _gradients(cells, u, out):
    for c in cells:
        out[cells.entity_id(c)] = world_gradient(cells, u, c, cells.parametric_center())


@tack.kernel
def _row_gradients(cells, u0, u1, u2, out):
    # A 3-vector field's gradient at each cell's center, its components' (each read
    # in place, ``ExtractComponent``) as _gradients computes each, written once as
    # the nine values row by row.
    for c in cells:
        g0 = world_gradient(cells, u0, c, cells.parametric_center())
        g1 = world_gradient(cells, u1, c, cells.parametric_center())
        g2 = world_gradient(cells, u2, c, cells.parametric_center())
        out[cells.entity_id(c)] = [g0[0], g0[1], g0[2], g1[0], g1[1], g1[2], g2[0], g2[1],
                                   g2[2]]


@tack.kernel
def _node_gradients(cells, u, out):
    # The gradient at each of the cell's nodes of the target space; at a
    # pyramid's apex, where its Jacobian is singular, extrapolated from two
    # points just below it on the axis, as _corner_gradients does.
    for c in cells:
        for j in range(cells.node_count(c)):
            pc = cells.node_parametric_point(c, j)
            if cells.ID == shapes.PYRAMID and pc[2] > 0.999:
                ga = world_gradient(cells, u, c, tack.vec3(0.5, 0.5, 0.998))
                gb = world_gradient(cells, u, c, tack.vec3(0.5, 0.5, 0.996))
                out[cells.node_dof(c, j)] = 2.0 * ga - gb
            else:
                out[cells.node_dof(c, j)] = world_gradient(cells, u, c, pc)


#: A corner whose scaled Jacobian (the determinant over its columns' lengths) is
#: within this of 0 is flat, two of the cell's faces meeting there in one plane,
#: whatever rounding left of the 0 -- in f32, positions of size 6 round a cell of
#: size 1e-3 by 4e-4 of it, and AhmedML's flat corners came out at 1e-4 to 2e-4 --
#: its angle under a tenth of a degree; below its negative, the cell is tangled.
#: The same band applies to f64 data, where rounding is far smaller: a corner
#: within it is as good as flat, its gradient a thousand times the cell's and more.
_FLAT = tack.constant(1e-3)

#: A cell's Green-Gauss gradient is trusted while its signed volume is more than
#: this of the sum of its sub-tetrahedra's absolute volumes (1 for a cell that
#: does not fold). A folded cell's parts cancel as it turns inside out, and its
#: gradient grows as one over the fraction: on a hexahedron folded by one point
#: (`test_gradients._tangled`), the largest point gradient was 7 at 0.11, 21 at
#: 0.04 and 612 at 0.002.
_THIN = tack.constant(0.1)


@tack.func
def _scaled(m):
    """A solid's Jacobian ``m``, scaled: its determinant over the product of its
    columns' lengths (at a hexahedron's corner, its three edges there), 1 for a
    right angle, 0 flat, negative folded; 0 for a column of no length."""
    a = tack.vec3(m[0, 0], m[1, 0], m[2, 0])
    b = tack.vec3(m[0, 1], m[1, 1], m[2, 1])
    d = tack.vec3(m[0, 2], m[1, 2], m[2, 2])
    lengths = a.norm() * b.norm() * d.norm()
    scaled = lengths - lengths
    if lengths > 0.0:
        scaled = m.determinant() / lengths
    return scaled


@tack.func
def _corner_kind(cells, c, pc):
    """``(singular, folded)`` where the geometry's Jacobian at parametric `pc` of cell
    `c` is: singular 1 where it has no inverse -- a solid's flat (its scaled
    Jacobian within ``_FLAT`` of 0), a 2D cell's in-plane determinant
    (`_in_plane`'s) exactly 0 -- and folded 1 where a solid's is below ``-_FLAT``
    (a tetrahedron, whose Jacobian is one, never: inside out is ``orient``'s)."""
    m = cells.geometry_jacobian(c, pc)
    s = 0
    folded = 0
    if cells.DIMENSION == 3:
        scaled = _scaled(m)
        if abs(scaled) <= _FLAT:
            s = 1
        elif scaled < -_FLAT and cells.ID != shapes.TETRA:
            folded = 1
    elif cells.DIMENSION == 2:
        a = tack.vec3(m[0, 0], m[1, 0], m[2, 0])
        b = tack.vec3(m[0, 1], m[1, 1], m[2, 1])
        aa = a.dot(a)
        ab = a.dot(b)
        bb = b.dot(b)
        if aa * bb - ab * ab == 0.0:
            s = 1
    return s, folded


@tack.func
def _shape_green_gauss(cells, u, c):
    """A solid cell's gradient as a polyhedron's (``_polyhedral_gradients``): Green-Gauss
    over its faces from the shape's tables, each fanned from its points' mean, so a
    linear field's is exact, without the map's Jacobian. Positions and values from
    the cell's first corner. Faces wound all outward or all inward give the same
    gradient, the volume's sign cancelling. Also whether it is trusted: 1 where its
    signed volume is more than ``_THIN`` of its sub-tetrahedra's absolute volumes
    (each fan triangle's with the first corner)."""
    origin = cells.corner_position(c, 0)
    u0 = u.corner_value(c, 0)
    six = origin[0] - origin[0]
    whole = six
    total = origin - origin
    for k in range(cells.NUM_FACES):
        size = cells.face_num_points(k)
        first = cells.corner_position(c, cells.face_corner(k, 0)) - origin
        u_first = u.corner_value(c, cells.face_corner(k, 0)) - u0
        a = first
        ua = u_first
        points = first
        values = u_first
        newell = origin - origin
        spun = origin - origin
        along = origin - origin
        for j in range(1, size + 1):
            b = first
            ub = u_first
            if j < size:
                b = cells.corner_position(c, cells.face_corner(k, j)) - origin
                ub = u.corner_value(c, cells.face_corner(k, j)) - u0
                points += b
                values += ub
            n = a.cross(b)
            both = ua + ub
            newell += n
            spun += n * both
            along += (b - a) * both
            a = b
            ua = ub
        apex = points / size
        six += apex.dot(newell)
        total += spun + along.cross(apex) + newell * (values / size)
        # The sub-tetrahedra over this face, apex . (a x b) each, again.
        a = first
        for j in range(1, size + 1):
            b = first
            if j < size:
                b = cells.corner_position(c, cells.face_corner(k, j)) - origin
            whole += abs(apex.dot(a.cross(b)))
            a = b
    trusted = 1 if abs(six) > _THIN * whole else 0
    return total / six, trusted


#: A hexahedron's vertex ``j``'s neighbours along r, s and t (``3 j`` to ``3 j + 2``), in
#: VTK's order of its corners, and the sign taking each edge from r (s, t) = 0 to 1.
_HEXAHEDRON_NEXT = tack.constant((1, 3, 4, 0, 2, 5, 3, 1, 6, 2, 0, 7,
                                  5, 7, 0, 4, 6, 1, 7, 5, 2, 6, 4, 3), tack.i32)
_HEXAHEDRON_SIGN = tack.constant((1, 1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1,
                                  1, 1, -1, -1, 1, -1, -1, -1, -1, 1, -1, -1), tack.i32)


@tack.func
def _hexahedron_corner(cells, u, c, j):
    """A straight hexahedron's Jacobian at its vertex ``j`` and an order-1 field's
    parametric gradient there: at a vertex only it and its three neighbours along the
    axes have a shape gradient (of 1), so the Jacobian's columns are those three
    edges and the gradient the values' differences along them -- what the
    trilinear map gives there, without evaluating its eight shape gradients. Returns
    the three edges (the Jacobian's columns) and the gradient."""
    x = cells.corner_position(c, j)
    v = u.corner_value(c, j)
    a = _HEXAHEDRON_NEXT[3 * j]
    b = _HEXAHEDRON_NEXT[3 * j + 1]
    d = _HEXAHEDRON_NEXT[3 * j + 2]
    sa = tack.f32(_HEXAHEDRON_SIGN[3 * j])
    sb = tack.f32(_HEXAHEDRON_SIGN[3 * j + 1])
    sd = tack.f32(_HEXAHEDRON_SIGN[3 * j + 2])
    ea = (cells.corner_position(c, a) - x) * sa
    eb = (cells.corner_position(c, b) - x) * sb
    ed = (cells.corner_position(c, d) - x) * sd
    g = tack.vec3((u.corner_value(c, a) - v) * sa, (u.corner_value(c, b) - v) * sb,
                  (u.corner_value(c, d) - v) * sd)
    return ea, eb, ed, g


@tack.func
def _edges_frame(ea, eb, ed):
    """For a Jacobian of columns ``ea``, ``eb``, ``ed``: the cross products that make
    its inverse transpose -- J^-T g = (g0 (eb x ed) + g1 (ed x ea) + g2 (ea x eb)) / det
    -- its determinant, and its scaled Jacobian (``_scaled``'s), without inverting
    a matrix."""
    bc = eb.cross(ed)
    ca = ed.cross(ea)
    ab = ea.cross(eb)
    det = ea.dot(bc)
    lengths = ea.norm() * eb.norm() * ed.norm()
    scaled = lengths - lengths
    if lengths > 0.0:
        scaled = det / lengths
    return bc, ca, ab, det, scaled


@tack.func
def _hexahedron_corner_rows(cells, u, c, j):
    """``_hexahedron_corner`` for a 3-vector field: the edges, and the field's
    differences along them (each a 3-vector, one component a component)."""
    x = cells.corner_position(c, j)
    v = u.corner_value(c, j)
    a = _HEXAHEDRON_NEXT[3 * j]
    b = _HEXAHEDRON_NEXT[3 * j + 1]
    d = _HEXAHEDRON_NEXT[3 * j + 2]
    sa = tack.f32(_HEXAHEDRON_SIGN[3 * j])
    sb = tack.f32(_HEXAHEDRON_SIGN[3 * j + 1])
    sd = tack.f32(_HEXAHEDRON_SIGN[3 * j + 2])
    ea = (cells.corner_position(c, a) - x) * sa
    eb = (cells.corner_position(c, b) - x) * sb
    ed = (cells.corner_position(c, d) - x) * sd
    da = (u.corner_value(c, a) - v) * sa
    db = (u.corner_value(c, b) - v) * sb
    dd = (u.corner_value(c, d) - v) * sd
    return ea, eb, ed, da, db, dd


@tack.func
def _green_gauss_trusted(cells, c):
    """A 3-vector field's trust test on straight hexahedra, from the geometry: 1 where
    the cell's signed volume, summed by sub-tetrahedron, is more than ``_THIN`` of
    their absolute volumes (``_shape_green_gauss_trusted`` sums it by face, which
    may round otherwise)."""
    origin = cells.corner_position(c, 0)
    six = origin[0] - origin[0]
    whole = six
    for k in range(cells.NUM_FACES):
        size = cells.face_num_points(k)
        first = cells.corner_position(c, cells.face_corner(k, 0)) - origin
        points = first
        for j in range(1, size):
            points += cells.corner_position(c, cells.face_corner(k, j)) - origin
        apex = points / size
        a = first
        for j in range(1, size + 1):
            b = first
            if j < size:
                b = cells.corner_position(c, cells.face_corner(k, j)) - origin
            six += apex.dot(a.cross(b))
            whole += abs(apex.dot(a.cross(b)))
            a = b
    return 1 if abs(six) > _THIN * whole else 0


@tack.func
def _shape_green_gauss_trusted(cells, c):
    """``_shape_green_gauss``'s trust test alone, from the geometry: its sums of the
    signed volume (by faces' Newell vectors) and of the sub-tetrahedra's absolute
    volumes, the same bits, without a field."""
    origin = cells.corner_position(c, 0)
    six = origin[0] - origin[0]
    whole = six
    for k in range(cells.NUM_FACES):
        size = cells.face_num_points(k)
        first = cells.corner_position(c, cells.face_corner(k, 0)) - origin
        a = first
        points = first
        newell = origin - origin
        for j in range(1, size + 1):
            b = first
            if j < size:
                b = cells.corner_position(c, cells.face_corner(k, j)) - origin
                points += b
            newell += a.cross(b)
            a = b
        apex = points / size
        six += apex.dot(newell)
        a = first
        for j in range(1, size + 1):
            b = first
            if j < size:
                b = cells.corner_position(c, cells.face_corner(k, j)) - origin
            whole += abs(apex.dot(a.cross(b)))
            a = b
    return 1 if abs(six) > _THIN * whole else 0


@tack.func
def _green_gauss_rows(cells, u, c):
    """``_shape_green_gauss``'s gradient of each component of a 3-vector field, in one
    walk over the faces: each component's sums are its own, the same bits."""
    origin = cells.corner_position(c, 0)
    u0 = u.corner_value(c, 0)
    six = origin[0] - origin[0]
    t0 = origin - origin
    t1 = t0
    t2 = t0
    for f in range(cells.NUM_FACES):
        size = cells.face_num_points(f)
        first = cells.corner_position(c, cells.face_corner(f, 0)) - origin
        u_first = u.corner_value(c, cells.face_corner(f, 0))
        f0 = u_first[0] - u0[0]
        f1 = u_first[1] - u0[1]
        f2 = u_first[2] - u0[2]
        a = first
        a0 = f0
        a1 = f1
        a2 = f2
        points = first
        v0 = f0
        v1 = f1
        v2 = f2
        newell = origin - origin
        s0 = newell
        s1 = newell
        s2 = newell
        l0 = newell
        l1 = newell
        l2 = newell
        for j in range(1, size + 1):
            b = first
            b0 = f0
            b1 = f1
            b2 = f2
            if j < size:
                b = cells.corner_position(c, cells.face_corner(f, j)) - origin
                ub = u.corner_value(c, cells.face_corner(f, j))
                b0 = ub[0] - u0[0]
                b1 = ub[1] - u0[1]
                b2 = ub[2] - u0[2]
                points += b
                v0 += b0
                v1 += b1
                v2 += b2
            n = a.cross(b)
            both0 = a0 + b0
            both1 = a1 + b1
            both2 = a2 + b2
            newell += n
            s0 += n * both0
            s1 += n * both1
            s2 += n * both2
            l0 += (b - a) * both0
            l1 += (b - a) * both1
            l2 += (b - a) * both2
            a = b
            a0 = b0
            a1 = b1
            a2 = b2
        apex = points / size
        six += apex.dot(newell)
        t0 += s0 + l0.cross(apex) + newell * (v0 / size)
        t1 += s1 + l1.cross(apex) + newell * (v1 / size)
        t2 += s2 + l2.cross(apex) + newell * (v2 / size)
    return t0 / six, t1 / six, t2 / six


@tack.func
def _hexahedron_edges(cells, c, j):
    """``_hexahedron_corner``'s edges alone, the Jacobian's columns at vertex ``j``."""
    x = cells.corner_position(c, j)
    a = _HEXAHEDRON_NEXT[3 * j]
    b = _HEXAHEDRON_NEXT[3 * j + 1]
    d = _HEXAHEDRON_NEXT[3 * j + 2]
    sa = tack.f32(_HEXAHEDRON_SIGN[3 * j])
    sb = tack.f32(_HEXAHEDRON_SIGN[3 * j + 1])
    sd = tack.f32(_HEXAHEDRON_SIGN[3 * j + 2])
    ea = (cells.corner_position(c, a) - x) * sa
    eb = (cells.corner_position(c, b) - x) * sb
    ed = (cells.corner_position(c, d) - x) * sd
    return ea, eb, ed


@tack.kernel
def _corner_gradients(cells, u, start, edges, out, singular):
    # ``edges`` 1: a straight hexahedron's order-1 field, its corners' Jacobians and
    # gradients from their edges (``_hexahedron_corner``), as the general path's are.
    # singular, per corner: 0 a gradient; 1 none, left out of the point's mean; 2
    # left out too, but its cell's Green-Gauss gradient is in out, for a point all
    # of whose corners are left out (_without_singular); 3 folded, settled below.
    for c in cells:
        first = start + cells.index(c) * cells.NUM_POINTS
        # Tangled: the map folds over (a corner's scaled Jacobian below -_FLAT), so
        # its inverse, which the corner gradients take, is wrong near the fold and
        # unbounded at it. The cell's gradient is then its own as a polyhedron's,
        # at every corner, unless the cell is nearly as much inside out as not
        # (_THIN), where that grows without bound too: then a corner whose map does
        # not fold keeps its own, and the folded ones are left out.
        tangled = 0
        flats = 0
        for j in range(cells.NUM_POINTS):
            singular[first + j] = 0
            if cells.ID == shapes.PYRAMID and j == 4:
                # The Jacobian is singular at a pyramid's apex. Extrapolate from
                # two points just below it on the axis, as vtkPyramid does.
                ga = world_gradient(cells, u, c, tack.vec3(0.5, 0.5, 0.998))
                gb = world_gradient(cells, u, c, tack.vec3(0.5, 0.5, 0.996))
                out[first + j] = 2.0 * ga - gb
            elif edges == 1:
                ea, eb, ed, pg = _hexahedron_corner(cells, u, c, j)
                bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
                if scaled < -_FLAT:
                    tangled = 1
                    singular[first + j] = 3          # folded: settled below
                if abs(scaled) <= _FLAT:
                    out[first + j] = tack.vec3(0.0, 0.0, 0.0)
                    singular[first + j] = 1
                    flats = 1
                else:
                    out[first + j] = (pg[0] * bc + pg[1] * ca + pg[2] * ab) / det
            else:
                pc = cells.parametric_point(j)
                flat, folded = _corner_kind(cells, c, pc)
                if folded == 1:
                    tangled = 1
                    singular[first + j] = 3          # folded: settled below
                if flat == 1:
                    # Singular at this corner too, where two of the cell's faces
                    # meet flat (a corner on a straight edge of a face), or all but
                    # by rounding (AhmedML's hexahedra, which gave gradients to
                    # 1e9): its gradient grows without bound toward the corner and
                    # has no value there, so the cell is left out of the point's
                    # average.
                    out[first + j] = tack.vec3(0.0, 0.0, 0.0)
                    singular[first + j] = 1
                    flats = 1
                else:
                    out[first + j] = world_gradient(cells, u, c, pc)
        if cells.DIMENSION == 3 and (tangled == 1 or flats == 1):
            g, trusted = _shape_green_gauss(cells, u, c)
            for j in range(cells.NUM_POINTS):
                kind = singular[first + j]
                if tangled == 1 and trusted == 1:
                    out[first + j] = g
                    singular[first + j] = 0
                elif kind == 3:
                    out[first + j] = tack.vec3(0.0, 0.0, 0.0)
                    singular[first + j] = 1
                elif kind == 1 and trusted == 1:
                    # A flat corner keeps the cell's Green-Gauss gradient, which is
                    # bounded there, for a point with no other gradient.
                    out[first + j] = g
                    singular[first + j] = 2


def _by_edges(data, field, group):
    """1 where ``_corner_gradients`` takes a group's corners from their edges: straight
    hexahedra (an order-1 geometry) and a field of their corners' values (order-1
    point data) with its basis' gradient; else 0."""
    geometry = data.geometry.space
    space = field.space
    return int(group.shape is shapes.Hexahedron and field.gradient is None
               and isinstance(geometry, H1) and geometry.order == 1
               and isinstance(space, H1) and space.order == 1
               and space.dofs is None and space.basis is None)


@tack.kernel
def _without_singular(offsets, entries, singular, corners, out, nan):
    # A point's mean over its corners that have a gradient (singular 0); where none
    # has, over those left out with their cell's Green-Gauss gradient (2); NaN where
    # there is neither.
    for p in range(out.shape[0]):
        left_out = 0
        for k in range(offsets[p], offsets[p + 1]):
            if singular[entries[k]] != 0:
                left_out += 1
        if left_out > 0:
            total = out[p] - out[p]          # in the gradients' own type: Metal has no f64
            kept = 0
            for k in range(offsets[p], offsets[p + 1]):
                if singular[entries[k]] == 0:
                    total += corners[entries[k]]
                    kept += 1
            if kept == 0:
                for k in range(offsets[p], offsets[p + 1]):
                    if singular[entries[k]] == 2:
                        total += corners[entries[k]]
                        kept += 1
            if kept == 0:
                out[p] = total * nan             # of any width: 3 or 9 components
            else:
                out[p] = total / kept


# ── Corner gradients where the point links read them (D5) ───────────
#
# The gradients at the points are their cells' gradients at each corner, averaged
# over each point's cells. The corners' gradients are computed where the average
# reads them -- an implicit array of them, `_CornerValues`, indexed by the
# (cell, corner) entries of `corner_layout` -- rather than stored, a corner's 3 or 9
# values (9.3 GB on a 320^3 image), and summed in the point links' order, by
# `reduce_links`, so each point's mean is the same bits as the stored corners'. A
# corner's gradient depends on its cell as a whole where the cell folds over or has
# a flat corner (`_corner_gradients`' settling), so one pass over the cells first
# records that, a byte a cell (`_cell_flags`); a cell with neither, all but every
# cell, is read for the corner alone.

#: `_cell_flags`' bits: the cell folds over at a corner; it has a flat corner; its
#: Green-Gauss gradient is trusted (only where one of the others is set).
_TANGLED = tack.constant(1, tack.i32)
_FLATS = tack.constant(2, tack.i32)
_TRUSTED = tack.constant(4, tack.i32)


@tack.device_class
class _FromEdges:
    """A straight hexahedron's corners' kinds, from their edges (``_corner_gradients``'
    ``edges`` 1), for `_cell_flags`: ``(flat, folded)``."""

    @tack.func
    def kind(self, cells, c, j):
        ea, eb, ed = _hexahedron_edges(cells, c, j)
        bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
        return (1 if abs(scaled) <= _FLAT else 0), (1 if scaled < -_FLAT else 0)


@tack.device_class
class _FromJacobian:
    """A cell's corners' kinds from its geometry's Jacobian there (``_corner_kind``)."""

    @tack.func
    def kind(self, cells, c, j):
        return _corner_kind(cells, c, cells.parametric_point(j))


@tack.device_class
class _TrustedByFaces:
    """Whether a solid's Green-Gauss gradient is trusted, for `_cell_trusted`, as
    ``_shape_green_gauss`` finds it."""

    @tack.func
    def trusted(self, cells, c):
        return _shape_green_gauss_trusted(cells, c)


@tack.device_class
class _TrustedByParts:
    """As `_TrustedByFaces`, by ``_green_gauss_trusted``: a 3-vector field's on straight
    hexahedra."""

    @tack.func
    def trusted(self, cells, c):
        return _green_gauss_trusted(cells, c)


@tack.kernel
def _cell_flags(cells, way, flags):
    # Each cell's corners' kinds as _corner_gradients finds them (a pyramid's apex has
    # none).
    for c in cells:
        tangled = 0
        flats = 0
        for j in range(cells.NUM_POINTS):
            if cells.ID != shapes.PYRAMID or j != 4:
                flat, folded = way.kind(cells, c, j)
                if folded == 1:
                    tangled = 1
                if flat == 1:
                    flats = 1
        flags[cells.entity_id(c)] = tack.u8(tangled * _TANGLED + flats * _FLATS)


@tack.kernel
def _cell_trusted(cells, way, flags):
    # Where a solid's corner is flat or folded, whether its Green-Gauss gradient is
    # trusted: a pass of its own, over the shapes with such a cell only, since most
    # meshes have none and need not compile it.
    for c in cells:
        f = tack.i32(flags[cells.entity_id(c)])
        if f != 0:
            flags[cells.entity_id(c)] = tack.u8(f + way.trusted(cells, c) * _TRUSTED)


#: Cells a thread of `_count_flags` counts.
_FLAG_BLOCK = 256


@tack.kernel
def _count_flags(flags, size, block, blocks, slot, counts):
    # The cells with a flag, added (modulo 2^32) to counts[slot].
    for b in range(blocks):
        lo = tack.i64(b) * block
        n = 0
        for c in range(lo, min(lo + block, tack.i64(size))):
            if flags[c] != 0:
                n += 1
        if n > 0:
            tack.atomic_add(counts, slot, n)


def _flag_groups(checks, groups, flags):
    """Writes the cells' flags of each of ``checks``, ``(k, view, edges, by_parts)`` for
    ``groups[k]`` (``by_parts``, `_TrustedByParts`), and gives the ``k`` of those with a
    flagged cell. Counted after each group, its own the rise since the last, and read
    once, after them all: a read a group waited for the device a group."""
    if len(groups) > 1 or not groups[0].shape.REFERENCE:
        flags.fill(0)               # counted before every group has written its cells'
    size = flags.shape[0]
    counts = tack.zeros((len(checks),), tack.i32)
    for slot, (k, view, edges, _) in enumerate(checks):
        _cell_flags(view, _FromEdges() if edges else _FromJacobian(), flags)
        _count_flags(flags, size, _FLAG_BLOCK, -(-size // _FLAG_BLOCK), slot, counts)
    flagged = set()
    before = 0
    for (k, view, _, by_parts), count in zip(checks, counts.numpy().tolist()):
        if count != before:
            flagged.add(k)
            if groups[k].shape.DIMENSION == 3:
                _cell_trusted(view, _TrustedByParts() if by_parts else _TrustedByFaces(), flags)
        before = count
    return flagged


#: A corner's gradient, from its cell's flags (`_corner_how`): its own; none (left
#: out, 0); its cell's Green-Gauss gradient, left out but for a point with no other
#: (`_without_singular`'s 2); its cell's Green-Gauss gradient, counted (a cell folded
#: over whose Green-Gauss gradient is trusted).
_OWN = tack.constant(0, tack.i32)
_NONE = tack.constant(1, tack.i32)
_SPARE = tack.constant(2, tack.i32)
_WHOLE = tack.constant(5, tack.i32)


@tack.func
def _singular(how):
    """`_corner_gradients`' singular code of a corner taken ``how``."""
    return 0 if how == _WHOLE else how


@tack.func
def _corner_how(cells, c, j, flags):
    """How corner ``j`` of cell ``c`` takes its gradient, as `_corner_gradients` settles
    it, from the cell's `_cell_flags`: a cell folded over whose Green-Gauss gradient is
    trusted takes it at every corner; a folded corner gives none; a flat one none,
    or its cell's Green-Gauss gradient to spare where that is trusted; else (a
    pyramid's apex too) its own. With no flag set, its own, and nothing to compute."""
    tangled = flags & _TANGLED
    trusted = flags & _TRUSTED
    how = _OWN
    if cells.DIMENSION == 3 and tangled != 0 and trusted != 0:
        how = _WHOLE
    elif (flags & (_TANGLED | _FLATS)) != 0 and (cells.ID != shapes.PYRAMID or j != 4):
        flat, folded = _corner_kind(cells, c, cells.parametric_point(j))
        if folded == 1:
            how = _NONE
        elif flat == 1:
            how = _NONE
            if cells.DIMENSION == 3 and trusted != 0:
                how = _SPARE
    return how


@tack.func
def _rows(g0, g1, g2):
    """Three gradients as the nine values of a 3-vector field's, row by row."""
    return [g0[0], g0[1], g0[2], g1[0], g1[1], g1[2], g2[0], g2[1], g2[2]]


@tack.func
def _edge_how(scaled, flags):
    """`_corner_how` of a straight hexahedron's corner of scaled Jacobian ``scaled``
    (`_edges_frame`'s)."""
    trusted = flags & _TRUSTED
    how = _OWN
    if (flags & _TANGLED) != 0 and trusted != 0:
        how = _WHOLE
    elif scaled < -_FLAT:
        how = _NONE
    elif abs(scaled) <= _FLAT:
        how = _NONE
        if trusted != 0:
            how = _SPARE
    return how


# A group's corners (`_links._GroupCorners`) take their gradients through mixins, each
# with only the code its shape and field run: a kernel lowers every branch it is
# given, those a class constant rules out too, so a pyramid's apex or a surface's
# tangent plane in every shape's code cost each kernel more than its own gradient.
# ``own(c, j)`` is a corner's own gradient, 3 values or 9; ``whole(c)`` its cell's
# Green-Gauss gradient; ``corner(c, j, flags)`` what the corner gives and its
# singular code, `_AsTheyAre`'s where no cell of the group has a flag.

class _SolidOwn:
    """A solid's (but a pyramid's) from the field's basis: `_BasisGradient`'s."""

    @tack.func
    def own(self, c, j):
        pc = self.cells.parametric_point(j)
        return (self.cells.geometry_jacobian(c, pc).inverse().transpose()
                @ self.u.parametric_gradient(c, pc))


class _SurfaceOwn:
    """A 2D cell's, in its plane, from the field's basis: `_BasisGradient`'s."""

    @tack.func
    def own(self, c, j):
        pc = self.cells.parametric_point(j)
        return _in_plane(self.cells.geometry_jacobian(c, pc),
                         self.u.parametric_gradient(c, pc))


class _AnyOwn:
    """Any field view's ``world_gradient`` (a field given its gradient, or a space with
    its own)."""

    @tack.func
    def own(self, c, j):
        return world_gradient(self.cells, self.u, c, self.cells.parametric_point(j))


class _PyramidOwn:
    """A pyramid's: at the apex, where its Jacobian is singular, extrapolated from two
    points just below it on the axis, as vtkPyramid does."""

    @tack.func
    def own(self, c, j):
        g = tack.vec3(0.0, 0.0, 0.0)
        if j == 4:
            ga = world_gradient(self.cells, self.u, c, tack.vec3(0.5, 0.5, 0.998))
            gb = world_gradient(self.cells, self.u, c, tack.vec3(0.5, 0.5, 0.996))
            g = 2.0 * ga - gb
        else:
            g = world_gradient(self.cells, self.u, c, self.cells.parametric_point(j))
        return g


class _EdgesOwn:
    """A straight hexahedron's, of an order-1 field, from its edges
    (``_hexahedron_corner``)."""

    @tack.func
    def own(self, c, j):
        ea, eb, ed, pg = _hexahedron_corner(self.cells, self.u, c, j)
        bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
        return (pg[0] * bc + pg[1] * ca + pg[2] * ab) / det


@tack.func
def _solid_rows(cells, u0, u1, u2, c, pc):
    """`_BasisGradient`'s gradient on a solid of three scalar fields' views, the
    geometry's Jacobian formed once: the same arithmetic, so the same bits, as each's
    own."""
    inverse = cells.geometry_jacobian(c, pc).inverse().transpose()
    return _rows(inverse @ u0.parametric_gradient(c, pc), inverse @ u1.parametric_gradient(c, pc),
                 inverse @ u2.parametric_gradient(c, pc))


class _SolidRows:
    """A 3-vector field's on a solid, each component's gradient as a scalar field's
    (``u0``, ``u1``, ``u2``)."""

    @tack.func
    def own(self, c, j):
        return _solid_rows(self.cells, self.u0, self.u1, self.u2, c,
                           self.cells.parametric_point(j))


class _SurfaceRows:
    """`_SolidRows` of a 2D cell, in its plane."""

    @tack.func
    def own(self, c, j):
        pc = self.cells.parametric_point(j)
        m = self.cells.geometry_jacobian(c, pc)
        g0 = _in_plane(m, self.u0.parametric_gradient(c, pc))
        g1 = _in_plane(m, self.u1.parametric_gradient(c, pc))
        g2 = _in_plane(m, self.u2.parametric_gradient(c, pc))
        return _rows(g0, g1, g2)


class _PyramidRows:
    """`_SolidRows` of a pyramid, its apex as `_PyramidOwn`'s."""

    @tack.func
    def own(self, c, j):
        g = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if j == 4:
            ga = _solid_rows(self.cells, self.u0, self.u1, self.u2, c,
                             tack.vec3(0.5, 0.5, 0.998))
            gb = _solid_rows(self.cells, self.u0, self.u1, self.u2, c,
                             tack.vec3(0.5, 0.5, 0.996))
            g = 2.0 * ga - gb
        else:
            g = _solid_rows(self.cells, self.u0, self.u1, self.u2, c,
                            self.cells.parametric_point(j))
        return g


class _EdgesRows:
    """`_EdgesOwn` of a 3-vector field, every component from one frame
    (``_edges_frame``): component i's gradient is (da_i (eb x ed) + db_i (ed x ea) +
    dd_i (ea x eb)) / det, row i."""

    @tack.func
    def own(self, c, j):
        ea, eb, ed, da, db, dd = _hexahedron_corner_rows(self.cells, self.u, c, j)
        bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
        g0 = (da[0] * bc + db[0] * ca + dd[0] * ab) / det
        g1 = (da[1] * bc + db[1] * ca + dd[1] * ab) / det
        g2 = (da[2] * bc + db[2] * ca + dd[2] * ab) / det
        return _rows(g0, g1, g2)


class _Whole:
    @tack.func
    def whole(self, c):
        g, trusted = _shape_green_gauss(self.cells, self.u, c)
        return g


class _WholeRows:
    @tack.func
    def whole(self, c):
        g0, g1, g2 = _green_gauss_rows(self.cells, self.u, c)
        return _rows(g0, g1, g2)


class _AsTheyAre:
    @tack.func
    def corner(self, c, j, flags):
        return self.own(c, j), 0


class _SettledSolid:
    """A solid's corners, settled by their cell's flags as `_corner_gradients` settles
    them (`_corner_how`)."""

    @tack.func
    def corner(self, c, j, flags):
        how = _corner_how(self.cells, c, j, flags)
        g = self.nothing()
        if how == _OWN:
            g = self.own(c, j)
        elif how != _NONE:
            g = self.whole(c)
        return g, _singular(how)


class _SettledEdges:
    """`_SettledSolid` of a straight hexahedron, a corner's kind from its edges
    (`_edge_how`)."""

    @tack.func
    def corner(self, c, j, flags):
        how = _OWN
        if flags != 0:
            ea, eb, ed = _hexahedron_edges(self.cells, c, j)
            bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
            how = _edge_how(scaled, flags)
        g = self.nothing()
        if how == _OWN:
            g = self.own(c, j)
        elif how != _NONE:
            g = self.whole(c)
        return g, _singular(how)


class _SettledSurface:
    """A 2D cell's corners: one of no area gives nothing (`_corner_how`)."""

    @tack.func
    def corner(self, c, j, flags):
        how = _corner_how(self.cells, c, j, flags)
        g = self.nothing()
        if how == _OWN:
            g = self.own(c, j)
        return g, _singular(how)


class _Three:
    @tack.func
    def nothing(self):
        return tack.vec3(0.0, 0.0, 0.0)


class _Nine:
    @tack.func
    def nothing(self):
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@tack.device_class
class _FlatCorners(_Three):
    """The corners of lines and vertices: a gradient of zero from the field's basis
    (`_BasisGradient`). One class whatever the shape."""

    @tack.func
    def settled(self, e):
        return self.nothing(), 0


@tack.device_class
class _FlatRows(_Nine):
    """`_FlatCorners` of a 3-vector field."""

    @tack.func
    def settled(self, e):
        return self.nothing(), 0


def _corner_mode(shape, basis, edges, size, checked):
    """The mixins of a group of ``shape``'s corners' gradients: ``size`` 3 or 9 values;
    ``basis``, whether the field's gradient is its basis' (`_BasisGradient`);
    ``edges``, `_by_edges`'; ``checked``, whether a cell of the group has a flag."""
    rows = size == 9
    if edges:
        own = _EdgesRows if rows else _EdgesOwn
    elif shape is shapes.Pyramid:
        own = _PyramidRows if rows else _PyramidOwn
    elif not basis:
        own = _AnyOwn
    elif shape.DIMENSION == 3:
        own = _SolidRows if rows else _SolidOwn
    else:
        own = _SurfaceRows if rows else _SurfaceOwn
    if not checked:
        return (own, _AsTheyAre)
    nothing = _Nine if rows else _Three
    if shape.DIMENSION == 2:
        return (own, _SettledSurface, nothing)
    return (own, _SettledEdges if edges else _SettledSolid, _WholeRows if rows else _Whole,
            nothing)


@tack.func
def _settled_mean(mean, total, kept, spare, spared, left_out, nan):
    """A point's gradient from its corners: their ``mean`` (``_average_links``'), or
    where ``left_out`` of them have none (`_without_singular`'s), the mean of the
    ``kept`` that have one, summed in ``total``; where none has, of the ``spared``
    with their cell's Green-Gauss gradient, summed in ``spare``; NaN where there is
    neither. ``total`` and ``spare`` are summed from 0, and ``mean - mean`` (0, or NaN
    for a mean that is not finite) added last: the bits of `_without_singular`, which
    starts from it, since a sum from +0 is never -0."""
    g = mean
    if left_out > 0:
        if kept == 0:
            total = spare
            kept = spared
        total = total + (mean - mean)
        if kept == 0:
            g = total * nan                  # of any width: 3 or 9 components
        else:
            g = total / kept
    return g


# On a mesh, one kernel a shape, run in turn over the shapes: a point's links are in
# increasing order of entry (``point_links``), so shape by shape, and each launch
# carries on the sum the ones before left in ``out``, the links' order and so the
# bits of one launch over every shape's corners. A mix of shapes then compiles only
# the shapes not seen before, where a kernel of the whole mix took seconds a mix
# (#782). What a mesh with a corner left out or a point of many links needs besides goes
# through the same compiled kernel again, over those points (`_settle_points`) or over
# the chunks of their links (`_add_long`). A large mesh's shapes are chained into one
# launch all the same (`_CHAINED`, `_mean_short`), which reads a point's links and its
# cells' points once, not once a shape, and settles its points itself.

#: Links from which a mesh's shapes are summed in one launch. A launch a shape took a
#: fifth to a third longer once compiled (12M cells of four shapes: 100 ms of 350 on 32
#: threads, 4 ms of 9 on an RTX 4060 Ti), one of the whole mix 2 s or more to compile.
_CHAINED = 1 << 22

#: What `_add_corners` sums: every corner's gradient; or those of one singular code,
#: 0 (a gradient) or 2 (to spare).
_EVERY = tack.constant(-1, tack.i32)


@tack.kernel
def _add_corners(starts, s0, stops, s1, n, points, entries, corners, first, end, opens, closes,
                 limit, which, out, marks, counts):
    # Adds to out[p] point p's corners in one shape's entries, [first, end), of its
    # links entries[starts[p + s0]:stops[p + s1]], in their order. `which` _EVERY: p
    # every point below n, its first link's gradient starting the sum; the first shape's
    # launch (`opens`) marks a point of more than `limit` links 1 for the chunks, which
    # sum it, and the last's (`closes`) divides by the links; marks 2 a point with a
    # corner left out. Else p the n `points`, summing the corners whose code is `which`,
    # and marks counts them.
    for r in range(n):
        p = tack.i64(r)
        if which != _EVERY:
            p = points[r]
        b = starts[p + s0]
        e = stops[p + s1]
        mark = marks[p]
        if opens == 1:
            mark = 0
            if e - b > limit:
                mark = 1
                tack.atomic_add(counts, 0, 1)
        if e > b and e - b <= limit:
            here = 0
            if entries[b] < end and entries[e - 1] >= first:
                here = 1
            if here == 1 or closes == 1:
                acc = out[p]
                left_out = 0
                taken = 0
                if here == 1:
                    for k in range(b, e):
                        i = entries[k]
                        if i >= first and i < end:
                            g, kind = corners.settled(i)
                            if kind != 0:
                                left_out = 1
                            if which == _EVERY and k == b:
                                acc = g
                            elif which == _EVERY or which == kind:
                                acc = acc + g
                                taken += 1
                if closes == 1:
                    acc = acc / (e - b)
                out[p] = acc
                if which != _EVERY:
                    mark += taken
                elif left_out == 1 and mark == 0:
                    mark = 2
                    tack.atomic_add(counts, 1, 1)
        marks[p] = mark


@tack.kernel
def _mean_short(offsets, entries, corners, limit, nan, out, marks, counts):
    # _add_corners over every shape's corners at once, the corners left out settled as
    # _without_singular settles them, each corner computed once, at one place in the
    # code: a large mesh's (`_CHAINED`). The settled mean is never put back into a sum:
    # it is f64 where a field is (`nan` is), and would make an f32 mesh's sums f64.
    for p in range(out.shape[0]):
        b = offsets[p]
        e = offsets[p + 1]
        mark = 0
        if e - b > limit:
            mark = 1
            tack.atomic_add(counts, 0, 1)
        elif e > b:
            acc = out[p]
            total = acc
            spare = acc
            kept = 0
            spared = 0
            left_out = 0
            for k in range(b, e):
                g, kind = corners.settled(entries[k])
                if k == b:
                    acc = g
                else:
                    acc = acc + g
                if kind == 0:
                    total += g
                    kept += 1
                else:
                    left_out += 1
                    if kind == 2:
                        spare += g
                        spared += 1
            out[p] = _settled_mean(acc / (e - b), total, kept, spare, spared, left_out, nan)
        marks[p] = mark


@tack.kernel
def _grid_mean(links, corners, nan, out):
    # Each point's mean of its cells' gradients at it over a structured grid's point
    # links (_structured_incidence's _reduce_links): the point's cells found from its
    # (i, j, k), read in the links' order, and the corners left out settled as
    # _without_singular settles them, the same bits, each corner computed once, at one
    # place in the code. Every point has a cell.
    for p in range(len(out)):
        nx = tack.i64(links.nx)
        ny = tack.i64(links.ny)
        nz = tack.i64(links.nz)
        q = tack.i64(p)
        rest = q // nx
        i = q - rest * nx
        k = rest // ny
        j = rest - k * ny
        ax = links.count(i, nx)
        ay = links.count(j, ny)
        az = links.count(k, nz)
        ci = i - (1 if i > 0 else 0)
        cj = j - (1 if j > 0 else 0)
        ck = k - (1 if k > 0 else 0)
        cy = 1 + 0 * ny if ny == 1 else ny - 1
        acc = out[p]
        total = acc
        spare = acc
        kept = 0
        spared = 0
        left_out = 0
        for m in range(ax * ay * az):
            mx = m & (ax - 1)
            my = (m >> (ax - 1)) & (ay - 1)
            mz = m >> (ax - 1 + ay - 1)
            g, kind = corners.settled(links.at_cell(i, j, k, ci + mx, cj + my, ck + mz, nx - 1,
                                                    cy))
            if m == 0:
                acc = g
            else:
                acc = acc + g
            if kind == 0:
                total += g
                kept += 1
            else:
                left_out += 1
                if kind == 2:
                    spare += g
                    spared += 1
        out[p] = _settled_mean(acc / (ax * ay * az), total, kept, spare, spared, left_out, nan)


@tack.kernel
def _is_marked(marks, mark, flags):
    for p in range(marks.shape[0]):
        flags[p] = 1 if marks[p] == mark else 0


@tack.kernel
def _list_marked(flags, slots, points):
    for p in range(flags.shape[0]):
        if flags[p] == 1:
            points[slots[p]] = p


def _marked(marks, mark, count):
    """The ``count`` points whose mark is ``mark``, in order."""
    flags = tack.empty(marks.shape, tack.i32)
    _is_marked(marks, mark, flags)
    slots = tack.empty(marks.shape, tack.i64)
    exclusive_scan(flags, slots, marks.shape[0], total=False)
    points = tack.empty((count,), tack.i64)
    _list_marked(flags, slots, points)
    return points


@tack.kernel
def _restart(points, out, marks):
    # The sum settled from 0, or from NaN where the mean is not finite, as
    # _without_singular's.
    for r in range(points.shape[0]):
        out[points[r]] = out[points[r]] - out[points[r]]
        marks[points[r]] = 0


@tack.kernel
def _settled(points, last, nan, out, marks, counts):
    # The means of the points that kept a corner; the rest marked 2 and counted, or
    # NaN on the last round.
    for r in range(points.shape[0]):
        p = points[r]
        kept = marks[p]
        if kept > 0:
            out[p] = out[p] / kept
            marks[p] = 0
        elif last == 1:
            out[p] = out[p] * nan            # of any width: 3 or 9 components
        else:
            marks[p] = 2
            tack.atomic_add(counts, 1, 1)


@tack.kernel
def _long_parts(starts, stops, nlong, n, chunk, open_starts, open_stops, open_seg, head_starts,
                head_stops):
    # segmented._reduce_chunks' chunks of the entries, for segments longer than one:
    # the part in each of the segment running on past it (open_seg, -1 for none), and
    # of the one begun before that ends in it.
    for c in range(open_seg.shape[0]):
        lo = tack.i64(c) * chunk
        hi = min(lo + chunk, tack.i64(n))
        open_starts[c] = 0
        open_stops[c] = 0
        open_seg[c] = -1
        head_starts[c] = 0
        head_stops[c] = 0
        k = segmented._first_overlapping(stops, 0, nlong, lo)
        for r in range(k, min(k + 2, tack.i64(nlong))):
            b = max(starts[r], lo)
            if b < hi:
                if stops[r] > hi:
                    open_starts[c] = b
                    open_stops[c] = hi
                    open_seg[c] = r
                else:
                    head_starts[c] = b
                    head_stops[c] = stops[r]


@tack.kernel
def _mark_long(starts, stops, points, chunk, opened, heads, marks, counts):
    # A long point with a corner left out in one of its chunks is marked 2.
    for r in range(points.shape[0]):
        last = (stops[r] - 1) // chunk
        left_out = 0
        for c in range(starts[r] // chunk, last):
            if opened[c] != 0:
                left_out = 1
        if heads[last] != 0:
            left_out = 1
        if left_out == 1:
            marks[points[r]] = 2
            tack.atomic_add(counts, 1, 1)


def _add_long(add, offsets, total, marks, counts, out):
    """The means of the points of many links (marked 1; a pole every cell of a fan
    meets) by chunks of the entries, as ``segment_reduce`` sums them, the same bits:
    each chunk's part of a point summed as a point's links are, then the parts by
    ``segmented``."""
    n = marks.shape[0]
    chunk = segmented._CHUNK
    flags = tack.empty((n,), tack.i32)
    _is_marked(marks, 1, flags)
    starts, stops, points, nlong = segmented._long(offsets, flags, counts, n)
    nchunks = -(-total // chunk)
    ids = arrays.dtype_of(offsets)
    open_starts, open_stops, head_starts, head_stops = (tack.empty((nchunks,), ids)
                                                        for _ in range(4))
    open_seg = tack.empty((nchunks,), tack.i64)
    _long_parts(starts, stops, nlong, total, chunk, open_starts, open_stops, open_seg,
                head_starts, head_stops)
    kind = arrays.element_type(out)
    parts = []
    for part_starts, part_stops in ((open_starts, open_stops), (head_starts, head_stops)):
        sums = tack.zeros((nchunks,), kind)
        left_out = tack.zeros((nchunks,), tack.i32)
        add(part_starts, 0, part_stops, 0, nchunks, None, False, chunk, int(_EVERY), sums,
            left_out, tack.zeros((2,), tack.i32))
        parts.append((sums, left_out))
    (opened, open_left), (heads, head_left) = parts
    run_starts, run_stops, run_seg, nruns = segmented._open_runs(open_seg, nchunks)
    upper = tack.empty((nruns,), kind)
    zero = tack.zeros((1,), kind)
    add_up = segmented._OPS["sum"]
    segmented._reduce(opened, run_starts, 0, run_stops, 0, nruns, nchunks, add_up, upper, zero)
    sums = tack.empty((nlong,), kind)
    segmented._finish_runs(run_stops, run_seg, upper, heads, add_up, sums, nruns)
    segmented._scatter_long(points, starts, stops, sums, segmented._OPS["mean"], out, nlong)
    _mark_long(starts, stops, points, chunk, open_left, head_left, marks, counts)


def _settle_points(add, offsets, marks, counts, out):
    """`_without_singular` at the points with a corner left out (marked 2, counted in
    ``counts[1]``): the mean of their corners with a gradient; where none has, of those
    with their cell's Green-Gauss gradient to spare; NaN where there is neither."""
    for which, last in ((0, 0), (2, 1)):
        count = int(counts[1])
        if not count:
            return
        points = _marked(marks, 2, count)
        _restart(points, out, marks)
        # No limit: a point of many links is one thread's here.
        add(offsets, 0, offsets, 1, count, points, False, 2 ** 31 - 1, which, out, marks,
            counts)
        counts.fill(0)
        _settled(points, last, float("nan"), out, marks, counts)


def _mean_over_links(offsets, entries, parts, total, out):
    """``_at_points`` over corners computed as they are read, the same bits: ``parts``,
    ``(corners, first, end)`` a shape group, its `_CornerValues` and its entries.
    ``out`` is filled with 0."""
    n = arrays.size_of(out)
    parts = sorted(parts, key=lambda part: part[1])
    no_points = tack.zeros((1,), tack.i64)

    def add(starts, s0, stops, s1, count, points, whole, limit, which, out, marks, counts):
        for k, (corners, first, end) in enumerate(parts):
            _add_corners(starts, s0, stops, s1, count, no_points if points is None else points,
                         entries, corners, first, end, int(whole and k == 0),
                         int(whole and k == len(parts) - 1), limit, which, out, marks, counts)

    marks = tack.empty((n,), tack.i32)
    counts = tack.zeros((2,), tack.i32)
    if total >= _CHAINED:
        [(corners, _, _)] = parts
        _mean_short(offsets, entries, corners, segmented._CHUNK, float("nan"), out, marks, counts)
    else:
        add(offsets, 0, offsets, 1, n, None, True, segmented._CHUNK, int(_EVERY), out, marks,
            counts)
    nlong, left_out = (int(count) for count in counts.numpy())
    if nlong:
        _add_long(add, offsets, total, marks, counts, out)
        left_out = int(counts[1])
    if left_out:
        _settle_points(add, offsets, marks, counts, out)


@tack.kernel
def _polyhedral_gradients(cells, u, out):
    for c in cells:
        # Green-Gauss: (1/V) times the sum over the cell's boundary of each triangle's
        # outward area vector times the mean of its three values, the faces walked
        # outward and fanned from their points' means -- in position and in value,
        # so a linear field's gradient is exact. The triangles are cell_geometry's,
        # so V is its volume. Positions are taken from the cell's first point and
        # values from its value there (the area vectors of a closed surface sum to
        # zero), so cells far from the origin keep their precision.
        origin = cells.side_position(c, 0, 0)
        u0 = u[cells.side_point_id(c, 0, 0)]
        six = 0.0                                  # six times the volume
        total = tack.vec3(0.0, 0.0, 0.0)           # 2 A_t times 3 mean(u) on each triangle
        for k in range(cells.num_faces(c)):
            # One walk round the face. With F its points' mean, triangle j's
            # 2 A_j = p_j x p_j+1 + (p_j+1 - p_j) x F, so the face's share is
            # S + W x F + u_F N, with S = sum (p_j x p_j+1)(u_j + u_j+1),
            # W = sum (p_j+1 - p_j)(u_j + u_j+1) and N = sum p_j x p_j+1 (the
            # Newell vector, sum 2 A_j); its share of 6V is F . N. F and u_F are
            # known only at the end, and none of the sums needs them.
            size = cells.side_num_points(c, k)
            first = cells.side_position(c, k, 0) - origin
            u_first = u[cells.side_point_id(c, k, 0)] - u0
            a = first
            ua = u_first
            points = first
            values = u_first
            newell = tack.vec3(0.0, 0.0, 0.0)
            spun = tack.vec3(0.0, 0.0, 0.0)
            along = tack.vec3(0.0, 0.0, 0.0)
            for j in range(1, size + 1):
                b = first
                ub = u_first
                if j < size:
                    b = cells.side_position(c, k, j) - origin
                    ub = u[cells.side_point_id(c, k, j)] - u0
                    points += b
                    values += ub
                n = a.cross(b)
                both = ua + ub
                newell += n
                spun += n * both
                along += (b - a) * both
                a = b
                ua = ub
            apex = points / size
            six += apex.dot(newell)
            total += spun + along.cross(apex) + newell * (values / size)
        # (1/V) sum A_t mean(u)_t = sum (2 A_t)(3 mean(u)_t) / 6V. No volume: NaN.
        out[cells.entity_id(c)] = total / six


@tack.kernel
def _polygon_gradients(cells, u, out):
    for c in cells:
        # In-plane Green-Gauss: (1/A) times the sum over the edges of each edge's
        # outward in-plane normal (its length long) times its mean value, with N
        # the Newell vector (2A along the normal): sum (u_k + u_k+1) ((p_k+1 - p_k)
        # x N) / |N|^2. Exact for a linear field on a planar polygon. Positions
        # and values from the first point, as the polyhedral gradient takes them.
        origin = cells.side_position(c, 0, 0)
        u0 = u[cells.side_point_id(c, 0, 0)]
        newell = tack.vec3(0.0, 0.0, 0.0)
        total = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            a = cells.side_position(c, k, 0) - origin
            b = cells.side_position(c, k, 1) - origin
            newell += a.cross(b)
            total += (u[cells.side_point_id(c, k, 0)] + u[cells.side_point_id(c, k, 1)]
                      - 2.0 * u0) * (b - a)
        out[cells.entity_id(c)] = total.cross(newell) / newell.dot(newell)


@tack.kernel
def _zero_gradients(cells, out):
    for c in cells:
        out[cells.entity_id(c)] = [0.0, 0.0, 0.0]


def _no_reference_gradients(field, view, values, dimension, out):
    """The gradients of the cells of ``view``, a group without a reference element:
    Green-Gauss over a 3D cell's fanned faces, a polygon's in its plane over its
    edges (both exact for a linear field), zero for polylines and for cell data
    (constant in each cell, as on the shape path). ``values`` are the field's,
    materialized, for point data."""
    if isinstance(field.space, H1) and dimension == 3:
        _polyhedral_gradients(view, values, out)
    elif isinstance(field.space, H1) and dimension == 2:
        _polygon_gradients(view, values, out)
    else:
        _zero_gradients(view, out)


def _polyhedral_scalar_gradients(data, field, at):
    """A scalar field's gradient on a topology without reference elements: each
    cell's by `_no_reference_gradients`, and at the points the mean of the cells'
    around each point, each read through its entry's cell (`_EntryOwners`), not
    copied to the entries."""
    cells = _vectors(data.num_cells, data.dtype)
    values = materialize(field.values) if isinstance(field.space, H1) else None
    for group in data.launch_groups("cells", []):
        if group.count:
            _no_reference_gradients(field, data.domain_view("cells", group), values,
                                    group.shape.DIMENSION, cells)
    if at == "cells":
        return cells
    out = tack.empty((data.num_points,), tack.vec(3, data.dtype))
    out.fill(0)
    point_offsets, point_ids = data.topology.cell_points()
    entries = point_ids.shape[0]
    if entries:
        offsets, links = data.topology.point_links()
        owners = _EntryOwners(point_offsets, entries, data.id_dtype)
        _average_links(offsets, links, arrays.Permutation(owners, cells), out)
    return out


@tack.kernel
def _component(values, k, out):
    for i in range(out.shape[0]):
        out[i] = values[i][k]


@tack.kernel
def _place_rows(rows, k, out):
    for i in range(out.shape[0]):
        g = rows[i]
        out[i][3 * k] = g[0]
        out[i][3 * k + 1] = g[1]
        out[i][3 * k + 2] = g[2]


@tack.kernel
def _corner_gradient_means(grid, cells, u, out):
    # Each point the mean of its cells' gradients at it, on a grid of straight
    # hexahedra (_grid_corners): the cells around the point in increasing id, as
    # the point links list them, each one's gradient at the corner the point is
    # (corner 4 d + 2 b + (a ^ b) of offset (a, b, d)) from its edges, as
    # _corner_gradients computes it, summed and divided by their number, as the
    # links' mean is: the same bits, with no corner array and no links.
    for p in grid:
        q = p[2] // grid.nz
        g = grid.grids[q]
        k = p[2] % grid.nz
        total = tack.vec3(0.0, 0.0, 0.0)
        n = 0
        for dk in range(2):
            ck = k - 1 + dk
            if ck >= 0 and ck < grid.cz:
                for dj in range(2):
                    cj = p[1] - 1 + dj
                    if cj >= 0 and cj < grid.cy:
                        for di in range(2):
                            ci = p[0] - 1 + di
                            if ci >= 0 and ci < grid.cx:
                                a = p[0] - ci
                                b = p[1] - cj
                                corner = 4 * (k - ck) + 2 * b + (a ^ b)
                                c = [ci, cj, q * grid.cz + ck]
                                ea, eb, ed, pg = _hexahedron_corner(cells, u, c, corner)
                                bc, ca, ab, det, scaled = _edges_frame(ea, eb, ed)
                                gradient = (pg[0] * bc + pg[1] * ca + pg[2] * ab) / det
                                if n == 0:
                                    total = gradient
                                else:
                                    total += gradient
                                n += 1
        out[grid.point_start[g] + p[0] + grid.nx * (p[1] + grid.ny * k)] = total / n


def _grid_corners(data, field):
    """Whether a scalar field's gradients at the points go by index
    (`_corner_gradient_means`): a structured grid (``point_grids``) of hexahedra on
    `_by_edges`' path (straight, an order-1 field), at the positions of an image
    without a direction matrix or of a rectilinear grid, every step positive -- so no
    corner is flat or folded, and every corner counts in its point's mean, as
    `_corner_gradients` would find."""
    from tack.arrays import CartesianProduct, UniformCoordinates

    if getattr(data.topology, "point_grids", None) is None or not data.num_points:
        return False
    groups = data.topology.groups()
    if not groups or any(g.shape is not shapes.Hexahedron or not _by_edges(data, field, g)
                         for g in groups):
        return False
    positions = data.geometry.values
    if type(positions) is UniformCoordinates:
        return not positions.ORIENTED and min(positions._spacing) > 0
    if type(positions) is CartesianProduct:
        return all(bool((np.diff(arrays.to_host(axis).reshape(-1)) > 0).all())
                   for axis in (positions.xs, positions.ys, positions.zs))
    return False


def _scalar_gradients(data, field, at):
    if isinstance(at, L2):
        # At an L2 space's nodes: each cell's own, from the cell alone.
        out = _vectors(at.size, data.dtype)
        groups = data.launch_groups("cells", [field], keys=(at,) if at.varies else ())
        for group, view in data._cell_node_views(at, groups):
            _node_gradients(view, field.view(group), out)
        return out
    if not getattr(data.topology, "reference_cells", True) and not data.topology.mixed:
        return _polyhedral_scalar_gradients(data, field, at)
    # Polyhedra beside the shapes: theirs as on a polyhedral topology, each
    # shape's from its basis.
    values = (materialize(field.values) if data.topology.mixed
              and isinstance(field.space, H1) else None)
    if at == "cells":
        out = _vectors(data.num_cells, data.dtype)
        if not data.topology.mixed:
            for_each(_gradients, data, "cells", field, out)
            return out
        for group in data.launch_groups("cells", [field]):
            if not group.count:
                continue
            view = data.domain_view("cells", group)
            if group.shape.REFERENCE:
                _gradients(view, field.view(group), out)
            else:
                _no_reference_gradients(field, view, values, group.shape.DIMENSION, out)
        return out
    # At the points: each cell's gradient at each of its corners, averaged over
    # the cells around each point, in layout order (VTK's and Viskores' point
    # gradients). Lines and vertices contribute zero; a polyhedron gives its
    # cell's gradient at each of its points, as on a polyhedral topology. A
    # structured grid of straight hexahedra goes by index (_grid_corners).
    if _grid_corners(data, field):
        from tack.dataset.algorithms.project import _GridPoints

        out = _vectors(data.num_points, data.dtype)
        for grid, group in zip(data.topology.point_grids(), data.topology.groups()):
            _corner_gradient_means(_GridPoints(*grid), data.domain_view("cells", group),
                                   field.view(group), out)
        return out
    means = _corner_means(data, field, values, 3)
    if means is not None:
        return means
    start_of, total = corner_layout(data.topology)
    corners = _vectors(total, data.dtype)
    # Each shape's corners say; a polyhedron's (its cell's gradient) never are.
    singular = (tack.zeros if data.topology.mixed else tack.empty)((total,), tack.i32)
    _corner_rows(data, field, values, start_of, corners, singular)
    return _at_points(data, corners, singular, 3)


def _corner_rows(data, field, values, start_of, corners, singular):
    """A scalar field's gradient at each corner of each cell, into ``corners`` (in
    ``corner_layout``'s order), and ``singular`` where a corner has none: where
    `_corner_means` does not apply, a field whose space splits a shape's cells."""
    for group in data.launch_groups("cells", [field]):
        if not group.count:
            continue
        view = data.domain_view("cells", group)
        if group.shape.REFERENCE:
            _corner_gradients(view, field.view(group), start_of[group.root],
                              _by_edges(data, field, group), corners,
                              singular)
        else:
            cells = _vectors(data.num_cells, data.dtype)
            _no_reference_gradients(field, view, values, group.shape.DIMENSION, cells)
            _cell_values_at_corners(view, cells, start_of[group.root],
                                    polyhedral_corners(data.topology)[0], corners)


def _at_points(data, corners, singular, size):
    """The corners' gradients (``size`` components) averaged over the cells around each
    point, the corners ``singular`` says left out."""
    out = tack.empty((data.num_points,), tack.vec(size, data.dtype))
    out.fill(0)
    if arrays.size_of(corners):
        offsets, entries = data.topology.point_links()
        _average_links(offsets, entries, corners, out)
        if singular.max() > 0:              # rare: only then is any point rescaled
            _without_singular(offsets, entries, singular, corners, out, float("nan"))
    return out


def _cell_gradients(data, field, values, width, group):
    """A group without a reference element's cells' gradients, by cell id: 3 values a
    cell, or 9 of a 3-vector field, a component at a time (``values`` the field's,
    materialized)."""
    view = data.domain_view("cells", group)
    dimension = group.shape.DIMENSION
    if width == 1:
        cells = _vectors(data.num_cells, data.dtype)
        _no_reference_gradients(field, view, values, dimension, cells)
        return cells
    cells = _vectors(data.num_cells, data.dtype, 9)
    rows = _vectors(data.num_cells, data.dtype)
    part = tack.empty((arrays.size_of(values),), arrays.dtype_of(values))
    for k in range(3):
        if part.shape[0]:
            _component(values, k, part)
        _no_reference_gradients(Field(field.space, part), view, part, dimension, rows)
        _place_rows(rows, k, cells)
    return cells


def _corner_means(data, field, values, size):
    """A field's gradients at the points (``size`` 3 for a scalar field, 9 for a
    3-vector one): each point's mean of its cells' gradients at it, the corners'
    gradients computed as the point links read them (`_CornerValues`) and none
    stored, the same bits as `_at_points` over the stored corners. None where a
    group is not one a corner's cell can be found in: a field whose space splits a
    shape's cells (an order per cell)."""
    groups = [g for g in data.launch_groups("cells", [field]) if g.count]
    if any(g.shape.REFERENCE and _handle(g) is None for g in groups):
        return None
    out = tack.empty((data.num_points,), tack.vec(size, data.dtype))
    out.fill(0)
    start_of, total = corner_layout(data.topology)
    if not total:
        return out
    # Where no corner can be flat or folded (an image, a rectilinear grid), no flags.
    checked = not _grid_corners(data, field)
    flags = tack.empty((data.num_cells if checked else 1,), tack.u8)
    if values is None and any(not g.shape.REFERENCE for g in groups):
        values = materialize(field.values)
    views = [data.domain_view("cells", group) for group in groups]
    by_edges = [group.shape.REFERENCE and _by_edges(data, field, group) for group in groups]
    checks = [(k, views[k], by_edges[k], bool(size == 9 and by_edges[k]))
              for k, group in enumerate(groups)
              if checked and group.shape.REFERENCE and group.shape.DIMENSION >= 2]
    flagged = _flag_groups(checks, groups, flags) if checks else ()
    parts = []
    for k, (group, view, edges) in enumerate(zip(groups, views, by_edges)):
        start = start_of[group]
        if not group.shape.REFERENCE:
            offsets, count = polyhedral_corners(data.topology)
            cells = _cell_gradients(data, field, values, size // 3, group)
            parts.append((_CellCorners(view, cells, offsets, group.count, start), start,
                          start + count))
            continue
        u = field.view(group)
        fields = (u,)
        basis = _BasisGradient in type(u).__mro__
        if size == 9 and not edges:
            components = tuple(field.component(i).view(group) for i in range(3))
            if not all(_BasisGradient in type(part).__mro__ for part in components):
                return None
            fields = (u, *components)
            basis = True
        end = start + group.count * group.shape.NUM_POINTS
        if basis and group.shape.DIMENSION < 2:
            parts.append(((_FlatRows if size == 9 else _FlatCorners)(), start, end))
            continue
        check = int(k in flagged)
        mode = _corner_mode(group.shape, basis, edges, size, check)
        parts.append((group_corners(mode, group, view, fields, flags, start, check), start, end))
    offsets, entries = data.topology.point_links()
    if isinstance(entries, _LinkEntries) or total >= _CHAINED:
        parts = [(chained([(corners, end) for corners, _, end in parts]), 0, total)]
    parts = [(corner_values(data, corners, total, size, data.dtype), first, end)
             for corners, first, end in parts]
    if isinstance(entries, _LinkEntries):
        _grid_mean(entries.links, parts[0][0], float("nan"), out)
    else:
        _mean_over_links(offsets, entries, parts, total, out)
    return out


def _vector_point_gradients(data, field):
    """A 3-vector point field's gradient at the points, ``d(u_i)/d(x_j)`` at ``3 i + j``:
    each point's mean of its cells' gradients at it (`_corner_means`), straight
    hexahedra's corners (``_by_edges``) all three components at once, one Jacobian
    inverse a corner, every other group's a component at a time; where a shape's
    cells are split, from the corners' gradients stored a component at a time."""
    values = materialize(field.values) if data.topology.mixed else None
    means = _corner_means(data, field, values, 9)
    if means is not None:
        return means
    start_of, total = corner_layout(data.topology)
    corners = tack.empty((total,), tack.vec(9, data.dtype))
    singular = (tack.zeros if data.topology.mixed else tack.empty)((total,), tack.i32)
    values = materialize(field.values)
    rows = _vectors(total, data.dtype)
    part = tack.empty((arrays.size_of(values),), arrays.dtype_of(values))
    for k in range(3):
        if part.shape[0]:
            _component(values, k, part)
        _corner_rows(data, Field(field.space, part), part, start_of, rows, singular)
        _place_rows(rows, k, corners)
    return _at_points(data, corners, singular, 9)


@on_inputs_device
def gradients(data, field, at="cells", level=None):
    """Computes a field's gradient at cell centers, at the points, or at a space's nodes.

    At the points each cell's gradient at the point is averaged over the cells
    around it, as VTK's vtkGradientFilter and Viskores' point gradients do. At
    an ``L2`` space's nodes, the gradient at each of its nodes in each cell is
    a discontinuous field, exact at the nodes, so an ``H1`` field of order
    ``p`` keeps its order's detail in ``L2`` of order ``p``, where a gradient
    at the points averages it away. The field's basis gives its derivative in
    parametric coordinates and the geometry's Jacobian turns that into a
    world gradient, so the two need not share a space. A field given its
    gradient (``Field(..., gradient=)``) gives that instead of its basis',
    evaluated at the same points and averaged the same way.
    ``flow_quantities`` derives divergence, vorticity and the Q-criterion from
    a vector field's gradient.

    On a polyhedral topology there is no reference element. A cell's gradient
    of point data is then Green-Gauss over its boundary: the faces walked
    outward and fanned from their points' means, each triangle's area vector
    times the mean of its values, over the volume. That is exact for a linear
    field and needs no interpolant. A polygon's is the same in its plane,
    over its edges; polylines get zero.

    Of an ``AMRDataSet``, at the cells, it runs over the box set: each box's
    own, bit for bit, a field on the set that ``amr.with_field`` puts on the
    boxes. At the points (of a 3D hierarchy's point data) a point's cells are
    found in its level, across box faces, a sibling's cell giving its
    gradient as the sibling computes it: inside a box, box by box's, bit for
    bit.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset.
    field : Field or str or tuple
        ``H1``, ``L2`` or ``Constant``, scalar or vector, or its key (by name on
        an ``AMRDataSet``, whose field must not be on the cells alone).
    at : str or L2, optional
        ``"cells"`` (default: each cell's parametric center), ``"points"``, or
        an ``L2`` space of the dataset.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Field
        A 3-vector per entity of a scalar; of a vector of ``k`` components
        ``3k`` values, row by row -- ``d(u_i)/d(x_j)`` at ``3 * i + j``, the
        layout of VTK's and Viskores' gradient tensors.

    Raises
    ------
    ValueError
        If ``at`` is none of its values or a space of another topology;
        ``level`` is given for a dataset that is not an ``AMRDataSet``; or an
        ``AMRDataSet``'s field is on the cells, whose gradient is zero in each
        (project it to the points first, across box faces:
        ``amr.with_field(name, project(amr, field, H1))``).
    TypeError
        If an ``AMRDataSet``'s field is not given by name.
    NotImplementedError
        On a mesh without reference elements, if the field is neither point
        nor cell data, is given its gradient, or ``at`` is an ``L2`` space; at
        the points of an ``AMRDataSet``, if it is 2D or the field is not point
        data.

    Notes
    -----
    A 2D cell's gradient lies in its plane (VTK's and Viskores' in-plane
    gradient), lines and vertices get zero, and a cell of no volume or area
    NaN (its Jacobian is singular). Cell data, constant in each cell, has a
    zero gradient.

    At the points, a pyramid's apex gives its gradient extrapolated from just
    below it, as vtkPyramid does; a cell whose Jacobian is singular at any
    other corner -- where two of its faces meet flat, as in a hexahedron with
    a straight corner -- has no gradient there (it grows without bound toward
    the corner) and is left out of that point's average; at a point no other
    cell gives a gradient, a mesh's corner say, the point takes the cell's
    gradient over its faces (Green-Gauss, bounded there) instead, and only a
    2D cell or a solid as much inside out as not leaves the point NaN (VTK
    leaves its inverse Jacobian unset there; Viskores adds nothing but still
    counts the cell). A solid folded over (a corner's scaled Jacobian below
    -1e-3) takes its Green-Gauss gradient at every corner.
    """
    from tack.dataset.amr import AMRDataSet

    if isinstance(data, AMRDataSet):
        from tack.dataset.box_set import over_box_set

        if not isinstance(field, str):
            raise TypeError("gradients of an AMRDataSet take a field by name")
        if not isinstance(at, str) or at not in ("cells", "points"):
            raise ValueError("gradients of an AMRDataSet are at 'cells' or 'points'")
        amr = data
        data = over_box_set(amr, [field], level)
        source = _field(data, field, uniform_for="gradients")
        if _on_cells_alone(source.space):
            raise ValueError(
                f"{field!r} is on the cells, whose gradient is zero in each: project it to "
                f"the points first, across box faces, with amr.with_field(name, "
                f"td.project(amr, {field!r}, td.H1))")
        if at == "points":
            # Across box faces within each level (_amr_point_gradients, the plan's D7).
            if not (isinstance(source.space, H1) and source.space.order == 1):
                raise NotImplementedError(
                    "gradients at the points of an AMRDataSet take point data (order-1 H1)")
            from tack.dataset.algorithms._amr_point_gradients import point_gradients

            # One level: only its boxes' points computed, neighbours read in the whole.
            from tack.dataset.box_set import box_set

            whole = (box_set(amr, [field], _collective=True) if level is not None
                     else data)
            values = point_gradients(amr, whole, _field(whole, field).values, level)
            unit = units.derived(units.delta(source.unit), (data.unit, -1))
            return Field(Values(data, "points"), values, unit)
    elif level is not None:
        raise ValueError("level is for an AMRDataSet")
    field = _with_basis(data, _field(data, field, uniform_for="gradients"))
    if not getattr(data.topology, "reference_cells", True) and field.gradient is not None:
        raise NotImplementedError("gradients of a field given its gradient on a mesh without "
                                  "reference elements")
    if (not getattr(data.topology, "reference_cells", True)
            and not isinstance(field.space, (H1, Constant))):
        raise NotImplementedError(f"gradients of a field on {field.space!r} on a mesh "
                                  "without reference elements: point or cell data only")
    if isinstance(at, L2):
        if at.topology is not data.topology:
            raise ValueError("gradients at the nodes of a space of another topology")
        if not getattr(data.topology, "reference_cells", True):
            raise NotImplementedError("gradients at an L2 space's nodes take cells with a "
                                      "reference element")
        space = at
    elif at not in ("cells", "points"):
        raise ValueError(f"gradients are at 'cells' or 'points', or an L2 space's nodes, "
                         f"not {at!r}")
    else:
        space = Values(data, at)
    # Per unit length; a difference of degrees Celsius is in kelvin.
    unit = units.derived(units.delta(field.unit), (data.unit, -1))
    width = width_of(field.values)
    if not width:
        return Field(space, _scalar_gradients(data, field, at), unit)
    if (at == "points" and width == 3 and field.gradient is None
            and (getattr(data.topology, "reference_cells", True) or data.topology.mixed)):
        return Field(space, _vector_point_gradients(data, field), unit)
    n = space.size if isinstance(at, L2) else data.num_cells if at == "cells" \
        else data.num_points
    out = tack.empty((n,), tack.vec(3 * width, data.dtype))
    if (at == "cells" and width == 3 and field.gradient is None
            and getattr(data.topology, "reference_cells", True) and not data.topology.mixed):
        # The three components' gradients in one pass, each read in place and written
        # into its row: the same values as a component at a time, without copying
        # each component out and its gradients into place (on AMR-Wind's box set,
        # 0.87 s to 0.43).
        parts = [field.component(k) for k in range(3)]
        for group in data.launch_groups("cells", parts):
            if group.count:
                _row_gradients(data.domain_view("cells", group),
                               *(part.view(group) for part in parts), out)
        return Field(space, out, unit)
    for k in range(width):
        rows = _scalar_gradients(data, field.component(k), at)
        if n:
            _place_rows(rows, k, out)
    return Field(space, out, unit)


def _on_cells_alone(space):
    """Whether ``space`` holds one value a cell (``Constant``, or values on cells)."""
    return isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells")
