# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``integrate``: the measure of a dataset and the integrals of its fields over it, by
quadrature in each cell's reference element through its own map -- curved cells and
fields of any order exactly, to rounding (VTK's vtkIntegrateAttributes)."""

import math
from typing import NamedTuple

import numpy as np

import tack
from tack import arrays
from tack.arrays import _Implicit, _metadata
from tack.dataset import shapes, units, views
from tack.dataset.algorithms._common import _field, _table, _with_basis
from tack.dataset.algorithms.cell_geometry import _signed_twice_area
from tack.dataset.dataset import Field, is_field_key
from tack.dataset.spaces import H1, L2, Constant, Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['Integrals', 'integrate']


class Integrals(NamedTuple):
    """Holds ``integrate``'s answer.

    Parameters
    ----------
    measure : float
        The total volume, area or length.
    measure_unit : str or None
        The measure's unit.
    values : dict
        Each field's integral by name: a float, or a tuple for a vector field.
    units : dict
        Each integral's shared unit or ordered component units, by name.
    """

    measure: float
    measure_unit: object
    values: dict
    units: dict


@tack.func
def _element(m, dimension):
    # The measure element of a cell of ``dimension`` mapped by Jacobian m: a volume's
    # |det J|, a surface's |J0 x J1|, a line's |J0| (columns past the cell's
    # dimension are zero).
    out = abs(m.determinant())
    if dimension == 2:
        a = tack.vec3(m[0, 0], m[1, 0], m[2, 0])
        b = tack.vec3(m[0, 1], m[1, 1], m[2, 1])
        out = a.cross(b).norm()
    elif dimension == 1:
        out = tack.vec3(m[0, 0], m[1, 0], m[2, 0]).norm()
    return out


@tack.device_class
class _Quadrature:
    """A cell's measure and centroid through its own map, by the rule ``points``,
    ``weights``: the weights times the measure element, and the positions those
    weigh (a curved geometry's ``cell_geometry``, ``cell_measures``)."""

    def __init__(self, points, weights):
        self.points = points
        self.weights = weights

    @tack.func
    def geometry(self, cells, c):
        m = self.weights[0] * 0.0
        x = cells.position(c, self.points[0]) * 0.0
        for q in range(self.weights.shape[0]):
            d = self.weights[q] * _element(cells.geometry_jacobian(c, self.points[q]),
                                           cells.DIMENSION)
            m += d
            x += d * cells.position(c, self.points[q])
        centroid = cells.position(c, cells.parametric_center())
        if m > 0.0:
            centroid = x / m
        return m, centroid


@tack.func
def _cell_integral(cells, u, c, points, weights):
    # Cell c's integral of the field and its measure, ``(integral, measure)``: the
    # quadrature's weights times the measure element (through the cell's own map)
    # times the field's value by its own basis, and the same without the value.
    # integrate's and project's one quadrature of a cell.
    m = weights[0] * 0.0
    total = u.value(c, points[0]) * 0.0
    for q in range(weights.shape[0]):
        d = weights[q] * _element(cells.geometry_jacobian(c, points[q]), cells.DIMENSION)
        m += d
        total += d * u.value(c, points[q])
    return total, m


@tack.kernel
def _cell_integrals(cells, u, points, weights, out):
    # Each cell's integral of the field (_cell_integral).
    for c in cells:
        total, _ = _cell_integral(cells, u, c, points, weights)
        out[cells.entity_id(c)] = total


@tack.device_class
class _Rule:
    """A Gauss rule of ``N`` points along an axis on [0, 1] (``points``, ``weights``),
    for a field of ``W`` components (1 a scalar), for ``_tensor_integrals``: ``N``
    and ``W`` class constants, so its local arrays have a size (``_rule``, one class
    per pair)."""

    N = 1
    W = 1

    def __init__(self, points, weights):
        self.points = points
        self.weights = weights


_rules = {}


def _rule(data, n, width=1):
    """The ``n``-point Gauss-Legendre rule on [0, 1] as a ``_Rule`` for ``width``
    components, in the geometry's float type."""
    key = (int(n), int(width))
    if key not in _rules:
        _rules[key] = type(f"_Rule{n}x{width}", (_Rule,), {"N": key[0], "W": key[1]})
    x, w = np.polynomial.legendre.leggauss(int(n))
    dtype = data.dtype.numpy_dtype
    return _rules[key](tack.array(((x + 1) / 2).astype(dtype)), tack.array((w / 2).astype(dtype)))


@tack.func
def _basis_at_rule(u, rule, line, b):
    # The 1D basis at the rule's points: b[q p + i], p = u.ORDER + 1.
    p = u.ORDER + 1
    for q in range(rule.N):
        u.lagrange_values(rule.points[q], line)
        for i in range(p):
            b[q * p + i] = line[i]


@tack.func
def _along_x_and_y(b, coeffs, xs, xys, n, p, d):
    # Component d's cell values (coeffs from d p^3, node i + p (j + p k)) contracted
    # along x and y, into xys from d n^2 p: xys[(qx n + qy) p + k] = sum_ij b[qx, i]
    # b[qy, j] coeffs[i + p (j + p k)] (xs, n p^2, between).
    at = d * p * p * p
    for qx in range(n):
        for jk in range(p * p):
            v = b[qx * p] * coeffs[at + jk * p]
            for i in range(1, p):
                v += b[qx * p + i] * coeffs[at + jk * p + i]
            xs[qx * p * p + jk] = v
    to = d * n * n * p
    for qx in range(n):
        for qy in range(n):
            for k in range(p):
                v = b[qy * p] * xs[qx * p * p + k * p]
                for j in range(1, p):
                    v += b[qy * p + j] * xs[qx * p * p + k * p + j]
                xys[to + (qx * n + qy) * p + k] = v


@tack.func
def _along_z(b, xys, n, p, d, qx, qy, qz):
    # Component d's value at point (qx, qy, qz): xys contracted along z.
    at = d * n * n * p + (qx * n + qy) * p
    v = b[qz * p] * xys[at]
    for k in range(1, p):
        v += b[qz * p + k] * xys[at + k]
    return v


@tack.device_class
class _PointElements:
    """The measure element at each of a rule's points from the geometry's Jacobian
    there, a point at a time: any geometry of hexahedra or voxels."""

    @tack.func
    def fill(self, cells, c, rule, out):
        # out[(qz N + qy) N + qx]: |det J| at point (qx, qy, qz).
        n = rule.N
        for qz in range(n):
            for qy in range(n):
                for qx in range(n):
                    pc = tack.vec3(rule.points[qx], rule.points[qy], rule.points[qz])
                    out[(qz * n + qy) * n + qx] = _element(cells.geometry_jacobian(c, pc), 3)


@tack.device_class
class _TensorElements:
    """The measure element at each of a rule's points by sum factorization, for a
    curved geometry in a tensor basis (``views._TensorGeometry``, ORDER + 1 = g
    nodes an axis): its node positions (less node 0's, as its own Jacobian takes
    them, so f32 keeps thin cells) contracted along x by the 1D basis' values and
    derivatives, then along y, keeping the three products a column needs; each
    column of J at a point is then one contraction along z."""

    @tack.func
    def fill(self, cells, c, rule, out):
        g = cells.ORDER + 1
        n = rule.N
        line = tack.local_array_like(cells.basis_nodes, cells.ORDER + 1)
        vb = tack.local_array_like(cells.basis_nodes, rule.N * (cells.ORDER + 1))
        db = tack.local_array_like(cells.basis_nodes, rule.N * (cells.ORDER + 1))
        for q in range(n):
            cells.lagrange_values(rule.points[q], line)
            for i in range(g):
                vb[q * g + i] = line[i]
            cells.lagrange_derivatives(rule.points[q], line)
            for i in range(g):
                db[q * g + i] = line[i]
        cube = g * g * g
        pos = tack.local_array_like(cells.basis_nodes, 3 * (cells.ORDER + 1) * (cells.ORDER + 1)
                                    * (cells.ORDER + 1))
        first = cells.get(cells.dof_index(c, 0))
        for m in range(cube):
            x = cells.get(cells.dof_index(c, m)) - first
            pos[m] = x[0]
            pos[cube + m] = x[1]
            pos[2 * cube + m] = x[2]
        # Along x, by values (xv) and derivatives (xd): [qx g^2 + j + g k] a coordinate.
        xv = tack.local_array_like(cells.basis_nodes, rule.N * (cells.ORDER + 1) * (cells.ORDER + 1))
        xd = tack.local_array_like(cells.basis_nodes, rule.N * (cells.ORDER + 1) * (cells.ORDER + 1))
        # Along y: vv (value, value), vd (x value, y derivative), dv (x derivative, y
        # value), each [((a n + qx) n + qy) g + k] for coordinate a.
        vv = tack.local_array_like(cells.basis_nodes, 3 * rule.N * rule.N * (cells.ORDER + 1))
        vd = tack.local_array_like(cells.basis_nodes, 3 * rule.N * rule.N * (cells.ORDER + 1))
        dv = tack.local_array_like(cells.basis_nodes, 3 * rule.N * rule.N * (cells.ORDER + 1))
        for a in range(3):
            for qx in range(n):
                for jk in range(g * g):
                    at = a * cube + jk * g
                    sv = vb[qx * g] * pos[at]
                    sd = db[qx * g] * pos[at]
                    for i in range(1, g):
                        sv += vb[qx * g + i] * pos[at + i]
                        sd += db[qx * g + i] * pos[at + i]
                    xv[qx * g * g + jk] = sv
                    xd[qx * g * g + jk] = sd
            for qx in range(n):
                for qy in range(n):
                    for k in range(g):
                        at = qx * g * g + k * g
                        s_vv = vb[qy * g] * xv[at]
                        s_vd = db[qy * g] * xv[at]
                        s_dv = vb[qy * g] * xd[at]
                        for j in range(1, g):
                            s_vv += vb[qy * g + j] * xv[at + j]
                            s_vd += db[qy * g + j] * xv[at + j]
                            s_dv += vb[qy * g + j] * xd[at + j]
                        to = ((a * n + qx) * n + qy) * g + k
                        vv[to] = s_vv
                        vd[to] = s_vd
                        dv[to] = s_dv
        for qz in range(n):
            for qy in range(n):
                for qx in range(n):
                    m = tack.mat3([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
                    for a in range(3):
                        at = ((a * n + qx) * n + qy) * g
                        jx = vb[qz * g] * dv[at]
                        jy = vb[qz * g] * vd[at]
                        jz = db[qz * g] * vv[at]
                        for k in range(1, g):
                            jx += vb[qz * g + k] * dv[at + k]
                            jy += vb[qz * g + k] * vd[at + k]
                            jz += db[qz * g + k] * vv[at + k]
                        m[a, 0] = jx
                        m[a, 1] = jy
                        m[a, 2] = jz
                    out[(qz * n + qy) * n + qx] = abs(m.determinant())


@tack.kernel
def _tensor_integrals(cells, u, rule, geo, out):
    # Each hexahedron's integral of a scalar field in a tensor basis (u, ORDER + 1 = p
    # nodes an axis, x fastest) on the rule's N^3 points, by sum factorization: the
    # 1D basis at the rule's points once, the cell's values contracted one axis at a
    # time (p^3 -> N p^2 -> N^2 p -> one value a point), so a point costs p
    # multiply-adds rather than p^3; then the weights times the measure element at
    # each point, as _cell_integrals.
    for c in cells:
        p = u.ORDER + 1
        n = rule.N
        line = tack.local_array_like(u.basis_nodes, u.ORDER + 1)
        b = tack.local_array_like(u.basis_nodes, rule.N * (u.ORDER + 1))
        coeffs = tack.local_array_like(u.basis_nodes, (u.ORDER + 1) * (u.ORDER + 1) * (u.ORDER + 1))
        xs = tack.local_array_like(u.basis_nodes, rule.N * (u.ORDER + 1) * (u.ORDER + 1))
        xys = tack.local_array_like(u.basis_nodes, rule.N * rule.N * (u.ORDER + 1))
        elements = tack.local_array_like(u.basis_nodes, rule.N * rule.N * rule.N)
        geo.fill(cells, c, rule, elements)
        _basis_at_rule(u, rule, line, b)
        u.dofs_into(c, coeffs)
        _along_x_and_y(b, coeffs, xs, xys, n, p, 0)
        total = rule.weights[0] * 0.0
        for qz in range(n):
            for qy in range(n):
                for qx in range(n):
                    w = (rule.weights[qx] * rule.weights[qy] * rule.weights[qz]
                         * elements[(qz * n + qy) * n + qx])
                    total += w * _along_z(b, xys, n, p, 0, qx, qy, qz)
        out[cells.entity_id(c)] = total


@tack.kernel
def _tensor_vector_integrals(cells, u, rule, geo, out):
    # _tensor_integrals for a field of rule.W components: each component's values
    # gathered into its own block and contracted alone; the measure elements once
    # for all of them.
    for c in cells:
        p = u.ORDER + 1
        n = rule.N
        cube = p * p * p
        line = tack.local_array_like(u.basis_nodes, u.ORDER + 1)
        b = tack.local_array_like(u.basis_nodes, rule.N * (u.ORDER + 1))
        coeffs = tack.local_array_like(
            u.basis_nodes, rule.W * (u.ORDER + 1) * (u.ORDER + 1) * (u.ORDER + 1))
        xs = tack.local_array_like(u.basis_nodes, rule.N * (u.ORDER + 1) * (u.ORDER + 1))
        xys = tack.local_array_like(u.basis_nodes, rule.W * rule.N * rule.N * (u.ORDER + 1))
        totals = tack.local_array_like(u.basis_nodes, rule.W)
        elements = tack.local_array_like(u.basis_nodes, rule.N * rule.N * rule.N)
        geo.fill(cells, c, rule, elements)
        _basis_at_rule(u, rule, line, b)
        for m in range(cube):
            v = u.dof(c, m)
            for d in range(rule.W):
                coeffs[d * cube + m] = v[d]
        for d in range(rule.W):
            _along_x_and_y(b, coeffs, xs, xys, n, p, d)
            totals[d] = rule.weights[0] * 0.0
        for qz in range(n):
            for qy in range(n):
                for qx in range(n):
                    w = (rule.weights[qx] * rule.weights[qy] * rule.weights[qz]
                         * elements[(qz * n + qy) * n + qx])
                    for d in range(rule.W):
                        totals[d] += w * _along_z(b, xys, n, p, d, qx, qy, qz)
        e = cells.entity_id(c)
        for d in range(rule.W):
            out[e][d] = totals[d]


@tack.kernel
def _drop_cells(cells, values):
    # Cells of a lower dimension than the mesh's: no part of its measure.
    for c in cells:
        values[cells.entity_id(c)] = 0.0


def _top_cells(data, values):
    """``values`` (one per cell) with the cells below the mesh's dimension zeroed."""
    top = data.topology.dimension
    for group in data.topology.groups():
        if group.count and group.shape.DIMENSION < top:
            _drop_cells(data.domain_view("cells", group), values)
    return values


@tack.kernel
def _polyhedron_integrals(cells, u, out):
    # A point field is linear on a polyhedron's sub-tetrahedra (each face fanned
    # from its points' mean, the fans from the cell's points' mean, values too):
    # each one's volume times the mean of its corners' values. Positions from the
    # cell's first point, as cell_geometry takes them.
    for c in cells:
        origin = cells.point_position(cells.point_id(c, 0))
        xc = origin - origin
        uc = u[cells.point_id(c, 0)] * 0.0
        for j in range(cells.num_points(c)):
            xc += cells.point_position(cells.point_id(c, j)) - origin
            uc += u[cells.point_id(c, j)]
        xc = xc / cells.num_points(c)
        uc = uc / cells.num_points(c)
        total = uc * 0.0
        for k in range(cells.num_faces(c)):
            size = cells.side_num_points(c, k)
            xf = origin - origin
            uf = uc * 0.0
            for j in range(size):
                xf += cells.side_position(c, k, j) - origin
                uf += u[cells.side_point_id(c, k, j)]
            xf = xf / size
            uf = uf / size
            for j in range(size):
                nxt = j + 1 if j + 1 < size else 0
                a = cells.side_position(c, k, j) - origin - xc
                b = cells.side_position(c, k, nxt) - origin - xc
                six = a.dot(b.cross(xf - xc))
                total += six * (uc + uf + u[cells.side_point_id(c, k, j)]
                                + u[cells.side_point_id(c, k, nxt)])
        out[cells.entity_id(c)] = total / 24.0


@tack.kernel
def _polygon_integrals(cells, u, out):
    # Linear on the triangles fanning a polygon from its points' mean: each one's
    # own area (signed by the polygon's normal, Newell's, so a planar polygon not
    # star-shaped from its mean cancels as it should) times its corners' mean
    # value. A non-planar polygon is that fan, as Tack interpolates and locates in
    # it, not its projection onto the normal, which measured a contour's wrinkled
    # free surface 1% small.
    for c in cells:
        origin = cells.side_position(c, 0, 0)
        n = origin - origin
        for k in range(cells.num_faces(c)):
            n += (cells.side_position(c, k, 0) - origin).cross(
                cells.side_position(c, k, 1) - origin)
        length = n.norm()
        unit = n / length if length > 0.0 else n
        xc = origin - origin
        uc = u[cells.point_id(c, 0)] * 0.0
        for j in range(cells.num_points(c)):
            xc += cells.point_position(cells.point_id(c, j)) - origin
            uc += u[cells.point_id(c, j)]
        xc = xc / cells.num_points(c)
        uc = uc / cells.num_points(c)
        total = uc * 0.0
        for k in range(cells.num_faces(c)):
            a = cells.side_position(c, k, 0) - origin - xc
            b = cells.side_position(c, k, 1) - origin - xc
            twice = _signed_twice_area(a, b, unit)
            total += twice * (uc + u[cells.side_point_id(c, k, 0)]
                              + u[cells.side_point_id(c, k, 1)])
        out[cells.entity_id(c)] = total / 6.0


@tack.kernel
def _polyline_integrals(cells, u, out):
    # Linear on each segment: its length times its ends' mean value.
    for c in cells:
        total = u[cells.line_point_id(c, 0)] * 0.0
        for j in range(cells.line_num_points(c) - 1):
            p, q = cells.line_point_id(c, j), cells.line_point_id(c, j + 1)
            total += (cells.point_position(q) - cells.point_position(p)).norm() * (u[p] + u[q])
        out[cells.entity_id(c)] = total / 2.0


# ── Integrals as weighted sums ──────────────────────────────────────
#
# A field linear in its points' values (order-1 point data) has the integral
# sum_p u_p W_p, W_p the integral of point p's shape function over its cells; cell
# data has sum_c u_c |c|. The weights depend on the mesh alone: one quadrature
# makes them, and each field is then a dot product (``_weights``), rather than a
# quadrature of its own per field (14 of them took 13.6 s on AhmedML).

@tack.kernel
def _corner_weights(cells, points, weights, start, mask, out):
    # Each corner's share of its cell's integral of a field linear in its points'
    # values: its shape function's integral, the quadrature's weights times the
    # measure element times the shape function; 0 for a cell ``mask`` drops.
    for c in cells:
        first = start + cells.index(c) * cells.NUM_POINTS
        for j in range(cells.NUM_POINTS):
            out[first + j] = weights[0] * 0.0
        if mask[cells.entity_id(c)] != 0:
            for q in range(weights.shape[0]):
                d = weights[q] * _element(cells.geometry_jacobian(c, points[q]), cells.DIMENSION)
                for j in range(cells.NUM_POINTS):
                    out[first + j] += d * cells.shape_function(j, points[q])


@tack.func
def _local(cells, c, p):
    """Point ``p``'s place among cell ``c``'s points."""
    at = 0
    for j in range(cells.num_points(c)):
        if cells.point_id(c, j) == p:
            at = j
    return at


@tack.kernel
def _polyhedron_corner_weights(cells, corners, start, mask, out):
    # ``_polyhedron_integrals``' weight on each of the cell's points: each
    # sub-tetrahedron's volume over 4 to each of its corners, the cell point's
    # share spread evenly over the cell's points and a face point's over its face's.
    for c in cells:
        first = start + corners[cells.index(c)]
        n = cells.num_points(c)
        origin = cells.point_position(cells.point_id(c, 0))
        zero = origin[0] - origin[0]
        for j in range(n):
            out[first + j] = zero
        if mask[cells.entity_id(c)] != 0:
            xc = origin - origin
            for j in range(n):
                xc += cells.point_position(cells.point_id(c, j)) - origin
            xc = xc / n
            centre = zero
            for k in range(cells.num_faces(c)):
                size = cells.side_num_points(c, k)
                xf = origin - origin
                for j in range(size):
                    xf += cells.side_position(c, k, j) - origin
                xf = xf / size
                face = zero
                for j in range(size):
                    nxt = j + 1 if j + 1 < size else 0
                    a = cells.side_position(c, k, j) - origin - xc
                    b = cells.side_position(c, k, nxt) - origin - xc
                    w = a.dot(b.cross(xf - xc)) / 24.0
                    centre += w
                    face += w
                    out[first + _local(cells, c, cells.side_point_id(c, k, j))] += w
                    out[first + _local(cells, c, cells.side_point_id(c, k, nxt))] += w
                for j in range(size):
                    out[first + _local(cells, c, cells.side_point_id(c, k, j))] += face / size
            for j in range(n):
                out[first + j] += centre / n


@tack.kernel
def _polygon_corner_weights(cells, corners, start, mask, out):
    # ``_polygon_integrals``' weight on each of the polygon's points: each fan
    # triangle's signed area over 3 to each of its corners, the cell point's share
    # spread evenly over the polygon's points.
    for c in cells:
        first = start + corners[cells.index(c)]
        n = cells.num_points(c)
        origin = cells.side_position(c, 0, 0)
        zero = origin[0] - origin[0]
        for j in range(n):
            out[first + j] = zero
        if mask[cells.entity_id(c)] != 0:
            normal = origin - origin
            for k in range(cells.num_faces(c)):
                normal += (cells.side_position(c, k, 0) - origin).cross(
                    cells.side_position(c, k, 1) - origin)
            length = normal.norm()
            unit = normal / length if length > 0.0 else normal
            xc = origin - origin
            for j in range(n):
                xc += cells.point_position(cells.point_id(c, j)) - origin
            xc = xc / n
            centre = zero
            for k in range(cells.num_faces(c)):
                a = cells.side_position(c, k, 0) - origin - xc
                b = cells.side_position(c, k, 1) - origin - xc
                w = _signed_twice_area(a, b, unit) / 6.0
                centre += w
                out[first + _local(cells, c, cells.side_point_id(c, k, 0))] += w
                out[first + _local(cells, c, cells.side_point_id(c, k, 1))] += w
            for j in range(n):
                out[first + j] += centre / n


@tack.kernel
def _owned_cells(marks, skipped, mask):
    for c in range(mask.shape[0]):
        mask[c] = 1 if (marks[c] & skipped) == 0 else 0


@tack.kernel
def _weighted_chunks(values, weights, first, end, chunk, out, at, count):
    # The sum of value times weight over each of ``count`` chunks of ``chunk``
    # entries from chunk ``at``, those of entries ``first`` to ``end`` (``weights``
    # from ``first``, a batch's) added to what out[chunk] holds: a chunk a batch
    # splits continues where the batch before left it, in order. Accumulated in
    # ``out``'s type (f64 where the device has it). An entry of weight 0 adds
    # nothing: a cell left out, or a point only such cells use, may hold NaN or an
    # infinity, which times 0 is NaN.
    for k in range(count):
        total = out[at + k]
        for i in range(max((at + k) * chunk, first), min((at + k + 1) * chunk, end)):
            w = weights[i - first]
            if w != 0:
                total += values[i] * w
        out[at + k] = total


@tack.kernel
def _measure_chunks(weights, first, end, chunk, out, at, count):
    # ``_weighted_chunks`` of the measures themselves (each owned cell's measure
    # times 1): their sum, by the same chunks.
    for k in range(count):
        total = out[at + k]
        for i in range(max((at + k) * chunk, first), min((at + k + 1) * chunk, end)):
            w = weights[i - first]
            if w != 0:
                total += w
        out[at + k] = total


@tack.kernel
def _kept_chunks(values, measures, flags, skipped, keep, chunk, n, out):
    # ``_weighted_chunks`` by the cells' kept measures (``cell_geometry``'s), each
    # counted where ``flags[c] & skipped`` is ``keep`` (``_counted``): the masked
    # measures' sums, without a masked copy.
    for k in range(out.shape[0]):
        total = out[k]
        for i in range(k * chunk, min((k + 1) * chunk, n)):
            if (flags[i] & skipped) == keep:
                w = measures[i]
                if w != 0:
                    total += values[i] * w
        out[k] = total


@tack.kernel
def _kept_measure_chunks(measures, flags, skipped, keep, chunk, n, out):
    # ``_kept_chunks`` of the measures themselves: their sum, by the same chunks.
    for k in range(out.shape[0]):
        total = out[k]
        for i in range(k * chunk, min((k + 1) * chunk, n)):
            if (flags[i] & skipped) == keep:
                w = measures[i]
                if w != 0:
                    total += w
        out[k] = total


#: Entries a chunk of ``_weighted_chunks``: its sums go to the host, summed there in f64.
_CHUNK = 4096


def _chunk_sums(values, n):
    """The zeroed chunk sums of ``n`` entries like ``values`` (an array, or a
    ``(dtype, width)``): in f64 where the device has it, else in the values' type."""
    from tack.runtime.dispatch import get_backend

    dtype, width = values if isinstance(values, tuple) else (arrays.dtype_of(values),
                                                             arrays.width_of(values))
    acc = tack.f64 if get_backend().supports_f64 else dtype
    return tack.zeros((max(-(-n // _CHUNK), 1),), tack.vec(width, acc) if width else acc)


def _summed(out):
    """The chunk sums ``out`` summed in f64 on the host: a float, or an array for
    vector values."""
    return np.asarray(out.numpy(), np.float64).sum(axis=0)


def _weighted_sum(values, weights):
    """``sum_i values[i] weights[i]`` as a float (or an array, for vector values): by
    chunks on the device, in f64 where it has it, then in f64 on the host."""
    n = arrays.size_of(values)
    out = _chunk_sums(values, n)
    if n:
        _weighted_chunks(values, weights, 0, n, _CHUNK, out, 0, arrays.size_of(out))
    return _summed(out)


def _owned_mask(data):
    """A byte a cell: 1 for a cell the integrals count (owned, by the ghost marks,
    and of the mesh's dimension), else 0. For the stored corners alone
    (``_stored_point_weights``)."""
    mask = tack.empty((data.num_cells,), tack.u8)
    ghosts = data.ghosts
    if ghosts is not None and ghosts.cells is not None:
        from tack.dataset.ghosts import Ghosts

        if data.num_cells:
            _owned_cells(ghosts.cells, int(Ghosts.SKIPPED_CELLS), mask)
    else:
        mask.fill(1)
    return _top_cells(data, mask)


def _stored_point_weights(data, mask):
    """Each point's weight through every corner's, stored (`corner_layout`) and
    reduced over the point links; ``mask`` (``_owned_mask``) the cells counted.
    For polyhedra and polygons, whose corners ``_point_batches`` does not compute
    where it reads them; ``None`` where a group's cells are not ones it weighs."""
    from tack.dataset.algorithms._links import reduce_links
    from tack.dataset.topology import corner_layout, polyhedral_corners

    topology = data.topology
    top = topology.dimension
    start_of, total = corner_layout(topology)
    corners = tack.zeros((max(total, 1),), data.dtype)
    for group in data.launch_groups("cells", []):
        if not group.count or group.shape.DIMENSION != top:
            continue                                  # weighs nothing
        cells = data.domain_view("cells", group)
        start = start_of[group.root]
        if group.shape.REFERENCE:
            n = _per_axis(group.shape, _points_per_axis(data, 1, group.shape))
            _corner_weights(cells, *_tables(data, group.shape, n), start, mask, corners)
        elif group.shape.DIMENSION == 3:
            _polyhedron_corner_weights(cells, polyhedral_corners(topology)[0], start, mask,
                                       corners)
        elif group.shape.DIMENSION == 2:
            _polygon_corner_weights(cells, polyhedral_corners(topology)[0], start, mask,
                                    corners)
        else:
            return None
    weights = tack.zeros((data.num_points,), data.dtype)
    if total and data.num_points:
        offsets, entries = topology.point_links()
        reduce_links(offsets, entries, corners, "sum", weights)
    return weights


# ── Weights by batches ──────────────────────────────────────────────
#
# The cells' measures are ``cell_geometry``'s, kept with the mesh (problem-sized
# fields, read again by other filters), and read by the sums in place (``_kept_chunks``,
# the ownership mask applied as they are read). The points' weights are not stored
# for every corner (a 320^3 image's were 1.04 GB): they are computed for a batch of
# ``_BATCH`` points at a time, which every field's sums read before the next batch.
# Each weight is the stored one's bits, and a chunk of ``_weighted_chunks`` that two
# batches share is summed on in order, so the sums are a single pass's.
#
# - A box set's measures, which a hierarchy's box set (made for each call) would
#   not keep, are computed a batch of cells at a time by its groups' ``cell_geometry``
#   code (``_group_geometry``), for the group's cells whose ids fall in the batch:
#   ids grow with a group's cells, so they are a range of them, found by
#   ``_bounds``.
# - A point's weight is the sum, in its links' order, of what each corner's cell
#   gives it. A structured grid's points find their cells by index: the corners'
#   weights of the cells around a batch's points, a stretch of their ids, are
#   computed once (``_cell_corner_weights``) and read in the links' order
#   (``_grid_point_sums``). A mesh's points have no such order: every point's
#   weight is summed on, in its links' order, over the corners of a stretch of
#   cells at a time, whose weights are computed once (``_cell_corner_weights``,
#   ``_link_partial_sums``), so a mesh keeps a weight a point for the call, not one
#   a corner; the few points of more than 256 links are summed by segment_reduce's
#   chunks, their corners computed where they are read (``_CornerWeights``, a chain
#   of the shape groups). Polyhedra and polygons store their corners as before
#   (``_stored_point_weights``).

#: Cells or points a batch.
_BATCH = 1 << 20

#: Corners' weights a batch of points stores, in multiples of ``_BATCH``: those of the
#: cells around a structured grid's points (at least two layers of cells'), those of a
#: stretch of a mesh's cells.
_GRID_CORNERS = 8


@tack.device_class
class _ByIndex:
    """A group's cell ``n`` (its place in the group) as the loop index of its
    view: itself."""

    @tack.func
    def at(self, n):
        return n


@tack.device_class
class _ByIJ:
    """A group's cell ``n`` as ``(i, j)``, x fastest, ``cx`` cells a row."""

    def __init__(self, cx):
        self.cx = cx

    @tack.func
    def at(self, n):
        cx = tack.i64(self.cx)
        return [n % cx, n // cx]


@tack.device_class
class _ByIJK:
    """A group's cell ``n`` as ``(i, j, k)``, x fastest, ``cx`` by ``cy`` a layer."""

    def __init__(self, cx, cy):
        self.cx = cx
        self.cy = cy

    @tack.func
    def at(self, n):
        cx = tack.i64(self.cx)
        cy = tack.i64(self.cy)
        r = n // cx
        return [n - r * cx, r % cy, r // cy]


def _handle(view):
    """What gives ``view``'s loop index from a cell's place in its group: its loop
    runs over its cells in that order, by one index or by (i, j) or (i, j, k)."""
    walk = type(view).__tack_iterate__
    if isinstance(walk, str):
        return _ByIndex()
    if len(walk) == 2:
        return _ByIJ(int(view.cx))
    return _ByIJK(int(view.cx), int(view.cy))


@tack.kernel
def _bounds(cells, handle, cuts, count, out):
    # Each cut's place among the group's ``count`` cells: the first whose id is at
    # least the cut (a group's ids grow with its cells).
    for t in range(cuts.shape[0]):
        lo = tack.i64(0)
        hi = tack.i64(count)
        while lo < hi:
            mid = (lo + hi) // 2
            if cells.entity_id(handle.at(mid)) < cuts[t]:
                lo = mid + 1
            else:
                hi = mid
        out[t] = lo


@tack.kernel
def _batch_measures(cells, how, handle, lo, first, marks, skipped, count, out):
    # The measures of the group's cells lo to lo + count, at out[id - first]; a
    # literal 0 for a cell the ghost marks leave out (its measure times 0 would be
    # NaN where the measure is NaN or infinite).
    for t in range(count):
        c = handle.at(tack.i64(lo) + t)
        e = cells.entity_id(c)
        m, centroid = how.geometry(cells, c)
        out[e - first] = m if (marks[e] & skipped) == 0 else 0.0


def _marks(data):
    """``(marks, skipped)``: a cell is counted where ``marks[cell] & skipped`` is 0
    (``Ghosts.SKIPPED_CELLS``), every cell where it has no marks."""
    ghosts = data.ghosts
    if ghosts is not None and ghosts.cells is not None:
        from tack.dataset.ghosts import Ghosts

        return ghosts.cells, int(Ghosts.SKIPPED_CELLS)
    return arrays.ConstantArray(0, max(data.num_cells, 1), dtype=tack.u8), 0


def _counted(data):
    """``(flags, skipped, keep)``: a cell counts where ``flags[cell] & skipped`` is
    ``keep``. The ghost marks themselves (every cell where there are none), or
    where there are cells of a lower dimension than the mesh's, a byte a cell
    (``_owned_mask``, 1 for a cell counted)."""
    top = data.topology.dimension
    if any(g.count and g.shape.DIMENSION < top for g in data.launch_groups("cells", [])):
        return _owned_mask(data), 1, 1
    marks, skipped = _marks(data)
    return marks, skipped, 0


def _cell_batches(data, size):
    """``(first, count, measures)`` for each batch of ``size`` cells: the batch's
    measures (``measures[c - first]``) as ``cell_geometry`` gives them, 0 for a cell
    left out (ghost marks) or of a lower dimension than the mesh."""
    from tack.dataset.algorithms.cell_geometry import _group_geometry, curved

    n = data.num_cells
    if not n:
        return
    top = data.topology.dimension
    marks, skipped = _marks(data)
    groups = [g for g in data.launch_groups("cells", []) if g.count]
    whole = len(groups) == 1
    parts = []
    for group in groups:
        if group.shape.DIMENSION != top:
            continue                                  # measures nothing here
        cells = data.domain_view("cells", group)
        how = _quadrature_of(data, group) if curved(data) else _group_geometry(data, group)
        parts.append((group, cells, how, _handle(cells)))
    cuts = [*range(0, n, size), n]
    if whole:
        # One group of every cell: its places are the ids.
        places = [np.asarray(cuts, np.int64) for _ in parts]
    else:
        device_cuts = tack.array(np.asarray(cuts, np.int64))
        places = []
        for group, cells, how, handle in parts:
            found = tack.empty((len(cuts),), tack.i64)
            _bounds(cells, handle, device_cuts, group.count, found)
            places.append(found.numpy())
    measures = tack.empty((min(size, n),), data.dtype)
    covered = sum(group.count for group, *_ in parts) == n
    for b in range(len(cuts) - 1):
        first, count = cuts[b], cuts[b + 1] - cuts[b]
        if not covered:
            measures.fill(0)
        for (group, cells, how, handle), at in zip(parts, places):
            lo, hi = int(at[b]), int(at[b + 1])
            if hi > lo:
                _batch_measures(cells, how, handle, lo, first, marks, skipped, hi - lo,
                                measures)
        yield first, count, measures


@tack.func
def _corner_weight(cells, c, j, points, weights):
    # Corner j's share of cell c's integral of a field linear in its points'
    # values (``_corner_weights``'): the quadrature's weights times the measure
    # element times the shape function, summed in the same order.
    w = weights[0] * 0.0
    for q in range(weights.shape[0]):
        d = weights[q] * _element(cells.geometry_jacobian(c, points[q]), cells.DIMENSION)
        w += d * cells.shape_function(j, points[q])
    return w


@tack.kernel
def _cell_corner_weights(cells, handle, points, weights, lo, marks, skipped, count, out):
    # The corners' weights of the group's cells lo to lo + count, cell lo + t's at
    # out[t NUM_POINTS + j]: ``_corner_weights``' arithmetic, 0 for a cell left out.
    for t in range(count):
        c = handle.at(tack.i64(lo) + t)
        first = t * cells.NUM_POINTS
        for j in range(cells.NUM_POINTS):
            out[first + j] = weights[0] * 0.0
        if (marks[cells.entity_id(c)] & skipped) == 0:
            for q in range(weights.shape[0]):
                d = weights[q] * _element(cells.geometry_jacobian(c, points[q]), cells.DIMENSION)
                for j in range(cells.NUM_POINTS):
                    out[first + j] += d * cells.shape_function(j, points[q])


@tack.kernel
def _grid_point_sums(corners, place, lo, first, nx, ny, cx, cy, cz, count, out):
    # Each point's weight on a structured grid: its cells' corner weights (those of
    # cells lo on, ``_cell_corner_weights``, which hold every cell around the
    # points) summed in the order of the cells' ids, as the point links list them
    # and segment_reduce's ``_reduce_short`` adds them (the first, then each in
    # turn). ``place[a + 2 b + 4 d]`` is the corner at offset (a, b, d) in its cell.
    for t in range(count):
        p = tack.i64(first) + t
        i = p % nx
        r = p // nx
        j = r % ny
        k = r // ny
        acc = corners[0] * 0.0
        started = 0
        for dk in range(2):
            ck = k - 1 + dk
            for dj in range(2):
                cj = j - 1 + dj
                for di in range(2):
                    ci = i - 1 + di
                    if ci >= 0 and ci < cx and cj >= 0 and cj < cy and ck >= 0 and ck < cz:
                        e = ci + cx * (cj + cy * ck)
                        w = corners[(e - lo) * place.shape[0]
                                    + place[(1 - di) + 2 * (1 - dj) + 4 * (1 - dk)]]
                        if started == 1:
                            acc = acc + w
                        else:
                            acc = w
                            started = 1
        out[t] = acc


def _grid_cells_around(dims, cell_dims, first, end):
    """``(lo, hi)``: the lowest and highest ids of the cells around points ``first``
    to ``end`` of a structured grid (``dims`` points, ``cell_dims`` cells an axis,
    three each). Within a row a point's lowest and highest cells grow with it, and
    from row to row too, but for the first two rows, which reach the same cells,
    and the last two (likewise layers): the lowest is the first point's, or the
    second row's or layer's first; the highest the last point's, or the one-but-last
    row's or layer's last."""
    nx, ny, _ = dims
    cx, cy, cz = cell_dims

    def around(p):
        i, j, k = p % nx, (p // nx) % ny, p // (nx * ny)
        low = max(i - 1, 0) + cx * (max(j - 1, 0) + cy * max(k - 1, 0))
        high = min(i, cx - 1) + cx * (min(j, cy - 1) + cy * min(k, cz - 1))
        return low, high

    last = end - 1
    firsts = [q for q in (first, (first // nx + 1) * nx, (first // (nx * ny) + 1) * nx * ny)
              if q <= last]
    lasts = [q for q in (last, (last // nx) * nx - 1, (last // (nx * ny)) * nx * ny - 1)
             if q >= first]
    return min(around(q)[0] for q in firsts), max(around(q)[1] for q in lasts)


#: Each shape's corner at offset (a, b, d) in its cell, at a + 2 b + 4 d.
_GRID_PLACES = {shapes.Line: (0, 1), shapes.Quad: (0, 1, 3, 2),
                shapes.Hexahedron: (0, 1, 3, 2, 4, 5, 7, 6)}


@tack.kernel
def _link_partial_sums(cells, handle, offsets, entries, corners, n0, first, end, limit, count,
                       out):
    # Each point's weight summed on over its links to corners first to end (the
    # corners of the group's cells n0 on, ``corners[e - first]``), in its links'
    # order, from what out[point] holds: a point's links are in corner order, so
    # those to a stretch of corners are a stretch of them, and stretches taken in
    # corner order add as segment_reduce's ``_reduce_short`` does. The thread of a
    # point's first corner in the stretch adds them all; a point of more than
    # ``limit`` links is left to segment_reduce's chunks (``_long_point_weights``).
    for t in range(count):
        e = tack.i64(first) + t
        n = tack.i64(n0) + t // cells.NUM_POINTS
        p = cells.point_id(handle.at(n), t - (n - n0) * cells.NUM_POINTS)
        b = tack.i64(offsets[p])
        stop = tack.i64(offsets[p + 1])
        if stop - b <= limit:
            lo = b
            hi = stop
            while lo < hi:
                mid = (lo + hi) // 2
                if entries[mid] < first:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < stop and entries[lo] == e:
                acc = out[p]
                k = lo
                while k < stop and entries[k] < end:
                    acc = acc + corners[entries[k] - first]
                    k += 1
                out[p] = acc


@tack.kernel
def _count_long(offsets, limit, count, n):
    # The points of more than ``limit`` links, counted.
    for p in range(n):
        if offsets[p + 1] - offsets[p] > limit:
            tack.atomic_add(count, 0, 1)


@tack.kernel
def _long_points(offsets, limit, flags, n):
    # 1 for a point of more than ``limit`` links.
    for p in range(n):
        flags[p] = 1 if offsets[p + 1] - offsets[p] > limit else 0


def _long_point_weights(data, offsets, entries, chain, total, out):
    """The weights of the points of more than ``segmented._CHUNK`` links, summed as
    ``segment_reduce`` sums them (by chunks), each corner's weight computed where
    it is read (``chain``): rare, a pole's."""
    from tack.algorithms import segmented
    from tack.arrays import Permutation

    n = data.num_points
    count = tack.zeros((1,), tack.i32)
    _count_long(offsets, segmented._CHUNK, count, n)
    if not int(count[0]):
        return
    flags = tack.empty((n,), tack.i32)
    _long_points(offsets, segmented._CHUNK, flags, n)
    starts, stops, ids, nlong = segmented._long(offsets, flags, count, n)
    del flags
    values = Permutation(entries, _CornerWeights(chain, total, data.dtype, data._device))
    sums = tack.empty((nlong,), data.dtype)
    identity = tack.zeros((1,), data.dtype)
    segmented._reduce(values, starts, 0, stops, 0, nlong, arrays.size_of(values),
                      segmented._OPS["sum"], sums, identity)
    segmented._scatter_long(ids, starts, stops, sums, segmented._OPS["sum"], out, nlong)


@tack.device_class
class _ShapeCorners:
    """A shape group's corners from ``start`` in `corner_layout` (cell ``n``'s
    ``NUM_POINTS`` from ``start + n NUM_POINTS``): each one's weight computed when
    read (``_corner_weight``), 0 for a cell the marks leave out."""

    def __init__(self, cells, handle, points, weights, marks, skipped, start):
        self.cells = cells
        self.handle = handle
        self.points = points
        self.weights = weights
        self.marks = marks
        self.skipped = skipped
        self.start = start

    @tack.func
    def weight(self, e):
        i = tack.i64(e) - self.start
        n = i // self.cells.NUM_POINTS
        c = self.handle.at(n)
        w = self.weights[0] * 0.0
        if (self.marks[self.cells.entity_id(c)] & self.skipped) == 0:
            w = _corner_weight(self.cells, c, i - n * self.cells.NUM_POINTS, self.points,
                               self.weights)
        return w


@tack.device_class
class _NoCorners:
    """A group's corners that weigh nothing: its cells are of a lower dimension than
    the mesh's. ``zero`` gives the type."""

    def __init__(self, zero):
        self.zero = zero

    @tack.func
    def weight(self, e):
        return self.zero[0] * 0.0


@tack.device_class
class _Either:
    """Corners of several groups: entries before ``end`` are ``here``'s, the rest
    ``rest``'s (another ``_Either``, or the last group's)."""

    def __init__(self, here, end, rest):
        self.here = here
        self.end = end
        self.rest = rest

    @tack.func
    def weight(self, e):
        if e < self.end:
            return self.here.weight(e)
        return self.rest.weight(e)


@tack.device_class
class _CornerWeights(_Implicit):
    """Every corner's weight by its `corner_layout` entry, computed when read from
    ``corners`` (a group's, or an ``_Either`` of several)."""

    def __init__(self, corners, size, dtype, device):
        self.corners = corners
        self._found = device
        _metadata(self, size, None, dtype)

    @property
    def _device(self):
        return self._found

    @tack.func
    def get(self, e):
        return self.corners.weight(e)


def _point_weighing(data):
    """How point data is weighed: ``"computed"`` (``_point_batches``), ``"stored"``
    where polyhedra or polygons store their corners (``_stored_point_weights``), or
    None where it is not (integrated cell by cell): a topology other than an
    unstructured or a structured one, a geometry other than ``H1``, or polylines."""
    from tack.dataset.topology import StructuredTopology, UnstructuredTopology

    if (not isinstance(data.topology, (UnstructuredTopology, StructuredTopology))
            or not isinstance(data.geometry.space, H1)):
        return None
    top = data.topology.dimension
    shaped = [g.shape for g in data.launch_groups("cells", []) if g.count
              and g.shape.DIMENSION == top]
    if all(shape.REFERENCE for shape in shaped):
        return "computed"
    if any(not shape.REFERENCE and shape.DIMENSION not in (2, 3) for shape in shaped):
        return None
    return "stored"


def _point_batches(data, size):
    """``(first, count, weights)`` for each batch of points, where
    ``_point_weighing`` says ``"computed"``: each point's weight, the bits the
    stored corners' sum over its links gives (``_stored_point_weights``). A
    structured grid's batches are of at most ``size`` points; a mesh's one, every
    point's."""
    from tack.algorithms import segmented
    from tack.dataset.topology import StructuredTopology, corner_layout

    topology = data.topology
    top = topology.dimension
    groups = [g for g in data.launch_groups("cells", []) if g.count]
    npoints = data.num_points
    marks, skipped = _marks(data)
    if not npoints:
        return
    if not groups:
        weights = tack.zeros((min(size, npoints),), data.dtype)
        for first in range(0, npoints, size):
            yield first, min(size, npoints - first), weights
        return

    def rule(group):
        n = _per_axis(group.shape, _points_per_axis(data, 1, group.shape))
        return _tables(data, group.shape, n)

    if isinstance(topology, StructuredTopology):
        (group,) = groups
        cells = data.domain_view("cells", group)
        handle = _handle(cells)
        dims = tuple(topology.point_dims) + (1,) * (3 - len(topology.point_dims))
        cell_dims = tuple(max(d - 1, 1) for d in dims)
        place = _table(("grid places", group.shape), _GRID_PLACES[group.shape], tack.i32)
        points, rule_weights = rule(group)
        # Points a batch whose cells' corners fit: the cells around a stretch of
        # points reach a cell, a row and a layer of cells before its own count; a
        # batch takes at least that many points.
        reach = (1 + (cell_dims[0] if dims[1] > 1 else 0)
                 + (cell_dims[0] * cell_dims[1] if dims[2] > 1 else 0))
        step = max(_GRID_CORNERS * size // group.shape.NUM_POINTS - reach, reach)
        cells_kept = min(step + reach, group.count)
        weights = tack.empty((min(step, npoints),), data.dtype)
        corners = tack.empty((cells_kept * group.shape.NUM_POINTS,), data.dtype)
        for first in range(0, npoints, step):
            count = min(step, npoints - first)
            lo, hi = _grid_cells_around(dims, cell_dims, first, first + count)
            _cell_corner_weights(cells, handle, points, rule_weights, lo, marks, skipped,
                                 hi + 1 - lo, corners)
            _grid_point_sums(corners, place, lo, first, dims[0], dims[1], *cell_dims, count,
                             weights)
            yield first, count, weights
        return
    # A mesh's: every point's weight summed on over the corners of a stretch of
    # cells at a time, whose weights are computed once (``_link_partial_sums``).
    start_of, total = corner_layout(topology)
    offsets, entries = topology.point_links()
    weights = tack.zeros((npoints,), data.dtype)
    parts = []
    for group in groups:
        start = start_of[group.root]
        end = start + group.count * group.shape.NUM_POINTS
        if group.shape.DIMENSION != top:
            parts.append((_NoCorners(_table(("zero", data.dtype), (0,), data.dtype)), end))
            continue                                  # its corners weigh 0
        cells = data.domain_view("cells", group)
        handle = _handle(cells)
        points, rule_weights = rule(group)
        parts.append((_ShapeCorners(cells, handle, points, rule_weights, marks, skipped, start),
                      end))
        np_ = group.shape.NUM_POINTS
        step = max(_GRID_CORNERS * size // np_, 1)
        corners = tack.empty((min(step, group.count) * np_,), data.dtype)
        for n0 in range(0, group.count, step):
            count = min(step, group.count - n0)
            _cell_corner_weights(cells, handle, points, rule_weights, n0, marks, skipped, count,
                                 corners)
            _link_partial_sums(cells, handle, offsets, entries, corners, n0, start + n0 * np_,
                               start + (n0 + count) * np_, segmented._CHUNK, count * np_,
                               weights)
        del corners
    chain = parts[-1][0]
    for corners, end in reversed(parts[:-1]):
        chain = _Either(corners, end, chain)
    _long_point_weights(data, offsets, entries, chain, total, weights)
    yield 0, npoints, weights


class _Sums:
    """The sums ``integrate`` takes of a piece by weights: the owned cells' measure,
    and each field given (``add``) as a weighted sum of its values, cell data by the
    cells' measures and point data by the points' weights. The weights are made by
    batches (``_cell_batches``, ``_point_batches``), each read by every field before
    the next; ``run`` makes them."""

    def __init__(self, data):
        self.data = data
        self.cells = []
        self.points = []
        self.weighing = _point_weighing(data)
        self._stored = None

    def add(self, on, values):
        """Sums ``values`` (on ``"cells"`` or ``"points"``), when ``run`` runs;
        returns its chunk sums, which ``_summed`` adds up."""
        n = arrays.size_of(values)
        out = _chunk_sums(values, n)
        if on == "points" and self.weighing == "stored":
            if self._stored is None:
                self._stored = _stored_point_weights(self.data, _owned_mask(self.data))
            if n:
                _weighted_chunks(values, self._stored, 0, n, _CHUNK, out, 0,
                                 arrays.size_of(out))
            return out
        (self.cells if on == "cells" else self.points).append((values, n, out))
        return out

    def run(self, f64):
        """Sums every field added, and gives the owned cells' measure: summed as the
        fields are where the device has f64, else in f64 on the host
        (``owned_values``). The measures are ``cell_geometry``'s, kept with the mesh,
        except a box set's, made for one call, which are computed by batches here
        and dropped."""
        from tack.dataset.box_set import BoxSetTopology

        if isinstance(self.data.topology, BoxSetTopology):
            measure = self._by_batches(f64)
        else:
            measure = self._by_kept(f64)
        if self.points:
            for first, count, weights in _point_batches(self.data, _BATCH):
                for values, size, out in self.points:
                    _accumulate(values, weights, first, count, size, out)
        return measure

    def _by_kept(self, f64):
        """The measure and the cell data's sums by ``cell_geometry``'s measures,
        made and kept with the mesh on first use."""
        from tack.dataset.algorithms.cell_geometry import cell_geometry
        from tack.dataset.ghosts import owned_values

        data = self.data
        n = data.num_cells
        measures = arrays.materialize(cell_geometry(data).measure.values)
        flags, skipped, keep = _counted(data)
        for values, size, out in self.cells:
            if size:
                _kept_chunks(values, measures, flags, skipped, keep, _CHUNK, size, out)
        if not f64:                             # the host's f64 sum, not the device's f32
            if keep:                            # cells of a lower dimension: zeroed
                measures = _top_cells(data, measures.copy())
            owned = owned_values(data, Field(Values(data, "cells"), measures))
            return float(np.sum(np.asarray(owned.numpy(), np.float64)))
        out = _chunk_sums((data.dtype, None), n)
        if n:
            _kept_measure_chunks(measures, flags, skipped, keep, _CHUNK, n, out)
        return float(_summed(out))

    def _by_batches(self, f64):
        """The measure and the cell data's sums by measures computed a batch of cells
        at a time (``_cell_batches``)."""
        from tack.dataset.ghosts import owned_values

        data = self.data
        n = data.num_cells
        measures = _chunk_sums((data.dtype, None), n)
        whole = None
        for first, count, weights in _cell_batches(data, _BATCH if f64 else n):
            if f64:
                _accumulate(None, weights, first, count, n, measures)
            else:
                whole = weights
            for values, size, out in self.cells:
                _accumulate(values, weights, first, count, size, out)
        weights = None                              # the last batch, let go
        if f64:
            return float(_summed(measures))
        if whole is None:
            return 0.0
        owned = owned_values(data, Field(Values(data, "cells"), whole))
        return float(np.sum(np.asarray(owned.numpy(), np.float64)))


def _accumulate(values, weights, first, count, n, out):
    """A batch's part of the chunk sums ``out``: of ``values`` times ``weights``, or
    of the weights alone (``values`` None), entries ``first`` to ``first + count``
    of ``n``; a chunk a batch splits continues where the batch before left it."""
    end = min(first + count, n)
    if first >= end:
        return
    at = first // _CHUNK
    chunks = (end - 1) // _CHUNK - at + 1
    if values is None:
        _measure_chunks(weights, first, end, _CHUNK, out, at, chunks)
    else:
        _weighted_chunks(values, weights, first, end, _CHUNK, out, at, chunks)


def quadrature(shape, n):
    """``(points, weights)``: ``n``-point Gauss-Legendre rules along each axis of
    ``shape``'s reference element, collapsed onto a simplex (Duffy: the triangle
    ``(u, v (1 - u))`` weighted by ``1 - u``, the tetrahedron likewise) and a wedge
    (the triangle's rule times the segment's). A pyramid's reference element is the
    unit cube -- its map collapses the top itself -- so it takes the cube's.
    ``points`` are ``(m, 3)``, the weights sum to the element's measure, and a
    polynomial of degree ``2 n - 1`` along each axis of the cube (fewer collapsed)
    integrates exactly."""
    d = shape.DIMENSION
    if d == 0:
        return np.zeros((1, 3)), np.ones(1)     # a vertex: its point, measure 0
    x, w = np.polynomial.legendre.leggauss(int(n))
    x, w = (x + 1) / 2, w / 2
    if shape in (shapes.Triangle, shapes.Tetra, shapes.Wedge):
        u, v = np.meshgrid(x, x, indexing="ij")
        wu, wv = np.meshgrid(w, w, indexing="ij")
        if shape is shapes.Tetra:
            u, v, t = np.meshgrid(x, x, x, indexing="ij")
            wu, wv, wt = np.meshgrid(w, w, w, indexing="ij")
            points = np.stack([u, v * (1 - u), t * (1 - u) * (1 - v)], -1).reshape(-1, 3)
            return points, (wu * wv * wt * (1 - u) ** 2 * (1 - v)).reshape(-1)
        tri = np.stack([u, v * (1 - u)], -1).reshape(-1, 2)
        tri_w = (wu * wv * (1 - u)).reshape(-1)
        if shape is shapes.Triangle:
            return np.c_[tri, np.zeros(len(tri))], tri_w
        points = np.array([[a, b, z] for a, b in tri for z in x])
        return points, np.outer(tri_w, w).reshape(-1)
    grids = np.meshgrid(*([x] * d), indexing="ij")
    weights = np.prod(np.meshgrid(*([w] * d), indexing="ij"), axis=0).reshape(-1)
    points = np.stack([g.reshape(-1) for g in grids], -1)
    return np.c_[points, np.zeros((len(points), 3 - d))], weights


def _order(space):
    """The polynomial order a space's values carry along an axis: an evaluated
    space's ``integration_order``."""
    if space.evaluated:
        if space.integration_order is None:
            raise TypeError(f"integrate needs {space!r} to give its integration_order")
        return int(space.integration_order)
    if isinstance(space, (Constant, Values)):
        return 0 if isinstance(space, Constant) or space.on == "cells" else 1
    if getattr(space, "varies", False):
        return space.max_order                  # an order per cell: the highest
    return max(int(getattr(space, "order", 1)), 0)


def _tables(data, shape, n):
    """The rule of ``n`` points an axis for ``shape`` as device arrays in the
    geometry's float type."""
    points, weights = quadrature(shape, n)
    dtype = data.dtype
    p = tack.empty((len(points),), tack.vec(3, dtype))
    tack.copyto(p, points.astype(dtype.numpy_dtype))
    w = tack.empty((len(weights),), dtype)
    tack.copyto(w, weights.astype(dtype.numpy_dtype))
    return p, w


_TENSOR = (shapes.Line, shapes.Pixel, shapes.Quad, shapes.Voxel, shapes.Hexahedron)

#: Gauss points an axis on a quad, at least: a quad out of plane has an area element
#: (|J0 x J1|, a square root) no rule integrates exactly; four points an axis give
#: its bilinear patch's area within rounding unless it is twisted far out of plane
#: (a saddle of unit height on a unit square: 6e-5).
_QUAD_POINTS = 4


def _per_axis(shape, n):
    """``n`` points an axis, or ``_QUAD_POINTS`` on a quad if more."""
    return max(n, _QUAD_POINTS) if shape is shapes.Quad else n


def _points_per_axis(data, field_order, shape=None):
    """Enough Gauss points an axis for a field of ``field_order`` on ``data``'s
    geometry: the integrand's degree along an axis is at most the field's plus the
    measure element's (the dimension times the geometry's order), and a collapsed
    rule loses one more an axis. Given a ``shape`` that is a tensor product (no
    collapse), the fewest that are exact there: the measure element's degree along
    an axis is one less, and a rule of n points is exact to degree 2 n - 1."""
    g = _order(data.geometry.space)
    if shape in _TENSOR:
        return max(1, (field_order + shape.DIMENSION * g + 1) // 2)
    dimension = data.topology.dimension
    return max(1, (field_order + dimension * g + dimension) // 2 + 1)


def cell_measures(data, n=None):
    """``(measures, centroids)`` of every cell with a reference element, by quadrature
    (``n`` points an axis, by default enough for the geometry): the curved cells'
    ``cell_geometry``."""
    from tack.dataset.algorithms.cell_geometry import _measured

    vec = tack.vec(3, data.dtype)
    measures = tack.empty((data.num_cells,), data.dtype)
    centroids = tack.empty((data.num_cells,), vec)
    for group in data.launch_groups("cells", []):
        if group.count:
            _measured(data.domain_view("cells", group), _quadrature_of(data, group, n),
                      measures, centroids)
    return measures, centroids


def _quadrature_of(data, group, n=None):
    """``_Quadrature`` for ``group``'s cells: ``n`` points an axis, by default enough
    for the geometry (at least ``_QUAD_POINTS`` on a quad)."""
    if n is None:
        n = _per_axis(group.shape, _points_per_axis(data, 0))
    return _Quadrature(*_tables(data, group.shape, n))


def _group_integrals(data, field, group, order, out):
    """``group``'s cells' integrals of ``field`` into ``out``, on the fewest Gauss
    points exact for the shape: by sum factorization (``_tensor_integrals``,
    ``_tensor_vector_integrals``) for a field in a tensor basis on hexahedra or
    voxels, its measure element too on a curved tensor geometry (``_TensorElements``);
    by a value a point (``_cell_integrals``) otherwise."""
    cells = data.domain_view("cells", group)
    view = field.view(group)
    n = _per_axis(group.shape, _points_per_axis(data, order, group.shape))
    width = arrays.width_of(field.values)
    if group.shape in _TENSOR and group.shape.DIMENSION == 3 and isinstance(
            view, views._TensorBasis):
        geo = _TensorElements() if isinstance(cells, views._TensorGeometry) else \
            _PointElements()
        if width:
            _tensor_vector_integrals(cells, view, _rule(data, n, width), geo, out)
        else:
            _tensor_integrals(cells, view, _rule(data, n), geo, out)
    else:
        _cell_integrals(cells, view, *_tables(data, group.shape, n), out)


def _cell_values(data, field):
    """Each cell's integral of ``field`` (a field with a basis), by quadrature."""
    field = _with_basis(data, field)
    width = arrays.width_of(field.values)
    dtype = arrays.dtype_of(field.values)
    out = tack.zeros((data.num_cells,), tack.vec(width, dtype) if width else dtype)
    order = _order(field.space)
    top = data.topology.dimension
    for group in data.launch_groups("cells", [field]):
        if group.count and group.shape.DIMENSION == top:
            # The fewest points exact for the shape (2 an axis on a hexahedron for
            # order 1, not the 4 a collapsed rule needs).
            _group_integrals(data, field, group, order, out)
    return out


def _on_points(space):
    """Whether ``space`` holds one value a point: linear on polyhedra's pieces."""
    return ((isinstance(space, H1) and space.order == 1 and space.dofs is None
             and space.basis is None)
            or (isinstance(space, Values) and space.on == "points"))


def _no_reference_values(data, field):
    """Each polyhedron's, polygon's or polyline's integral of a point field, exact
    on the pieces it is linear on."""
    values = arrays.materialize(field.values)
    width = arrays.width_of(values)
    dtype = arrays.dtype_of(values)
    out = tack.zeros((data.num_cells,), tack.vec(width, dtype) if width else dtype)
    for group in data.launch_groups("cells", []):
        if not group.count or group.shape.REFERENCE:        # shapes beside polyhedra
            continue
        cells = data.domain_view("cells", group)
        if group.shape.DIMENSION == 3:
            _polyhedron_integrals(cells, values, out)
        elif group.shape.DIMENSION == 2:
            _polygon_integrals(cells, values, out)
        elif group.shape is shapes.PolyLine:
            _polyline_integrals(cells, values, out)
    return out


@tack.kernel
def _times_measures(cells, values, measures, out):
    for c in cells:
        e = cells.entity_id(c)
        out[e] = values[e] * measures[e]


def _mixed_cell_values(data, field, measures):
    """Each cell's integral of ``field`` on a topology with polyhedra beside its
    shapes: a shape's by quadrature, a polyhedron's exactly on its sub-tetrahedra
    (point data) or as its value times its measure (cell data, ``measures``)."""
    field = _with_basis(data, field)
    space = field.space
    if not (_on_points(space) or isinstance(space, Constant)):
        raise NotImplementedError(
            f"integrating {space!r} needs a reference element (polyhedra integrate cell "
            "data and point data)")
    width = arrays.width_of(field.values)
    dtype = arrays.dtype_of(field.values)
    out = tack.zeros((data.num_cells,), tack.vec(width, dtype) if width else dtype)
    values = arrays.materialize(field.values)
    order = _order(space)
    for group in data.launch_groups("cells", [field]):
        if not group.count:
            continue
        cells = data.domain_view("cells", group)
        if group.shape.REFERENCE:
            _group_integrals(data, field, group, order, out)
        elif isinstance(space, Constant):
            _times_measures(cells, values, measures, out)
        elif group.shape.DIMENSION == 3:
            _polyhedron_integrals(cells, values, out)
        else:
            _polygon_integrals(cells, values, out)
    return out


def _piece(data, names):
    """One dataset's owned cells' measure and integrals, summed in cell order (f64):
    ``names`` as ``_names`` gives them. Each sum leaves duplicate, hidden and
    refined cells out (``Ghosts.SKIPPED_CELLS``, as ``owned_values`` does), so the
    dataset is taken as it is, not extracted (#404). The cells' measures are
    ``cell_geometry``'s, kept with the mesh; the points' weights are computed by
    batches where the sums read them (``_Sums``), none kept."""
    from tack.dataset.ghosts import owned_values
    from tack.runtime.dispatch import get_backend

    f64 = get_backend().supports_f64
    if f64:
        # The owned cells' measures summed as the fields are, by chunks in f64 on the
        # device, not copied to the host (21.5M of AhmedML's: 0.1 s of 0.17 on CUDA);
        # refused, as owned_values refuses, where the cells' marks were lost.
        from tack.dataset.ghosts import refuse_lost

        refuse_lost(data, Values(data, "cells"))
    given = [field for _, field in names]
    sums = _Sums(data)
    values = {}
    field_units = {}
    for (name, _), field in zip(names, given):
        field = _field(data, field)
        field_units[name] = field.unit
        if not getattr(data.topology, "reference_cells", True):
            field = field.space.stored(field, data)
        # Point data and cell data: a weighted sum of their values.
        space = _with_basis(data, field).space
        if _on_points(space) and sums.weighing is not None:
            values[name] = sums.add("points", arrays.materialize(field.values))
            continue
        if isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells"):
            values[name] = sums.add("cells", arrays.materialize(field.values))
            continue
        if data.topology.mixed:
            # Polyhedra beside the shapes: each group its own way, cell by cell (cell
            # data, which needs the measures, is summed above).
            per_cell = _top_cells(data, _mixed_cell_values(data, field, None))
            values[name] = np.asarray(owned_values(data, Field(Values(data, "cells"), per_cell))
                                      .numpy(), np.float64).sum(axis=0)
            continue
        if not getattr(data.topology, "reference_cells", True):
            space = _with_basis(data, field).space
            if not _on_points(space):
                raise NotImplementedError(
                    f"integrating {space!r} needs a reference element (polygons and "
                    "polyhedra integrate cell data and point data)")
            per_cell = _top_cells(data, _no_reference_values(data, field))
            values[name] = np.asarray(owned_values(data, Field(Values(data, "cells"),
                                                               per_cell)).numpy(),
                                      np.float64).sum(axis=0)
            continue
        per_cell = _cell_values(data, field)
        values[name] = np.asarray(owned_values(data, Field(Values(data, "cells"), per_cell))
                                  .numpy(), np.float64).sum(axis=0)
    measure = sums.run(f64)
    values = {name: _summed(v) if isinstance(v, tack.Array) else v
              for name, v in values.items()}
    return measure, values, field_units


@on_inputs_device
def integrate(data, fields=None, level=None):
    """Computes a dataset's measure and the integral over it of each field.

    It gives them as VTK's ``vtkIntegrateAttributes`` does.

    Each cell is integrated by Gauss quadrature in its reference element
    through its own map (``quadrature``: collapsed onto simplices and wedges),
    with enough points for the field's order and the geometry's, so a curved
    geometry and a field of any order (``H1``, ``L2``, point and cell data)
    integrate exactly, to rounding. An evaluated field (an expression's) is
    integrated through its view in the same way, with points for its space's
    ``integration_order``: exact where the field is a polynomial of that
    order, a quadrature approximation where it is not. Polyhedra, polygons
    and polylines take their measure from ``cell_geometry`` and integrate
    cell data and point data, which is linear on their pieces
    (sub-tetrahedra, triangles, segments), exactly.

    Only the cells of the mesh's dimension count, as in VTK: a volume's
    integrals leave out its surfaces, lines and vertices. Only owned cells
    count (ghost marks), and a ``PartitionedDataSet`` sums its pieces over
    every rank, in the pieces' order. Of an ``AMRDataSet``, it runs over the
    box set (``amr.box_set()``, or one ``level``'s), its refined cells left
    out, as the box set masks them, so each region is integrated once, at
    its finest level; over MPI ranks the ranks' sums are added.

    Parameters
    ----------
    data : DataSet or PartitionedDataSet or AMRDataSet
        The dataset.
    fields : sequence of str or dict, optional
        Names, or a mapping of names to field arguments, each integral under
        its name; by default every field with a basis or on the cells. Of an
        ``AMRDataSet``, names alone.
    level : int, optional
        Of an ``AMRDataSet``, one level's boxes alone; every level by
        default.

    Returns
    -------
    Integrals
        ``(measure, measure_unit, values, units)``.

    Raises
    ------
    TypeError
        If a ``Field`` is given unnamed, a field is not given by name over
        pieces or of an ``AMRDataSet``, or an evaluated field's space gives
        no ``integration_order``.
    ValueError
        If the pieces do not have the same fields to integrate, or ``level``
        is given for a dataset that is not an ``AMRDataSet``.
    NotImplementedError
        If a field other than point or cell data is on cells without a
        reference element.
    """
    from tack.dataset.algorithms._common import _measure_unit
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.partitioned import PartitionedDataSet, agree

    if isinstance(data, AMRDataSet):
        if fields is None or is_field_key(fields):
            names = None if fields is None else [fields]
        elif hasattr(fields, "items"):
            names = list(fields.values())
        else:
            names = list(fields)
        if names is not None and not all(isinstance(n, str) for n in names):
            raise TypeError("integrate of an AMRDataSet takes its fields by name")
        return integrate(PartitionedDataSet([data.box_set(names, level)], data.world), fields)
    if level is not None:
        raise ValueError("level is for an AMRDataSet")

    if isinstance(data, PartitionedDataSet):
        from tack.dataset.algorithms.statistics import _over_pieces

        pieces = list(data)
        # Refused alike on every rank, a rank without pieces too: from the arguments.
        given = (list(fields.values()) if hasattr(fields, "items") else
                 [] if fields is None else
                 [fields] if is_field_key(fields) or isinstance(fields, Field) else list(fields))
        if any(isinstance(field, Field) for field in given):
            raise TypeError("integrate over a PartitionedDataSet takes fields by name or "
                            "as objects whose on(piece) gives the piece's: a Field belongs "
                            "to one partition's topology")
        if not hasattr(fields, "items") and any(not is_field_key(f) for f in given):
            raise TypeError("integrate names each Field it is given: pass {name: field}")

        def mine():
            # This rank's names, measure unit and fields' units, every piece's
            # checked: the same names on each, one unit each, so that a piece
            # without a field, or in another unit, fails on every rank.
            if not pieces:
                return None
            return _schema_over(pieces, fields, "integrate over a PartitionedDataSet's "
                                "partitions")

        # Every rank's, the same on every rank with pieces, so that sums of values
        # in two units are refused on every rank; a rank without pieces gets them too.
        held = [m for m in agree(data.world, mine) if m is not None]
        labels, measure_unit = _schema_across(
            held, "integrate over a PartitionedDataSet's ranks") if held else ([], None)
        names = _names(pieces[0], fields) if pieces else [(name, name) for name in labels]
        parts = _over_pieces(data, lambda piece: _piece(piece, names))
        # Every piece's fields' units, every rank's (so every rank refuses alike):
        # one each, or the sums would add values in two units.
        field_units = {name: units.common(f"integrate over a PartitionedDataSet's field "
                                          f"{name!r}", [u[name] for _, _, u in parts])
                       for name in labels}
        measure = math.fsum(m for m, _, _ in parts)
        values = {name: np.sum([v[name] for _, v, _ in parts], axis=0) for name in labels}
    else:
        names = _names(data, fields)
        measure, values, field_units = _piece(data, names)
        measure_unit = _measure_unit(data)
    out_units = {}
    for name, label in field_units.items():
        if isinstance(label, tuple):
            components = [units.derived(u, measure_unit) for u in label]
            out_units[name] = units.for_components(components, len(components))
        else:
            out_units[name] = units.derived(label, measure_unit)
    return Integrals(measure=measure, measure_unit=measure_unit,
                     values={name: (float(v) if np.ndim(v) == 0 else tuple(map(float, v)))
                             for name, v in values.items()},
                     units=out_units)


def _schema_over(pieces, fields, what):
    """``(names, measure unit)`` of ``pieces``, which must have the same fields to
    integrate (``_names``, in any order) and one unit for the measure
    (``units.common``: unknown where one is). The fields' units are compared
    where every piece's integrals are, with no field evaluated twice."""
    from tack.dataset.algorithms._common import _measure_unit

    found = [_names(piece, fields) for piece in pieces]
    labels = [name for name, _ in found[0]]
    for i, names in enumerate(found[1:], 1):
        if sorted(name for name, _ in names) != sorted(labels):
            raise ValueError(f"{what} need the same fields to integrate: 0 has {labels}, {i} "
                             f"{[name for name, _ in names]} (choose fields=)")
    return labels, units.common(f"{what}' geometry", [_measure_unit(p) for p in pieces])


def _schema_across(schemas, what):
    """``_schema_over``'s of every rank with pieces as one: the same names, one
    measure unit."""
    labels, _ = schemas[0]
    for other, _ in schemas[1:]:
        if sorted(other) != sorted(labels):
            raise ValueError(f"{what} need the same fields to integrate, not {labels} and "
                             f"{other} (choose fields=)")
    return labels, units.common(f"{what}' geometry", [m for _, m in schemas])


def _names(data, fields):
    """``[(name, field)]``, each field a field argument (``_field``): every stored
    field with a basis or on the cells by default, the names given, or a mapping's
    entries. Names and ``Field``s are checked here; an object whose ``on(data)``
    gives the field is resolved once a piece, where it is integrated."""
    if fields is None:
        return [(name, name) for name, field in data.fields.items()
                if isinstance(field.space, (H1, L2, Constant)) or field.space.evaluated
                or (isinstance(field.space, Values) and field.space.on in ("points", "cells"))]
    if hasattr(fields, "items"):
        names = list(fields.items())
    else:
        entries = [fields] if is_field_key(fields) or isinstance(fields, Field) else list(fields)
        if any(not is_field_key(entry) for entry in entries):
            raise TypeError("integrate names each Field it is given: pass {name: field}")
        names = [(entry, entry) for entry in entries]
    for _, field in names:
        if is_field_key(field) or isinstance(field, Field):
            _field(data, field)
    return names
