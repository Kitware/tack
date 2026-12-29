# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Implicit functions: regions of space by the sign of a function.

``value(p)`` is negative inside, zero on the surface and positive outside,
in the forms VTK (``vtkImplicitFunction``) and Viskores
(``viskores::ImplicitFunction``) use, so a slice by one lands on the same
points as theirs: a sphere and a cylinder are quadrics (squared distance
minus squared radius), a plane and a set of planes signed distances (a set's
the largest of its planes'), a box the signed distance to it.

Each is a ``@tack.device_class`` object whose parameters are instance
values: a kernel takes it as a template and calls ``f.value(p)`` on a
3-vector, and moving a sphere or resizing a box does not compile anything
anew. ``algorithms.implicit_values`` evaluates one on a dataset's geometry;
``slice``, ``clip``, ``extract_geometry`` and ``extract_points`` take one.
``Union``, ``Intersection`` and ``Difference`` combine them, as VTK's
``vtkImplicitBoolean`` does (the smaller value, the larger, the first's or the
second's negated), on the device: a kernel inlines the whole tree.
``Transformed`` evaluates one at positions moved by an affine map, as VTK's
``SetTransform`` does, and ``SelectionLoop`` is VTK's
``vtkImplicitSelectionLoop``, the prism over a closed loop of points.

Parameters are positions in world coordinates. On a dataset with an origin
(``DataSet.origin``) a filter evaluates the function at the geometry's values
-- positions relative to that origin -- through ``relative_to``: each
function here moves its parameters by the origin in double precision
(``_relative_to``), so nothing is lost far from zero; any other object with a
``value`` gets the origin added to the position it is given, in the
geometry's type.

Every product in a ``value`` is named, so the float contract rounds it on its
own and no backend fuses it into a sum: a function gives the same bits on
every backend. A slice through mesh points -- whose values are then exactly
the level, and merge (``contour``) -- cuts alike everywhere; with a fused
multiply-add, Metal's noise around zero cut a plane through grid points into
1015 triangles where the CPU made 883.
"""

import numpy as np

import tack
from tack.dataset._deprecations import PLANE_COMPONENTS

__all__ = ["Box", "Cylinder", "Difference", "Intersection", "Plane", "Planes", "SelectionLoop",
           "Sphere", "Transformed", "Union"]


def relative_to(function, origin):
    """``function`` for positions relative to ``origin`` (three floats): itself at
    a zero origin, a copy with its parameters moved where the function has
    ``_relative_to``, else ``function`` evaluated at the position plus
    ``origin``."""
    if not any(origin):
        return function
    moved = getattr(type(function), "_relative_to", None)
    if moved is not None:
        return moved(function, np.asarray(origin, np.float64))
    return _Shifted(function, origin)


def _value_unit(function, axes):
    """Unit of a plane's signed distance, or unknown for a user function."""
    from tack.dataset import units

    if isinstance(function, Plane):
        if not isinstance(axes, tuple):
            return axes
        active = [u for u, n in zip(axes, function.normal) if n]
        return units.uniform("plane distance along its normal", units.for_components(active, len(active)))
    if isinstance(function, (Sphere, Cylinder, Box, Planes, SelectionLoop, _Boolean, Transformed)):
        units.uniform(f"{type(function).__name__} geometry", axes)
    return None


def _copy(original, **values):
    """A copy of ``original`` with some instance values replaced."""
    out = object.__new__(type(original))
    out.__dict__.update(original.__dict__)
    out.__dict__.update(values)
    return out


def _vector(value, name):
    v = np.asarray(value, float).reshape(-1)
    if v.size != 3 or not np.isfinite(v).all():
        raise ValueError(f"{name} must be three finite numbers, not {value!r}")
    return v


def _unit(value, name):
    v = _vector(value, name)
    length = np.linalg.norm(v)
    if length == 0:
        raise ValueError(f"{name} must not be zero")
    return v / length


@tack.device_class
class Plane:
    """Gives the half-space below a plane: ``n . (p - origin)``, ``n`` the unit normal.

    Parameters
    ----------
    origin : sequence of float
        A point on the plane.
    normal : sequence of float
        The plane's normal, made unit.

    Raises
    ------
    ValueError
        If ``origin`` or ``normal`` is not three finite numbers, or
        ``normal`` is zero.
    """

    origin: tack.vec3
    normal: tack.vec3

    def __init__(self, origin, normal):
        self.origin = tuple(map(float, _vector(origin, "origin")))
        self.normal = tuple(map(float, _unit(normal, "normal")))

    def _relative_to(self, origin):
        return _copy(self, origin=tuple(float(a - b) for a, b in zip(self.origin, origin)))

    @tack.func
    def value(self, p):
        # Each product named, so rounded on its own (the module's docstring).
        terms = (p - self.origin) * self.normal
        return terms.x + terms.y + terms.z


def _deprecated_component(field, k):
    def component(self):
        PLANE_COMPONENTS.warn()
        return getattr(self, field)[k]
    return property(component)


for _k, _axis in enumerate("xyz"):
    setattr(Plane, f"o{_axis}", _deprecated_component("origin", _k))
    setattr(Plane, f"n{_axis}", _deprecated_component("normal", _k))
del _k, _axis


@tack.device_class
class Sphere:
    """Gives a ball: ``|p - center|^2 - radius^2``.

    Parameters
    ----------
    center : sequence of float
        The centre.
    radius : float
        The radius.

    Raises
    ------
    ValueError
        If ``center`` is not three finite numbers, or ``radius`` is not
        positive.
    """

    def __init__(self, center, radius):
        self.cx, self.cy, self.cz = map(float, _vector(center, "center"))
        if not radius > 0:
            raise ValueError(f"radius must be positive, not {radius!r}")
        self.r2 = float(radius) ** 2

    def _relative_to(self, origin):
        return _copy(self, cx=self.cx - origin[0], cy=self.cy - origin[1],
                     cz=self.cz - origin[2])

    @tack.func
    def value(self, p):
        dx = p[0] - self.cx
        dy = p[1] - self.cy
        dz = p[2] - self.cz
        xx = dx * dx
        yy = dy * dy
        zz = dz * dz
        return xx + yy + zz - self.r2


@tack.device_class
class Cylinder:
    """Gives an infinite cylinder: the squared distance from its axis minus ``radius^2``.

    Parameters
    ----------
    center : sequence of float
        A point on the axis.
    axis : sequence of float
        The axis' direction, made unit.
    radius : float
        The radius.

    Raises
    ------
    ValueError
        If ``center`` or ``axis`` is not three finite numbers, ``axis`` is
        zero, or ``radius`` is not positive.
    """

    def __init__(self, center, axis, radius):
        self.cx, self.cy, self.cz = map(float, _vector(center, "center"))
        self.ax, self.ay, self.az = map(float, _unit(axis, "axis"))
        if not radius > 0:
            raise ValueError(f"radius must be positive, not {radius!r}")
        self.r2 = float(radius) ** 2

    def _relative_to(self, origin):
        return _copy(self, cx=self.cx - origin[0], cy=self.cy - origin[1],
                     cz=self.cz - origin[2])

    @tack.func
    def value(self, p):
        dx = p[0] - self.cx
        dy = p[1] - self.cy
        dz = p[2] - self.cz
        tx = dx * self.ax
        ty = dy * self.ay
        tz = dz * self.az
        t = tx + ty + tz
        sx = t * self.ax
        sy = t * self.ay
        sz = t * self.az
        rx = dx - sx
        ry = dy - sy
        rz = dz - sz
        xx = rx * rx
        yy = ry * ry
        zz = rz * rz
        return xx + yy + zz - self.r2


@tack.device_class
class Box:
    """Gives an axis-aligned box: the signed distance to it, negative inside.

    Inside, the distance is to the nearest face.

    Parameters
    ----------
    lower : sequence of float
        The lower corner.
    upper : sequence of float
        The upper corner.

    Raises
    ------
    ValueError
        If a corner is not three finite numbers, or ``lower`` is not below
        ``upper`` on every axis.
    """

    def __init__(self, lower, upper):
        lo, hi = _vector(lower, "lower"), _vector(upper, "upper")
        if not (lo < hi).all():
            raise ValueError(f"lower {lo} must be below upper {hi} on every axis")
        self.cx, self.cy, self.cz = map(float, (lo + hi) / 2)
        self.hx, self.hy, self.hz = map(float, (hi - lo) / 2)

    def _relative_to(self, origin):
        return _copy(self, cx=self.cx - origin[0], cy=self.cy - origin[1],
                     cz=self.cz - origin[2])

    @tack.func
    def value(self, p):
        qx = abs(p[0] - self.cx) - self.hx
        qy = abs(p[1] - self.cy) - self.hy
        qz = abs(p[2] - self.cz) - self.hz
        ox = max(qx, 0.0)
        oy = max(qy, 0.0)
        oz = max(qz, 0.0)
        xx = ox * ox
        yy = oy * oy
        zz = oz * oz
        return sqrt(xx + yy + zz) + min(max(qx, max(qy, qz)), 0.0)


@tack.device_class
class Planes:
    """Gives the region below every one of several planes: the largest of their distances.

    The region is convex: a frustum, or a clipping box at any angle.

    Parameters
    ----------
    origins : array_like
        A point on each plane, ``(n, 3)``.
    normals : array_like
        Each plane's normal, ``(n, 3)``, made unit.

    Raises
    ------
    ValueError
        If there is not one origin and one normal per plane, at least one, or
        a normal is zero.

    Notes
    -----
    The planes follow the data's precision, as the other functions' Python
    numbers do: ``implicit_values``, and every filter that takes an implicit
    function, evaluate a copy holding them in the geometry's floating type
    (f64 for f64 data) on its device. Made, it holds them in f32 on the
    default device, which a kernel of one's own calling ``value`` reads.
    """

    def __init__(self, origins, normals):
        origins = np.asarray(origins, float).reshape(-1, 3)
        normals = np.asarray(normals, float).reshape(-1, 3)
        if len(origins) == 0 or origins.shape != normals.shape:
            raise ValueError("Planes needs one origin and one normal per plane, at least one")
        lengths = np.linalg.norm(normals, axis=1)
        if not (lengths > 0).all():
            raise ValueError("a plane's normal must not be zero")
        # Kept as given (underscored: no kernel receives them), and stored per
        # precision and device as they are asked for.
        self._rows = np.hstack([origins, normals / lengths[:, None]]).reshape(-1)
        self._kept = {}
        self.planes = self._stored(tack.f32, None)

    def _stored(self, dtype, device):
        planes = tack.empty((self._rows.size,), dtype, device=device)
        tack.copyto(planes, self._rows.astype(dtype.numpy_dtype))
        return planes

    def _relative_to(self, origin):
        rows = self._rows.reshape(-1, 6)
        return Planes(rows[:, :3] - origin, rows[:, 3:])

    def _matching(self, dtype, device):
        """These planes in ``dtype`` on ``device``: itself, or a copy made once."""
        if self.planes.dtype is dtype and self.planes.device == device:
            return self
        key = (dtype, device)
        if key not in self._kept:
            copy = object.__new__(Planes)
            copy._rows, copy._kept = self._rows, self._kept
            copy.planes = self._stored(dtype, device)
            self._kept[key] = copy
        return self._kept[key]

    @tack.func
    def value(self, p):
        most = -3.0e38
        for k in range(self.planes.shape[0] // 6):
            b = 6 * k
            x = (p[0] - self.planes[b]) * self.planes[b + 3]
            y = (p[1] - self.planes[b + 1]) * self.planes[b + 4]
            z = (p[2] - self.planes[b + 2]) * self.planes[b + 5]
            most = max(most, x + y + z)
        return most


@tack.device_class
class SelectionLoop:
    """Gives the infinite prism over a closed loop of points, as VTK's ``vtkImplicitSelectionLoop``.

    The value is the position projected onto the loop's plane, its distance
    there to the nearest side, negative where the projection is inside the
    loop (by winding number, or on a side within VTK's tolerance and the
    loop's bounds). The plane passes through the points' mean. The loop is
    projected onto it once, in double precision; like ``Planes``, it follows
    the data's precision and device in a filter.

    Parameters
    ----------
    points : array_like
        The loop, three or more finite points, an ``(n, 3)`` array.
    normal : sequence of float, optional
        The plane's normal; by default the loop's own (Newell's).

    Raises
    ------
    ValueError
        If there are fewer than three points or one is not finite, or the
        normal is zero.

    Notes
    -----
    VTK first tests the projection against the loop's bounds, and a loop in
    a plane of two axes has bounds of no thickness, which the projection's
    rounding may miss: VTK then reads the whole prism as outside. Tack tests
    the bounds only on the axes the loop spans, so there it differs from VTK,
    and is right.
    """

    def __init__(self, points, normal=None):
        points = np.array(points, float).reshape(-1, 3)      # a copy: kept to move
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("a selection loop needs three or more finite points")
        origin = points.mean(axis=0)
        if normal is None:
            # Newell's: the sides' cross products about the mean, a fan's area.
            d = points - origin
            normal = np.cross(d, np.roll(d, -1, axis=0)).sum(axis=0)
        n = _unit(normal, "the loop's normal")
        # vtkPlane::ProjectPoint: each point less its height above the plane.
        projected = points - np.outer((points - origin) @ n, n)
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        # vtkPolygon::PointInPolygon's tolerance, squared twice as there.
        tol2 = 1e-8 * float(((hi - lo) ** 2).sum())
        tol2 = tol2 * tol2 or float(np.finfo(np.float32).eps)
        # The winding plane: the coordinates the normal's largest component leaves.
        a = np.abs(n)
        if a[0] > a[1]:
            axes = (1, 2) if a[0] > a[2] else (0, 1)
        else:
            axes = (0, 2) if a[1] > a[2] else (0, 1)
        self._points, self._normal = points, n
        self.ox, self.oy, self.oz = map(float, origin)
        self.nx, self.ny, self.nz = map(float, n)
        self.tol2 = tol2
        self.axis0, self.axis1 = axes
        self.axis2 = 3 - axes[0] - axes[1]
        self.lox, self.loy, self.loz = map(float, lo)
        self.hix, self.hiy, self.hiz = map(float, hi)
        # The count as a run-time value: the loop's shape read in the kernel would
        # compile a variant per length.
        self.count = len(points)
        self._rows = projected.reshape(-1)
        self._kept = {}
        self.loop = self._stored(tack.f32, None)

    def _stored(self, dtype, device):
        loop = tack.empty((self._rows.size,), dtype, device=device)
        tack.copyto(loop, self._rows.astype(dtype.numpy_dtype))
        return loop

    def _relative_to(self, origin):
        return SelectionLoop(self._points - origin, self._normal)

    def _matching(self, dtype, device):
        """This loop in ``dtype`` on ``device``: itself, or a copy made once."""
        if self.loop.dtype is dtype and self.loop.device == device:
            return self
        key = (dtype, device)
        if key not in self._kept:
            self._kept[key] = _copy(self, loop=self._stored(dtype, device))
        return self._kept[key]

    @tack.func
    def value(self, p):
        # The position projected onto the plane (vtkPlane::ProjectPoint).
        hx = (p[0] - self.ox) * self.nx
        hy = (p[1] - self.oy) * self.ny
        hz = (p[2] - self.oz) * self.nz
        t = hx + hy + hz
        sx = t * self.nx
        sy = t * self.ny
        sz = t * self.nz
        qx = p[0] - sx
        qy = p[1] - sy
        qz = p[2] - sz
        # The coordinate the normal leaves out of the winding plane, from the
        # plane's equation: the height subtracted far along the prism leaves the
        # projection off the plane by its rounding, which a side's distance reads.
        gx = (qx - self.ox) * self.nx
        gy = (qy - self.oy) * self.ny
        gz = (qz - self.oz) * self.nz
        if self.axis2 == 2:
            rest = gx + gy
            qz = self.oz - rest / self.nz
        elif self.axis2 == 1:
            rest = gx + gz
            qy = self.oy - rest / self.ny
        else:
            rest = gy + gz
            qx = self.ox - rest / self.nx
        qa = qx if self.axis0 == 0 else qy
        qb = qy if self.axis1 == 1 else qz
        # VTK's test against the loop's bounds, on the axes the loop spans: a loop
        # in an axis plane is flat there, which a projected position misses by
        # its rounding. It only limits the sides' tolerance: outside the bounds
        # the winding number is 0 anyway.
        within = 1
        if self.hix > self.lox and (qx < self.lox or qx > self.hix):
            within = 0
        if self.hiy > self.loy and (qy < self.loy or qy > self.hiy):
            within = 0
        if self.hiz > self.loz and (qz < self.loz or qz > self.hiz):
            within = 0
        on_side = 0
        winding = 0
        nearest = 0.0
        for k in range(self.count):
            b = 3 * k
            e = 3 * ((k + 1) % self.count)
            ax = self.loop[b]
            ay = self.loop[b + 1]
            az = self.loop[b + 2]
            bx = self.loop[e]
            by = self.loop[e + 1]
            bz = self.loop[e + 2]
            ex = bx - ax
            ey = by - ay
            ez = bz - az
            dx = qx - ax
            dy = qy - ay
            dz = qz - az
            # vtkLine::DistanceToLine: the nearest point of the side, a side of
            # no length (against VTK_TOL) its first end.
            ux = ex * dx
            uy = ey * dy
            uz = ez * dz
            num = ux + uy + uz
            ee = ex * ex
            ff = ey * ey
            gg = ez * ez
            den = ee + ff + gg
            s = 0.0
            if num != 0.0:
                if den < 1.0e-5 * abs(num):
                    s = 3.0e38 if num > 0.0 else -3.0e38
                else:
                    s = num / den
            c = min(max(s, 0.0), 1.0)
            cx = c * ex
            cy = c * ey
            cz = c * ez
            rx = dx - cx
            ry = dy - cy
            rz = dz - cz
            xx = rx * rx
            yy = ry * ry
            zz = rz * rz
            d2 = xx + yy + zz
            if k == 0 or d2 < nearest:
                nearest = d2
            # vtkPolygon::PointInPolygon: on a corner or a side within tolerance.
            vx = dx * dx
            vy = dy * dy
            vz = dz * dz
            if vx + vy + vz <= self.tol2 or (d2 <= self.tol2 and s > 0.0 and s < 1.0):
                on_side = 1
            # Its winding number in the plane the normal's largest component leaves.
            pa = ax if self.axis0 == 0 else ay
            pb = ay if self.axis1 == 1 else az
            end = by if self.axis1 == 1 else bz
            da = ex if self.axis0 == 0 else ey
            db = ey if self.axis1 == 1 else ez
            l1 = da * (qb - pb)
            l2 = (qa - pa) * db
            left = l1 - l2
            if pb <= qb:
                if end > qb and left > 0.0:
                    winding += 1
            elif end <= qb and left < 0.0:
                winding -= 1
        distance = sqrt(nearest)
        inside = winding != 0 or (on_side == 1 and within == 1)
        return -distance if inside else distance


def _operand(function):
    if not callable(getattr(function, "value", None)):
        raise TypeError(f"an implicit function has a value(p): {function!r} has none")
    return function


def _matched(function, dtype, device):
    """``function`` at ``dtype`` on ``device``, where it holds arrays."""
    matching = getattr(type(function), "_matching", None)
    return matching(function, dtype, device) if matching is not None else function


class _Boolean:
    """Two functions combined, as VTK's ``vtkImplicitBoolean`` combines them;
    more than two fold into a chain of the same operation. The operands are
    device classes held as attributes, so a kernel inlines the whole tree."""

    def __init__(self, first, second, *more):
        self.a = _operand(first)
        self.b = type(self)(second, *more) if more else _operand(second)

    def _relative_to(self, origin):
        return _copy(self, a=relative_to(self.a, origin), b=relative_to(self.b, origin))

    def _matching(self, dtype, device):
        """The operands at ``dtype`` on ``device`` (a ``Planes`` holds arrays)."""
        a, b = _matched(self.a, dtype, device), _matched(self.b, dtype, device)
        return self if a is self.a and b is self.b else _copy(self, a=a, b=b)


@tack.device_class
class Union(_Boolean):
    """Gives the region inside either function's: the smaller of their values.

    More than two functions fold into a chain of unions, as VTK's
    ``vtkImplicitBoolean`` combines them.

    Parameters
    ----------
    first : implicit function
        A function with ``value(p)``.
    second : implicit function
        Another.
    *more : implicit function
        Others.

    Raises
    ------
    TypeError
        If an operand has no ``value(p)``.
    """

    @tack.func
    def value(self, p):
        return min(self.a.value(p), self.b.value(p))


@tack.device_class
class Intersection(_Boolean):
    """Gives the region inside both functions': the larger of their values.

    More than two functions fold into a chain of intersections, as VTK's
    ``vtkImplicitBoolean`` combines them.

    Parameters
    ----------
    first : implicit function
        A function with ``value(p)``.
    second : implicit function
        Another.
    *more : implicit function
        Others.

    Raises
    ------
    TypeError
        If an operand has no ``value(p)``.
    """

    @tack.func
    def value(self, p):
        return max(self.a.value(p), self.b.value(p))


@tack.device_class
class Difference(_Boolean):
    """Gives the region inside the first function's and outside the others'.

    Its value is the first's value or the others' union's negated, whichever
    is larger.

    Parameters
    ----------
    first : implicit function
        A function with ``value(p)``.
    second : implicit function
        A function whose region is taken away.
    *more : implicit function
        Others whose regions are taken away.

    Raises
    ------
    TypeError
        If an operand has no ``value(p)``.
    """

    def __init__(self, first, second, *more):
        # first - (second | more...): the rest as one union.
        self.a = _operand(first)
        self.b = Union(second, *more) if more else _operand(second)

    @tack.func
    def value(self, p):
        return max(self.a.value(p), -self.b.value(p))


def _affine(matrix):
    """``matrix`` (3x4, or 4x4 with a last row of ``0 0 0 1``) as its 3x4 rows."""
    m = np.asarray(matrix, float)
    if m.shape == (4, 4):
        if not (m[3] == (0, 0, 0, 1)).all():
            raise ValueError(f"a transform's last row must be 0 0 0 1, not {m[3]}")
        m = m[:3]
    if m.shape != (3, 4) or not np.isfinite(m).all():
        raise ValueError(f"a transform is a 3x4 or 4x4 matrix of finite numbers, not "
                         f"{matrix!r}")
    return m


@tack.device_class
class Transformed:
    """Gives an implicit function at each position moved by an affine map.

    The value at ``p`` is ``function`` of ``A p + b``, ``matrix`` being
    ``[A | b]``. As VTK's ``SetTransform`` on an implicit function, the map
    takes world positions into the function's frame: to place a function,
    give the inverse of its placement, so a function that follows
    ``transform(data, m)`` is ``Transformed(function, inv(m))``. The values
    are the function's in that frame (not scaled back).

    Parameters
    ----------
    function : implicit function
        The function: an object with a ``value(p)`` method.
    matrix : array_like
        A 3x4 matrix, or a 4x4 one with a last row of ``0 0 0 1``, of finite
        numbers.

    Raises
    ------
    ValueError
        If the matrix is not 3x4 or 4x4, its last row is not ``0 0 0 1``, or
        it holds a number that is not finite.
    TypeError
        If ``function`` has no ``value`` method.

    Notes
    -----
    The translation ``b`` moves the function in double precision where it
    can be moved (Tack's functions, which have ``_relative_to``, as
    ``relative_to`` says); a function of one's own without ``_relative_to`` is
    given ``A p + b`` on the device instead, in the data's precision, where a
    large ``b`` loses the digits a small ``A p`` adds: give it ``_relative_to``
    to keep them.
    """

    def __init__(self, function, matrix):
        m = _affine(matrix)
        self._source, self._linear, self._shift = _operand(function), m[:, :3], m[:, 3]
        self.m00, self.m01, self.m02 = map(float, m[0, :3])
        self.m10, self.m11, self.m12 = map(float, m[1, :3])
        self.m20, self.m21, self.m22 = map(float, m[2, :3])
        # f(A p + b): the function moved by b, in double precision, sees A p alone,
        # so a large translation loses nothing.
        self.function = relative_to(self._source, tuple(map(float, self._shift)))

    def _relative_to(self, origin):
        # f(A (p + o) + b) = f(A p + c), c = A o + b: the function moved by c.
        c = self._linear @ np.asarray(origin, float) + self._shift
        return _copy(self, function=relative_to(self._source, tuple(map(float, c))))

    def _matching(self, dtype, device):
        """The function at ``dtype`` on ``device`` (a ``Planes`` holds arrays)."""
        function = _matched(self.function, dtype, device)
        return self if function is self.function else _copy(self, function=function)

    @tack.func
    def value(self, p):
        # VTK's vtkLinearTransform::TransformPoint, each product named.
        a0 = self.m00 * p[0]
        a1 = self.m01 * p[1]
        a2 = self.m02 * p[2]
        b0 = self.m10 * p[0]
        b1 = self.m11 * p[1]
        b2 = self.m12 * p[2]
        c0 = self.m20 * p[0]
        c1 = self.m21 * p[1]
        c2 = self.m22 * p[2]
        return self.function.value([a0 + a1 + a2, b0 + b1 + b2, c0 + c1 + c2])


@tack.device_class
class _Shifted:
    """A function given positions relative to an origin: its own ``value`` at the
    position plus the origin, added in the position's type (``relative_to``,
    for functions without ``_relative_to``)."""

    def __init__(self, function, origin):
        self.function = function
        self.ox, self.oy, self.oz = (float(v) for v in origin)

    @tack.func
    def value(self, p):
        return self.function.value([p[0] + self.ox, p[1] + self.oy, p[2] + self.oz])

