# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Shader-style helpers as device functions: ``fract``, ``mix``, ``clamp``...

GLSL, MSL and Taichi's ``taichi.math`` share a small vocabulary that
graphics and simulation code reaches for constantly, and that Python's
``math`` lacks. These are ordinary ``@tack.func`` device functions, so
they inline into kernels, and because Tack's arithmetic and builtins apply
to each component of a vector, each one works on scalars and on vectors
(and matrices) alike, as the GLSL functions do::

    from tack import math as tm

    @tack.kernel
    def shade(uv, out, n):
        for i in range(n):
            st = tm.fract(uv[i] * 8.0) - 0.5          # a 2-vector
            edge = tm.smoothstep(0.0, 0.05, st.x)     # a scalar
            out[i] = tm.mix(DARK, LIGHT, edge)        # 3-vectors

The definitions are GLSL's, so ``mix(x, y, a)`` is ``x * (1 - a) + y * a``,
``smoothstep`` is the Hermite polynomial on the clamped ratio, and ``step``
and ``sign`` select per component through ``tack.select``. They are
only callable from kernels and device functions; a NumPy reference writes
the same one-liners with ``np.floor``, ``np.clip`` and friends.
"""

import tack


@tack.func
def fract(x):
    """Computes the fractional part, ``x - floor(x)``, in ``[0, 1)``.

    Parameters
    ----------
    x : float or vector
        Value, component by component.

    Returns
    -------
    float or vector
        The fractional part, of ``x``'s shape.
    """
    return x - floor(x)


@tack.func
def mix(x, y, a):
    """Blends two values linearly, ``x * (1 - a) + y * a``.

    Parameters
    ----------
    x : float or vector
        Value at ``a = 0``.
    y : float or vector
        Value at ``a = 1``, of ``x``'s shape.
    a : float or vector
        Blend weight, a scalar or of ``x``'s shape.

    Returns
    -------
    float or vector
        The blend, of ``x``'s shape.
    """
    return x * (1.0 - a) + y * a


@tack.func
def clamp(x, lo, hi):
    """Limits a value to ``[lo, hi]``, component by component.

    Parameters
    ----------
    x : float or vector
        Value to limit.
    lo : float or vector
        Lower bound, a scalar or of ``x``'s shape.
    hi : float or vector
        Upper bound, a scalar or of ``x``'s shape.

    Returns
    -------
    float or vector
        The limited value, of ``x``'s shape.
    """
    return min(max(x, lo), hi)


@tack.func
def saturate(x):
    """Limits a value to ``[0, 1]``, component by component.

    Parameters
    ----------
    x : float or vector
        Value to limit.

    Returns
    -------
    float or vector
        The limited value, of ``x``'s shape.
    """
    return min(max(x, 0.0), 1.0)


@tack.func
def smoothstep(edge0, edge1, x):
    """Interpolates smoothly from 0 below ``edge0`` to 1 above ``edge1``, by Hermite's polynomial.

    Parameters
    ----------
    edge0 : float or vector
        Where the step starts.
    edge1 : float or vector
        Where the step ends.
    x : float or vector
        Value to step.

    Returns
    -------
    float or vector
        The step, in ``[0, 1]``, of ``x``'s shape.

    Notes
    -----
    ``edge0`` greater than ``edge1`` reverses the step, as in GLSL.
    """
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@tack.func
def step(edge, x):
    """Gives 0.0 where ``x < edge``, else 1.0, component by component.

    Parameters
    ----------
    edge : float or vector
        The step's position.
    x : float or vector
        Value to compare.

    Returns
    -------
    float or vector
        0.0 or 1.0 per component.
    """
    return tack.select(x < edge, 0.0, 1.0)


@tack.func
def sign(x):
    """Gives -1.0, 0.0 or 1.0 by the sign of a value, component by component.

    Parameters
    ----------
    x : float or vector
        Value to test.

    Returns
    -------
    float or vector
        The sign of each component.
    """
    return tack.select(x > 0.0, 1.0, tack.select(x < 0.0, -1.0, 0.0))


@tack.func
def length(v):
    """Computes the Euclidean length of a vector.

    Parameters
    ----------
    v : vector
        The vector.

    Returns
    -------
    float
        Its length.
    """
    return v.norm()


@tack.func
def distance(a, b):
    """Computes the Euclidean distance between two points.

    Parameters
    ----------
    a : vector
        First point.
    b : vector
        Second point, of ``a``'s width.

    Returns
    -------
    float
        The distance.
    """
    return (a - b).norm()


@tack.func
def normalize(v):
    """Scales a vector to unit length.

    Parameters
    ----------
    v : vector
        The vector.

    Returns
    -------
    vector
        The unit vector in ``v``'s direction.

    Notes
    -----
    A zero vector gives NaNs, as in GLSL.
    """
    return v / v.norm()
