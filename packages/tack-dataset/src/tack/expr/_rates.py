# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Forward-mode derivatives of an expression with respect to its parameters.

A value carries its derivative as in ``_derivative``, with three directions of change of the
parameters in place of the three directions in space: the parameters have derivatives, and
coords and fields, which do not change with them, have none. At the zero of a length or a
square root, where there is no derivative, it is 0: a distance built from ``mag(max(q, 0))``
then has the derivative of its other terms where that one is out of play. Inside ``grad()``
such a zero gives NaN, as it does without rates.
"""

from . import parser as P
from ._derivative import ZERO_V, Derivative
from ._second import Second, argument_tokens

S, V = P.S, P.V

#: Directions one run of a kernel takes.
DIRECTIONS = 3


def per(top, length):
    """Divided by a length or a square root, or 0 where that is 0."""
    return f"{top} * tack.select({length} == 0.0, 0.0, 1.0 / {length})"


class Rates(Derivative):
    """Compiles the parent compiler's text, its values with their rates of change."""

    def __init__(self, parent, defined):
        super().__init__(parent, parent.toks)
        self.defined = defined

    def per(self, top, length):
        return per(top, length)

    def name(self, val, pos):
        p = self.p
        if val in self.defined:
            return self.defined[val]
        if val in p.parameters:
            return (*p.name(val, pos), parameter_rate(p, val))
        if val in ("coords", "coordsX", "coordsY", "coordsZ") and not p.has_field(val):
            return (*p.name(val, pos), None)
        return super().name(val, pos)

    def field(self, name, pos):
        return (*self.p.field(name, pos), None)

    def call(self, fn, pos):
        p = self.p
        if fn in ("points", "owner", "neighbor"):
            name, npos = self.field_arg(fn)
            got = p.points_of(name, npos) if fn == "points" else p.side(fn, name, npos)
            return (*got, None)
        if fn == "grad":
            inner, self.k = argument_tokens(self.toks, self.k, self.error, pos, fn)
            found = Mixed(p, inner).parse()
            if isinstance(found, tuple):
                return found[1] or ZERO_V, V, found[2]
            self.error("the rate of a vector's grad() is not implemented", pos)
        if fn in ("div", "curl", "laplacian", "qcrit"):
            self.error(f"the rate of {fn}() is not implemented", pos)
        return super().call(fn, pos)


def parameter_rate(parent, name):
    k = parent.parameters[name]
    R = parent.raw("parameters:rates", lambda d, m: m["rates"])
    at = ", ".join(f"{R}[{DIRECTIONS * k + j}]" for j in range(DIRECTIONS))
    return parent.load(f"rates:{name}", f"tack.vec3({at})", V)[0]


class Mixed(Second):
    """The rates of a gradient in space: a scalar carries its value, gradient, the gradient's rates (a matrix,
    a row for each axis and a column for each direction) and its own rates."""

    def const(self, value):
        return (value, None, None, None)

    def constant(self, a):
        return a[1] is None and a[3] is None

    def add(self, a, b, sign="+"):
        moves = self.total([a[3], f"-({b[3]})" if (b[3] and sign == "-") else b[3]])
        return (*super().add(a, b, sign), moves)

    def mul(self, a, b):
        g = self.total([f"{a[0]} * {b[1]}" if b[1] else None, f"{b[0]} * {a[1]}" if a[1] else None])
        moves = self.total([f"{a[0]} * {b[3]}" if b[3] else None, f"{b[0]} * {a[3]}" if a[3] else None])
        mixed = self.total([f"{a[0]} * {b[2]}" if b[2] else None, f"{b[0]} * {a[2]}" if a[2] else None,
                            f"{a[1]}.outer_product({b[3]})" if (a[1] and b[3]) else None,
                            f"{b[1]}.outer_product({a[3]})" if (b[1] and a[3]) else None])
        return (self.e(f"{a[0]} * {b[0]}"), g, mixed, moves)

    def chain(self, value, a, d1, d2):
        g, moves = (self.e(f"({d1}) * {a[k]}") if (d1 and a[k]) else None for k in (1, 3))
        mixed = self.total([f"({d1}) * {a[2]}" if (d1 and a[2]) else None,
                            f"({d2}) * {a[1]}.outer_product({a[3]})" if (d2 and a[1] and a[3]) else None])
        return (value, g, mixed, moves)

    def blend(self, m, a, b):
        moves = self.e(f"tack.select({m} != 0.0, {a[3] or ZERO_V}, {b[3] or ZERO_V})") if (a[3] or b[3]) else None
        return (*super().blend(m, a, b), moves)

    def name(self, val, pos):
        p = self.p
        if val in p.texts:
            return self.named(val)
        if val in p.parameters:
            return (p.name(val, pos)[0], None, None, parameter_rate(p, val))
        got = super().name(val, pos)
        if isinstance(got, tuple):
            return (*got[:3], None)
        got.comps = [(*c[:3], None) for c in got.comps]
        return got

    def field(self, name, pos):
        self.p.error("grad() with rates reads coords, parameters and constants, not fields", pos)


def parse(parent, defined):
    """The value, type and rate of the parent's text; a scalar's rate is a vector, one entry a direction."""
    value, t, rate = Rates(parent, defined).parse()
    return value, t, rate


def output(parent, parsed, text):
    if parsed[1] != S:
        raise P.ExprError("rates are of scalar expressions", 0, text)
    return parsed[2] or ZERO_V, P.V
