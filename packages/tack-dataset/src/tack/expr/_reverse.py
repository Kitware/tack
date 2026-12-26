# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Reverse-mode derivatives of weighted sums of expressions with respect to their parameters.

The expressions are compiled operation by operation onto a tape: each scalar is its code and
its place on the tape, or None when it does not depend on a parameter or a wanted field, and a
vector is its three scalars. The kernel computes a point's values, then goes back over the tape
from the weights to the parameters, so one launch gives the derivatives with respect to all of
them. A choice (min, max, a condition) is taken as in the value. At the zero of a length or a
square root the derivative is 0, as in ``_rates``.

Points add into copies of the sums, one of at most ``COPIES`` for each parameter, so that few write to one
place at once. The copies are then added up on the device, and one number a parameter is read back.
"""

import numpy as np

import tack
from tack.algorithms import segment_reduce

from . import parser as P
from ._rates import per
from ._second import Second, Vec, argument_tokens

S = P.S

#: Copies of the sums, and the bytes they may take together: with many parameters there are fewer.
COPIES = 4096
WORKSPACE = 8 << 20


class Tape(Second):
    """A scalar is (code, node). A node holds the nodes it depends on, each with its partial derivative."""

    def __init__(self, parent, toks=(), defined=None, nodes=None, leaves=None, fields=()):
        super().__init__(parent, toks)
        self.defined = defined if defined is not None else {}
        self.nodes = nodes if nodes is not None else []
        self.leaves = leaves if leaves is not None else {}
        self.fields = fields

    def per(self, top, length):
        return per(top, length)

    def node(self, code, partials):
        partials = [(n, d) for n, d in partials if n is not None and d is not None]
        if not partials:
            return (code, None)
        self.nodes.append(partials)
        return (code, len(self.nodes) - 1)

    def leaf_node(self, kind, name, code):
        if (kind, name) not in self.leaves:
            self.nodes.append([])
            self.leaves[kind, name] = len(self.nodes) - 1
        return (code, self.leaves[kind, name])

    # --- the operations everything is made of -------------------------------

    def const(self, value):
        return (value, None)

    def constant(self, a):
        return a[1] is None

    def negated(self, a):
        return self.node(self.e(f"-{a[0]}"), [(a[1], "-1.0")])

    def add(self, a, b, sign="+"):
        return self.node(self.e(f"{a[0]} {sign} {b[0]}"), [(a[1], "1.0"), (b[1], f"{sign}1.0".lstrip("+"))])

    def mul(self, a, b):
        return self.node(self.e(f"{a[0]} * {b[0]}"), [(a[1], b[0]), (b[1], a[0])])

    def chain(self, value, a, d1, d2):
        return self.node(value, [(a[1], d1)])

    def atan2(self, y, x):
        r = self.e(f"{x[0]} * {x[0]} + {y[0]} * {y[0]}")
        return self.node(self.e(f"atan2({y[0]}, {x[0]})"), [(y[1], per(x[0], r)), (x[1], per(f"-{y[0]}", r))])

    def blend(self, m, a, b):
        return self.node(self.e(f"tack.select({m} != 0.0, {a[0]}, {b[0]})"), [(a[1], m), (b[1], f"(1.0 - {m})")])

    # --- what is read -------------------------------------------------------

    def name(self, val, pos):
        p = self.p
        if val in self.defined and val in p.texts:
            return self.defined[val]
        if val in p.parameters:
            return self.leaf_node("parameter", val, p.name(val, pos)[0])
        if val in ("coords", "coordsX", "coordsY", "coordsZ") and not p.has_field(val):
            x, _ = p.coords(pos)
            comps = [self.const(self.e(f"{x}[{k}]")) for k in range(3)]
            return self.vec(comps) if val == "coords" else comps["XYZ".index(val[-1])]
        return super().name(val, pos)

    def field(self, name, pos):
        code, t = self.p.field(name, pos)
        if name in self.fields:
            if t != S:
                self.p.error(f"derivatives are with respect to scalar fields, and '{name}' is not one", pos)
            return self.leaf_node("field", name, code)
        if t == S:
            return self.const(code)
        if t == P.M:
            self.p.error("tensor fields are not implemented here", pos)
        return self.vec([self.const(self.e(f"{code}[{k}]")) for k in range(3)])

    def call(self, fn, pos):
        if fn == "grad":
            inner, self.k = argument_tokens(self.toks, self.k, self.p.error, pos, fn)
            found = Slope(self, inner).parse()
            if self.is_vec(found):
                self.p.error("grad() of a vector is not implemented here", pos)
            return self.vec([g or self.const("0.0") for g in found[2] or [None] * 3])
        if fn in ("points", "owner", "neighbor", "div", "curl", "qcrit", "laplacian"):
            self.p.error(f"{fn}() is not implemented here", pos)
        return super().call(fn, pos)

    # --- back over the tape -------------------------------------------------

    def back(self, seeds):
        """Lines that compute the derivative with respect to each node, from {node: [code]}; and the
        names of the leaves'."""
        given = {n: list(codes) for n, codes in seeds.items()}
        lines = []
        for n in range(len(self.nodes) - 1, -1, -1):
            if n not in given:
                continue
            lines.append(f"r{n} = {' + '.join(given[n])}")
            for to, partial in self.nodes[n]:
                # A zero adjoint stays zero whatever the partial: a branch not taken may have NaN ones.
                given.setdefault(to, []).append(f"r{n}" if partial == "1.0" else f"r{n} * ({partial})" if _number(partial)
                                                else f"tack.select(r{n} == 0.0, 0.0, r{n} * ({partial}))")
        return lines, {leaf: f"r{n}" for leaf, n in self.leaves.items() if n in given}


def _number(code):
    try:
        float(code)
    except ValueError:
        return False
    return True


class Slope(Second):
    """The argument of grad(): (code, node, the three components of its gradient on the tape, or None)."""

    def __init__(self, tape, toks):
        super().__init__(tape.p, toks)
        self.tape = tape

    def like(self, toks):
        return Slope(self.tape, toks).parse()

    def each(self, *terms):
        """The gradient's components from functions of k giving tape scalars or None, added."""
        out = []
        for k in range(3):
            parts = [x for x in (term(k) for term in terms) if x is not None]
            out.append(self.tape.sum(parts) if parts else None)
        return out if any(x is not None for x in out) else None

    def times(self, a, g):
        """a tape scalar times a gradient, as a term of ``each``."""
        return lambda k: self.tape.mul(a, g[k]) if g is not None and g[k] is not None else None

    def const(self, value):
        return (value, None, None)

    def constant(self, a):
        return a[1] is None and a[2] is None

    def negated(self, a):
        return (*self.tape.negated(a[:2]), self.each(self.times(("-1.0", None), a[2])))

    def add(self, a, b, sign="+"):
        return (*self.tape.add(a[:2], b[:2], sign),
                self.each(self.times(("1.0", None), a[2]), self.times((f"{sign}1.0".lstrip("+"), None), b[2])))

    def mul(self, a, b):
        return (*self.tape.mul(a[:2], b[:2]), self.each(self.times(a[:2], b[2]), self.times(b[:2], a[2])))

    def chain(self, value, a, d1, d2):
        slope = self.tape.chain(self.e(d1), a[:2], d2, None) if d1 and a[2] else None
        return (*self.tape.chain(value, a[:2], d1, d2), self.each(self.times(slope, a[2])) if slope else None)

    def blend(self, m, a, b):
        if a[2] is None and b[2] is None:
            return (*self.tape.blend(m, a[:2], b[:2]), None)
        comp = lambda g, k: g[k] if g is not None and g[k] is not None else ("0.0", None)
        return (*self.tape.blend(m, a[:2], b[:2]), [self.tape.blend(m, comp(a[2], k), comp(b[2], k)) for k in range(3)])

    def name(self, val, pos):
        if val in self.p.texts:
            return self.named(val)
        if val in self.p.parameters:
            return (*self.tape.name(val, pos), None)
        if val in ("coords", "coordsX", "coordsY", "coordsZ") and not self.p.has_field(val):
            x, _ = self.p.coords(pos)
            comps = [(self.e(f"{x}[{k}]"), None, [("1.0", None) if j == k else None for j in range(3)])
                     for k in range(3)]
            return self.vec(comps) if val == "coords" else comps["XYZ".index(val[-1])]
        return super().name(val, pos)

    def field(self, name, pos):
        self.p.error("grad() here reads coords, parameters and constants, not fields", pos)


class WeightedSums:
    """Compiled by ``compile_vjp``."""

    def __init__(self, names, parameters, fields, kernel, source, args, consts, reached):
        self.names, self.parameters, self.fields = names, parameters, fields
        self.kernel, self.source, self.args, self.consts, self.reached = kernel, source, args, consts, reached

    def copies(self, n, dtype):
        """How many copies of the sums a call over n points makes."""
        size = np.dtype(dtype.numpy_dtype).itemsize * max(len(self.parameters), 1)
        return max(min(COPIES, WORKSPACE // size, n), 1)

    def __call__(self, data, weights, parameters=None):
        """weights: {name: array or td.Field}, one weight a point for each expression that is summed.

        Gives the derivatives of the sum over the points of weight times value: {parameter: float},
        and {field: td.Field} for the fields asked for."""
        from tack import dataset as td

        values = {**self.parameters, **(parameters or {})}
        if unknown := [n for n in values if n not in self.parameters]:
            raise ValueError(f"not parameters of these expressions: {unknown}")
        if set(weights) != set(self.names):
            raise ValueError(f"weights are for {self.names}, not {list(weights)}")
        n, dtype, device = data.num_points, data.dtype, data.device
        on = lambda a: tack.array(np.asarray(a, dtype.numpy_dtype), device=device)
        given = []
        for name in self.names:
            w = weights[name].values if isinstance(weights[name], td.Field) else weights[name]
            w = w if isinstance(w, tack.Array) and w.dtype is dtype else on(w.numpy() if isinstance(w, tack.Array) else w)
            if tuple(w.shape) != (n,):
                raise ValueError(f"the weights of '{name}' have shape {tuple(w.shape)}, for {n} points")
            given.append(w)
        count = len(self.parameters)
        copies = self.copies(n, dtype)
        sums = tack.zeros((copies * max(count, 1),), dtype, device=device)
        outs = [tack.zeros((n,), dtype, device=device) for _ in self.fields]
        memo = {"parameters": on(list(values.values()) or [0.0])}
        consts = ([on(self.consts)] if len(self.consts) > P.MAX_CONSTANTS else [P._scalar(data, v) for v in self.consts])
        self.kernel(n, *[get(data, memo) for _, get in self.args], *given, sums, copies, *outs, *consts)
        ends = tack.array(np.arange(count + 1, dtype=np.int32) * copies, device=device)
        total = segment_reduce(sums, ends).numpy() if count else np.zeros(0)
        return (dict(zip(self.parameters, total.tolist())),
                {name: td.Field(td.H1(data), out) for name, out in zip(self.fields, outs)})


def compile_vjp(expressions, data, parameters, outputs=None, fields=()):
    """The derivatives of weighted sums of expressions over a dataset's points with respect to their
    parameters, all from one launch however many there are (a vector-Jacobian product).

    expressions, parameters and outputs: as ``compile_many``'s; the outputs are the scalars that are
    summed. fields: names of scalar point fields the expressions read, for the derivative with respect
    to their value at each point as well.

    Calling the result with a weight a point for each output gives the derivatives, which are exact::

        back = fx.compile_vjp({"d": "mag(coords - {a, 0, 0}) - r"}, data, {"r": 0.5, "a": 0.0})
        slopes, _ = back(data, {"d": weights})       # {"r": -weights.sum(), "a": ...}

    The derivatives come from one launch, which costs a few evaluations of the expressions. A call also adds up
    on the device the partial sums it keeps (8 MiB at most) and waits for one number a parameter; a field in
    ``fields`` takes one value a point. ``compile_many``'s rates are the derivatives at
    each point, in a few directions."""
    if not expressions:
        raise ValueError("compile_vjp needs at least one expression")
    names = list(expressions)
    outputs = list(outputs if outputs is not None else names)
    if unknown := [n for n in outputs if n not in expressions] or not outputs:
        raise ValueError(f"outputs names expressions to sum, not {unknown if unknown is not True else outputs!r}")
    fields, parameters = tuple(fields), dict(parameters or {})
    if len(set(fields)) != len(fields):
        raise ValueError(f"fields names each field once, not {list(fields)!r}")
    stored = dict(data.fields.entries())
    if unknown := [f for f in fields if f not in stored]:
        raise ValueError(f"no field named {unknown[0]!r} to take the derivative with respect to")
    from ._front import needs_front
    if any(needs_front(expressions[n], None, None, data) for n in names):
        raise NotImplementedError("compile_vjp is for expressions without units, complex values or a field dictionary")
    c = P._Compiler(expressions[names[0]], data, "pointloop", False, None)
    c.parameters = {n: k for k, n in enumerate(parameters)}
    tape = Tape(c, fields=fields)
    for k, name in enumerate(names):
        if k:
            c.texts[names[k - 1]], c.defined[names[k - 1]] = (c.toks, c.text), None
            c.restart(expressions[name])
        tape.toks, tape.k = c.toks, 0
        tape.defined[name] = tape.parse()
    seeds = {}
    for k, name in enumerate(outputs):
        found = tape.defined[name]
        if tape.is_vec(found):
            raise P.ExprError("weights are of scalar expressions", 0, name)
        if found[1] is not None:
            seeds.setdefault(found[1], []).append(f"w{k}[p]")
    lines, reached = tape.back(seeds)
    ends = []
    for (kind, name), code in reached.items():
        if kind == "parameter":
            ends += [f"if {code} != 0.0:",
                     f"    tack.atomic_add(sums, {c.parameters[name]} * copies + p % copies, {code})"]
        else:
            ends.append(f"o{fields.index(name)}[p] = {code}")
    many = len(c.consts) > P.MAX_CONSTANTS
    lines = P._live([*c.lines, *lines], ends)
    if many:
        lines, ends = ([P._CONSTANT.sub(r"K[\1]", line) for line in part] for part in (lines, ends))
    params = ["n", *(f"A{k}" for k in range(len(c.args))), *(f"w{k}" for k in range(len(outputs))), "sums", "copies",
              *(f"o{k}" for k in range(len(fields))), *(["K"] if many else [f"c{k}" for k in range(len(c.consts))])]
    body = "\n".join("        " + line for line in [*lines, *ends] or ["pass"])
    source = f"{P._imports(c)}\n\n@tack.kernel\ndef fx({', '.join(params)}):\n    for p in range(n):\n{body}\n"
    return WeightedSums(outputs, parameters, fields, P._load(source, "fx"), source, list(c.args), list(c.consts), reached)


__all__ = ["Vec", "compile_vjp"]
