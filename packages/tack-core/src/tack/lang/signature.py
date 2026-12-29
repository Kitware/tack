# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The types a kernel's parameters declare.

An annotation is honoured or refused, never ignored:

- ``a: tack.f64``: a scalar of that type, whatever the other arguments are;
- ``origin: tack.vec3`` or ``tack.vec3(tack.f64)``: a vector passed by value, given
  as a tuple, a list or a NumPy array, one scalar parameter per component
  (`Signature.expand`). Without a component type, floats of the call's precision;
- ``a: float``, ``n: int``: a floating or an integer scalar of the inferred width;
- ``mesh: Mesh``, a class: the argument is an instance of it.

Without an annotation a parameter takes any argument, as ever.
"""

import ast

import numpy as np

from tack.lang.array import Array
from tack.lang.kernel_types import KernelType, from_node
from tack.lang.source_validation import UnsupportedSyntaxError


class _Unresolved:
    def __init__(self, text):
        self.text = text


def _declared(func, funcdef, arg):
    """What ``arg``'s annotation declares: a `KernelType`, ``float``, ``int``, a class,
    or `_Unresolved`."""
    from tack.lang.call_bindings import _DYNAMIC, _UNBOUND, CallBindings

    node = arg.annotation
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return _Unresolved(ast.unparse(node))
    bindings = CallBindings(funcdef, func)
    kind = from_node(node, bindings.lookup)
    if kind is not None:
        return kind
    import builtins
    found = bindings.lookup(node) if isinstance(node, (ast.Name, ast.Attribute)) else _UNBOUND
    if found is _UNBOUND and isinstance(node, ast.Name):
        found = getattr(builtins, node.id, _UNBOUND)
    if found is _UNBOUND or found is _DYNAMIC or not isinstance(found, type):
        return _Unresolved(ast.unparse(node))
    return found


_NUMBERS = frozenset((int, float))


def _width(kind):
    """0 for a declared scalar, a vector's width, None for anything else."""
    if kind is float or kind is int:
        return 0
    if not isinstance(kind, KernelType):
        return None
    if kind.shape is None:
        return 0
    return kind.shape[0] if len(kind.shape) == 1 else None


class Signature:
    """A kernel's declared parameters, and the check of a call against them."""

    def __init__(self, func, funcdef):
        self._func, self._funcdef = func, funcdef
        self.name = funcdef.name
        self.params = [a.arg for a in funcdef.args.args]
        self._source = {a.arg: a for a in funcdef.args.args if a.annotation is not None}
        self._kinds = {name: _declared(func, funcdef, a) for name, a in self._source.items()}
        self._expand(funcdef)
        # Last first, so that a vector's components do not move the ones to come:
        # (index, name, how a plain number or tuple is told right at once).
        self._checked = [(k, name, _width(self._kinds[name]))
                         for k, name in reversed(list(enumerate(self.params)))
                         if name in self._kinds]

    def _expand(self, funcdef):
        """Mark each scalar parameter with its type, and put a vector's components in
        its place: ``funcdef._tack_vectors[name]`` is ``(component names, shape)``."""
        taken = {n.id for n in ast.walk(funcdef) if isinstance(n, ast.Name)} | set(self.params)
        funcdef._tack_vectors = {}
        args = []
        for arg in funcdef.args.args:
            kind = self._kinds.get(arg.arg)
            if kind is float or kind is int:
                arg._tack_scalar = kind
            if not isinstance(kind, KernelType) or kind.shape is None:
                if isinstance(kind, KernelType):
                    arg._tack_scalar = kind.scalar
                args.append(arg)
                continue
            names = []
            for c in range(int(np.prod(kind.shape))):
                name = f"{arg.arg}__{c}"
                while name in taken:
                    name += "_"
                taken.add(name)
                names.append(name)
                part = ast.copy_location(ast.arg(arg=name), arg)
                part._tack_scalar = kind.scalar or float
                args.append(part)
            funcdef._tack_vectors[arg.arg] = (names, kind.shape)
        funcdef.args.args = args

    def _fail(self, name, message):
        raise TypeError(f"Kernel '{self.name}': the parameter '{name}' is declared {message}")

    def admit(self, args):
        """``args`` checked, each vector replaced by its components."""
        if len(args) != len(self.params):
            raise TypeError(f"Kernel '{self.name}' expects {len(self.params)} arguments, "
                            f"got {len(args)}")
        out = list(args)
        for k, name, width in self._checked:
            value = args[k]
            if width == 0:
                if type(value) in _NUMBERS:
                    continue
            elif width is not None and type(value) is tuple and len(value) == width \
                    and _NUMBERS.issuperset(map(type, value)):
                out[k:k + 1] = value
                continue
            kind = self._kinds[name]
            if isinstance(kind, _Unresolved):
                kind = self._resolve_late(name)
            if not isinstance(kind, KernelType):
                if kind is float or kind is int:
                    self._scalar(name, value, kind.__name__)
                elif not isinstance(value, kind):
                    self._fail(name, f"{kind.__qualname__} and is given a {type(value).__name__}")
            elif kind.shape is None:
                self._scalar(name, value, kind)
            else:
                out[k:k + 1] = self._components(name, value, kind)
        return tuple(out)

    def _resolve_late(self, name):
        """A class defined after the kernel, named by a string."""
        kind = _declared(self._func, self._funcdef, self._source[name])
        if isinstance(kind, _Unresolved) or isinstance(kind, KernelType) or kind in (int, float):
            raise UnsupportedSyntaxError(
                f"Kernel '{self.name}': the annotation of '{name}', {kind.text if isinstance(kind, _Unresolved) else kind}, "
                "is not a type a kernel's parameter can have: a Tack type (tack.f64, tack.vec3), "
                "float, int or a class")
        self._kinds[name] = kind
        return kind

    def _scalar(self, name, value, kind):
        # Its range, and an integer's being given to an integer, are checked with
        # the device classes' fields (`type_inference.declared_dtype`).
        if not isinstance(value, (int, float, np.integer, np.floating)):
            what = "an array" if isinstance(value, Array) else f"a {type(value).__name__}"
            self._fail(name, f"{kind}, a scalar, and is given {what}")

    def _components(self, name, value, kind):
        if isinstance(value, Array) or not isinstance(value, (tuple, list, np.ndarray)):
            self._fail(name, f"{kind}, passed by value: give it a tuple, a list or a NumPy "
                       f"array, not a {type(value).__name__}")
        # As objects: one array of (1, 1.5, 1) would make its integers floats.
        host = np.asarray(value, dtype=object)
        parts = host.reshape(-1).tolist()
        if host.shape != kind.shape or not all(
                isinstance(p, (int, float, np.integer, np.floating)) for p in parts):
            self._fail(name, f"{kind} and is given {value!r}")
        return parts
