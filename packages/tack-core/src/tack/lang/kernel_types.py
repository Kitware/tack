# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The types kernel source names: ``tack.f64``, ``tack.vec3``, ``tack.vec3(tack.f64)``.

A `KernelType` is what an annotation (``total: tack.f64 = 0``, a parameter's, a
device class's field) or a conversion (``x.dtype(0)``) says: an element shape,
and the type of its components, given (``scalar``), taken from a value
(``like``, typed when the kernel is) or left to inference.
"""

import ast

from tack.lang import types as _types
from tack.lang.types import ElementType, ScalarType

_SHAPES = {_types.vec2: (2,), _types.vec3: (3,), _types.vec4: (4,),
           _types.mat2: (2, 2), _types.mat3: (3, 3), _types.mat4: (4, 4)}


class KernelType:
    """An element ``shape`` (None for a scalar) and its components' type: ``scalar``,
    or that of the IR expression ``like``, or inferred where both are None."""

    __slots__ = ("like", "scalar", "shape")

    def __init__(self, shape=None, scalar=None, like=None):
        self.shape = shape
        self.scalar = scalar
        self.like = like

    def key(self):
        """Equal for two spellings of one type."""
        from tack.lang.ir import dump
        return self.shape, self.scalar, None if self.like is None else dump(self.like)

    def __repr__(self):
        scalar = self.scalar if self.scalar is not None else "..."
        if self.shape is None:
            return "a scalar" if self.scalar is None and self.like is None else str(scalar)
        name = "vec" if len(self.shape) == 1 else "mat"
        return f"tack.{name}({', '.join(map(str, self.shape))}, {scalar})"


def from_object(value):
    """The `KernelType` of a Python object that is a Tack type, else None."""
    if isinstance(value, ScalarType):
        return KernelType(None, value)
    if isinstance(value, ElementType):
        return KernelType(tuple(value.shape), value.scalar_dtype)
    try:
        shape = _SHAPES.get(value)
    except TypeError:                   # unhashable
        return None
    return None if shape is None else KernelType(shape)


def from_node(node, resolve, scalar_of=None):
    """The `KernelType` source names at ``node``, else None.

    ``resolve(node)`` gives what a name is bound to; ``scalar_of(node)``, inside a
    kernel, the type of ``x.dtype``. A string is the annotation it holds.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return None
    marked = getattr(node, "_tack_type", None)
    if marked is not None:
        return from_object(marked)
    if scalar_of is not None:
        found = scalar_of(node)
        if found is not None:
            return found
    if isinstance(node, (ast.Name, ast.Attribute)):
        return from_object(resolve(node))
    if not isinstance(node, ast.Call) or node.keywords:
        return None
    maker = resolve(node.func) if isinstance(node.func, (ast.Name, ast.Attribute)) else None
    args = list(node.args)
    try:
        shape = _SHAPES.get(maker)
    except TypeError:
        return None
    extents = 1 if maker is _types.vec else 2 if maker is _types.mat else 0
    if shape is None:
        if not extents or len(args) < extents:
            return None
        given, args = args[:extents], args[extents:]
        if not all(isinstance(a, ast.Constant) and type(a.value) is int for a in given):
            return None
        shape = tuple(a.value for a in given)
    if not args:
        return KernelType(shape)
    component = from_node(args[0], resolve, scalar_of) if len(args) == 1 else None
    if component is None or component.shape is not None:
        return None
    return KernelType(shape, component.scalar, component.like)
