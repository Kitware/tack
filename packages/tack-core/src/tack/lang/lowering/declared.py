# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Types written in kernel source: declared locals and ``x.dtype``.

``total: tack.f64 = 0`` gives a local one type for the whole function: every
assignment to it converts (`_pin_declared`), so the join of its assignments
(``ir_type_annotate``) is that type. ``x.dtype(v)`` converts to the type of an
array's elements or of a value: an ``IRCast`` whose type is that of its ``like``
expression, found when the kernel is typed.
"""

import ast

from tack.lang import ir
from tack.lang.kernel_types import KernelType, from_node
from tack.lang.lowering.values import VectorValue, _describe_value, _size

_ARRAY_TYPES = ("dtype", "scalar_dtype")


class DeclaredTypes:
    """Declared locals and conversions to a named type.

    Owns `_declared` (the `KernelType` of each declared local, by its name in
    the lowered function) and `_pinned` (the type of each scalar binding those
    make: a vector's components apart).
    """

    def _init_declared(self):
        self._declared: dict[str, KernelType] = {}
        self._pinned: dict[str, KernelType] = {}

    # ── Naming a type ──

    def _type_named(self, node):
        """The type ``node`` names, or None."""
        return from_node(node, self._call_bindings.resolve, self._type_of_value)

    def _type_of_value(self, node):
        """``x.dtype`` (an element's type) or ``x.scalar_dtype`` (its components') of
        an array or a local; None for anything else."""
        if not (isinstance(node, ast.Attribute) and node.attr in _ARRAY_TYPES
                and isinstance(node.value, ast.Name)
                and node.value.id in self._call_bindings.locals):
            return None
        name = node.value.id
        shape = None
        like = name
        if name in self._table_arrays or name in self._texture_arrays:
            raise self._source_error(node, "attribute", f"asks the element type of '{name}', "
                                     "which is an array table or a texture")
        if name in self._vector_arrays:
            shape = self._array_shape(name)
            if name in self._soa_arrays:
                like = self._soa_arrays[name][0]
        elif name in self._vector_vars:
            shape = self._matrix_vars.get(name) or (self._vector_vars[name],)
            like = self._component_name(name, 0)
        elif name in self._tuple_vars:
            raise self._source_error(node, "attribute", f"asks the type of '{name}', which "
                                     "holds several values")
        return KernelType(shape if node.attr == "dtype" else None, like=ir.IRName(like))

    # ── Converting ──

    def _as_type(self, node, kind, value, what):
        """``value`` as the type ``kind``: converted, and a scalar given to every
        component of a vector. Another shape is refused."""
        if kind.shape is None:
            if isinstance(value, list):
                raise self._source_error(node, what, f"is a scalar, {kind}, and is given "
                                         f"{_describe_value(value)}")
            return self._component_as(kind, value)
        if not isinstance(value, list):
            value = self._capture_value(value, self._pre_stmts)
            value = VectorValue([value] * _size(kind.shape), kind.shape)
        if getattr(value, "shape", None) != kind.shape:
            raise self._source_error(node, what, f"is {VectorValue([0] * _size(kind.shape), kind.shape).describe()}"
                                     f" and is given {_describe_value(value)}")
        return VectorValue([self._component_as(kind, c) for c in value], kind.shape)

    @staticmethod
    def _component_as(kind, value):
        if kind.scalar is None and kind.like is None and kind.shape is None:
            return value                # float, int: a scalar
        if kind.scalar is None and kind.like is None:
            # tack.vec3: floating components, of the precision they meet.
            if isinstance(value, ir.IRConstant) and type(value.value) is int:
                return ir.IRConstant(float(value.value))
            return value
        cast = ir.IRCast(value=value, dtype=kind.scalar)
        if kind.like is not None:
            cast.like = ir.IRName(kind.like.name)
        return cast

    def _try_visit_conversion(self, node: ast.Call):
        """``x.dtype(v)`` and a call of a type held by name, or None."""
        if not (isinstance(node.func, (ast.Name, ast.Attribute))):
            return None
        kind = self._type_named(node.func)
        if kind is None or (kind.shape is not None and kind.scalar is None and kind.like is None):
            return None                 # not a type; tack.vec3(...) constructs
        if len(node.args) != 1:
            raise self._source_error(node, f"{ast.unparse(node.func)}()", "converts one value")
        value = self.visit(node.args[0])
        if kind.shape is None and isinstance(value, list):
            # A scalar type converts each component, as tack.f64(v) always has.
            return VectorValue([self._component_as(kind, c) for c in value],
                               getattr(value, "shape", None) or (len(value),))
        return self._as_type(node, kind, value, f"{ast.unparse(node.func)}()")

    # ── Device functions' parameters ──

    def _declared_parameters(self, funcdef, bindings):
        """The `KernelType` each annotated parameter of a device function declares, and
        its result's under ``"return"``. ``float`` and ``int`` say a scalar."""
        kinds = {}
        given = [(a.arg, a.annotation) for a in funcdef.args.args]
        for name, node in [*given, ("return", funcdef.returns)]:
            if node is None:
                continue
            kind = from_node(node, bindings.resolve)
            if kind is None and ast.unparse(node).strip("'\"") in ("float", "int"):
                kind = KernelType()
            if kind is None:
                raise self._source_error(
                    node, "annotation", f"'{ast.unparse(node)}' of '{name}' is not a type a "
                    "device function's value can have: a Tack type (tack.f64, tack.vec3), "
                    "float or int")
            kinds[name] = kind
        return kinds

    def _as_declared_argument(self, call, func, name, renamed, kind, arg, value):
        """The argument ``value`` of a device function's declared parameter."""
        if isinstance(arg, ast.Name) and arg.id in self._vector_arrays:
            raise self._source_error(call, "call", f"gives the array '{arg.id}' to '{name}' of "
                                     f"'{func}', declared {kind}")
        value = self._as_type(call, kind, value, f"'{name}' of '{func}'")
        self._declare(call, renamed, kind)
        return value

    # ── Declared locals ──

    def visit_AnnAssign(self, node: ast.AnnAssign):
        name = node.target.id
        kind = self._type_named(node.annotation)
        if kind is None:
            raise self._source_error(
                node, "annotation", f"'{ast.unparse(node.annotation)}' is not a type a kernel's "
                "local can have: a Tack type (tack.f64, tack.vec3, tack.vec3(tack.f64)) or "
                "another value's (x.dtype)")
        if name in self._shared_vars:
            raise self._source_error(node, "annotation", f"declares '{name}', an array")
        self._declare(node, name, kind)
        return self._assign_declared(node, name, self.visit(node.value))

    def _declare(self, node, name, kind):
        """Give ``name`` the type ``kind`` for the whole function."""
        before = self._declared.get(name)
        if before is not None and before.key() != kind.key():
            raise self._source_error(node, "annotation", f"declares "
                                     f"'{getattr(node, '_source_id', name)}' {kind}, declared "
                                     f"{before} before: a local has one type")
        self._declared[name] = kind
        if kind.scalar is None and kind.like is None:
            return
        names = [name] if kind.shape is None else [
            self._component_name(name, c) for c in range(_size(kind.shape))]
        for each in names:
            self._pinned[each] = kind

    def _assign_declared(self, node, name, value):
        """Assign ``value`` to the declared local ``name``, as its type."""
        source = getattr(getattr(node, "target", None), "_source_id", name)
        value = self._as_type(node, self._declared[name], value, f"'{source}'")
        self._tuple_vars.pop(name, None)
        if isinstance(value, list):
            return self._assign_vector_from_ir(name, value)
        self._vector_vars.pop(name, None)
        return ir.IRAssign(target=name, value=value)

    def _pin_declared(self, body):
        """Convert every value assigned to a declared local that is not converted yet:
        an augmented assignment's, a component's, one unpacked from a tuple."""
        if not self._pinned:
            return
        from tack.lang.ir_traversal import walk_ir
        for stmt in walk_ir(body):
            if isinstance(stmt, (ir.IRSequentialFor, ir.IRParallelFor)) and (
                    stmt.var in self._declared):
                raise TypeError(f"'{stmt.var}' is declared {self._declared[stmt.var]} and is a "
                                "loop's variable, which is an integer")
            if not isinstance(stmt, ir.IRAssign):
                continue
            kind = self._pinned.get(stmt.target)
            if kind is None:
                continue
            value = stmt.value
            if isinstance(value, ir.IRCast) and (
                    value.dtype is kind.scalar if kind.like is None
                    else value.like is not None and value.like.name == kind.like.name):
                continue
            stmt.value = self._component_as(kind, value)
