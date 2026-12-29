# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``copy_ast``: a deep copy of a Python syntax tree, as ``copy.deepcopy`` makes it.

Lowering copies a device function's or a template method's tree for every
call it inlines or resolves; ``copy.deepcopy``'s generic protocol made that
a second of a large kernel's cold compile. This walks the nodes' attributes
directly: nodes and lists copied, immutable leaves and the weak references
of ``_tack_origin`` shared (as deepcopy shares them), anything else through
``copy.deepcopy``.

The nodes without fields (``Load``, ``Add``, ``Lt``) are shared too: the parser
makes one of each for every tree in the process, so an attribute another library
sets on one is on Tack's trees as well. IPython's tracebacks (``executing``) set
``parent``, which leads back to the node: a copy that followed it never ended.
"""

import ast
import copy
import weakref

_SHARED = (str, int, float, bool, type(None), bytes, complex, type(Ellipsis),
           weakref.ReferenceType,
           ast.expr_context, ast.boolop, ast.operator, ast.unaryop, ast.cmpop)


def copy_ast(value):
    """A deep copy of ``value``: a node, a list of nodes, or a leaf."""
    if isinstance(value, _SHARED):
        return value
    if isinstance(value, ast.AST):
        kind = type(value)
        new = kind.__new__(kind)
        attributes = new.__dict__
        for name, item in value.__dict__.items():
            attributes[name] = copy_ast(item)
        return new
    if type(value) is list:
        return [copy_ast(item) for item in value]
    return copy.deepcopy(value)
