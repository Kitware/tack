# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``copy_ast`` on trees whose shared nodes another library has annotated."""

import ast

import pytest

from tack.lang.ast_copy import copy_ast


@pytest.fixture
def parent_links():
    """A tree with a ``parent`` on every node, as the ``executing`` library
    (IPython's tracebacks) leaves them: on the nodes the parser shares between
    all trees (``Load``, ``Add``) too, so tack's own trees see them."""
    tree = ast.parse("a = b + -c if a < b and c else d")
    shared = [n for n in ast.walk(tree) if not n._fields and not n._attributes]
    saved = [(n, dict(vars(n))) for n in shared]
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node
    yield
    for node, attributes in saved:
        vars(node).clear()
        vars(node).update(attributes)


def test_parent_links_on_shared_nodes_are_not_followed(parent_links):
    tree = ast.parse("x = y + -z if x < y and z else w")
    assert hasattr(tree.body[0].value.body.left.ctx, "parent")  # shared with the other tree
    copied = copy_ast(tree)
    assert ast.dump(copied) == ast.dump(tree)
    assert copied.body[0] is not tree.body[0]
    assert copied.body[0].value.body.left is not tree.body[0].value.body.left
