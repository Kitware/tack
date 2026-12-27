# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""An MkDocs hook that writes the Kernel API pages' tables and entries.

``docs/_api/kernel_api.py`` holds the descriptions of what has no one definition in the
code, and ``PAGES``, what each page lists. In a page, ``<!-- kernel-api-index: cells -->``
becomes the tables of its entries by topic, each with its summary and (for a view) where it
is available; ``<!-- kernel-api-entries: cells -->`` the full entries, which mkdocstrings
renders; and ``<!-- kernel-api-constants: Cells -->`` the table of a description's
constants. It reads the sources and imports nothing of Tack.

An entry of ``PAGES`` is ``Class.name``, a description; ``tack.module.name``, a function
with a docstring of its own; or either after ``see ``, which is listed with a link to the
page that has its entry.
"""

import ast
import functools
import itertools
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "_api" / "kernel_api.py"

_CORE = ROOT / "packages" / "tack-core" / "src" / "tack"
_DATASET = ROOT / "packages" / "tack-dataset" / "src" / "tack" / "dataset"

#: Where the functions a page may name are defined: by the path mkdocstrings has them under.
_MODULES = {
    "tack": (_CORE / "__init__.py",),
    "tack.math": (_CORE / "math.py",),
    "tack.random": (_CORE / "random.py",),
    "tack.dataset": (_DATASET / "vector_spaces.py", _DATASET / "algorithms" / "gradients.py"),
}

_BASIS = "``H1`` and ``L2`` fields on a shape, and ``Constant`` fields"

#: What the paragraph after a view method's summary may say, and the index's word for it.
SCOPES = {
    # Cells
    "every cell": "every cell",
    "every cell but vertices and lines": "all but vertices and lines",
    "cells with a shape": "with a shape",
    "polyhedra, polygons and polylines": "without a shape",
    "polylines": "polylines",
    'every cell but vertices and lines, with ``incidence="faces"``':
        'all but vertices and lines; `incidence="faces"`',
    '2D and 3D cells with a shape, with ``incidence="faces"``':
        'with a shape, 2D and 3D; `incidence="faces"`',
    '2D and 3D cells with a shape, with ``incidence="edges"``':
        'with a shape, 2D and 3D; `incidence="edges"`',
    # Faces and edges
    "every face": "every face",
    "faces of polyhedra": "faces of polyhedra",
    "every edge": "every edge",
    # Fields
    _BASIS: "`H1` and `L2` on a shape; `Constant`",
    "``H1``, ``L2`` and ``Constant`` fields": "`H1`, `L2`, `Constant`",
    "``H1``, ``L2`` and ``Constant`` fields on a shape": "`H1`, `L2`, `Constant` on a shape",
    "``Values`` fields": "`Values`",
    "``SideTraces`` fields": "`SideTraces`",
    "``HDiv`` and ``HCurl`` fields": "`HDiv`, `HCurl`",
    "``HDiv`` fields": "`HDiv`",
    "``HCurl`` fields": "`HCurl`",
    # Nodes
    "every space with nodes": "every space with nodes",
    "spaces whose nodes are each a cell's own": "`L2`, `Constant`, `Values` on cells",
}

_MARK = re.compile(r"<!-- kernel-api-(constants|index|entries): (\w+) -->")


class Entry:
    """One documented function: its ``path``, ``args``, ``summary``, ``scope`` (None where its
    page has none) and ``example``."""

    def __init__(self, path, node, method):
        doc = ast.get_docstring(node) or ""
        paragraphs = [" ".join(p.split()) for p in doc.split("\n\n")]
        a = node.args
        self.path = path
        self.name = node.name
        self.args = [x.arg for x in a.args[1 if method else 0:]] + (
            [f"*{a.vararg.arg}"] if a.vararg else [])
        self.summary = paragraphs[0]
        if not self.summary:
            raise ValueError(f"{path} has no docstring")
        self.scope = None
        if len(paragraphs) > 1 and paragraphs[1].startswith("Available on "):
            self.scope = paragraphs[1].removeprefix("Available on ").removesuffix(".")
            if self.scope not in SCOPES:
                raise ValueError(f"{path}: 'Available on {self.scope}' is not one of SCOPES")
        code = re.search(r"```python\n(.*?)```", doc, flags=re.S)
        self.example = code.group(1) if code else None


@functools.cache
def _tree(path, stamp):
    return ast.parse(path.read_text(encoding="utf-8"))


def _parse(path):
    return _tree(path, path.stat().st_mtime_ns)      # `mkdocs serve` rereads what changed


def _assigned(name):
    return next(ast.literal_eval(n.value) for n in _parse(SOURCE).body
                if isinstance(n, ast.Assign) and n.targets[0].id == name)


def _class(name):
    return next(n for n in _parse(SOURCE).body if isinstance(n, ast.ClassDef) and n.name == name)


def methods(name):
    """A description's methods, as ``{name: Entry}``."""
    return {n.name: Entry(f"kernel_api.{name}.{n.name}", n, True)
            for n in _class(name).body if isinstance(n, ast.FunctionDef)}


def constants(name):
    """A description's constants, as ``{name: what it is}``."""
    body = _class(name).body
    return {n.target.id: " ".join(after.value.value.split())
            for n, after in itertools.pairwise(body) if isinstance(n, ast.AnnAssign)}


def entry(item):
    """``(Entry, the name its page shows)`` for an entry of `PAGES`."""
    module, _, name = item.removeprefix("see ").rpartition(".")
    if module in _MODULES:
        node = next((n for path in _MODULES[module] for n in _parse(path).body
                     if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if node is None:
            raise ValueError(f"no function {module}.{name} in {_MODULES[module]}")
        shown = "td" if module == "tack.dataset" else module
        return Entry(f"{module}.{name}", node, False), f"{shown}.{name}"
    return methods(module)[name], _assigned("PREFIXES")[module] + name


def page_entries(page):
    """``{topic: [(Entry, shown name, whether this page has the full entry)]}``."""
    return {topic: [(*entry(item), not item.startswith("see ")) for item in items]
            for topic, items in _assigned("PAGES")[page].items()}


def _code(text):
    return text.replace("``", "`").replace("|", "&#124;")


def _constants(name):
    rows = ["| Constant | What it is |", "|---|---|"]
    return "\n".join(rows + [f"| `{n}` | {_code(d)} |" for n, d in constants(name).items()])


def _index(page):
    out = []
    for topic, found in page_entries(page).items():
        scoped = any(e.scope for e, _, _ in found)
        out += [f"**{topic}**", "", "| Name | What it does |" + (" Available on |" if scoped else ""),
                "|---|---|" + ("---|" if scoped else "")]
        for e, shown, _ in found:
            where = f" {SCOPES[e.scope] if e.scope else ''} |" if scoped else ""
            out.append(f"| [`{shown}({', '.join(e.args)})`][{e.path}] | {_code(e.summary)} |{where}")
        out.append("")
    return "\n".join(out)


def _entries(page):
    out = []
    for topic, found in page_entries(page).items():
        own = [(e, shown) for e, shown, here in found if here]
        if own:
            out += [f"### {topic}", ""]
        for e, shown in own:
            out += [f"::: {e.path}", "    options:",
                    f"      heading: {shown}", f"      toc_label: {e.name}",
                    "      heading_level: 4", "      show_source: false",
                    "      docstring_section_style: list", ""]
    return "\n".join(out)


def on_page_markdown(markdown, page, config, files):
    write = {"constants": _constants, "index": _index, "entries": _entries}
    return _MARK.sub(lambda m: write[m.group(1)](m.group(2)), markdown)
