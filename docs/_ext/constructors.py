# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A Griffe extension that gives a class the constructor it is called with, where Griffe finds none.

Griffe reads a class's parameters from its ``__init__`` alone, so the numpy
parser warns of every parameter a class's docstring lists that ``__init__``
does not name, and ``mkdocs build --strict`` fails. Three kinds of class in
Tack are called with parameters their ``__init__`` does not spell out:

- a class made in ``__new__`` (a ``tack.dataset`` space, interned by
  ``Space.__new__``, which hands everything after ``where`` to the class's
  ``_params``; a polyhedral topology's size buckets);
- a ``NamedTuple``, whose fields are its parameters;
- a VTK algorithm wrapper (``tack.interop.vtk.algorithms``), whose
  ``__init__(self, **parameters)`` takes its ``Parameter`` attributes by name.

For each this adds an ``__init__`` with those parameters, which
``merge_init_into_class`` folds into the class's signature.

It reads the source, not the classes Python makes, so a wrapper's signature
shows only the ``Parameter`` attributes its class (or a base) declares, not
the function arguments ``__init_subclass__`` adds at import (``Contour``
shows ``field`` and ``value``, which it redeclares, and leaves the rest to
``**parameters``); and a required parameter shows its placeholder default,
``None``. It needs ``tack.dataset`` loaded into ``tack``, so it runs after
``tack_namespace.py``'s extension (``mkdocs.yml`` lists them in that order).
"""

from __future__ import annotations

from typing import Any

import griffe

_MARK = "tack_constructors"


def _copied(parameter: griffe.Parameter) -> griffe.Parameter:
    return griffe.Parameter(parameter.name, annotation=parameter.annotation,
                            kind=parameter.kind, default=parameter.default)


def _classes(obj: griffe.Object):
    for member in obj.members.values():
        if member.is_alias:
            continue
        if member.is_class:
            yield member
        if member.is_module or member.is_class:
            yield from _classes(member)


def _from_new(cls: griffe.Class, members) -> list[griffe.Parameter] | None:
    new = members.get("__new__")
    if new is None or not new.is_function:
        return None
    parameters = list(new.parameters)[1:]           # without cls
    own = members.get("_params")
    # Space.__new__(cls, where, *args, **kwargs) hands the rest to _params, so a
    # subclass is called with _params' parameters: none for Constant. The class
    # that defines __new__ keeps its *args and **kwargs, which stand for its
    # subclasses' parameters.
    if (own is not None and own.is_function and new.canonical_path != f"{cls.path}.__new__"
            and any(p.kind is griffe.ParameterKind.var_positional for p in parameters)):
        parameters = parameters[:1] + list(own.parameters)[1:]
    return [_copied(p) for p in parameters]


def _from_fields(cls: griffe.Class) -> list[griffe.Parameter] | None:
    if not any(str(base).endswith("NamedTuple") for base in cls.bases):
        return None
    return [griffe.Parameter(name, annotation=member.annotation, default=member.value,
                             kind=griffe.ParameterKind.positional_or_keyword)
            for name, member in cls.members.items()
            if not member.is_alias and member.is_attribute and member.annotation is not None]


def _from_parameter_attributes(members, keywords: griffe.Parameter) -> list[griffe.Parameter]:
    # A default is Parameter's first positional argument: every use in Tack
    # passes it so; a keyword form (Parameter(default=1)) would need reading here.
    named = []
    for name, member in members.items():
        value = member.value if member.is_attribute else None    # a base's too
        if isinstance(value, griffe.ExprCall) and str(value.function) == "Parameter":
            default = value.arguments[0] if value.arguments else "None"
            named.append(griffe.Parameter(name, kind=griffe.ParameterKind.keyword_only,
                                          default=default))
    return [*named, _copied(keywords)] if named else []


def _keywords_alone(init) -> griffe.Parameter | None:
    """``__init__``'s ``**parameters``, where it takes nothing else."""
    rest = list(init.parameters)[1:]
    if [p.kind for p in rest] == [griffe.ParameterKind.var_keyword]:
        return rest[0]
    return None


class Constructors(griffe.Extension):
    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        if pkg.name != "tack":
            return
        for cls in _classes(pkg):
            try:
                members = cls.all_members
            except (griffe.AliasResolutionError, griffe.CyclicAliasError):
                continue
            init = members.get("__init__")
            if init is not None and not init.is_function:     # an alias is its base's
                continue
            # An __init__ made here for a base is remade for each subclass, whose
            # _params or Parameter attributes may differ.
            made = {} if init is None else init.extra.get(_MARK, {})
            keywords = made.get("keywords") if made else init and _keywords_alone(init)
            if keywords is not None:
                parameters = _from_parameter_attributes(members, keywords)
                mark = {"keywords": keywords}
            elif init is None or made:
                parameters = _from_fields(cls) or _from_new(cls, members)
                mark = {"made": True}
            else:
                continue
            if not parameters:
                continue
            anchor = init or members.get("__new__") or cls
            new = griffe.Function(
                "__init__", lineno=anchor.lineno, endlineno=anchor.endlineno,
                parameters=griffe.Parameters(griffe.Parameter("self"), *parameters))
            new.extra[_MARK] = mark
            cls.set_member("__init__", new)
