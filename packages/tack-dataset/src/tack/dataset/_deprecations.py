# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""tack-dataset's deprecations (``tack._deprecation``), declared here so the registry is
complete without importing what they deprecate."""

from tack._deprecation import deprecated

#: The split reading of a grid with polyhedra beside shaped cells (#307): two pieces
#: whose surfaces differ where a hexahedron and a polyhedron share a face that is
#: not planar, leaving slivers no piece holds (#337). One topology holds both now.
SPLIT = deprecated(
    'vtk_to_dataset(..., polyhedral="split")', since="0.8", removed_in="0.9",
    use="the default reading, the polyhedra beside the shaped cells in one "
        'UnstructuredTopology (polyhedral="all" reads every cell as a polyhedron)',
    package="tack-dataset")

#: ``polyhedral`` as a flag: ``True`` meant ``"all"`` and ``False`` the default, one
#: option spelled two ways once ``"split"`` came (#389's review).
POLYHEDRAL_FLAG = deprecated(
    "vtk_to_dataset(..., polyhedral=True or False)", since="0.8", removed_in="0.9",
    use='polyhedral="all" for True, and the default (None) for False',
    package="tack-dataset")

#: tack-expr, the package of field expressions, is ``tack.expr`` in tack-dataset now; the
#: old top-level module is an alias of it (``tack_expr/__init__.py``).
TACK_EXPR = deprecated(
    "import tack_expr", since="0.8", removed_in="0.9", use="import tack.expr",
    package="tack-dataset")

#: A plane's vectors were six numbers; they are declared fields now (#824).
PLANE_COMPONENTS = deprecated(
    "Plane.ox, .oy, .oz, .nx, .ny and .nz", since="1.0", removed_in="1.1",
    use="Plane.origin and Plane.normal, each a tuple of three numbers",
    package="tack-dataset")
