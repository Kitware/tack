# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``dual_grid``: an AMR hierarchy's dual mesh, the cells' centres joined across
boxes and levels, whose contours do not crack between levels (``_amr_dual``)."""

__all__ = ["dual_grid"]


def _kind(field):
    """``"cells"`` for a field with a value a cell (``Constant``, values on cells),
    ``"points"`` for a point field, else None."""
    from tack.dataset.spaces import Constant, Values

    space = field.space
    if isinstance(space, Constant) or (isinstance(space, Values) and space.on == "cells"):
        return "cells"
    if getattr(space, "on", None) == "points" or getattr(space, "continuous", False):
        return "points"
    return None


def _on_cells(amr, name):
    """Whether ``amr``'s field ``name`` has a value a cell, as every rank finds it
    from a rank that has boxes (collective over ranks)."""
    box = next(iter(amr), (None, None))[1]
    mine = None
    if box is not None and name in box.fields.keys():
        mine = _kind(box.fields[name])
    if amr.world.size > 1:
        mine = next((k for k in amr.world._allgather(mine) if k is not None), None)
    return mine == "cells"


def _cell_names(amr, fields):
    """The cell fields to carry, as ``(name, key)``: those ``fields`` names (a name,
    or a key with its space, as ``("u", td.Constant)``), or every cell field of the
    boxes where None. Collective over ranks: a rank with no boxes gets another's."""
    from tack.dataset.algorithms._amr_dual import _agreed

    def named(boxes):
        box = boxes[0][1]
        if fields is None:
            return [(name, name) for name, field in box.fields.items()
                    if _kind(field) == "cells"]
        names = []
        for key in fields:
            name = key if isinstance(key, str) else key[0]
            if _kind(box.fields[key]) != "cells":
                raise TypeError(f"{key!r} is not a cell field: the dual mesh's points "
                                "are the cells' centres")
            names.append((name, key))
        return names

    return _agreed(amr, named)


def dual_grid(amr, fields=None):
    """Makes an AMR hierarchy's dual mesh: the cells' centres joined across boxes and levels.

    Its points are every cell's centre, carrying the cell fields as point fields,
    and its cells are hexahedra, one about each corner shared by leaf cells, their
    corners snapped to the finest leaf holding them, so some collapse into wedges,
    pyramids and tetrahedra where levels meet (Wald, 2020). Unlike the boxes' own
    cells, the dual mesh is continuous across boxes and levels: a contour of it
    does not crack where levels meet, which is what ``contour`` of a hierarchy's
    cell field runs on (making only the dual cells its values cross).

    Of an ``OctreeDataSet``, it is VTK's hyper tree grid dual: a point at each
    visible leaf's centre (point ``c`` the ``c``-th leaf, in the nodes' order),
    and a hexahedron (a quad in 2D) about each corner inside the domain, of the
    leaves around it, its corners repeated where a coarser leaf is around the
    corner more than once. Built from each node's neighbourhood, with no search.

    Parameters
    ----------
    amr : AMRDataSet or OctreeDataSet
        The hierarchy: image boxes along the axes in 3D, on one device a rank.
        Over MPI ranks the call is collective. Or an octree, 2D or 3D.
    fields : sequence of str or tuple, optional
        The cell fields to carry, by key (a name, or a name and its space, as
        ``("u", td.Constant)``); every cell field by default.

    Returns
    -------
    DataSet
        The dual mesh: an unstructured topology of hexahedra (collapsed where
        corners repeat), its points the cells' centres, its fields the cell
        fields as point fields (``H1``). Point ``g`` is the hierarchy's cell
        ``g``, its boxes' cells end to end. It stops half a cell inside the
        domain's faces, and leaves out the cells around a hole (hidden cells).
        Over ranks, each rank's dataset holds the dual cells its own cells make,
        each dual cell on one rank; its points are its own cells' centres, then
        those of the other ranks' boxes next to its own (a halo), which carry
        those boxes' values.

    Raises
    ------
    TypeError
        If a field named is not a cell field.
    ValueError
        If the hierarchy has no boxes.
    NotImplementedError
        If the hierarchy is not 3D, or has boxes other than images along the
        axes of one element type, origin and unit, or on more than one device a
        rank.
    """
    from tack.dataset.octree import OctreeDataSet

    if isinstance(amr, OctreeDataSet):
        from tack.dataset.algorithms._octree_dual import octree_dual_grid
        from tack.dataset.algorithms.octrees import _names

        return octree_dual_grid(amr, _names(amr, fields))
    from tack.dataset.algorithms._amr_dual import dual_mesh

    return dual_mesh(amr, _cell_names(amr, fields))
