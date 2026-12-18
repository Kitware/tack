# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``net_flux``: each cell's outward sum of ``flux``, values on faces measured out of side 0 (``Values(data, "faces", oriented=True)``, or plain face values taken so): a face's value counts plus for its side-0 cell and minus for its side-1 cell."""

import tack
from tack.arrays import materialize
from tack.dataset.algorithms._common import _field
from tack.dataset.algorithms._faces import _on_faces
from tack.dataset.carry import _like
from tack.dataset.dataset import Field
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['net_flux']


def _hierarchy_faces(data, flux, reflux, mean):
    """``(dataset, flux)``: of an ``AMRDataSet``, its box set and ``flux`` on its
    faces, refluxed unless ``reflux`` is False (``_amr_fluxes.refluxed``: the fine
    faces' sum, their mean with ``mean``); of a dataset, itself and its field."""
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.box_set import box_set

    if not isinstance(data, AMRDataSet):
        if reflux is not None:
            raise ValueError("reflux is for an AMRDataSet")
        return data, _field(data, flux)
    amr = data
    data = box_set(amr, [], _collective=True)
    flux = _field(data, flux)
    if not _on_faces(data, flux):
        raise TypeError("of an AMRDataSet, the flux is a field on its box set's faces "
                        "(td.Values(amr.box_set(), 'faces'))")
    if reflux is None or reflux:
        from tack.dataset.algorithms._amr_fluxes import refluxed

        flux = Field(flux.space, refluxed(amr, data, materialize(flux.values), mean),
                     flux.unit)
    return data, flux


@tack.kernel
def _outward_sums(cells, flux, out):
    for c in cells:
        total = flux[0] * 0.0
        for f in range(cells.num_faces(c)):     # the shape's count, or a polyhedron's
            sign = 1.0 if cells.face_side(c, f) == 0 else -1.0
            total += sign * flux[cells.face_id(c, f)]
        out[cells.entity_id(c)] = total


@on_inputs_device
def net_flux(data, flux, reflux=None):
    """Sums each cell's outward flux over its faces.

    A face's value counts plus for its side-0 cell and minus for its side-1
    cell. Given each face's integrated flux (``upwind_flux``, or a normal
    component times the area), it is the net outflow of each cell, ``V``
    times the divergence; ``divergence`` divides by the cells' measure.
    Nothing is weighted: the values are summed as they are, so face area
    vectors sum to zero on a closed cell.

    Of an AMR hierarchy's box set (``amr.box_set()``), the faces are each
    box's own, numbered by index (each box's x faces, then y, then z, x
    fastest; a face two sibling boxes share is in both), every normal along
    +x, +y or +z, so a face's side 0 is the cell below it. Of the hierarchy
    itself, a coarse face against the next level takes the sum of the fine
    faces over it (``reflux``), so a coarse cell beside a finer level sums
    what crosses into the fine cells. Of its box set given as a dataset, the
    faces are taken as they are: such a cell sums its own faces' values (no
    reflux).

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset; of an ``AMRDataSet``, its box set (``amr.box_set()``).
    flux : Field or str or tuple
        Values on faces measured out of side 0
        (``Values(data, "faces", oriented=True)``, or plain face values taken
        so), or its key; of an ``AMRDataSet``, a field on its box set's faces.
    reflux : bool, optional
        Of an ``AMRDataSet``: whether a coarse face against the next level takes
        the sum of the fine faces' values over it (AMReX's reflux), so what leaves
        the fine region enters the coarse cell. True by default; False gives each
        box's own faces, as box by box.

    Returns
    -------
    Field
        The sums, a field on cells; zero on cells of a lower dimension than
        the mesh's, which have no faces.

    Raises
    ------
    TypeError
        If ``flux`` is not a field on faces.
    ValueError
        If ``reflux`` is given for a dataset that is not an ``AMRDataSet``.
    NotImplementedError
        If the reflux is asked of a hierarchy of more than one level that is over
        MPI ranks, has ghost layers (``ghost_cells``), has fine boxes off their
        coarse cells' lattice, or whose levels are not properly nested (a level's
        boxes a cell inside the next coarser level's, as AMReX makes them).
    """
    data, flux = _hierarchy_faces(data, flux, reflux, mean=False)
    if not _on_faces(data, flux):
        raise TypeError("net_flux sums a field on faces")
    data.topology.faces()                          # the incidence the cell views need
    out = _like(flux.values, data.num_cells)
    out.fill(0)
    # Cells of a lower dimension (a surface's triangles among tetrahedra) have
    # no faces of the mesh's, so no flux: zero. Nor has a mesh of vertices any.
    values = materialize(flux.values)
    for group in data.launch_groups("cells", []):
        if group.count and group.shape.DIMENSION == data.topology.dimension > 0:
            _outward_sums(data.domain_view("cells", group, incidence="faces"), values, out)
    return Field(Values(data, "cells"), out, flux.unit)
