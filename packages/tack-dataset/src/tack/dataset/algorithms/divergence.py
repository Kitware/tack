# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``divergence``: each cell's finite-volume divergence, its net outflow (``net_flux``) over its measure."""

import tack
from tack.dataset import units
from tack.dataset.algorithms.cell_geometry import cell_geometry
from tack.dataset.algorithms.net_flux import net_flux
from tack.dataset.carry import _like
from tack.dataset.dataset import Field
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['divergence']


@tack.kernel
def _per_measure(net, measure, out):
    for c in range(out.shape[0]):
        out[c] = net[c] / measure[c]


@on_inputs_device
def divergence(data, flux, reflux=None):
    """Computes each cell's finite-volume divergence of a flux through its faces.

    It is ``net_flux`` over the cell's measure (``cell_geometry``), so for a
    linear field it is the field's divergence. ``flow_quantities`` gives the
    finite-element divergence instead, the trace of a field's gradient.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset; of an ``AMRDataSet``, its box set (``amr.box_set()``).
    flux : Field or str or tuple
        The integrated flux through each face out of its side 0 (``upwind_flux``,
        or a normal component times the area), a field on faces or its key; of
        an ``AMRDataSet``, a field on its box set's faces.
    reflux : bool, optional
        Of an ``AMRDataSet``: whether a coarse face against the next level takes
        the sum of the fine faces' values over it (AMReX's reflux), so what leaves
        the fine region enters the coarse cell. True by default; False gives each
        box's own faces, as box by box.

    Returns
    -------
    Field
        The divergence, a field on cells.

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

    Notes
    -----
    A cell of no measure gives no finite value, as ``perot`` and
    ``gradients`` give.

    Of an AMR hierarchy, each box's faces are its own, as ``net_flux`` says,
    and a coarse cell beside a finer level takes the fine faces' fluxes where
    they cover its faces (the reflux, ``reflux``). Of its box set given as a
    dataset, such a cell takes its own faces' fluxes (no reflux).
    """
    from tack.dataset.amr import AMRDataSet
    from tack.dataset.box_set import box_set

    net = net_flux(data, flux, reflux)
    if isinstance(data, AMRDataSet):
        data = box_set(data, [], _collective=True)
    measure = cell_geometry(data).measure
    out = _like(net.values, data.num_cells)
    if data.num_cells:
        _per_measure(net.values, measure.values, out)
    return Field(Values(data, "cells"), out, units.derived(net.unit, (measure.unit, -1)))
