# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``perot``: a vector per cell from each face's normal component -- Perot's reconstruction, ``u_c = (1/V) sum_f A_f u_f (r_f - r_c)``, as C-grid models (MPAS, ICON) need to show their face-normal velocity at cells."""

import tack
from tack.arrays import materialize
from tack.dataset.algorithms._common import _vectors
from tack.dataset.algorithms._faces import _on_faces
from tack.dataset.algorithms.cell_geometry import cell_geometry
from tack.dataset.algorithms.face_centers import face_centers
from tack.dataset.algorithms.face_geometry import face_geometry
from tack.dataset.dataset import Field
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['perot']


@tack.kernel
def _perot(cells, flux, areas, centers, centroids, volumes, out):
    for c in cells:
        e = cells.entity_id(c)
        r = centroids[e]
        u = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            f = cells.face_id(c, k)
            outward = 1.0 - 2.0 * cells.face_side(c, k)
            u += (outward * areas[f] * flux[f]) * (centers[f] - r)
        out[e] = u / volumes[e]


@tack.kernel
def _box_perot(cells, flux, out):
    # A box's cell is a cuboid: each face's offset from the centroid is half the
    # spacing along its axis and its area the volume over that spacing, so Perot's sum
    # is, on each axis, the mean of the two faces' components along it (the faces'
    # normals are +axis, so no signs).
    for c in cells:
        u = tack.vec3(0.0, 0.0, 0.0)
        for k in range(cells.num_faces(c)):
            u[cells.face_axis(c, k)] += 0.5 * flux[cells.face_id(c, k)]
        out[cells.entity_id(c)] = u


@on_inputs_device
def perot(data, flux, reflux=None):
    """Reconstructs a vector per cell from each face's normal component (Perot's method).

    It is ``u_c = (1/V) sum_f A_f u_f (r_f - r_c)``, as C-grid models (MPAS,
    ICON) need to show their face-normal velocity at cells. Face centers,
    areas and cell centroids and volumes are this module's, so a uniform
    field's normal components give it back exactly on cells with planar
    faces. It is first order, as Perot's method is.

    Of an AMR hierarchy, each box's faces are its own, as ``net_flux`` says,
    and a coarse cell beside a finer level reconstructs from the mean of the
    fine faces' components where they cover its faces (the reflux,
    ``reflux``). Of its box set given as a dataset, such a cell reconstructs
    from its own faces (no reflux).

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset; of an ``AMRDataSet``, its box set (``amr.box_set()``).
    flux : Field or str or tuple
        A scalar field on faces, the component along each face's normal out
        of its side 0, or its key; the side each cell is on gives the sign. Of
        an ``AMRDataSet``, a field on its box set's faces.
    reflux : bool, optional
        Of an ``AMRDataSet``: whether a coarse face against the next level takes
        the mean of the fine faces' components over it (their area-weighted
        mean), as the reflux sums fluxes. True by default; False gives each
        box's own faces, as box by box.

    Returns
    -------
    Field
        A 3-vector per cell: NaN on a cell of no volume, zero on one of a
        lower dimension than the mesh's (no faces of it).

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
    from tack.dataset.algorithms.net_flux import _hierarchy_faces

    data, flux = _hierarchy_faces(data, flux, reflux, mean=True)
    if not _on_faces(data, flux):
        raise TypeError("perot reconstructs from a field on faces")
    from tack.dataset.box_set import BoxSetTopology

    if isinstance(data.topology, BoxSetTopology):
        out = _vectors(data.num_cells, data.dtype)
        for group in data.launch_groups("cells", []):
            if group.count:
                _box_perot(data.domain_view("cells", group, incidence="faces"),
                           materialize(flux.values), out)
        return Field(Values(data, "cells"), out, flux.unit)
    _, areas = face_geometry(data)
    centers = face_centers(data)
    volumes, centroids = cell_geometry(data)
    out = _vectors(data.num_cells, data.dtype)
    out.fill(0)                       # cells of a lower dimension, and vertices: no faces
    for group in data.launch_groups("cells", []):
        if group.count and group.shape.DIMENSION == data.topology.dimension > 0:
            _perot(data.domain_view("cells", group, incidence="faces"),
                   materialize(flux.values), areas.values,
                   centers.values, centroids.values, volumes.values, out)
    # Areas times offsets over volumes cancel: the components' unit.
    return Field(Values(data, "cells"), out, flux.unit)
