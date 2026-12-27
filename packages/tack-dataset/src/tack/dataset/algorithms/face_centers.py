# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``face_centers``: each face's area centroid: a field on faces. The face is fanned from its points' mean, so both its cells -- which store it once -- see the same fan."""

import tack
from tack.dataset import _side_map
from tack.dataset._side_map import side_zero_corners
from tack.dataset.algorithms._common import _vectors
from tack.dataset.dataset import Field, for_each
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['face_centers']


@tack.kernel
def _face_centers(faces, out):
    for f in faces:
        size = faces.num_points(f)
        origin = faces.corner_position(f, 0)
        apex = tack.vec3(0.0, 0.0, 0.0)
        for j in range(size):
            apex += faces.corner_position(f, j) - origin
        apex = apex / size
        total = 0.0
        weighted = tack.vec3(0.0, 0.0, 0.0)
        for j in range(size):
            a = faces.corner_position(f, j) - origin
            b = faces.corner_position(f, j + 1 if j + 1 < size else 0) - origin
            area = (a - apex).cross(b - apex).norm()
            total += area
            weighted += area * (a + b + apex)
        if size < 3 or total == 0.0:
            # An edge, a 2D mesh's face, or a polyline's end -- or a face of no
            # area: its points' mean.
            out[faces.entity_id(f)] = origin + apex
        else:
            out[faces.entity_id(f)] = origin + weighted / (3.0 * total)


@tack.kernel
def _face_centers_by_cells(cells, stored, out):
    # _face_centers, each face computed by its side 0's cell from the cell's
    # corners (_side_map.side_zero_corners): the same arithmetic in the same order,
    # so the same bits. The first ``stored`` faces are the face groups'.
    for c in cells:
        for k in range(cells.NUM_FACES):
            f = cells.face_id(c, k)
            if cells.face_slot(c, k) == 0 and f >= stored:
                size, x0, x1, x2, x3 = side_zero_corners(cells, c, k)
                origin = x0
                apex = tack.vec3(0.0, 0.0, 0.0)
                for j in range(size):
                    apex += (x0 if j == 0 else (x1 if j == 1 else (x2 if j == 2 else x3))) - origin
                apex = apex / size
                total = 0.0
                weighted = tack.vec3(0.0, 0.0, 0.0)
                for j in range(size):
                    a = (x0 if j == 0 else (x1 if j == 1 else (x2 if j == 2 else x3))) - origin
                    i = j + 1 if j + 1 < size else 0
                    b = (x0 if i == 0 else (x1 if i == 1 else (x2 if i == 2 else x3))) - origin
                    area = (a - apex).cross(b - apex).norm()
                    total += area
                    weighted += area * (a + b + apex)
                if size < 3 or total == 0.0:
                    out[f] = origin + apex
                else:
                    out[f] = origin + weighted / (3.0 * total)


@on_inputs_device
def face_centers(data):
    """Computes each face's area centroid.

    The face is fanned from its points' mean, so both its cells -- which
    store it once -- see the same fan. A 2D mesh's face, an edge, has its
    midpoint, and a polyline's end its point.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset; of an ``AMRDataSet``, its box set (``amr.box_set()``).

    Returns
    -------
    Field
        The centroids, a field on faces, in the spatial unit.

    Notes
    -----
    Of an AMR hierarchy's box set the faces are each box's own, numbered by
    index (``net_flux`` says how), and the centres an implicit array computed
    from each box's origin and spacing when read.
    """
    from tack.dataset import _box_faces
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [])
    if _box_faces.image_geometry(data):
        # Each box's faces by index, computed from its image when read.
        return Field(Values(data, "faces"), _box_faces.face_centers(data), data.unit)
    out = _vectors(data.topology.faces().num_faces, data.dtype)
    walks = _side_map.side_zero_views(data)
    if walks is None:
        for_each(_face_centers, data, "faces", out)
    else:
        # Each face by its side 0's cell, which reads its points in order.
        cells, stored = walks
        for view in cells:
            _face_centers_by_cells(view, stored, out)
        for group in _side_map.stored_face_groups(data, stored):
            _face_centers(data.domain_view("faces", group), out)
    return Field(Values(data, "faces"), out, data.unit)
