# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``face_geometry``: ``(normal, area)``: fields on faces, of any size of polygon. A face's normal points out of its side 0; on a non-planar face it is the mean normal."""

from typing import NamedTuple

import tack
from tack.dataset import _side_map, units
from tack.dataset._side_map import side_zero_corners
from tack.dataset.algorithms._common import _vectors
from tack.dataset.dataset import Field, for_each
from tack.dataset.spaces import Values
from tack.runtime.dispatch import on_inputs_device

__all__ = ['FaceGeometry', 'face_geometry']


@tack.kernel
def _face_geometry(faces, normals, areas):
    for f in faces:
        size = faces.num_points(f)                # the shape's constant, or a polygon's
        origin = faces.corner_position(f, 0)
        n = tack.vec3(0.0, 0.0, 0.0)
        for j in range(1, size - 1):
            # Newell's normal, from the face's first point: a fan of triangles.
            n += (faces.corner_position(f, j) - origin).cross(faces.corner_position(f, j + 1) - origin)
        length = n.norm()
        normals[faces.entity_id(f)] = n / length if length > 0.0 else n   # none: no area
        areas[faces.entity_id(f)] = 0.5 * length


@tack.kernel
def _face_geometry_by_cells(cells, stored, normals, areas):
    # _face_geometry, each face computed by its side 0's cell from the cell's
    # corners (_side_map.side_zero_corners): the same arithmetic in the same order,
    # so the same bits. The first ``stored`` faces are the face groups'.
    for c in cells:
        for k in range(cells.NUM_FACES):
            f = cells.face_id(c, k)
            if cells.face_slot(c, k) == 0 and f >= stored:
                size, x0, x1, x2, x3 = side_zero_corners(cells, c, k)
                origin = x0
                n = tack.vec3(0.0, 0.0, 0.0)
                for j in range(1, size - 1):
                    a = x1 if j == 1 else x2
                    b = x2 if j == 1 else x3
                    n += (a - origin).cross(b - origin)
                length = n.norm()
                normals[f] = n / length if length > 0.0 else n
                areas[f] = 0.5 * length


@tack.kernel
def _edge_geometry(cells, normals, areas):
    # A 2D cell's faces are its edges: each one's outward normal is its direction
    # crossed with the cell's normal (Newell's, from its edges going round it),
    # its "area" its length. Side 0's cell measures it.
    for c in cells:
        origin = cells.side_position(c, 0, 0)
        n = origin - origin
        for k in range(cells.num_faces(c)):
            n += (cells.side_position(c, k, 0) - origin).cross(cells.side_position(c, k, 1)
                                                                - origin)
        for k in range(cells.num_faces(c)):
            if cells.face_slot(c, k) == 0:
                d = cells.side_position(c, k, 1) - cells.side_position(c, k, 0)
                out = d.cross(n)
                length = out.norm()
                f = cells.face_id(c, k)
                normals[f] = out / length if length > 0.0 else out
                areas[f] = d.norm()


@tack.kernel
def _end_geometry(cells, normals, areas):
    # A polyline's facets are its ends: each one's normal is the chain's direction
    # there, pointing out of it, and its "area" 1. Side 0's cell measures it.
    for c in cells:
        last = cells.line_num_points(c) - 1
        for k in range(2):
            if cells.face_side(c, k) == 0:
                at = 0 if k == 0 else last
                inside = 1 if k == 0 else last - 1
                d = (cells.point_position(cells.line_point_id(c, at))
                     - cells.point_position(cells.line_point_id(c, inside)))
                length = d.norm()
                f = cells.face_id(c, k)
                normals[f] = d / length if length > 0.0 else d
                areas[f] = 1.0


class FaceGeometry(NamedTuple):
    """Holds ``face_geometry``'s fields, on the faces.

    Parameters
    ----------
    normal : Field
        Each face's unit normal, out of its side 0.
    area : Field
        Each face's area (an edge's length, a polyline end's 1).
    """

    normal: Field
    area: Field


@on_inputs_device
def face_geometry(data):
    """Computes each face's normal and area.

    A face's normal points out of its side 0. A 3D mesh's faces are polygons
    of any size, the normal the mean one on a non-planar face; a 2D mesh's
    faces are edges, the normal in the plane of side 0's cell and the "area"
    the edge's length; a polyline mesh's faces are the polylines' ends, the
    normal along the line out of side 0 and the "area" 1.

    Parameters
    ----------
    data : DataSet or AMRDataSet
        The dataset; of an ``AMRDataSet``, its box set (``amr.box_set()``).

    Returns
    -------
    FaceGeometry
        ``(normal, area)``, fields on faces.

    Notes
    -----
    The fields are kept with the mesh (``mesh_kept``): computed once a mesh,
    and again when its geometry changes.

    Of an AMR hierarchy's box set the faces are each box's own, numbered by
    index (``net_flux`` says how), the normal +x, +y or +z: implicit arrays
    computed from each box's spacing when read, so nothing a face is stored.
    """
    from tack.dataset.algorithms._common import mesh_kept
    from tack.dataset.box_set import over_box_set

    data = over_box_set(data, [])
    return mesh_kept(data, "face_geometry", lambda: _face_geometry_of(data))


def _face_geometry_of(data):
    from tack.dataset import _box_faces
    from tack.dataset.box_set import BoxSetTopology

    if _box_faces.image_geometry(data):
        # Each box's faces by index, computed from its image when read.
        normals, areas = _box_faces.face_geometry(data)
        area = units.derived((data.unit, data.topology.dimension - 1))
        return FaceGeometry(Field(Values(data, "faces"), normals, "dimensionless"),
                            Field(Values(data, "faces"), areas, area))
    faces = data.topology.faces()
    dtype = data.dtype
    normals = _vectors(faces.num_faces, dtype)
    areas = tack.empty((faces.num_faces,), dtype)
    dimension = data.topology.dimension
    if dimension in (1, 2):
        # Faces of a 2D or 1D mesh are its cells' sides; cells of a lower
        # dimension (a surface's lines, a line mesh's vertices) have none.
        kernel = _edge_geometry if dimension == 2 else _end_geometry
        for group in data.launch_groups("cells", []):
            if group.count and group.shape.DIMENSION == dimension:
                kernel(data.domain_view("cells", group, incidence="faces"), normals, areas)
    else:
        walks = _side_map.side_zero_views(data)
        if walks is None:
            for_each(_face_geometry, data, "faces", normals, areas)
        else:
            # Each face by its side 0's cell, which reads its points in order.
            cells, stored = walks
            for view in cells:
                _face_geometry_by_cells(view, stored, normals, areas)
            for group in _side_map.stored_face_groups(data, stored):
                _face_geometry(data.domain_view("faces", group), normals, areas)
    if isinstance(data.topology, BoxSetTopology):
        # Rows on a lower boundary wind outward; box fluxes use the opposite normal.
        from tack.dataset.carry import _negate_turned

        _negate_turned(normals, faces.lower_boundary_flags())
    # A face of a k-dimensional mesh measures k - 1 dimensions; a polyline end's
    # "area" is 1.
    area = units.derived((data.unit, data.topology.dimension - 1))
    return FaceGeometry(Field(Values(data, "faces"), normals, "dimensionless"),
                        Field(Values(data, "faces"), areas, area))
