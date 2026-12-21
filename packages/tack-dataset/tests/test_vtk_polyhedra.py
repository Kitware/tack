# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Polyhedra read through VTK's oriented face arrays (#523).

VTK 9.8 may store a face two polyhedra share once, wound outward for one of them,
the other listing it as ``-(n+1)``: face ``n`` reversed. ``vtk_to_dataset`` reads
those arrays (``GetOrientedPolyhedronFaces``) where VTK has them, rather than the
deprecated getters' copy a cell, and VTK 9.7's copies as before. A grid of shared
faces must read as the same grid written a copy a cell does, on the host and on a
device; the cases that need the oriented accessors skip on VTK 9.7.
"""

import warnings

import numpy as np
import pytest
from test_dataset_api import _two_hexes_and_a_pyramid
from test_mixed_cells import _as_mixed, _hexes
from test_vtk_device_read import on_device  # noqa: F401 (a fixture)

import tack.dataset as td

dm = pytest.importorskip("vtkmodules.vtkCommonDataModel")

pytestmark = pytest.mark.quick

oriented = pytest.mark.skipif(
    not hasattr(dm.vtkUnstructuredGrid, "GetOrientedPolyhedronFaces"),
    reason="needs VTK's oriented polyhedron faces (9.8)")


def test_a_listed_minus_n_plus_one_is_face_n_reversed():
    """``_listed_rings`` reads ``-(n+1)`` as face ``n``'s points in reverse, as VTK's
    ``vtkPolyhedronCellArray`` does, and a positive id as stored."""
    from tack.interop.vtk import _listed_rings

    face_offsets = np.array([0, 4, 7], np.int64)
    face_points = np.array([10, 11, 12, 13, 20, 21, 22])
    loc_offsets = np.array([0, 2, 4], np.int64)
    loc_faces = np.array([0, 1, -1, -2], np.int64)       # cell 1 lists both reversed
    count, sizes, points = _listed_rings(loc_offsets, loc_faces, face_offsets, face_points,
                                         np.array([1, 0]))
    assert count.tolist() == [2, 2] and sizes.tolist() == [4, 3, 4, 3]
    assert points.tolist() == [13, 12, 11, 10, 22, 21, 20, 10, 11, 12, 13, 20, 21, 22]


def _shared(data):
    """``data``, whose topology holds polyhedra, as VTK 9.8 may keep it: every face
    once, wound outward for the cell on its side 0, the cell on its side 1 listing
    ``-(f+1)``. ``dataset_to_vtk`` writes a copy a cell; this replaces its faces."""
    from vtkmodules.vtkCommonCore import vtkUnsignedCharArray

    from tack.interop.vtk import dataset_to_vtk

    grid = dataset_to_vtk(data)
    topology = data.topology
    if isinstance(topology, td.PolyhedralTopology):
        face_offsets, face_points, cell_offsets, cell_faces, sides = topology.arrays()
        types = np.full(topology.num_cells, 42, np.uint8)
    else:
        face_offsets, face_points, cell_offsets, cell_faces, sides = (
            getattr(topology, name).numpy() for name in topology._POLYHEDRAL)
        types = np.asarray(grid.cell_types, np.uint8)
    listed = np.where(np.asarray(sides) == 0, cell_faces, -(np.asarray(cell_faces) + 1))
    assert (listed < 0).any()                        # some face is shared
    grid.SetPolyhedralCells(
        vtkUnsignedCharArray(types), grid.GetCells(),
        dm.vtkCellArray(offsets=np.asarray(cell_offsets, np.int64),
                        connectivity=listed.astype(np.int64)),
        dm.vtkCellArray(offsets=np.asarray(face_offsets, np.int64),
                        connectivity=np.asarray(face_points, np.int64)))
    return grid


def _faces(data):
    """A topology's polyhedra's faces as point sets, each with the sides that list
    it, and the cells' volumes: what a reading must agree on, whatever ring a face
    starts from."""
    from itertools import pairwise

    topology = data.topology
    if isinstance(topology, td.PolyhedralTopology):
        face_offsets, face_points, cell_offsets, cell_faces, sides = topology.arrays()
    else:
        face_offsets, face_points, cell_offsets, cell_faces, sides = (
            getattr(topology, name).numpy() for name in topology._POLYHEDRAL)
    face_points = np.asarray(face_points)
    ring = [frozenset(face_points[a:b].tolist()) for a, b in pairwise(face_offsets)]
    listed = sorted((c, tuple(sorted(ring[f])), int(side))
                    for c, (a, b) in enumerate(pairwise(cell_offsets))
                    for f, side in zip(cell_faces[a:b], sides[a:b]))
    return listed, td.cell_geometry(data).measure.values.numpy()


def _strict(convert):
    """``convert()`` with VTK's deprecations made errors: nothing reads the old
    getters."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        return convert()


@oriented
@pytest.mark.parametrize("polyhedral", ["all", None])
def test_shared_faces_read_as_their_copies(polyhedral):
    """Two hexahedra and a pyramid as polyhedra, their shared faces stored once:
    every cell a polyhedron (``polyhedral="all"``) or beside shapes, the same faces
    and volumes as the grid written a copy a cell, with no deprecation warning."""
    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset

    data = td.as_polyhedra(_two_hexes_and_a_pyramid())
    copies = _strict(lambda: vtk_to_dataset(dataset_to_vtk(data), polyhedral=polyhedral))
    shared = _strict(lambda: vtk_to_dataset(_shared(data), polyhedral=polyhedral))
    sets, volumes = _faces(copies)
    assert _faces(shared)[0] == sets
    np.testing.assert_allclose(_faces(shared)[1], volumes, rtol=1e-6)
    np.testing.assert_allclose(volumes, [1, 1, 1 / 3], rtol=1e-6)


@oriented
def test_shared_faces_of_polyhedra_beside_shapes():
    """Polyhedra beside hexahedra (``UnstructuredTopology``'s polyhedra), their shared
    faces stored once, read as their copies."""
    from tack.interop.vtk import dataset_to_vtk, vtk_to_dataset

    data = _as_mixed(_hexes(), [0, 1, 5])
    copies = _strict(lambda: vtk_to_dataset(dataset_to_vtk(data)))
    shared = _strict(lambda: vtk_to_dataset(_shared(data)))
    assert _faces(shared)[0] == _faces(copies)[0]
    np.testing.assert_allclose(_faces(shared)[1], _faces(copies)[1], rtol=1e-6)


@oriented
def test_shared_faces_read_on_a_device(on_device):
    """The device path gathers a reversed face's points in reverse: the host's
    dataset, the device path taken."""
    from tack.interop.vtk import vtk_to_dataset

    grid = _shared(_as_mixed(_hexes(), [0, 1, 5]))
    host = vtk_to_dataset(grid)
    data, taken = on_device(lambda: _strict(lambda: vtk_to_dataset(grid)))
    assert taken
    assert _faces(data)[0] == _faces(host)[0]
    np.testing.assert_allclose(_faces(data)[1], _faces(host)[1], rtol=1e-6)


@oriented
def test_merging_points_keeps_the_shared_faces():
    """``merge_points`` copies the grid on its merged points (``_merged_grid``): the
    oriented arrays go across as stored, ``-(n+1)`` and all, so a mesh written per
    processor, its boundary points repeated, reads as the one mesh."""
    from tack.interop.vtk import _merged_grid, _polyhedron_arrays, vtk_to_dataset

    grid = _shared(td.as_polyhedra(_two_hexes_and_a_pyramid()))
    merged = _merged_grid(grid, 0.0)
    assert (np.asarray(_polyhedron_arrays(merged)[0].connectivity_array) < 0).any()
    data = _strict(lambda: vtk_to_dataset(grid, merge_points=True, polyhedral="all"))
    assert _faces(data)[0] == _faces(vtk_to_dataset(grid, polyhedral="all"))[0]
    np.testing.assert_allclose(_faces(data)[1], [1, 1, 1 / 3], rtol=1e-6)


def test_cells_tack_has_no_shape_for_read_whole_by_vtks_faces():
    """A pentagonal prism, a cell Tack has no shape for, read whole as a polyhedron:
    its seven faces from VTK's face tables, as before the fast reading (berk's
    review of #662), which takes only Tack's shapes."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid

    from tack.interop.vtk import vtk_to_dataset

    angles = 2 * np.pi * np.arange(5) / 5
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(5)], 1)
    x = np.concatenate([ring, ring + np.array([0.0, 0.0, 1.0])]).astype(np.float64)
    grid = vtkUnstructuredGrid()
    grid.points = vtkPoints(data=x)
    grid.cells = (dm.VTK_PENTAGONAL_PRISM,
                  vtkCellArray(offsets=np.array([0, 10], np.int64),
                               connectivity=np.arange(10, dtype=np.int64)))
    data = vtk_to_dataset(grid, polyhedral="all")
    assert isinstance(data.topology, td.PolyhedralTopology)
    assert data.num_cells == 1 and data.topology.num_faces == 7
    sizes = np.diff(data.topology.face_offsets.numpy())
    assert sorted(sizes.tolist()) == [4, 4, 4, 4, 4, 5, 5]
    area = 5 / 2 * np.sin(2 * np.pi / 5)                     # the pentagon, unit radius
    np.testing.assert_allclose(td.cell_geometry(data).measure.values.numpy(), [area],
                               rtol=1e-6)
