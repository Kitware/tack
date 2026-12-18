# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A box set's faces, numbered by index (#580, step 3; ``docs/design/plans/
amr-neighbour-filters.md``, D5): each box's own faces, normals along +x, +y, +z, and
``net_flux``, ``divergence`` and ``perot`` over them, held to the geometry, to exact
answers for linear and uniform fields, and to each box's own derived faces."""

import numpy as np
import pytest
from test_amr import hierarchy

import tack
import tack.dataset as td
from tack.arrays import materialize

pytestmark = pytest.mark.quick


def _faces(data):
    """Each face's centre, normal and area on the host."""
    centers = materialize(td.face_centers(data).values).numpy().reshape(-1, 3)
    normals, areas = td.face_geometry(data)
    return (centers, materialize(normals.values).numpy().reshape(-1, 3),
            materialize(areas.values).numpy())


def _flux(data, u, integrated=True):
    """A field on ``data``'s faces: ``u`` at each face's centre along its normal, times
    its area if ``integrated``."""
    centers, normals, areas = _faces(data)
    values = np.einsum("ij,ij->i", u(centers), normals)
    if integrated:
        values = values * areas
    return td.Field(td.Values(data, "faces"), tack.array(values.astype(np.float32)))


@tack.kernel
def _incidence(cells, ids, sides):
    for c in cells:
        e = cells.entity_id(c)
        for f in range(cells.num_faces(c)):
            ids[e * cells.NUM_FACES + f] = cells.face_id(c, f)
            sides[e * cells.NUM_FACES + f] = cells.face_side(c, f)


def _cell_faces(data):
    """Each cell's faces and its side of each, ``(cells, faces a cell)``."""
    nf = 6 if data.topology.dimension == 3 else 4
    ids = tack.empty((data.num_cells * nf,), tack.i64)
    sides = tack.empty((data.num_cells * nf,), tack.i32)
    for group in data.launch_groups("cells", []):
        _incidence(data.domain_view("cells", group, incidence="faces"), ids, sides)
    return ids.numpy().reshape(-1, nf), sides.numpy().reshape(-1, nf)


@pytest.mark.parametrize("d", [2, 3])
def test_each_box_has_its_own_faces_numbered_by_index(d):
    """Every face is some cell's: side 0 the cell below it along its normal's axis,
    side 1 the one above, each at most once; a face's centre is half a cell from its
    cells' centroids; the count is each box's faces, shared ones in both boxes."""
    amr = hierarchy(d=d)
    data = amr.box_set(fields=[])
    faces = data.topology.faces()
    counts = [sum((np.prod(np.array(box.topology.point_dims[:d]) - 1
                           + (np.arange(d) == a))) for a in range(d)) for _, box in amr]
    assert faces.num_faces == sum(counts)
    ids, sides = _cell_faces(data)
    assert ids.min() >= 0 and ids.max() < faces.num_faces
    centers, normals, areas = _faces(data)
    centroids = td.cell_geometry(data).centroid.values.numpy().reshape(-1, 3)
    for side in (0, 1):
        taken = ids[sides == side]
        assert len(np.unique(taken)) == len(taken)         # each face's side once
    assert len(np.unique(ids)) == faces.num_faces          # every face some cell's
    cell = np.repeat(np.arange(data.num_cells), ids.shape[1]).reshape(ids.shape)
    axis = np.argmax(normals[ids], axis=-1)
    offset = np.take_along_axis(centers[ids] - centroids[cell][..., :3],
                                axis[..., None], axis=-1)[..., 0]
    # Side 0 is below the face (the face above its centroid), side 1 above.
    assert ((offset > 0) == (sides == 0)).all()
    # Half a cell away along the axis, and on the cell's centre across it.
    spacing = np.abs(offset) * 2
    across = np.abs(centers[ids] - centroids[cell])
    across[np.arange(ids.shape[0])[:, None], np.arange(ids.shape[1])[None, :], axis] = 0
    assert np.allclose(across, 0, atol=1e-6)
    assert (spacing > 0).all()
    np.testing.assert_allclose(normals.sum(axis=1), 1.0)


@pytest.mark.parametrize("d", [2, 3])
def test_divergence_of_a_linear_field_is_its_trace(d):
    """Midpoint fluxes of a linear field are exact, so each cell's divergence is the
    trace of its gradient, coarse cells and fine alike."""
    amr = hierarchy(d=d)
    data = amr.box_set(fields=[])
    grad = np.array([[1.5, 0.2, -0.3], [0.4, -0.5, 0.1], [0.2, 0.3, 0.75]])
    if d == 2:
        grad[2] = 0
        grad[:, 2] = 0

    def u(x):
        return x @ grad.T + np.array([0.3, -0.2, 0.1 if d == 3 else 0.0])

    div = td.divergence(data, _flux(data, u)).values.numpy()
    np.testing.assert_allclose(div, np.trace(grad), rtol=1e-4, atol=1e-4)
    net = td.net_flux(data, _flux(data, u)).values.numpy()
    volumes = td.cell_geometry(data).measure.values.numpy()
    np.testing.assert_allclose(net, np.trace(grad) * volumes, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("d", [2, 3])
def test_perot_of_a_uniform_field_is_the_field(d):
    amr = hierarchy(d=d)
    data = amr.box_set(fields=[])
    u0 = np.array([0.7, -1.2, 0.4 if d == 3 else 0.0])
    out = td.perot(data, _flux(data, lambda x: np.broadcast_to(u0, x.shape),
                               integrated=False))
    np.testing.assert_allclose(out.values.numpy().reshape(-1, 3),
                               np.broadcast_to(u0, (data.num_cells, 3)), atol=1e-5)


def _swirl(x):
    return np.stack([np.sin(x[:, 0]) * np.cos(x[:, 1]), x[:, 0] * x[:, 2] - x[:, 1] ** 2,
                     np.cos(x[:, 2] + x[:, 0])], axis=1)


@pytest.mark.parametrize("d", [2, 3])
def test_the_filters_give_what_each_box_gives(d):
    """A nonlinear field's fluxes: ``net_flux``, ``divergence`` and ``perot`` of the box
    set are each box's own, over its own derived faces, cell for cell (no reflux)."""
    amr = hierarchy(d=d)
    data = amr.box_set(fields=[])
    net = td.net_flux(data, _flux(data, _swirl)).values.numpy()
    div = td.divergence(data, _flux(data, _swirl)).values.numpy()
    rec = td.perot(data, _flux(data, _swirl, integrated=False)).values.numpy().reshape(-1, 3)
    start = 0
    for _, box in amr:
        n = box.num_cells
        np.testing.assert_allclose(net[start:start + n],
                                   td.net_flux(box, _flux(box, _swirl)).values.numpy(),
                                   rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(div[start:start + n],
                                   td.divergence(box, _flux(box, _swirl)).values.numpy(),
                                   rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(
            rec[start:start + n],
            td.perot(box, _flux(box, _swirl, integrated=False)).values.numpy().reshape(-1, 3),
            rtol=1e-4, atol=1e-5)
        start += n
    assert start == data.num_cells


def test_faces_without_derived_tables_say_so():
    data = hierarchy(d=3).box_set(fields=[])
    faces = data.topology.faces()
    with pytest.raises(NotImplementedError, match="numbered by index"):
        _ = faces.side_face


def test_on_every_device(backend):
    amr = hierarchy(d=3)
    data = amr.box_set(fields=[])
    grad = np.diag([1.0, 2.0, -0.5])
    div = td.divergence(data, _flux(data, lambda x: x @ grad.T)).values.numpy()
    np.testing.assert_allclose(div, 2.5, rtol=1e-4)


def test_a_box_sets_boundary_is_each_boxs_outer_faces():
    """``boundary_faces`` of a box set, numbered by index: within each box, the faces
    on its extreme planes along their normals, as the derived faces made it (a box's
    points are its own). The tables of a mesh's derived faces are absent, which
    ``hasattr`` probes see as absent rather than as an error."""
    data = hierarchy().box_set()
    faces = data.topology.faces()
    assert not hasattr(faces, "rows") and not hasattr(faces, "side_face")
    ids = td.boundary_faces(data).ids.numpy()
    centers, normals, _ = _faces(data)
    axis = np.abs(normals).argmax(axis=1)
    start = faces.face_start.numpy()
    want = []
    for b in range(len(start) - 1):
        own = np.arange(start[b], start[b + 1])
        c = centers[own]
        lo, hi = c.min(axis=0), c.max(axis=0)
        on = np.array([np.isclose(c[i, a], lo[a]) or np.isclose(c[i, a], hi[a])
                       for i, a in enumerate(axis[own])])
        want.extend(own[on].tolist())
    np.testing.assert_array_equal(ids, np.array(want))
    with pytest.raises(AttributeError, match="launch_groups"):
        data.launch_groups("faces")
