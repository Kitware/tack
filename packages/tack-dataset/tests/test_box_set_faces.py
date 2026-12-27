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
    points are its own), in the topology's id type. The per-(cell, local face) tables
    of a mesh's derived faces are absent, which ``hasattr`` probes see as absent
    rather than as an error."""
    data = hierarchy().box_set()
    faces = data.topology.faces()
    assert hasattr(faces, "rows") and not hasattr(faces, "side_face")
    assert faces.boundary().dtype == data.id_dtype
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


# -- the faces' tables: the filters written for any mesh's faces -------------------------
#
# Before the faces were numbered by index, a box set's were derived as any mesh's are,
# from its cells and points (each box's own): the same faces, numbered and oriented
# otherwise. ``_derived`` is that mesh, and each filter is held to it by what does not
# depend on a face's number or orientation.


@tack.kernel
def _corners(cells, out):
    for c in cells:
        e = cells.entity_id(c)
        for j in range(cells.NUM_POINTS):
            out[e * cells.NUM_POINTS + j] = cells.point_id(c, j)


def _derived(data):
    """``data``'s cells and points as an unstructured mesh, with its fields: its faces
    are derived, as a box set's were before they were numbered by index."""
    from tack.dataset import shapes

    n = 8 if data.topology.dimension == 3 else 4
    corners = tack.empty((data.num_cells * n,), tack.i64)
    for group in data.launch_groups("cells", []):
        _corners(data.domain_view("cells", group), corners)
    kind = shapes.HEXAHEDRON if n == 8 else shapes.QUAD
    topology = td.UnstructuredTopology(
        np.full(data.num_cells, int(kind), np.uint8), np.arange(data.num_cells + 1) * n,
        corners.numpy(), num_points=data.num_points)
    out = td.DataSet(topology, materialize(data.geometry.values).numpy().reshape(-1, 3))
    for name, field in data.fields.items():
        space = td.H1(out) if field.space.on == "points" else td.Constant(out)
        out.fields[name] = td.Field(space, materialize(field.values))
    return out


def _with_fields(amr, level=None):
    """The box set, with a nonlinear cell field ``q`` beside the boxes' ``c`` and ``p``."""
    data = amr.box_set(level=level)
    x = materialize(td.cell_centers(data).values).numpy().reshape(-1, 3)
    q = np.sin(2 * x[:, 0]) + x[:, 1] ** 2 - 0.5 * x[:, 2]
    data.fields["q"] = td.Field(td.Constant(data), tack.array(q.astype(np.float32)))
    return data


def _rows(*columns):
    """The rows of ``columns`` side by side, rounded and sorted: a multiset of faces."""
    a = np.round(np.column_stack(columns).astype(np.float64), 4)
    return a[np.lexsort(a.T[::-1])]


def _jumps(data, name):
    """Each face's centre and its jump times its normal, which does not change when a
    face's sides swap."""
    centers = materialize(td.face_centers(data).values).numpy().reshape(-1, 3)
    normals = materialize(td.face_geometry(data)[0].values).numpy().reshape(-1, 3)
    jumps = materialize(td.jump(data, name).values).numpy().reshape(-1, 1)
    return _rows(centers, jumps * normals)


def _check_jump(d):
    data = _with_fields(hierarchy(d=d))
    derived = _derived(data)
    for name in ("c", "q", "p"):
        np.testing.assert_allclose(_jumps(data, name), _jumps(derived, name), atol=1e-4)


def _check_upwind(d):
    data = _with_fields(hierarchy(d=d))
    derived = _derived(data)
    for name in ("c", "q", "p"):
        got = td.divergence(data, td.upwind_flux(data, name, (1.0, -0.5, 0.25)))
        want = td.divergence(derived, td.upwind_flux(derived, name, (1.0, -0.5, 0.25)))
        np.testing.assert_allclose(got.values.numpy(), want.values.numpy(), atol=1e-4)


def _traces(data):
    """Each existing side of each face: a row point's position, the side and the trace
    there."""
    from tack.dataset.algorithms.traces import traces

    faces = data.topology.faces()
    n = 4 if data.topology.dimension == 3 else 2
    rows = materialize(faces.rows).numpy().reshape(-1, 4)[:, :n]
    sides = materialize(faces.sides).numpy().reshape(-1, 4)
    values = materialize(traces(data, "p").values).numpy().reshape(-1, 2, 4)[:, :, :n]
    positions = materialize(data.geometry.values).numpy().reshape(-1, 3)
    out = []
    for side in (0, 1):
        on = sides[:, 2 * side] >= 0
        out.append(np.column_stack([positions[rows[on].reshape(-1)],
                                    np.full(on.sum() * n, side),
                                    values[on, side].reshape(-1)]))
    return _rows(np.concatenate(out))


def _check_traces(d):
    data = _with_fields(hierarchy(d=d))
    np.testing.assert_allclose(_traces(data), _traces(_derived(data)), atol=1e-5)


@tack.kernel
def _probe(faces, positions, out):
    # A face's centroid from its points, its number of sides and its cells, sorted.
    for f in faces:
        e = faces.entity_id(f)
        x = positions[faces.point_id(f, 0)]
        for j in range(1, faces.num_points(f)):
            x += positions[faces.point_id(f, j)]
        x = x / faces.num_points(f)
        a = faces.side_cell(f, 0)
        b = faces.side_cell(f, 1) if faces.num_sides(f) == 2 else a
        out[6 * e] = x[0]
        out[6 * e + 1] = x[1]
        out[6 * e + 2] = x[2]
        out[6 * e + 3] = tack.f32(faces.num_sides(f))
        out[6 * e + 4] = tack.f32(min(a, b))
        out[6 * e + 5] = tack.f32(max(a, b))


def _probed(data, domain="faces"):
    out = tack.zeros((6 * data.topology.faces().num_faces,), tack.f32)
    td.for_each(_probe, data, domain, materialize(data.geometry.values), out)
    return out.numpy().reshape(-1, 6)


def _check_kernel(d):
    data = _with_fields(hierarchy(d=d))
    derived = _derived(data)
    np.testing.assert_allclose(_rows(_probed(data)), _rows(_probed(derived)), atol=1e-5)
    # Over a set of faces: the boundary's, each of one side.
    data.sets["boundary"] = td.boundary_faces(data)
    derived.sets["boundary"] = td.boundary_faces(derived)
    ids = data.sets["boundary"].ids.numpy()
    got = _probed(data, "boundary")[ids]
    assert (got[:, 3] == 1).all()
    want = _probed(derived, "boundary")[derived.sets["boundary"].ids.numpy()]
    np.testing.assert_allclose(_rows(got), _rows(want), atol=1e-5)


def _surface(surface):
    """A surface's cells (centre and area vector: a polygon's Newell vector, an edge's
    outward normal times its length), points and fields, as multisets."""
    points = materialize(surface.geometry.values).numpy().reshape(-1, 3)
    connectivity = surface.topology.connectivity.numpy()
    offsets = surface.topology.offsets.numpy()
    vectors = []
    for c in range(surface.num_cells):
        ring = points[connectivity[offsets[c]:offsets[c + 1]]]
        if len(ring) == 2:
            t = ring[1] - ring[0]
            vectors.append([t[1], -t[0], 0.0])
        else:
            vectors.append(0.5 * sum(np.cross(ring[i], ring[(i + 1) % len(ring)])
                                     for i in range(len(ring))))
    centers = materialize(td.cell_centers(surface).values).numpy().reshape(-1, 3)
    out = {"cells": _rows(centers, np.array(vectors)), "points": _rows(points)}
    for name, field in surface.fields.items():
        at = centers if field.space.on == "cells" else points
        out[name] = _rows(at, materialize(field.values).numpy().reshape(len(at), -1))
    return out


def _check_surface(d):
    data = hierarchy(d=d).box_set(level=2)
    derived = _derived(data)
    got = td.extract_surface(data, faces=td.boundary_faces(data))
    want = td.extract_surface(derived, faces=td.boundary_faces(derived))
    assert got.num_cells == want.num_cells == (40 if d == 3 else 16)
    got, want = _surface(got), _surface(want)
    assert sorted(got) == sorted(want) == ["c", "cells", "p", "points"]
    for key in got:
        np.testing.assert_allclose(got[key], want[key], atol=1e-5)
    data.sets["boundary"] = td.boundary_faces(data)
    by_name = _surface(td.extract_surface(data, faces="boundary"))
    np.testing.assert_allclose(by_name["cells"], want["cells"], atol=1e-5)


@pytest.mark.parametrize("d", [2, 3])
def test_jump_is_the_derived_faces(d):
    """``jump`` of cell fields and a point field, on each face, is the derived faces':
    the same jump times normal at the same centre (a face's sides are the cells below
    and above, where the derived faces' may be the other way round)."""
    _check_jump(d)


@pytest.mark.parametrize("d", [2, 3])
def test_divergence_of_upwind_fluxes_is_the_derived_faces(d):
    """``upwind_flux`` reads the faces' sides (cell fields) and traces (a point field):
    the divergence of its fluxes is the derived faces', cell for cell, the lower
    boundary's faces too, whose one cell is above them."""
    _check_upwind(d)


@pytest.mark.parametrize("d", [2, 3])
def test_traces_are_the_derived_faces(d):
    """``traces`` of a point field: each side's values at the face's row of points, in
    the row's order, as the derived faces hold them, a boundary face's in side 0."""
    _check_traces(d)


@pytest.mark.parametrize("d", [2, 3])
def test_a_kernel_over_faces_sees_the_derived_faces(d):
    """``for_each`` over the faces, and over a set of them: each face's points, sides
    and cells are the derived faces'."""
    _check_kernel(d)


@pytest.mark.parametrize("d", [2, 3])
def test_extract_surface_of_chosen_faces_is_the_derived_faces(d):
    """``extract_surface(faces=...)`` reads the faces' rows, kinds and sides: the same
    cells, wound outward, on the same points, with the same values, as the derived
    faces give, a set or its name."""
    _check_surface(d)


def test_the_face_filters_in_debug_mode():
    """The same, every kernel's accesses checked: rows, sides and traces of a box set
    computed by index stay within the arrays they index."""
    was = tack.runtime.dispatch.debug_enabled()
    tack.set_debug(True)
    try:
        for d in (2, 3):
            for check in (_check_jump, _check_upwind, _check_traces, _check_kernel,
                          _check_surface):
                check(d)
    finally:
        tack.set_debug(was)


def test_face_ids_of_a_large_box_are_counted_in_i64():
    """A box of 1300 cells a side has 6.6 billion faces: its y and z faces' numbers
    pass 2**31, which i32 products of its cell counts wrapped. The incidence is read
    through a view of the one box's counts, with nothing of its size allocated."""
    from tack.dataset._box_faces import _HexahedronFaces
    from tack.dataset.box_set import _BoxSetHexahedra

    n = 1300

    @tack.device_class
    class Big(_BoxSetHexahedra, _HexahedronFaces):
        def __init__(self, face_start):
            zero = tack.array(np.zeros(1, np.int64))
            super().__init__(n, n, n, zero, zero, zero, n ** 3)
            self.face_start = face_start

    @tack.kernel
    def first_faces(view, out):
        for t in range(1):
            c = [tack.i64(0) * t, tack.i64(0) * t, tack.i64(0) * t]
            out[0] = view.face_id(c, 2)        # the -y face of cell (0, 0, 0)
            out[1] = view.face_id(c, 4)        # its -z face

    out = tack.zeros((2,), tack.i64)
    first_faces(Big(tack.array(np.array([0, 3 * (n + 1) * n * n], np.int64))), out)
    np.testing.assert_array_equal(out.numpy(), [(n + 1) * n * n, 2 * (n + 1) * n * n])


def test_face_offsets_are_sealed():
    faces = hierarchy(d=3).box_set().topology.faces()
    with pytest.raises(RuntimeError, match="sealed"):
        faces.face_start.fill(0)


def test_box_faces_as_polyhedra_preserve_flux_orientation():
    data = hierarchy(d=3).box_set()
    flux = td.upwind_flux(data, "c", (1., 2., -3.))
    data.fields["flux"] = flux
    poly = td.as_polyhedra(data, fields=["flux"])
    np.testing.assert_array_equal(poly.topology.faces().sides.numpy(),
                                  materialize(data.topology.faces().sides).numpy())
    np.testing.assert_allclose(td.net_flux(poly, "flux").values.numpy(),
                               td.net_flux(data, "flux").values.numpy(), atol=1e-5)


@pytest.mark.parametrize("d", [2, 3])
def test_reconstruction_on_rotated_box_geometry(d):
    data = hierarchy(d=d).box_set()
    points = materialize(data.geometry.values).numpy().reshape(-1, 3)
    rotated = td.DataSet(data.topology, points[:, [1, 2, 0]])
    centers, normals, areas = _faces(rotated)
    orig_centers, orig_normals, orig_areas = _faces(data)
    np.testing.assert_allclose(centers, orig_centers[:, [1, 2, 0]], atol=1e-5)
    np.testing.assert_allclose(normals, orig_normals[:, [1, 2, 0]], atol=1e-5)
    np.testing.assert_allclose(areas, orig_areas, atol=1e-5)
    velocity = np.array([1., 0., 2.])
    flux = td.Field(td.Values(rotated, "faces"), tack.array((normals @ velocity).astype(np.float32)))
    got = td.perot(rotated, flux).values.numpy().reshape(-1, 3)
    np.testing.assert_allclose(got, np.broadcast_to(velocity, got.shape), atol=1e-5)


def test_reflected_box_faces_have_positive_area():
    box = td.uniform_grid((3, 4, 5), spacing=(-2., 3., 4.))
    data = td.AMRDataSet([[box]], []).box_set()
    _, _, areas = _faces(data)
    np.testing.assert_array_equal(np.unique(areas), [6., 8., 12.])


def test_perot_reads_implicit_flux():
    data = hierarchy(d=3).box_set()
    space = td.Values(data, "faces")
    flux = td.Field(space, tack.arrays.ConstantArray(2.0, space.size))
    np.testing.assert_array_equal(td.perot(data, flux).values.numpy(), 2.)
