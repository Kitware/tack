# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack.rendering``'s mesh volume: pictures of every kind of mesh against what a
constant field must give, against the AMR renderer where both draw the same function,
and the parts of a render (vector fields, cell fields, holes, hidden cells) against
what they must give."""

import numpy as np
import pytest

import tack
import tack.dataset as td
import tack.rendering as tr
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick

VIEW = tr.perspective((1.7, 1.3, 2.4), (0.5, 0.5, 0.5), (0, 1, 0), 35, 4 / 3, 0.2, 10.0)
SIZE = (64, 48)


def _rays(view, size, boxes):
    """Each pixel's ray length within the union of disjoint ``boxes``, in NumPy."""
    w, h = size
    inverse = np.linalg.inv(view)
    j, i = np.mgrid[0:h, 0:w]
    x = ((i + 0.5) / w * 2 - 1).reshape(-1)
    y = (1 - (j + 0.5) / h * 2).reshape(-1)

    def unproject(z):
        p = np.stack([x, y, np.full_like(x, z), np.ones_like(x)], axis=1) @ inverse.T
        return p[:, :3] / p[:, 3:]

    near = unproject(0.0)
    d = unproject(1.0) - near
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    total = np.zeros(len(near))
    for bounds in boxes:
        lo, hi = np.array(bounds[::2]), np.array(bounds[1::2])
        with np.errstate(divide="ignore"):
            a, b = (lo - near) / d, (hi - near) / d
        t0 = np.maximum(np.minimum(a, b).max(axis=1), 0)
        total += np.maximum(np.maximum(a, b).min(axis=1) - t0, 0)
    return total.reshape(h, w)


def _one_step(alpha, sample_distance, renderer, unit):
    """The most opacity one step through the largest cell gives: a ray is counted by
    the sample at each step's start, so a boundary inside the volume (a hole, hidden
    cells) is drawn within a step of where it is."""
    lo, hi = (a.numpy() for a in renderer._cells[:2])
    largest = np.linalg.norm(hi - lo, axis=1).max() / np.sqrt(3.0)
    return 1 - (1 - alpha) ** (sample_distance * largest / (unit * renderer.cell))


def _flat_table(alpha, colour=(1.0, 0.5, 0.25)):
    return np.tile(np.array([*colour, alpha], np.float32), (8, 1))


def _ramp_table():
    """Every value shows, so nothing is skipped and two renderers sample alike."""
    x = np.linspace(0, 1, 64)
    return np.stack([x, 0.5 + 0 * x, 1 - x, 0.02 + 0.2 * x], 1).astype(np.float32)


def _blob(p):
    return np.exp(-np.sum((p - (0.55, 0.5, 0.45)) ** 2, axis=-1) / 0.05)


def _with_points(data, field):
    """``data`` with the point field ``f`` of ``field`` at its points."""
    x = np.asarray(data.positions(), np.float64).reshape(-1, 3)
    data.fields["f"] = td.Field(td.H1(data, 1), tack.array(field(x).astype(np.float32)))
    return data


def _image(n=9):
    return td.uniform_grid((n, n, n), spacing=(1.0 / (n - 1),) * 3)


def _curvilinear(n=9):
    """The unit cube's grid, its points moved along each axis by a sine that is 0 on
    the cube's faces, so its cells are curvilinear and its boundary the cube."""
    x = np.asarray(_image(n).positions(), np.float64).reshape(-1, 3)
    moved = x + 0.04 * np.sin(2 * np.pi * x) * np.sin(np.pi * x[:, [1, 2, 0]])
    return td.DataSet(td.StructuredTopology((n, n, n)), moved.astype(np.float32))


def _hierarchy_dual():
    """The dual mesh of a hierarchy of three levels (hexahedra, and wedges, pyramids
    and tetrahedra where levels meet), over the box half a coarse cell inside [0, 1]^3."""

    def box(lo, hi, h):
        cells = tuple(int(b - a) for a, b in zip(lo, hi))
        grid = td.uniform_grid(tuple(n + 1 for n in cells), origin=tuple(a * h for a in lo),
                               spacing=(h,) * 3)
        out = td.DataSet(td.StructuredTopology(tuple(n + 1 for n in cells), offset=lo),
                         grid.geometry.values)
        out.fields["f"] = td.Field(td.Constant(out),
                                   tack.full((out.num_cells,), 0.5, tack.f32))
        return out

    boxes = [[((0, 0, 0), (8, 8, 8))], [((4, 4, 4), (12, 12, 12))], [((12, 12, 12), (20, 20, 20))]]
    amr = td.AMRDataSet([[box(lo, hi, 1 / (8 * 2 ** k)) for lo, hi in level]
                         for k, level in enumerate(boxes)], ratios=[2, 2])
    return td.dual_grid(amr, ["f"])


_KINDS = {
    "image": lambda: _with_points(_image(), lambda x: 0.5 + 0 * x[:, 0]),
    "curvilinear": lambda: _with_points(_curvilinear(), lambda x: 0.5 + 0 * x[:, 0]),
    "tetrahedra": lambda: td.tetrahedralize(_with_points(_image(), lambda x: 0.5 + 0 * x[:, 0])),
    "polyhedra": lambda: td.as_polyhedra(_with_points(_image(5), lambda x: 0.5 + 0 * x[:, 0])),
    "hierarchy dual": _hierarchy_dual,
}


@pytest.mark.parametrize("kind", list(_KINDS))
def test_a_constant_field_gives_the_opacity_of_its_length(kind, backend):
    """A constant value through a table of one colour and opacity ``a`` per unit: each
    pixel's opacity is ``1 - (1 - a)^(L / unit)`` for the length ``L`` its ray runs in
    the mesh, however the steps fall and whatever the cells: no sample between two
    cells is lost, and none outside the mesh is counted."""
    data = _KINDS[kind]()
    renderer = tr.MeshRenderer(data, "f")
    unit = 2.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              jitter=0.5)
    length = _rays(VIEW, SIZE, [renderer.bounds])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    assert expected.max() > 0.1 and (length == 0).any()
    np.testing.assert_allclose(picture[..., 3], expected, atol=2e-4)
    np.testing.assert_allclose(picture[..., :3], expected[..., None] * [1.0, 0.5, 0.25],
                               atol=2e-4)
    assert renderer.truncated == 0


def test_a_dual_mesh_renders_as_the_hierarchys_tents():
    """An image's cell field, tents across one level, is the trilinear interpolation of
    its cell centres, which is the point field of its dual mesh's hexahedra: within the
    dual mesh's box, rendered alike they give the same picture."""
    h = 1 / 16
    grid = td.uniform_grid((17, 17, 17), spacing=(h,) * 3)
    box = td.DataSet(td.StructuredTopology((17, 17, 17)), grid.geometry.values)
    k, j, i = np.meshgrid(*(np.arange(16),) * 3, indexing="ij")
    centres = (np.stack([i, j, k], axis=-1).reshape(-1, 3) + 0.5) * h
    box.fields["f"] = td.Field(td.Constant(box), tack.array(_blob(centres).astype(np.float32)))
    amr = td.AMRDataSet([[box]])
    mesh = tr.MeshRenderer(td.dual_grid(amr, ["f"]), "f")
    tents = tr.AMRRenderer(amr, "f")
    assert mesh.cell == pytest.approx(tents.cell)
    for jitter in (0.0, 0.6):
        want = tents.render(VIEW, SIZE, _ramp_table(), 0.0, 1.2, region=mesh.bounds,
                            jitter=jitter)
        got = mesh.render(VIEW, SIZE, _ramp_table(), 0.0, 1.2, region=mesh.bounds,
                          jitter=jitter)
        assert want[..., 3].max() > 0.3
        np.testing.assert_allclose(got, want, atol=1e-5)


def test_a_vector_field_renders_as_its_magnitude():
    """A vector field is rendered by its magnitude: one along a fixed direction gives
    the picture of its length as a scalar field, its range the same."""
    scalar = _with_points(td.tetrahedralize(_image()), _blob)
    vector = td.tetrahedralize(_image())
    x = np.asarray(vector.positions(), np.float64).reshape(-1, 3)
    values = (_blob(x)[:, None] * (0.6, 0.0, 0.8)).astype(np.float32)
    vector.fields["f"] = td.Field(td.H1(vector, 1), tack.array(values, tack.vec3()))
    want = tr.MeshRenderer(scalar, "f")
    got = tr.MeshRenderer(vector, "f")
    assert got.range == pytest.approx(want.range, rel=1e-6)
    np.testing.assert_allclose(got.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0),
                               want.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0), atol=1e-5)


def test_skipping_keeps_the_picture():
    """A table clear below the middle of the range skips the macrocells and divided
    cells it hides, and the picture is the one nothing skipped gives, but for where
    the steps fall after a skip; a table showing nothing draws nothing."""
    data = _with_points(td.tetrahedralize(_image(17)), _blob)
    renderer = tr.MeshRenderer(data, "f", macrocells=8)
    x = np.linspace(0, 1, 64)
    table = np.stack([x, 1 - x, 0.5 + 0 * x, np.clip((x - 0.5) * 0.6, 0, None)],
                     axis=1).astype(np.float32)
    whole = tr.MeshRenderer(data, "f", macrocells=1)
    want = whole.render(VIEW, SIZE, table, 0.0, 1.0, divide=-1)
    assert want[..., 3].max() > 0.1
    for divide in (-1, 1, 2):
        got = renderer.render(VIEW, SIZE, table, 0.0, 1.0, divide=divide)
        assert np.abs(got - want).max() < 0.02
        assert np.abs(got - want).mean() < 1e-3
    assert not renderer.render(VIEW, SIZE, _flat_table(0.0), 0.0, 1.0).any()


def test_a_cell_field_is_constant_in_each_cell():
    """A cell field is constant in its cell: two halves of 0.25 and 1.0 through a
    table whose opacity is the value give each pixel the opacity of its lengths in
    each half, within a step's."""
    data = td.tetrahedralize(_image(9))
    centres = _centres(data)
    data.fields["g"] = td.Field(td.Constant(data), tack.array(
        np.where(centres[:, 0] < 0.5, 0.25, 1.0).astype(np.float32)))
    renderer = tr.MeshRenderer(data, "g")
    x = np.linspace(0, 1, 64)
    table = np.stack([x, x, x, 0.2 * x], axis=1).astype(np.float32)
    picture = renderer.render(VIEW, SIZE, table, 0.0, 1.0, sample_distance=0.05)
    left = _rays(VIEW, SIZE, [(0.0, 0.5, 0.0, 1.0, 0.0, 1.0)])
    right = _rays(VIEW, SIZE, [(0.5, 1.0, 0.0, 1.0, 0.0, 1.0)])
    unit = renderer.cell
    expected = 1 - (1 - 0.05) ** (left / unit) * (1 - 0.2) ** (right / unit)
    assert expected.max() > 0.5
    np.testing.assert_allclose(picture[..., 3], expected,
                               atol=_one_step(0.2, 0.05, renderer, 1.0))


def _centres(data):
    points = np.asarray(data.positions(), np.float64).reshape(-1, 3)
    cells = data.topology
    offsets = cells.offsets.numpy()
    ids = cells.connectivity.numpy()
    sums = np.add.reduceat(points[ids], offsets[:-1], axis=0)
    return sums / np.diff(offsets)[:, None]


@pytest.mark.parametrize("divide", [-1, 2])
def test_a_hole_shows_nothing(divide):
    """Two slabs of a constant field with a gap between them: each ray shows the
    opacity of its length in the slabs, whether the gap's divided cells skip it or
    its samples find no cell, within the step a ray enters the second slab late."""
    full = _with_points(_image(17), lambda x: 0.5 + 0 * x[:, 0])
    k, j, i = np.meshgrid(*(np.arange(16),) * 3, indexing="ij")
    middle = ((i >= 6) & (i < 10)).reshape(-1)
    full.fields["keep"] = td.Field(td.Constant(full),
                                   tack.array(np.where(middle, 0.0, 1.0).astype(np.float32)))
    slabs = td.threshold(full, "keep", 0.5, 2.0)
    renderer = tr.MeshRenderer(slabs, "f", macrocells=4)
    unit = 2.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              sample_distance=0.25, divide=divide)
    length = _rays(VIEW, SIZE, [(0.0, 6 / 16, 0.0, 1.0, 0.0, 1.0),
                                (10 / 16, 1.0, 0.0, 1.0, 0.0, 1.0)])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    assert expected.max() > 0.2
    np.testing.assert_allclose(picture[..., 3], expected,
                               atol=2 * _one_step(0.05, 0.25, renderer, unit))


def test_hidden_cells_contribute_nothing():
    """Cells marked ``HIDDENCELL`` hold no samples: a mesh hidden whole shows nothing,
    and one with its upper half hidden shows the lower half's lengths alone."""
    data = _with_points(td.tetrahedralize(_image()), lambda x: 0.5 + 0 * x[:, 0])
    upper = _centres(data)[:, 1] > 0.5
    data.ghosts = Ghosts(cells=tack.array((upper * int(Ghosts.HIDDENCELL)).astype(np.uint8)),
                         points=tack.zeros((data.num_points,), tack.u8))
    renderer = tr.MeshRenderer(data, "f")
    unit = 2.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              sample_distance=0.25)
    length = _rays(VIEW, SIZE, [(0.0, 1.0, 0.0, 0.5, 0.0, 1.0)])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    assert expected.max() > 0.1
    np.testing.assert_allclose(picture[..., 3], expected,
                               atol=_one_step(0.05, 0.25, renderer, unit))


def test_what_the_mesh_renderer_refuses():
    """A mesh of no cells, of cells that are not solids, or a field it cannot read."""
    with pytest.raises(ValueError, match="no cells"):
        tr.MeshRenderer(td.threshold(_with_points(_image(), _blob), "f", 5.0, 6.0), "f")
    with pytest.raises(ValueError, match="solid"):
        tr.MeshRenderer(_with_points(td.uniform_grid((4, 4)), lambda x: x[:, 0]), "f")
    with pytest.raises(KeyError):
        tr.MeshRenderer(_with_points(_image(), _blob), "missing")


# -- pieces in one process ---------------------------------------------------------------

def _pieces(data, parts, ghosts=1):
    return td.split(data, parts, ghost_layers=ghosts)


def test_pieces_that_can_be_one_mesh_render_as_it():
    """Tetrahedral pieces with a ghost layer each are rendered as one mesh, as
    advection takes them (``piece_set``): the picture is the whole mesh's, each ghost
    cell drawn once."""
    whole = td.tetrahedralize(_with_points(_image(9), _blob))
    pieces = td.PartitionedDataSet([td.tetrahedralize(p) for p in
                                    _pieces(_with_points(_image(9), _blob), (2, 2, 1))])
    want = tr.MeshRenderer(whole, "f").render(VIEW, SIZE, _ramp_table(), 0.0, 1.0)
    renderer = tr.MeshRenderer(pieces, "f")
    assert renderer.pieces == "one mesh"
    assert want[..., 3].max() > 0.3
    np.testing.assert_allclose(renderer.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0), want,
                               atol=1e-5)


def test_curvilinear_pieces_render_as_one_mesh():
    """A curvilinear grid's pieces, cut by index ranges, overlap in space, so no planes
    order them: their cells are listed as hexahedra and they render as one mesh, the
    whole grid's picture."""
    pieces = _pieces(_with_points(_curvilinear(9), _blob), (2, 2, 1))
    renderer = tr.MeshRenderer(pieces, "f")
    assert renderer.pieces == "one mesh"
    want = tr.MeshRenderer(_with_points(_curvilinear(9), _blob), "f").render(
        VIEW, SIZE, _ramp_table(), 0.0, 1.0)
    assert want[..., 3].max() > 0.3
    np.testing.assert_allclose(renderer.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0), want,
                               atol=1e-5)


def test_polyhedral_pieces_render_each_over_its_region():
    """Polyhedral pieces (which cannot be one mesh) are each rendered over a region of
    their own and composited front to back: a constant field gives the opacity of each
    ray's length in the whole, exactly, and a varying one the whole mesh's picture but
    for where each region's steps start."""
    def polyhedra(field, parts):
        return td.PartitionedDataSet([td.as_polyhedra(p) for p in
                                      _pieces(_with_points(_image(9), field), parts)])

    renderer = tr.MeshRenderer(polyhedra(lambda x: 0.5 + 0 * x[:, 0], (2, 2, 2)), "f")
    assert renderer.pieces == "by regions" and len(renderer._parts) == 8
    unit = 2.0
    picture = renderer.render(VIEW, SIZE, _flat_table(0.05), 0.0, 1.0, unit_distance=unit,
                              jitter=0.5)
    length = _rays(VIEW, SIZE, [renderer.bounds])
    expected = 1 - (1 - 0.05) ** (length / (unit * renderer.cell))
    np.testing.assert_allclose(picture[..., 3], expected, atol=2e-4)
    varying = tr.MeshRenderer(polyhedra(_blob, (2, 1, 2)), "f")
    whole = tr.MeshRenderer(td.as_polyhedra(_with_points(_image(9), _blob)), "f")
    got = varying.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0, sample_distance=0.25)
    want = whole.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0, sample_distance=0.25)
    assert want[..., 3].max() > 0.3
    assert np.abs(got - want).max() < 0.02 and np.abs(got - want).mean() < 1e-3


def test_planes_order_boxes_that_share_faces_and_not_others():
    """``orderable`` cuts boxes that only touch into one region each, every region
    holding its box; boxes that overlap have no such planes."""
    boxes = [((i, j, 0), (i + 1, j + 1, 1)) for i in (0, 1) for j in (0, 1, 2)]
    tree, regions = tr.orderable(boxes)
    assert len(tree) == len(boxes) - 1
    for (lo, hi), region in zip(boxes, regions):
        assert all(region[2 * a] <= lo[a] and hi[a] <= region[2 * a + 1] for a in range(3))
    assert tr.orderable([((0, 0, 0), (1, 1, 1)), ((0.5, 0, 0), (1.5, 1, 1))]) is None


def test_pieces_no_planes_separate_are_refused():
    """Two polyhedral meshes that overlap cannot be one mesh, nor cut apart."""
    a = td.as_polyhedra(_with_points(_image(5), _blob))
    b = td.as_polyhedra(_with_points(td.uniform_grid((5, 5, 5), origin=(0.5, 0.0, 0.0),
                                                     spacing=(0.25, 0.25, 0.25)), _blob))
    with pytest.raises(ValueError, match="no planes"):
        tr.MeshRenderer(td.PartitionedDataSet([a, b]), "f")


def test_stop_gives_up_every_piece_and_one_piece_is_its_mesh():
    """``stop`` true gives the whole render up, every region's; a partitioned dataset
    of one piece renders as that piece."""
    renderer = tr.MeshRenderer(td.PartitionedDataSet(
        [td.as_polyhedra(p) for p in _pieces(_with_points(_image(9), _blob), (2, 1, 1))]), "f")
    assert renderer.pieces == "by regions"
    empty = renderer.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0, stop=lambda: True)
    assert renderer.interrupted and not empty.any()
    single = _with_points(_image(9), _blob)
    one = tr.MeshRenderer(td.PartitionedDataSet([single]), "f")
    assert one.pieces is None
    np.testing.assert_array_equal(
        one.render(VIEW, SIZE, _ramp_table(), 0.0, 1.0),
        tr.MeshRenderer(single, "f").render(VIEW, SIZE, _ramp_table(), 0.0, 1.0))


def test_a_mesh_over_mpi_ranks(mpiexec):
    """Over 2 and 3 MPI ranks, pieces no planes order (interleaved, curvilinear) are
    redistributed into a region a rank and composited: one process's picture of the
    whole mesh, exactly for a constant field. With ``mode="fragments"`` the cells stay
    where they are (interlocking tetrahedra, curvilinear pieces with ghost layers),
    within a step at each crossing, with no fragment past the cap, and progressive
    pictures end in the whole one (``_mesh_volume_mpi.py``)."""
    import os

    script = os.path.join(os.path.dirname(__file__), "_mesh_volume_mpi.py")
    for ranks in (2, 3):
        done = mpiexec(ranks, script)
        assert "ok" in done.stdout, done.stdout + done.stderr
