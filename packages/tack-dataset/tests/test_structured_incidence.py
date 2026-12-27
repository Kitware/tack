# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A structured grid's derived topology computed from indices, stored nowhere
(``docs/design/plans/filters-memory.md``, D2; ``tack.dataset._structured_incidence``):
every table is the general derivation's, element by element, the filters that read
them give what they gave over the derived tables, and nothing is left behind."""

import gc

import numpy as np
import pytest
from _explicit_faces import explicit_faces

import tack
import tack.dataset as td
from tack import arrays
from tack.dataset.buckets import bucket_order
from tack.dataset.topology import (
    Edges,
    StructuredTopology,
    UnstructuredTopology,
    corner_keys,
    corner_layout,
    uniform_cells,
)

pytestmark = pytest.mark.quick

DIMS_2D = [(2, 2), (3, 2), (2, 3), (4, 5), (2, 7)]
DIMS_3D = [(2, 2, 2), (3, 2, 2), (2, 3, 2), (2, 2, 3), (3, 4, 5), (5, 3, 4), (2, 5, 3)]


@pytest.fixture(params=["plain", "debug"])
def mode(request):
    """Plain and debug mode (bounds checks on every implicit table's reads)."""
    was = tack.runtime.dispatch.debug_enabled()
    tack.set_debug(request.param == "debug")
    yield request.param
    tack.set_debug(was)


#: Each id type in plain mode, and i32 in debug mode: the bounds checks read the
#: tables as plain mode does, whatever their type (``mode``, indirectly).
TYPES_AND_MODES = pytest.mark.parametrize(
    "id_dtype, mode", [(tack.i32, "plain"), (tack.i64, "plain"), (tack.i32, "debug")],
    indirect=["mode"], ids=["i32-plain", "i64-plain", "i32-debug"])


def _host(values):
    return values if isinstance(values, np.ndarray) else np.asarray(arrays.to_host(values))


def _same(computed, derived, what):
    a, b = _host(computed), _host(derived)
    assert a.shape == b.shape, what
    np.testing.assert_array_equal(a, b, err_msg=what)


def _derived_links(topology):
    """``point_links()`` as the general path derives them: every corner's point,
    bucketed."""
    start_of, total = corner_layout(topology)
    keys = corner_keys(topology, start_of, total)
    order, offsets = bucket_order(keys, topology.num_points, topology.id_dtype)
    return offsets, order


# ── The tables ──────────────────────────────────────────────────────

@TYPES_AND_MODES
@pytest.mark.parametrize("dims", DIMS_2D + DIMS_3D)
def test_faces_are_the_general_derivations(dims, id_dtype, mode):
    computed = StructuredTopology(dims, id_dtype=id_dtype).faces()
    derived = explicit_faces(StructuredTopology(dims, id_dtype=id_dtype))
    assert computed.num_faces == derived.num_faces
    for name in ("side_face", "side_slot", "side_orientation", "rows", "kinds", "sides"):
        table = getattr(computed, name)
        assert isinstance(table, arrays._Implicit), name
        _same(table, getattr(derived, name), f"{dims} {name}")
    boundary = computed.boundary()
    assert boundary.dtype == id_dtype
    _same(boundary, derived.boundary(), f"{dims} boundary")
    assert list(computed.group_starts.values()) == [0]


@pytest.mark.parametrize("dims", [(4, 5), (3, 4, 5)])
def test_face_groups_read_the_tables_through_their_ids(dims, mode):
    topology = StructuredTopology(dims)
    faces = topology.faces()
    derived = explicit_faces(StructuredTopology(dims))
    groups = faces.groups()
    assert [g.shape for g in groups] == [g.shape for g in derived.groups()]
    (whole,) = [g for g in groups if g.count]
    rows, ids, sides, count = whole.args
    assert count == faces.num_faces
    _same(ids, np.arange(faces.num_faces), "ids")
    subset = tack.array(np.array([0, 3, 5, faces.num_faces - 1], np.int32))
    (some,) = [g for g in faces.groups(subset) if g.count]
    (shaped,) = [g for g in derived.groups(subset) if g.count]
    assert some.shape is shaped.shape
    for k in range(3):
        _same(some.args[k], shaped.args[k], f"subset's {k}")


@TYPES_AND_MODES
@pytest.mark.parametrize("dims", DIMS_2D + DIMS_3D)
def test_edges_are_the_general_derivations(dims, id_dtype, mode):
    computed = StructuredTopology(dims, id_dtype=id_dtype).edges()
    derived = Edges._derive_sorted(StructuredTopology(dims, id_dtype=id_dtype))
    assert computed.num_edges == derived.num_edges
    for name in ("side_edge", "side_sign", "rows"):
        table = getattr(computed, name)
        assert isinstance(table, arrays._Implicit), name
        _same(table, getattr(derived, name), f"{dims} {name}")
    subset = tack.array(np.array([1, 2, computed.num_edges - 1], np.int32))
    _same(computed.groups(subset)[0].args[0], derived.groups(subset)[0].args[0], "subset rows")


@TYPES_AND_MODES
@pytest.mark.parametrize("dims", [(2,), (5,), *DIMS_2D, *DIMS_3D])
def test_point_links_are_the_general_derivations(dims, id_dtype, mode):
    offsets, entries = StructuredTopology(dims, id_dtype=id_dtype).point_links()
    assert isinstance(offsets, arrays._Implicit) and isinstance(entries, arrays._Implicit)
    assert offsets.dtype == entries.dtype == id_dtype
    derived = _derived_links(StructuredTopology(dims, id_dtype=id_dtype))
    _same(offsets, derived[0], f"{dims} offsets")
    _same(entries, derived[1], f"{dims} entries")


@pytest.mark.parametrize("dims", [(2,), (5,), *DIMS_2D, *DIMS_3D])
def test_cell_points_are_each_cells_corners(dims, mode):
    from tack.dataset._structured_incidence import cell_points

    topology = StructuredTopology(dims)
    cell_of, members = cell_points(topology)
    corners = 2 ** len(dims)
    cells = _host(cell_of).reshape(-1, corners)
    np.testing.assert_array_equal(cells, np.repeat(np.arange(topology.num_cells), corners)
                                  .reshape(-1, corners))
    # Each cell's corners, in any order.
    np.testing.assert_array_equal(np.sort(_host(members).reshape(-1, corners), axis=1),
                                  np.sort(_corners(dims), axis=1))


@pytest.mark.parametrize("dims", DIMS_3D)
def test_cell_neighbors_are_the_faces_other_cells(dims, mode):
    from tack.dataset.locator import _MAX_FACES, _face_neighbors

    data = _image(dims)
    neighbors = td.CellLocator(data).cell_neighbors()
    assert isinstance(neighbors, arrays._Implicit)
    derived = explicit_faces(StructuredTopology(dims))
    expected = tack.full((_MAX_FACES * data.num_cells,), -1, tack.i32)
    _face_neighbors(derived.sides, _MAX_FACES, expected)
    _same(neighbors, expected, "neighbors")


@tack.kernel
def _incidence(cells, faces, edges):
    for c in cells:
        for f in range(cells.NUM_FACES):
            s = cells.index(c) * cells.NUM_FACES + f
            faces[s] = [cells.face_id(c, f), cells.face_side(c, f),
                        cells.face_orientation(c, f)]
        for e in range(cells.NUM_EDGES):
            s = cells.index(c) * cells.NUM_EDGES + e
            edges[s] = [cells.edge_id(c, e), cells.edge_sign(c, e)]


@pytest.mark.parametrize("dims", DIMS_2D + DIMS_3D)
def test_cell_views_compute_their_faces_and_edges(dims, mode):
    """A structured cell view's incidence is computed from its (i, j, k)
    (``views._GridFaceIncidence``, ``_GridEdgeIncidence``), and a field view's alike
    (``dataset._grid_incidence``): the derived tables'."""
    from tack.dataset import views

    data = _image(dims)
    (group,) = data.topology.groups()
    cells = data.domain_view("cells", group, incidence=("faces", "edges"))
    assert isinstance(cells, views._GridFaceIncidence)
    assert isinstance(cells, views._GridEdgeIncidence)
    n = data.num_cells
    faces = tack.empty((n * group.shape.NUM_FACES,), tack.vec3(tack.i64))
    edges = tack.empty((n * group.shape.NUM_EDGES,), tack.vec2(tack.i64))
    _incidence(cells, faces, edges)
    derived = explicit_faces(StructuredTopology(dims))
    expected = np.stack([_host(derived.side_face), _host(derived.side_slot),
                         _host(derived.side_orientation)], 1)
    np.testing.assert_array_equal(faces.numpy(), expected)
    derived = Edges._derive_sorted(StructuredTopology(dims))
    np.testing.assert_array_equal(edges.numpy(), np.stack([_host(derived.side_edge),
                                                           _host(derived.side_sign)], 1))
    # A field whose values are on edges and faces reads them as the cells do.
    view = td.Field(td.H1(data, order=3), tack.zeros((td.H1(data, order=3).size,),
                                                     _real())).view(group)
    assert isinstance(view, views._GridFaceIncidence) == (len(dims) == 3)
    assert isinstance(view, views._GridEdgeIncidence)
    assert not hasattr(view, "side_face") and not hasattr(view, "side_edge")
    if len(dims) == 3:
        _incidence(view, faces, edges)
        np.testing.assert_array_equal(faces.numpy(), expected)


@tack.func
def _cubic(x):
    return tack.cos(3.0 * x[0]) * x[1] + x[2] * x[2] * x[0]


@pytest.mark.parametrize("kind, dims", [("image", (4, 3)), ("curvilinear", (4, 3, 3))])
def test_high_order_fields_give_what_the_derived_tables_gave(kind, dims):
    """An H1 field of order 3, whose values on edges and faces its node views and
    field views find from the grid's indices (``views._GridFaces``, ``_GridEdges``,
    ``_GridHexFaces``, ...), interpolates and evaluates as over the tables."""
    import tack.expr as fx

    now, before = _pair(kind, dims)
    for data in (now, before):
        data.fields["q"] = td.interpolate(data, _cubic, td.H1(data, order=3))
    _same(now.fields["q"].values, before.fields["q"].values, "q")
    _same(fx.evaluate("q * q", now, at=td.L2(now, order=4, layout="blocks")).values,
          fx.evaluate("q * q", before, at=td.L2(before, order=4, layout="blocks")).values,
          "q * q")


# ── The filters that read them ──────────────────────────────────────

def _curved(dims):
    """A curvilinear grid's points: a box's, bent and sheared."""
    axes = [np.linspace(0.0, 1.0 + 0.2 * a, n) for a, n in enumerate(dims)]
    axes += [np.zeros(1)] * (3 - len(dims))
    z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    out = np.stack([x + 0.15 * np.sin(2 * y) + 0.05 * z, y + 0.1 * x * x,
                    z + 0.1 * np.cos(3 * x) * (len(dims) == 3)], -1)
    return out.reshape(-1, 3)


def _real():
    """f64 where the device has it (to compare in it), else f32 (Metal)."""
    return tack.f64 if tack.get_default_device()._backend.supports_f64 else tack.f32


def _image(dims):
    return td.uniform_grid(dims, spacing=(0.3, 0.25, 0.2), origin=(0.1, -0.2, 0.3),
                           dtype=_real())


def _curvilinear(dims):
    topology = StructuredTopology(dims)
    return td.DataSet(topology, td.Field(td.H1(topology),
                                         tack.array(_curved(dims), tack.vec3(_real()))))


def _with_fields(data):
    rng = np.random.default_rng(len(data.topology.point_dims) * 100 + data.num_cells)
    x = data.geometry.values.numpy()
    data.fields["s"] = td.Field(td.H1(data), tack.array(np.sin(3 * x[:, 0]) + x[:, 1] * x[:, 2], _real()))
    data.fields["v"] = td.Field(td.H1(data), tack.array(
        np.stack([x[:, 1], -x[:, 0] + x[:, 2] ** 2, x[:, 0] * x[:, 1]], 1), tack.vec3(_real())))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(rng.random(data.num_cells), _real()))
    return data


def _as_before(data):
    """``data`` with its faces, edges and point links derived and stored, as every
    structured grid's were before they were computed."""
    t = data.topology
    t._faces = explicit_faces(t)
    t._edges = Edges._derive_sorted(t)
    t._point_links = _derived_links(t)
    return data


def _pair(kind, dims):
    make = _image if kind == "image" else _curvilinear
    return _with_fields(make(dims)), _as_before(_with_fields(make(dims)))


def _values(field):
    return _host(field.values if hasattr(field, "values") else field)


def _same_dataset(a, b):
    for name in ("types", "offsets", "connectivity", "face_offsets", "face_points",
                 "cell_offsets", "cell_faces", "cell_face_sides"):
        if hasattr(a.topology, name):
            _same(getattr(a.topology, name), getattr(b.topology, name), name)
    _same(a.geometry.values, b.geometry.values, "geometry")
    for name in a.fields:
        _same(a.fields[name].values, b.fields[name].values, name)


GRIDS = [("image", (4, 3)), ("image", (3, 4, 5)), ("curvilinear", (5, 4)),
         ("curvilinear", (4, 3, 5)), ("image", (2, 2, 3))]

#: Every grid in plain mode, and a curvilinear 2D one and an image 3D one in debug
#: mode (``mode``, indirectly): the bounds checks of each kernel, of both geometries,
#: with no grid compiled twice for them.
GRIDS_AND_MODES = pytest.mark.parametrize(
    "kind, dims, mode", [(*grid, "plain") for grid in GRIDS]
    + [("curvilinear", (5, 4), "debug"), ("image", (3, 4, 5), "debug")], indirect=["mode"])


@GRIDS_AND_MODES
def test_face_filters_give_what_the_derived_faces_gave(kind, dims, mode):
    now, before = _pair(kind, dims)
    _same(td.boundary_faces(now).ids, td.boundary_faces(before).ids, "boundary_faces")
    _same_dataset(td.extract_surface(now), td.extract_surface(before))
    for a, b in zip(td.face_geometry(now), td.face_geometry(before)):
        _same(_values(a), _values(b), "face_geometry")
    _same(_values(td.face_centers(now)), _values(td.face_centers(before)), "face_centers")
    _same(_values(td.jump(now, "c")), _values(td.jump(before, "c")), "jump")
    flux = td.face_geometry(now)[1].values
    for data in (now, before):
        data.fields["flux"] = td.Field(td.Values(data, "faces", oriented=True), flux)
    _same(_values(td.net_flux(now, "flux")), _values(td.net_flux(before, "flux")), "net_flux")
    if len(dims) == 3:
        _same_dataset(td.as_polyhedra(now), td.as_polyhedra(before))


@GRIDS_AND_MODES
def test_edge_and_link_filters_give_what_the_derived_ones_gave(kind, dims, mode):
    now, before = _pair(kind, dims)
    _same(_values(td.edge_lengths(now)), _values(td.edge_lengths(before)), "edge_lengths")
    for field in ("s", "v"):
        _same(_values(td.gradients(now, field, at="points")),
              _values(td.gradients(before, field, at="points")), f"gradients of {field}")
    a, b = td.integrate(now), td.integrate(before)
    assert a.measure == b.measure
    for name in b.values:
        np.testing.assert_array_equal(np.asarray(a.values[name]), np.asarray(b.values[name]),
                                      err_msg=name)


def _corners(dims):
    """Every cell's corner points of a grid of ``dims`` points, in VTK's order (a
    hexahedron's bottom face round, then its top), computed in NumPy."""
    points = np.arange(int(np.prod(dims))).reshape(tuple(reversed(dims)))
    steps = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1),
             (0, 1, 1)][:2 ** len(dims)]
    if len(dims) == 1:
        steps = [(0,), (1,)]
    return np.stack([points[tuple(slice(s[a], s[a] + dims[a] - 1)
                                  for a in reversed(range(len(dims))))].reshape(-1)
                     for s in steps], 1)


@GRIDS_AND_MODES
def test_connected_components_are_the_unstructured_meshs(kind, dims, mode):
    data = _with_fields(_image(dims) if kind == "image" else _curvilinear(dims))
    corners = _corners(dims)
    mesh = td.DataSet(UnstructuredTopology(
        *uniform_cells({2: 3, 4: 9, 8: 12}[corners.shape[1]], data.num_cells, tack.i32),
        tack.array(corners.reshape(-1).astype(np.int32)), num_points=data.num_points),
        tack.array(data.geometry.values.numpy(), tack.vec3(_real())))
    a, b = td.connected_components(data), td.connected_components(mesh)
    for name in b.fields:
        _same(a.fields[name].values, b.fields[name].values, name)


# ── Nothing left behind ─────────────────────────────────────────────

FILTERS = {
    "boundary_faces": lambda d: td.boundary_faces(d),
    "extract_surface": lambda d: td.extract_surface(d),
    "face_geometry": lambda d: td.face_geometry(d),
    "face_centers": lambda d: td.face_centers(d),
    "as_polyhedra": lambda d: td.as_polyhedra(d),
    "edge_lengths": lambda d: td.edge_lengths(d),
    "connected_components": lambda d: td.connected_components(d),
    "gradients": lambda d: td.gradients(d, "v", at="points"),
    "integrate": lambda d: td.integrate(d),
    "jump": lambda d: td.jump(d, "c"),
}


def _held(value, seen):
    """The bytes of the stored arrays ``value`` reaches: arrays, implicit arrays,
    containers, and the objects holding them (faces, edges, groups)."""
    if id(value) in seen or isinstance(value, (td.DataSet, type)):
        return 0
    seen.add(id(value))
    if isinstance(value, tack.Array):
        return sum(a.nbytes for a in arrays._stored(value))
    if isinstance(value, (list, tuple)):
        return sum(_held(v, seen) for v in value)
    if isinstance(value, dict):
        return sum(_held(v, seen) for v in value.values())
    if hasattr(value, "__dict__") and type(value).__module__.startswith("tack."):
        return sum(_held(v, seen) for v in vars(value).values())
    return 0


#: What other caches keep: extract_surface's surface and the maps onto it, and the
#: cells' measures kept on the geometry (face_geometry's and integrate's, the plan's
#: D8).
_KEPT_ELSEWHERE = {"extract_surface", "face_geometry", "integrate"}


@pytest.mark.parametrize("name", FILTERS)
def test_nothing_is_left_on_the_grid(name):
    # Once on another grid first: debug mode's per-thread bounds arrays are made on
    # first use and kept, and would count here.
    FILTERS[name](_with_fields(_image((24, 20, 18))))
    data = _with_fields(_image((24, 20, 18)))
    gc.collect()
    before = tack.memory_info().live
    out = FILTERS[name](data)
    del out
    tack.sync()             # Metal holds a launch's arrays until it completes
    gc.collect()
    # A grid's few tables (a cell's local faces' axes and corners) and nothing per
    # face, edge, cell or point: its faces alone were 1.4 MB here.
    # extract_surface keeps the surface it found (``_boundary``), output-sized.
    held = _held({k: v for k, v in vars(data.topology).items() if k != "_boundary"}, set())
    assert held < 1024, held
    if name not in _KEPT_ELSEWHERE:
        assert tack.memory_info().live - before < 1024
