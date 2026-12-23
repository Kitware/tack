# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's faces as a side map (``tack.dataset._side_map``;
``docs/design/plans/filters-memory.md``, D3b): each half-side's face and each face's
half-sides stored, everything else computed.

The oracle is the explicit tables as #748 derived them (``_explicit_faces``): the
computed ``rows``, ``kinds``, ``sides``, ``side_slot`` and ``side_orientation`` must be
those, element for element, on every kind of mesh, with ids of either width, in debug
mode too; and every filter that reads faces must give, bit for bit, what it gives with
the explicit tables in their place.
"""

import gc

import numpy as np
import pytest
from _explicit_faces import derive_mixed, derive_sorted
from test_dataset_api import _star_of_tetrahedra, _two_hexes_and_a_pyramid
from test_mixed_cells import _hexes, _mixed, _pentagonal_prisms

import tack
import tack.dataset as td
from tack import arrays
from tack.dataset import _side_map, shapes
from tack.dataset.algorithms.traces import traces
from tack.dataset.topology import Faces, _walked

pytestmark = pytest.mark.quick


def _real():
    """f64 where the default device has it, else f32 (Metal)."""
    return tack.f64 if tack.get_default_device()._backend.supports_f64 else tack.f32


def _made(make, *args):
    """``make(*args)`` on the default device, its points in ``_real()``. The meshes
    of ``test_mixed_cells`` have f64 points, which a device without f64 (Metal)
    cannot hold: they are made on the CPU, and made again here."""
    with tack.device("cpu"):
        data = make(*args)
    t = data.topology
    polyhedra = None
    if t.has_polyhedra:
        polyhedra = tuple(a.numpy() for a in (t.face_offsets, t.face_points,
                                               t.cell_face_offsets, t.cell_faces,
                                               t.cell_face_sides))
    topology = td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(),
                                       t.connectivity.numpy(), num_points=t.num_points,
                                       id_dtype=t.id_dtype, polyhedra=polyhedra)
    return td.DataSet(topology, tack.array(np.asarray(data.positions()), tack.vec3(_real())))


def _tetrahedra():
    """Tetrahedra of a grid, their point ids shuffled, so that buckets sort."""
    data = td.tetrahedralize(td.uniform_grid((6, 5, 4)))
    t = data.topology
    perm = np.random.default_rng(1).permutation(t.num_points)
    positions = np.empty((t.num_points, 3))
    positions[perm] = np.asarray(data.positions())
    return td.DataSet(td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(),
                                              perm[t.connectivity.numpy()],
                                              num_points=t.num_points), positions)


def _collapsed():
    """Hexahedra, every third collapsed to a wedge by repeating two corners: its
    faces collapse to triangles, and one to an edge (degenerate)."""
    data = _made(_hexes, (5, 4, 3))
    t = data.topology
    conn = t.connectivity.numpy().reshape(-1, 8).copy()
    conn[::3, 3] = conn[::3, 2]
    conn[::3, 7] = conn[::3, 6]
    return td.DataSet(td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(), conn.ravel(),
                                              num_points=t.num_points), np.asarray(data.positions()))


def _surface(polygons):
    """A surface of quadrilaterals (as polygons where ``polygons``) beside a strip of
    triangles: a 2D mesh, whose faces are its cells' edges."""
    nx, ny = 6, 5
    types, offsets, conn = [], [0], []
    for j in range(ny - 1):
        for i in range(nx - 1):
            p = i + nx * j
            if i == nx - 2:
                for tri in ([p, p + 1, p + 1 + nx], [p, p + 1 + nx, p + nx]):
                    types.append(5)
                    conn += tri
                    offsets.append(len(conn))
            else:
                types.append(7 if polygons else 9)
                conn += [p, p + 1, p + 1 + nx, p + nx]
                offsets.append(len(conn))
    pts = np.array([[i, j, 0.0] for j in range(ny) for i in range(nx)])
    return td.DataSet(td.UnstructuredTopology(np.array(types, np.uint8), np.array(offsets),
                                              np.array(conn), num_points=nx * ny), pts)


def _with_polyhedra(chosen):
    data = _made(_hexes)
    return td.DataSet(_mixed(data.topology, chosen), np.asarray(data.positions()))


_MESHES = {
    "tetrahedra": _tetrahedra,
    "hexahedra": lambda: _made(_hexes, (6, 5, 4)),
    "mixed shapes": _two_hexes_and_a_pyramid,
    "polyhedra": lambda: _with_polyhedra([0, 3, 5]),
    "all polyhedra": lambda: _with_polyhedra(list(range(12))),
    "polygon faces": lambda: _made(_pentagonal_prisms),
    "collapsed": _collapsed,
    "triangles and quads": lambda: _surface(False),
    "polygons": lambda: _surface(True),
    "crowded": lambda: _star_of_tetrahedra(300),
}


def _with_ids(data, id_dtype):
    """``data`` on its topology made again from its arrays, with ``id_dtype`` ids."""
    t = data.topology
    polyhedra = None
    if t.has_polyhedra:
        polyhedra = tuple(a.numpy() for a in (t.face_offsets, t.face_points,
                                               t.cell_face_offsets, t.cell_faces,
                                               t.cell_face_sides))
    topology = td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(),
                                       t.connectivity.numpy(), num_points=t.num_points,
                                       id_dtype=id_dtype, polyhedra=polyhedra)
    return td.DataSet(topology, np.asarray(data.positions()))


def _explicit(topology):
    """The explicit tables as #748 derived them, as ``Faces``."""
    found = derive_mixed(topology) if topology.mixed else derive_sorted(topology)
    faces = Faces()
    faces.__dict__.update(vars(found))
    faces._boundary = None
    if topology.mixed:
        faces.topology = topology
    return faces


def _element(values):
    """An array's element type, a computed one's too."""
    if isinstance(values, tack.Array):
        return values.dtype
    return tack.vec(values.width, values.dtype) if values.width else values.dtype


@pytest.fixture(params=[False, True], ids=["plain", "debug"])
def debug(request):
    from tack.runtime import dispatch
    was = dispatch.debug_enabled()
    tack.set_debug(request.param)
    yield request.param
    tack.set_debug(was)


_TABLES = ("rows", "kinds", "sides", "side_face", "side_slot", "side_orientation")


@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64], ids=["i32", "i64"])
@pytest.mark.parametrize("mesh", list(_MESHES))
def test_the_computed_tables_are_the_explicit_ones(backend, debug, mesh, id_dtype):
    """The side map's tables, computed, are the explicit tables, element for element
    and of their types; what it stores is each half-side's face and each face's
    half-sides, and each face's kind, a byte."""
    t = _with_ids(_MESHES[mesh](), id_dtype).topology
    faces = t.faces()
    reference = _explicit(t)
    assert faces.num_faces == reference.num_faces
    for name in _TABLES:
        ours, theirs = getattr(faces, name), getattr(reference, name)
        assert _element(ours) == theirs.dtype, name
        np.testing.assert_array_equal(arrays.to_host(ours), theirs.numpy(), err_msg=name)
    stored = [n for n, v in vars(faces).items() if isinstance(v, tack.Array)]
    assert sorted(stored) == sorted(["side_face", "half_sides", "side_info", "kinds"]
                                    + (["polyhedral_sides"] if t.mixed else []))
    # Each face's half-sides, side 0 first: a shaped cell's (cell, local face) as
    # cell * 8 + local face; -1 for none, or for a polyhedron's.
    half = faces.half_sides.numpy().astype(np.int64)
    sides = reference.sides.numpy().astype(np.int64)
    types = t.types.numpy()
    for slot in (0, 1):
        cell, local = sides[:, 2 * slot], sides[:, 2 * slot + 1]
        shaped = (cell >= 0) & (types[np.maximum(cell, 0)] != shapes.POLYHEDRON)
        shaped &= types[np.maximum(cell, 0)] != shapes.POLYGON
        np.testing.assert_array_equal(half[:, slot], np.where(shaped, cell * 8 + local, -1))


def test_the_crowded_mesh_takes_the_sort():
    """The crowded mesh above is the sorted derivation's, so both paths are held."""
    assert Faces._derive_bucketed(_star_of_tetrahedra(300).topology) is None


def _host(value):
    """What a filter gives, as host arrays, for a comparison bit for bit."""
    if isinstance(value, td.DataSet):
        t = value.topology
        parts = {name: _host(getattr(t, name)) for name in ("types", "offsets", "connectivity",
                                                             "face_offsets", "face_points",
                                                             "cell_face_offsets", "cell_faces",
                                                             "cell_face_sides")
                 if getattr(t, name, None) is not None}
        parts["positions"] = np.asarray(value.positions())
        parts.update({f"field {k}": _host(f) for k, f in value.fields.items()})
        return parts
    if isinstance(value, td.Field):
        return _host(value.values)
    if isinstance(value, tuple):
        return {str(i): _host(v) for i, v in enumerate(value)}
    if isinstance(value, td.Set):
        return _host(value.ids)
    return np.asarray(arrays.to_host(value))


@tack.kernel
def _face_walk(faces, out):
    # Each face's points, sides and kind, through a face group's view.
    for f in faces:
        e = faces.entity_id(f)
        total = faces.side_cell(f, 0) * 7 + faces.side_local(f, 0) + 1000 * faces.num_sides(f)
        if faces.num_sides(f) == 2:
            total += 13 * faces.side_cell(f, 1) + faces.side_local(f, 1)
        for j in range(faces.num_points(f)):
            total += (j + 1) * faces.point_id(f, j)
        out[e] = total


@tack.kernel
def _cell_walk(cells, out):
    # Each cell's faces, sides, orientations and the faces' positions of its corners.
    for c in cells:
        total = 0
        for f in range(cells.NUM_FACES):
            total += (f + 1) * (cells.face_id(c, f) * 3 + cells.face_side(c, f)
                                + 5 * cells.face_orientation(c, f))
            for k in range(cells.face_num_points(f)):
                total += cells.face_position(c, f, k) * (k + 2)
        out[cells.entity_id(c)] = total


def _filters(data):
    """Every filter that reads a mesh's faces, run on ``data``."""
    t = data.topology
    n = t.faces().num_faces
    flux = td.Field(td.Values(data, "faces"),
                    tack.array(np.sin(np.arange(n, dtype=np.float32))))
    cells = td.Field(td.Constant(data), tack.array(np.cos(np.arange(data.num_cells,
                                                                  dtype=np.float32))))
    found = {
        "face_geometry": lambda: td.face_geometry(data),
        "face_centers": lambda: td.face_centers(data),
        "boundary_faces": lambda: td.boundary_faces(data),
        "extract_surface": lambda: td.extract_surface(data),
        "net_flux": lambda: td.net_flux(data, flux),
        "divergence": lambda: td.divergence(data, flux),
        "perot": lambda: td.perot(data, flux),
        "jump": lambda: td.jump(data, cells),
        "connected_components": lambda: td.connected_components(data),
    }
    if t.dimension == 3:
        found["as_polyhedra"] = lambda: td.as_polyhedra(data)
    if t.reference_cells and t.dimension == 3:
        points = td.Field(td.H1(data, 1), tack.array(
            np.arange(data.num_points, dtype=np.float32) % 7))
        found["traces"] = lambda: traces(data, points)
        found["jump of points"] = lambda: td.jump(data, points)

    def walk_faces():
        out = tack.zeros((n,), tack.i64)
        td.for_each(_face_walk, data, "faces", out)
        return out

    def walk_cells():
        out = tack.zeros((data.num_cells,), tack.i64)
        for group in t.groups():
            if group.count and group.shape.REFERENCE and group.shape.DIMENSION == t.dimension:
                _cell_walk(data.domain_view("cells", group, incidence="faces"), out)
        return out

    found["for_each over faces"] = walk_faces
    found["cells' faces"] = walk_cells
    return found


@pytest.mark.parametrize("mesh", [m for m in _MESHES if m != "crowded"])
def test_filters_read_the_computed_tables_as_the_explicit_ones(backend, mesh):
    """Every filter that reads faces gives, bit for bit, what it gives with the
    explicit tables in the side map's place."""
    data = _MESHES[mesh]()
    assert isinstance(data.topology.faces().rows, _side_map.FaceRows)
    ours = {name: _host(run()) for name, run in _filters(data).items()}
    # The same mesh again, nothing derived yet, with the explicit tables as its faces.
    data = _MESHES[mesh]()
    t = data.topology
    t._faces = t._derived(_explicit(t))
    assert isinstance(t.faces().rows, tack.Array)
    theirs = {name: _host(run()) for name, run in _filters(data).items()}
    assert ours.keys() == theirs.keys()
    for name in ours:
        a, b = ours[name], theirs[name]
        if isinstance(a, dict):
            assert a.keys() == b.keys(), name
            for k in a:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{name}: {k}")
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64], ids=["i32", "i64"])
@pytest.mark.parametrize("mesh", list(_MESHES))
def test_faces_read_through_their_side_zero_cells(backend, debug, mesh, id_dtype):
    """``face_geometry`` and ``face_centers`` read each face's corners through its side
    0's cell (``_side_map.side_zero_views``; a mixed topology's polyhedral faces
    through their groups), and give, bit for bit, what the faces' own groups give
    over the explicit tables, with ids of either width, in debug mode too."""
    from tack.dataset.algorithms.face_geometry import _face_geometry_of

    def run(data):
        normals, areas = _face_geometry_of(data)
        return [_host(normals), _host(areas), _host(td.face_centers(data))]

    data = _with_ids(_MESHES[mesh](), id_dtype)
    walks = _side_map.side_zero_views(data)
    t = data.topology
    assert walks is not None
    assert walks[1] == (t.num_polyhedral_faces if t.mixed else 0)
    ours = run(data)
    data = _with_ids(_MESHES[mesh](), id_dtype)
    t = data.topology
    t._faces = t._derived(_explicit(t))
    assert _side_map.side_zero_views(data) is None
    for a, b in zip(ours, run(data), strict=True):
        np.testing.assert_array_equal(a, b)


def _live():
    gc.collect()
    tack.sync()
    return tack.memory_info().live


def test_the_faces_keep_the_mapping_alone_until_released(backend):
    """What the faces keep is the mapping -- a face id and a byte (slot and
    orientation) a half-side, two half-sides and a byte (its kind) a face -- and
    one call frees it."""
    t = _tetrahedra().topology
    t.groups()
    before = _live()
    faces = t.faces()
    assert t.faces() is faces
    w = t.id_dtype.numpy_dtype.itemsize
    kept = (faces.side_face.nbytes + faces.side_info.nbytes + faces.half_sides.nbytes
            + faces.kinds.nbytes)
    assert kept == (w + 1) * faces.side_face.size + (2 * w + 1) * faces.num_faces
    at = faces._map                                   # and the shapes' face tables, 2 KB
    tables = at.counts.nbytes + at.kinds.nbytes + at.corners.nbytes
    assert tables < 4096
    assert _live() - before == kept + tables
    for name in ("rows", "sides"):
        assert isinstance(getattr(faces, name), _side_map._Computed)
    assert isinstance(faces.kinds, tack.Array)
    for name in ("side_slot", "side_orientation"):
        assert isinstance(getattr(faces, name), _side_map._Info)
    del faces, at
    assert t.release_faces() is t
    assert _live() == before


def test_the_peak_is_the_records(backend, peak_memory):
    """The faces' records are dropped before the half-sides are gathered: the peak is
    the records with each half-side's face and slot, besides a few numbers a point."""
    t = _tetrahedra().topology
    t.groups()
    w = t.id_dtype.numpy_dtype.itemsize
    gc.collect()
    faces, peak = peak_memory(t.faces)
    entries = faces.side_face.size
    assert peak <= (4 * w + w + 1) * entries + (8 + 2 * w) * t.num_points


def test_a_cell_side_that_goes_round_neither_way_is_refused():
    """A cell whose face has the points of its neighbour's in another cycle is
    refused, as the explicit derivation refused it."""
    data = _made(_hexes, (3, 2, 2))
    conn = data.topology.connectivity.numpy().reshape(-1, 8).copy()
    # The second hexahedron's face against the first (its corners 0, 4, 7, 3) walked
    # from its first point to the diagonal one: corners 4 and 7 swapped.
    conn[1, [4, 7]] = conn[1, [7, 4]]
    t = td.UnstructuredTopology(data.topology.types.numpy(), data.topology.offsets.numpy(),
                                conn.ravel(), num_points=data.num_points)
    with pytest.raises(ValueError, match="go round"):
        t.faces()
    with pytest.raises(ValueError, match="go round"):
        Faces._derive_sorted(t)


@pytest.mark.parametrize("mesh", ["tetrahedra", "polygon faces", "polygons"])
def test_released_faces_come_back_the_same(backend, mesh):
    """Released and derived again, the faces are the same map."""
    t = _MESHES[mesh]().topology
    first = {name: arrays.to_host(getattr(t.faces(), name)) for name in _TABLES}
    t.release_faces()
    again = t.faces()
    for name in _TABLES:
        np.testing.assert_array_equal(arrays.to_host(getattr(again, name)), first[name])
    assert {int(k) for k in np.unique(arrays.to_host(again.kinds))} <= {
        int(shapes.LINE), int(shapes.TRIANGLE), int(shapes.QUAD), int(shapes.POLYGON)}


@tack.kernel
def _walks(rows, n, out):
    for i in range(len(rows)):
        r = rows[i]
        out[i] = _walked(n, r[0], r[1], r[2], r[3])


def _without_repeats(row):
    """``topology._without_repeats``, in Python: the points that differ from the one
    before them, cyclically; the walk itself where fewer than three are left."""
    out = [row[0]]
    for p in row[1:]:
        if p != -1 and p != out[-1]:
            out.append(p)
    if len(out) > 1 and out[-1] == out[0]:
        out.pop()
    return list(row) if len(out) < 3 else out + [-1] * (4 - len(out))


@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64], ids=["i32", "i64"])
def test_a_walk_compacts_without_branches_as_it_did(backend, id_dtype):
    """``_walked``, which compacts a face's walk with no branch, is ``_face_row``'s
    compaction as it was for every pattern of repeats: a quadrilateral's walk
    compacted where two neighbours are equal, a triangle's and a line's as they are."""
    import itertools

    for n in (2, 3, 4):
        rows = [tuple(t) + (-1,) * (4 - n) for t in itertools.product(range(4), repeat=n)]
        expected = [_without_repeats(r) if n == 4 and any(
            r[i] == r[(i + 1) % 4] for i in range(4)) else list(r) for r in rows]
        if n == 3:
            # A triangle with a repeat has fewer than three points: as it was.
            assert all(_without_repeats(r) == list(r) for r in rows if len(set(r[:3])) < 3)
        out = tack.empty((len(rows),), tack.vec(4, id_dtype))
        _walks(tack.array(np.array(rows), tack.vec(4, id_dtype)), n, out)
        np.testing.assert_array_equal(out.numpy(), expected)
