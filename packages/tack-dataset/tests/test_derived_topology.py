# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A mesh's derived topology, made by counts and not kept beyond what is asked
(``docs/design/plans/filters-memory.md``, D3).

The oracles are the derivations as they were: faces matched by a sort of their
keys (``Faces._derive_sorted``, ``_derive_mixed``), edges by a sort of their
(low, high) keys (``Edges._derive_sorted``), point links by ``bucket_order`` of
every corner's point id. The bucketed derivations must give the same arrays,
element for element, on every kind of mesh, with ids of either width and in
debug mode; and hold no more than they make.
"""

import gc
import itertools

import numpy as np
import pytest
from test_dataset_api import _star_of_tetrahedra, _two_hexes_and_a_pyramid
from test_mixed_cells import _hexes, _mixed, _pentagonal_prisms

import tack
import tack.dataset as td
from tack.dataset import _batches, shapes
from tack.dataset.buckets import bucket_order
from tack.dataset.topology import Edges, Faces, corner_keys, corner_layout

pytestmark = pytest.mark.quick


def _topology_of(make, *args):
    """``make(*args)``'s topology, its arrays on the default device. The helpers
    give f64 points, which a device without f64 (Metal) cannot hold, and the
    derivations read no points: the mesh is made on the CPU and its topology made
    again where the tests run (``_with_ids``)."""
    with tack.device("cpu"):
        t = make(*args).topology
    return _with_ids(t, t.id_dtype)


def _tetrahedra():
    """Tetrahedra of a grid, their point ids shuffled, so that buckets sort."""
    data = td.tetrahedralize(td.uniform_grid((6, 5, 4)))
    t = data.topology
    perm = np.random.default_rng(1).permutation(t.num_points)
    return td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(),
                                   perm[t.connectivity.numpy()], num_points=t.num_points)


def _collapsed():
    """Hexahedra, every third collapsed to a wedge by repeating two corners."""
    t = _topology_of(_hexes, (5, 4, 3))
    conn = t.connectivity.numpy().reshape(-1, 8).copy()
    conn[::3, 3] = conn[::3, 2]
    conn[::3, 7] = conn[::3, 6]
    return td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(), conn.ravel(),
                                   num_points=t.num_points)


def _polygons():
    """A surface: quadrilaterals as polygons, beside a strip of triangles."""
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
                types.append(7)
                conn += [p, p + 1, p + 1 + nx, p + nx]
                offsets.append(len(conn))
    return td.UnstructuredTopology(np.array(types, np.uint8), np.array(offsets),
                                   np.array(conn), num_points=nx * ny)


_MESHES = {
    "tetrahedra": _tetrahedra,
    "hexahedra": lambda: _topology_of(_hexes, (6, 5, 4)),
    "mixed shapes": lambda: _two_hexes_and_a_pyramid().topology,
    "polyhedra": lambda: _mixed(_topology_of(_hexes), [0, 3, 5]),
    "all polyhedra": lambda: _mixed(_topology_of(_hexes), list(range(12))),
    "polygon faces": lambda: _topology_of(_pentagonal_prisms),
    "collapsed": _collapsed,
    "polygons": _polygons,
    "crowded": lambda: _star_of_tetrahedra(300).topology,
}


def _with_ids(topology, id_dtype):
    """``topology`` made again from its arrays, with ``id_dtype`` ids."""
    t = topology
    polyhedra = None
    if t.has_polyhedra:
        polyhedra = tuple(a.numpy() for a in (t.face_offsets, t.face_points,
                                               t.cell_face_offsets, t.cell_faces,
                                               t.cell_face_sides))
    return td.UnstructuredTopology(t.types.numpy(), t.offsets.numpy(), t.connectivity.numpy(),
                                   num_points=t.num_points, id_dtype=id_dtype,
                                   polyhedra=polyhedra)


@pytest.fixture(params=[False, True], ids=["plain", "debug"])
def debug(request):
    from tack.runtime import dispatch
    was = dispatch.debug_enabled()
    tack.set_debug(request.param)
    yield request.param
    tack.set_debug(was)


def _same(ours, theirs, names, what):
    for name in names:
        if getattr(theirs, name, None) is None:
            assert getattr(ours, name, None) is None, f"{what}.{name}"
            continue
        np.testing.assert_array_equal(getattr(ours, name).numpy(),
                                      getattr(theirs, name).numpy(), err_msg=f"{what}.{name}")


_FACE_ARRAYS = ("rows", "kinds", "sides", "side_face", "side_slot", "side_orientation")


@pytest.mark.parametrize("id_dtype", [tack.i32, tack.i64], ids=["i32", "i64"])
@pytest.mark.parametrize("mesh", list(_MESHES))
def test_derived_topology_is_the_sorted_derivations(backend, debug, mesh, id_dtype):
    """Faces, edges and point links, derived by buckets, are what the sorts gave,
    array for array; the small numbers (kinds, slots, orientations, signs) a
    byte each."""
    t = _with_ids(_MESHES[mesh](), id_dtype)
    if t.dimension == 3:
        faces = t.faces()
        reference = Faces._derive_mixed(t) if t.mixed else Faces._derive_sorted(t)
        assert faces.num_faces == reference.num_faces
        _same(faces, reference, _FACE_ARRAYS[:-1], "faces")
        # A face collapsed to an edge has an orientation of no meaning, which the
        # sort (the fallback) and the buckets have always set differently: 7 and 0.
        rows = faces.rows.numpy()
        degenerate = np.array([len({int(p) for p in row if p >= 0}) < 3 for row in rows])
        if faces.kinds.numpy().size and (faces.kinds.numpy() == int(shapes.LINE)).all():
            degenerate[:] = False                  # a surface's faces are lines
        meaningful = ~degenerate[faces.side_face.numpy()]
        np.testing.assert_array_equal(faces.side_orientation.numpy()[meaningful],
                                      reference.side_orientation.numpy()[meaningful])
        for name in ("kinds", "side_slot", "side_orientation"):
            assert getattr(faces, name).dtype == tack.i8
    edges = t.edges()
    reference = Edges._derive_sorted(t)
    assert edges.num_edges == reference.num_edges
    _same(edges, reference, ("rows", "side_edge", "side_sign", "face_edge", "face_edge_sign"),
          "edges")
    assert edges.side_sign.dtype == tack.i8 and edges.rows.dtype == tack.vec(2, id_dtype)
    offsets, entries = t.point_links()
    keys = corner_keys(t, *corner_layout(t))
    order, starts = bucket_order(keys, t.num_points, t.id_dtype)
    np.testing.assert_array_equal(offsets.numpy(), starts.numpy())
    np.testing.assert_array_equal(entries.numpy(), order.numpy())
    assert offsets.dtype == starts.dtype and entries.dtype == order.dtype


@pytest.mark.parametrize("mesh", ["tetrahedra", "mixed shapes", "polygon faces", "collapsed"])
def test_face_groups_read_the_faces_in_place(backend, mesh):
    """A face group lists its faces' ids, in order, and its view reads their rows and
    sides where the faces keep them, for all the faces or a subset: the faces of
    each shape the groups of copies held."""
    t = _MESHES[mesh]()
    faces = t.faces()
    kinds, rows, sides = (a.numpy() for a in (faces.kinds, faces.rows, faces.sides))
    subset = np.arange(0, faces.num_faces, 3)
    for chosen in (None, subset):
        listed = np.arange(faces.num_faces) if chosen is None else chosen
        groups = faces.groups(None if chosen is None else tack.array(chosen.astype(np.int32)))
        names = [g.shape.__name__ for g in groups]
        assert names[:3] == ["Line", "Triangle", "Quad"]
        for group in groups:
            wanted = listed[kinds[listed] == int(group.shape.ID)]
            assert group.count == len(wanted)
            if group.shape is shapes.Polygon:
                np.testing.assert_array_equal(group.args[2].numpy(), wanted)
                continue
            group_rows, face_ids, group_sides, _ = group.args
            np.testing.assert_array_equal(np.asarray(face_ids.numpy()), wanted)
            np.testing.assert_array_equal(np.asarray(group_rows.numpy()), rows[wanted])
            np.testing.assert_array_equal(np.asarray(group_sides.numpy()), sides[wanted])
    assert not hasattr(faces, "_groups")


def _live():
    gc.collect()
    tack.sync()
    return tack.memory_info().live


def _bytes(*arrays):
    return sum(a.nbytes for a in arrays)


def test_faces_and_edges_are_kept_until_released_and_links_never(backend):
    """What the faces and edges keep is their own arrays and nothing more, freed by
    one call; the point links are the caller's, and leave nothing."""
    t = _tetrahedra()
    t.groups()
    before = _live()
    faces = t.faces()
    assert t.faces() is faces
    kept = _bytes(faces.side_face, faces.side_info, faces.half_sides, faces.kinds,  # D3b
                  faces._map.counts, faces._map.kinds, faces._map.corners)
    assert _live() - before == kept
    edges = t.edges()
    kept += _bytes(edges.rows, edges.side_edge, edges.side_sign)
    assert _live() - before == kept
    del faces, edges
    assert t.release_faces() is t and t.release_edges() is t
    assert _live() == before
    links = t.point_links()
    assert t.point_links() is not links
    del links
    assert _live() == before


def test_the_peaks_are_near_what_is_made(backend, peak_memory):
    """The faces' records are dropped before their arrays are made, and the edges'
    records are a pair of ids an entry: each derivation's peak is within the
    records of what it keeps, besides a few numbers a point (counts and offsets),
    and the links' within their counts."""
    t = _tetrahedra()
    t.groups()
    w = t.id_dtype.numpy_dtype.itemsize
    per_point = 8 + 2 * w
    gc.collect()
    faces, peak = peak_memory(t.faces)
    entries = faces.side_face.size
    kept = _bytes(faces.side_face, faces.side_info, faces.half_sides)
    assert peak <= max(kept, (4 * w + w + 1) * entries) + per_point * t.num_points
    edges, peak = peak_memory(t.edges)
    kept = _bytes(edges.rows, edges.side_edge, edges.side_sign)
    assert peak <= kept + 2 * w * edges.side_edge.size + per_point * t.num_points
    (offsets, entries), peak = peak_memory(t.point_links)
    assert peak <= _bytes(offsets, entries) + per_point * t.num_points


@pytest.mark.parametrize("mesh", ["tetrahedra", "polyhedra", "collapsed"])
def test_edges_in_batches_are_the_edges_whole(backend, monkeypatch, mesh):
    """Under a budget too small for the records at once, the edges are derived by
    ranges of low points (D10), the same arrays as whole, and the records held at
    once stay within the budget (and a bucket: a range never splits one)."""
    t = _MESHES[mesh]()
    t.groups()
    whole = Edges._derive_bucketed(t)
    monkeypatch.setattr(_batches, "_LEAST", 1)
    entries = whole.side_edge.size + (whole.face_edge.size if t.mixed else 0)
    w = t.id_dtype.numpy_dtype.itemsize
    record = 2 * w
    for parts in (2, 5):
        live = _live()
        tack.set_memory_budget(live + record * entries // parts)
        try:
            assert _batches.batch_count(entries, record) >= parts
            tack.reset_peak_memory()
            ours = Edges._derive_bucketed(t)
            peak = tack.memory_info().peak - live
        finally:
            tack.set_memory_budget(None)
        _same(ours, whole, ("rows", "side_edge", "side_sign", "face_edge", "face_edge_sign"),
              "edges")
        kept = _bytes(*(getattr(ours, name) for name in ("rows", "side_edge", "side_sign",
                                                         "face_edge", "face_edge_sign")
                        if getattr(ours, name, None) is not None))
        bucket = record * 24                       # a point's edges, at most, here
        assert peak <= (kept + record * entries // parts + bucket
                        + (12 + 2 * w) * t.num_points), parts


def test_whole_when_it_fits():
    """One batch where the work fits the budget, the room is unknown, or the work is
    smaller than a batch's least."""
    assert _batches.batch_count(10, 8) == 1
    tack.set_memory_budget(tack.memory_info().live + 8 * _batches._LEAST)
    try:
        assert _batches.batch_count(_batches._LEAST * 4, 8) == 4
        assert _batches.batch_count(_batches._LEAST // 2, 8) == 1
    finally:
        tack.set_memory_budget(None)
    offsets = tack.array(np.array([0, 3, 3, 10, 11, 20], np.int32))
    ranges = _batches.bucket_ranges(offsets, 5, 3)
    assert ranges[0][0] == 0 and ranges[-1][1] == 5
    assert all(a[1] == b[0] for a, b in itertools.pairwise(ranges))
    assert sum(end - base for _, _, base, end in ranges) == 20
