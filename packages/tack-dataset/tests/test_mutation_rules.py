# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""A topology's structure is read-only once built (#323, the mutation-rules plan,
``docs/design/plans/mutation-rules.md``, D1 to D3).

What Tack derives from a topology (faces, edges, links, groups, cell points, a
space's tables) and what it converts is sealed: no array over that memory
writes. The arrays a caller gives a topology are handed over: read-only to
whoever holds them, unless the caller gave a read-only view (``a.read_only()``)
and kept ``a``, as a solver does in situ; the topology then notices the
owner's writes and derives its structure again. Its structural attributes
cannot be reassigned.

What is derived from values (D4) follows their revision: a set's flags and the
cells' subgroups by it follow its ids, and ``Array.modified()`` reports a
write made outside Tack. A locator's cell neighbours, which depend on the cells
alone, are the topology's.
"""

import numpy as np
import pytest

import tack
import tack.dataset as td

TETRA = 10
# Two tetrahedra sharing the face (1, 2, 3), then sharing (0, 1, 2) instead.
FIRST = np.array([0, 1, 2, 3, 1, 2, 3, 4], np.int64)
SECOND = np.array([0, 1, 2, 3, 0, 2, 1, 4], np.int64)
POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)


@pytest.fixture
def debug():
    was = tack.runtime.dispatch.debug_enabled()
    tack.set_debug(True)
    yield
    tack.set_debug(was)


@tack.kernel
def _zero(x):
    for i in range(x.shape[0]):
        x[i] = 0


def _tets(connectivity, id_dtype=None):
    return td.UnstructuredTopology(np.full(2, TETRA, np.uint8), np.array([0, 4, 8]),
                                   connectivity, num_points=5, id_dtype=id_dtype)


def _structure(topology):
    """What a topology derives, on the host: faces, boundary, point links, cell points.
    The faces are what they store, their side map: their rows and sides are computed
    from it and the cells' points as they are read."""
    faces = topology.faces()
    return ([faces.side_face.numpy(), faces.half_sides.numpy(), faces.side_info.numpy(),
             faces.boundary().numpy()]
            + [a.numpy() for a in topology.point_links()]
            + [a.numpy() for a in topology.cell_points()])


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_writing_a_given_array_is_refused_with_the_remedy(backend):
    """The motivating bug: a topology's faces derived from its connectivity, then
    the connectivity written. The write is refused, naming what to do."""
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity)
    topology.faces()
    with pytest.raises(RuntimeError, match=r"given to a topology.*a\.read_only\(\)"):
        connectivity.fill(0)
    with pytest.raises(ValueError, match="given to a topology"):
        _zero(connectivity)
    assert topology.connectivity is connectivity          # kept as given, no copy
    np.testing.assert_array_equal(connectivity.numpy(), FIRST)


def test_derived_structure_is_sealed(backend):
    topology = _tets(tack.array(FIRST))
    faces = topology.faces()
    # The faces' stored side map (their rows and sides are computed from it).
    derived = [faces.side_face, faces.half_sides, faces.side_info, faces.boundary(),
               *topology.point_links(), *topology.cell_points(), topology.edges().rows]
    # Cells of one type: their ids are a CountingArray, stored nowhere.
    assert isinstance(topology.groups()[0].args[1], tack.arrays.CountingArray)
    for array in derived:
        with pytest.raises((RuntimeError, ValueError), match="sealed"):
            _zero(array._scalar_view())
    # A copy writes; an export is read-only (NumPy imports no discrete GPU's memory).
    copy = faces.half_sides.copy()
    copy.fill(0)
    if backend in ("cpu", "metal"):
        assert not np.from_dlpack(faces.boundary()).flags.writeable


def test_what_a_constructor_converts_is_sealed(backend):
    """Ids given on the host, or in another type, are Tack's own copy: sealed."""
    from_host = _tets(FIRST)
    wide = tack.array(FIRST.astype(np.int64))
    converted = _tets(wide, id_dtype=tack.i32)
    assert converted.connectivity is not wide
    for topology in (from_host, converted):
        with pytest.raises(RuntimeError, match="sealed"):
            topology.connectivity.fill(0)
    wide.fill(0)                    # the caller's array, not kept: still theirs


def test_handing_over_marks_the_object_not_the_memory(backend):
    """The limit of handing over: an array over the same memory made before it
    still writes, and the topology notices that write too."""
    connectivity = tack.array(FIRST)
    earlier = connectivity.reshape((2, 4))
    topology = _tets(connectivity)
    before = _structure(topology)
    tack.copyto(earlier, SECOND.reshape(2, 4))
    _same(_structure(topology), _structure(_tets(SECOND)))
    assert not all(np.array_equal(a, b) for a, b in zip(before, _structure(topology),
                                                        strict=True))


def test_an_owner_writing_in_place_gets_the_structure_derived_again(backend):
    """In situ: the solver keeps ``connectivity``, gives the topology a read-only
    view, and rewrites the mesh in place between steps. Every step's derived
    structure, and a filter's output, is the new mesh's."""
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    data = td.DataSet(topology, POINTS)
    for step, ids in enumerate((FIRST, SECOND, FIRST, SECOND)):
        tack.copyto(connectivity, ids)          # the solver's write, in place
        expected = _tets(ids.copy())
        _same(_structure(topology), _structure(expected))
        surface = td.extract_surface(data)
        reference = td.extract_surface(td.DataSet(expected, POINTS))
        assert surface.num_cells == reference.num_cells == 6
        np.testing.assert_array_equal(
            np.sort(surface.topology.connectivity.numpy().reshape(-1, 3), axis=1),
            np.sort(reference.topology.connectivity.numpy().reshape(-1, 3), axis=1))
    assert topology._structure == 4             # a write a step
    # Analysis code cannot write the simulation's mesh through what Tack gives out.
    for array in (topology.connectivity, topology.groups()[0].args[0]):
        with pytest.raises(RuntimeError, match="read-only"):
            array.fill(0)


def test_nothing_is_derived_again_without_a_write(backend):
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    faces = topology.faces()
    topology.groups()
    connectivity.numpy()                                    # a read
    assert topology.faces() is faces and topology._structure == 0


def test_spaces_laid_out_by_the_old_structure_are_refused(backend):
    """An order-2 field's values are laid out by the old edges; a field on points
    or cells is not, and goes on, its space the same object."""
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    data = td.DataSet(topology, POINTS)
    linear, quadratic = td.H1(topology), td.H1(topology, 2)
    on_cells, on_faces = td.Values(topology, "cells"), td.Values(topology, "faces")
    p1 = td.Field(linear, tack.array(np.arange(5, dtype=np.float32)))
    p2 = td.Field(quadratic, tack.zeros((quadratic.size,), tack.f32))
    data.fields.update(p1=p1, p2=p2)
    td.integrate(data, ["p1", "p2"])                          # both fields read
    tack.copyto(connectivity, SECOND)
    with pytest.raises(ValueError, match="make the space, and its fields, again"):
        td.integrate(data, ["p2"])
    with pytest.raises(ValueError, match="make the space"):
        td.Field(on_faces, tack.zeros((topology.faces().num_faces,), tack.f32))
    assert td.integrate(data, ["p1"]).values["p1"] > 0         # p1 still reads
    assert td.H1(topology) is linear and td.Values(topology, "cells") is on_cells
    again = td.H1(topology, 2)
    assert again is not quadratic
    data.fields["p2"] = td.Field(again, tack.zeros((again.size,), tack.f32))
    assert td.integrate(data, ["p2"]).values["p2"] == 0


def test_debug_mode_checks_the_ids_derived_again(backend, debug):
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    topology.faces()
    tack.copyto(connectivity, np.array([0, 1, 2, 3, 1, 2, 3, 9], np.int64))
    for _ in range(2):
        with pytest.raises(ValueError, match="connectivity are outside"):
            topology.faces()
    tack.copyto(connectivity, SECOND)
    _same(_structure(topology), _structure(_tets(SECOND)))


def test_locator_rejects_changed_connectivity(backend):
    from tack.dataset.locator import cached_locator

    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    data = td.DataSet(topology, POINTS)
    locator = cached_locator(data)
    tack.copyto(connectivity, SECOND)
    assert not locator.serves(data)
    assert not locator.holds_positions_of(data)
    with pytest.raises(ValueError, match="locator"):
        td.probe(data, POINTS, locator=locator)
    with pytest.raises(ValueError, match="locator"):
        locator.find(POINTS)
    assert cached_locator(data).serves(data)


def test_structural_attributes_cannot_be_reassigned(backend):
    topology = _tets(tack.array(FIRST))
    for name, value in (("connectivity", tack.array(SECOND)), ("num_points", 6),
                        ("id_dtype", tack.i64), ("types", None)):
        with pytest.raises(AttributeError, match=f"{name} cannot be reassigned"):
            setattr(topology, name, value)
    grid = td.uniform_grid((3, 3)).topology
    with pytest.raises(AttributeError, match="point_dims cannot be reassigned"):
        grid.point_dims = (4, 4)
    lines = td.PolylineTopology([0, 2, 4], [0, 1, 1, 2])
    with pytest.raises(AttributeError, match="line_points cannot be reassigned"):
        lines.line_points = tack.array(np.array([0, 1, 1, 2], np.int64))


def test_polylines_and_polygons_derive_again(backend):
    points = tack.array(np.array([0, 1, 1, 2], np.int64))
    lines = td.PolylineTopology([0, 2, 4], points.read_only(), num_points=4)
    assert lines.faces().num_faces == 3                      # ends 0, 1 (shared), 2
    tack.copyto(points, np.array([0, 1, 2, 3], np.int64))    # two chains apart
    assert lines.faces().num_faces == 4
    with pytest.raises(RuntimeError, match="sealed"):
        lines.face_points.fill(0)
    loops = tack.array(np.array([0, 1, 2, 2, 1, 3], np.int64))
    polygons = td.PolygonalTopology([0, 3, 6], loops.read_only(), num_points=5)
    assert polygons.faces().num_faces == 5                   # sharing edge (1, 2)
    tack.copyto(loops, np.array([0, 1, 2, 2, 4, 3], np.int64))
    assert polygons.faces().num_faces == 6


def test_polyhedra_hand_over_and_seal(backend):
    tets = td.as_polyhedra(td.tetrahedralize(td.uniform_grid((2, 2, 2)))).topology
    given = [tack.array(a) for a in tets.arrays()]
    polyhedra = td.PolyhedralTopology(*given)
    for array in given:
        with pytest.raises(RuntimeError, match="given to a topology"):
            array.fill(0)
    with pytest.raises(RuntimeError, match="sealed"):
        polyhedra.faces().sides.fill(0)


def test_a_sets_flags_follow_its_ids(backend):
    """The prototype's finding: writing a set's ids left its flags, and every filter
    reading them, on the old members."""
    data = td.uniform_grid((4, 2, 2))                       # three cells in a row
    chosen = td.Set(data, "cells", [0])
    np.testing.assert_array_equal(chosen.flags().numpy(), [1, 0, 0])
    tack.copyto(chosen.ids, np.array([2], chosen.ids.dtype.numpy_dtype))
    np.testing.assert_array_equal(chosen.flags().numpy(), [0, 0, 1])
    chosen.ids = tack.array(np.array([1], np.int32))        # reassigned
    np.testing.assert_array_equal(chosen.flags().numpy(), [0, 1, 0])
    flags = chosen.flags()
    assert chosen.flags() is flags                          # unchanged: kept


def test_subgroups_by_a_set_follow_its_ids(backend):
    from tack.dataset.dataset import _subgroups

    data = td.uniform_grid((5, 2, 2))
    chosen = td.Set(data, "cells", [0])
    group = data.topology.groups()[0]
    counts = [g.count for g in _subgroups(group, (chosen,))]
    assert sorted(counts) == [1, 3]
    assert _subgroups(group, (chosen,))[0] is _subgroups(group, (chosen,))[0]
    tack.copyto(chosen.ids, np.array([3], chosen.ids.dtype.numpy_dtype))
    by_key = {g.keys[chosen]: g.count for g in _subgroups(group, (chosen,))}
    assert by_key == {0: 3, 1: 1}
    chosen.ids = tack.array(np.array([0, 1], np.int32))
    by_key = {g.keys[chosen]: g.count for g in _subgroups(group, (chosen,))}
    assert by_key == {0: 2, 1: 2}


def test_modified_reports_writes_tack_cannot_see():
    """A solver writing the connectivity it shares through DLPack: the topology
    derives what it keeps again once told (``modified()``), not before. Its point
    links are derived for each call, from the connectivity as it then stands."""
    with tack.device("cpu"):                                # NumPy shares its memory
        connectivity = tack.array(FIRST)
        topology = _tets(connectivity.read_only())
        first = _structure(topology)
        np.from_dlpack(connectivity)[:] = SECOND           # outside Tack
        kept = 4                                            # the faces' arrays
        _same(_structure(topology)[:kept], first[:kept])    # not seen
        topology.connectivity.modified()                    # reported on the view it holds
        _same(_structure(topology), _structure(_tets(SECOND)))


def test_cell_neighbours_are_the_topologys(backend):
    """They depend on the cells alone: a locator made again for moved points finds
    them made, and the topology makes them again when its cells change."""
    from tack.dataset.locator import CellLocator

    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    data = td.DataSet(topology, POINTS)
    neighbours = CellLocator(data).cell_neighbors()
    assert neighbours is not None
    moved = td.DataSet(topology, POINTS * 2)
    assert CellLocator(moved).cell_neighbors() is neighbours
    with pytest.raises(RuntimeError, match="sealed"):
        neighbours.fill(0)
    tack.copyto(connectivity, SECOND)
    again = CellLocator(data).cell_neighbors()
    assert again is not neighbours
    np.testing.assert_array_equal(
        again.numpy(), CellLocator(td.DataSet(_tets(SECOND), POINTS)).cell_neighbors().numpy())


def test_ghosts_of_a_read_only_field_are_not_updated():
    """A solver's values wrapped read-only: their ghosts are the solver's to refresh."""
    whole = td.wavelet(4)
    pieces = td.ghost_cells(td.PartitionedDataSet(
        [td.extract_cells(p, np.arange(p.num_cells)) for p in td.split(whole, 2)]))
    for piece in pieces:
        u = tack.zeros((piece.num_points,), tack.f32)
        piece.fields["u"] = td.Field(td.H1(piece), u.read_only())
    with pytest.raises(ValueError, match=r"read-only array.*halo exchange"):
        td.update_ghosts(pieces, "u")


def test_an_implicit_connectivitys_numbers_are_watched(backend):
    """An implicit connectivity changes its values when its numbers are set, with no
    write to any storage: the derived structure is derived again from the new ids."""
    from tack.arrays import CountingArray

    connectivity = CountingArray(4, start=0, dtype=tack.i64)
    topology = td.UnstructuredTopology(np.full(1, TETRA, np.uint8), np.array([0, 4]),
                                       connectivity, num_points=5)
    assert 0 in topology.faces().rows.numpy()
    connectivity.start = 1                                   # ids [1, 2, 3, 4] now
    explicit = td.UnstructuredTopology(np.full(1, TETRA, np.uint8), np.array([0, 4]),
                                       np.array([1, 2, 3, 4], np.int64), num_points=5)
    _same(_structure(topology), _structure(explicit))
    assert topology._structure == 1
    assert topology.faces() is topology.faces()              # and once only


def test_a_space_asked_for_again_after_a_write_is_a_new_one(backend):
    """A space laid out by the old structure, asked for again straight after the
    write, before anything else reads the topology: the new one, usable at once."""
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    old = td.H1(topology, 2)
    _ = old.size
    topology.connectivity.modified()
    again = td.H1(topology, 2)
    assert again is not old
    expected = td.H1(_tets(FIRST.copy()), 2)
    assert again.size == expected.size
    td.Field(again, tack.zeros((again.size,), tack.f32))     # not refused


def test_a_box_sets_dimensions_are_its_own_and_read_only(backend):
    """The boxes' dimensions are the structure the starts and groups were made from:
    neither the caller's array nor the attribute changes them."""
    from tack.dataset.box_set import BoxSetTopology

    given = np.array([[2, 3, 4], [4, 4, 4]], np.int64)
    topology = BoxSetTopology(given, 3, tack.get_default_device())
    given[0] = (9, 9, 9)                                     # the caller's array
    np.testing.assert_array_equal(topology.box_cells, [[2, 3, 4], [4, 4, 4]])
    with pytest.raises(ValueError, match="read-only"):
        topology.box_cells[0, 0] = 5
    assert topology.num_cells == 2 * 3 * 4 + 4 * 4 * 4


def _geometry(topology):
    return td.DataSet(topology, td.Field(td.H1(topology), tack.array(POINTS, tack.vec3(tack.f32))))


def test_what_is_kept_with_the_mesh_follows_a_rebuild(backend):
    """``cell_geometry`` and ``face_geometry`` are kept with the mesh: after a write
    to the connectivity they are made again from the new cells, not handed back."""
    connectivity = tack.array(FIRST)
    data = _geometry(_tets(connectivity.read_only()))
    cells, faces = td.cell_geometry(data), td.face_geometry(data)
    tack.copyto(connectivity, SECOND)
    again, faces_again = td.cell_geometry(data), td.face_geometry(data)
    assert again is not cells and faces_again is not faces
    want = td.cell_geometry(_geometry(_tets(SECOND.copy())))
    np.testing.assert_allclose(again.centroid.values.numpy(), want.centroid.values.numpy())
    np.testing.assert_allclose(again.measure.values.numpy(), want.measure.values.numpy())
    faces_again.normal.space._current()                      # usable: not refused


@tack.func
def _ramp(x):
    return x[0] + 10 * x[1] + 100 * x[2]


def test_a_space_that_outlives_a_rebuild_forgets_what_it_made(backend):
    """An order-1 ``H1`` space stays the topology's through a rebuild, but its
    addressing by the old groups (``interpolate``'s writers) is made again."""
    second = np.array([1, 2, 3, 4, 0, 1, 2, 3], np.int64)

    def interpolated(topology, ids):
        corners = POINTS[ids] + np.repeat([[0, 0, 0], [0.5, 0, 0]], 4, axis=0)
        data = td.DataSet(topology, td.Field(td.L2(topology, 1),
                                             tack.array(corners.astype(np.float32),
                                                        tack.vec3(tack.f32))))
        return td.interpolate(data, _ramp, td.H1(topology)).values.numpy()

    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    held = td.H1(topology)
    interpolated(topology, FIRST)
    tack.copyto(connectivity, second)
    np.testing.assert_allclose(interpolated(topology, second),
                               interpolated(_tets(second.copy()), second))
    assert td.H1(topology) is held


def test_a_set_on_faces_is_refused_after_a_rebuild_one_on_cells_is_not(backend):
    """A face set names faces by the ids the old structure gave them: refused once
    the topology has derived its faces again, as a space on faces is; a cell set
    goes on."""
    from tack.dataset.sets import Set

    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    boundary = Set._from_sorted_ids(topology, "faces", topology.faces().boundary())
    cells = Set(topology, "cells", [1])
    tack.copyto(connectivity, SECOND)
    with pytest.raises(ValueError, match="make the set again"):
        _ = boundary.ids
    assert cells.ids.numpy().tolist() == [1]
    again = Set._from_sorted_ids(topology, "faces", topology.faces().boundary())
    assert len(again) == 6


def test_a_read_only_view_that_is_converted_warns(backend):
    """A read-only view says its owner keeps the array to write. Converted to the
    topology's id type, it is a copy the writes never reach: said so."""
    connectivity = tack.array(FIRST.astype(np.int32))
    offsets = tack.array(np.array([0, 4, 8], np.int64))
    with pytest.warns(RuntimeWarning, match="will not reach it"):
        td.UnstructuredTopology(np.full(2, TETRA, np.uint8), offsets,
                                connectivity.read_only(), num_points=5)


def test_one_thread_rebuilds_while_others_read(backend):
    """Threads finding a topology stale at once: one derives its structure again,
    the others wait for it, and every thread reads the new structure."""
    import sys
    import threading

    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    errors = []
    try:
        for _ in range(40):
            connectivity = tack.array(FIRST)
            topology = _tets(connectivity.read_only())
            topology.faces()
            topology.point_links()
            tack.copyto(connectivity, SECOND)
            barrier = threading.Barrier(4)

            def read(topology=topology, barrier=barrier):
                barrier.wait()
                try:
                    topology.faces()
                    topology.point_links()
                except Exception as e:                       # collected, then asserted
                    errors.append(repr(e))

            threads = [threading.Thread(target=read) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert topology._structure == 1
    finally:
        sys.setswitchinterval(switch)
    assert not errors, errors[:3]


def test_one_value_a_cell_is_not_refused_after_a_rebuild(backend):
    """``L2`` of order 0 lays a value a cell out by cell id alone: a write to the
    connectivity leaves it as it was."""
    connectivity = tack.array(FIRST)
    topology = _tets(connectivity.read_only())
    field = td.Field(td.L2(topology, 0), tack.array(np.array([1.0, 2.0], np.float32)))
    tack.copyto(connectivity, SECOND)
    td.Field(field.space, field.values)                      # not refused


def test_a_polygonal_topologys_converted_arrays_are_sealed():
    """What a polygonal topology converts (NumPy loops) is its own: sealed, and
    nothing of the caller's to watch, as for an unstructured one."""
    loops = td.PolygonalTopology(np.array([0, 3, 6]), np.array([0, 1, 2, 1, 3, 2]),
                                 num_points=4)
    assert loops.loop_points._buffer.sealed and loops.loop_offsets._buffer.sealed
    assert not loops._watched


def test_an_expression_field_outlives_a_rebuild(backend):
    """An expression field's space is on the cells: it outlives a rebuild, its
    compiled expression kept, and reads the new cells."""
    fx = pytest.importorskip("tack.expr")

    def made(topology):
        data = td.DataSet(topology, POINTS)
        data.fields["u"] = td.Field(td.H1(topology), tack.array(np.arange(5, dtype=np.float32)))
        data.fields["e"] = fx.field("u * 2", data)
        return data

    connectivity = tack.array(FIRST)
    data = made(_tets(connectivity.read_only()))
    td.integrate(data, ["e"])
    tack.copyto(connectivity, SECOND)
    got = td.integrate(data, ["e"]).values["e"]
    want = td.integrate(made(_tets(SECOND.copy())), ["e"]).values["e"]
    np.testing.assert_allclose(got, want, rtol=1e-5)
    td.probe(data, POINTS[:1], fields=["e"])


def test_the_conversion_warning_names_the_callers_line(backend):
    """The warning points at the line that made the topology, past Tack's own
    frames (its device decorator among them)."""
    connectivity = tack.array(FIRST.astype(np.int32))
    offsets = tack.array(np.array([0, 4, 8], np.int64))
    with pytest.warns(RuntimeWarning, match="will not reach it") as caught:
        td.UnstructuredTopology(np.full(2, TETRA, np.uint8), offsets,
                                connectivity.read_only(), num_points=5)
    assert caught[0].filename == __file__


def test_a_topologys_own_ids_are_shared_with_vtk_an_owners_view_is_not():
    """``dataset_to_vtk(copy=False)``'s device export: a filter's output's ids, handed
    over to its topology, are shared with VTK as before the hand-over; an owner's
    read-only view is copied, its memory the owner's to protect."""
    pytest.importorskip("vtkmodules.util.dlpack_support")    # VTK master's
    from tack.interop.vtk import _device_vtk_array

    connectivity = td.tetrahedralize(td.uniform_grid((3, 3, 3))).topology.connectivity
    assert not connectivity._writable                        # handed over
    exported = np.asarray(_device_vtk_array(connectivity))
    first = int(connectivity.numpy()[0])
    exported[0] = first + 1                                  # through VTK's array
    assert int(connectivity.numpy()[0]) == first + 1         # the same memory

    owned = tack.array(np.arange(8, dtype=np.int64))
    copied = np.asarray(_device_vtk_array(owned.read_only()))
    copied[0] = 99
    assert int(owned.numpy()[0]) == 0
