# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The reference's Kernel API pages against real views: each documented method is on the
views its page says, with as many arguments, and on no others; each example compiles and
gives what its text says; and a view's method the pages leave out is listed here."""

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

import tack
import tack.arrays as ta
import tack.dataset as td
from tack.dataset import shapes, views
from tack.lang.template_rewrite import template_func_owners

pytestmark = pytest.mark.quick

ROOT = Path(__file__).resolve().parents[3]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


api = _load(ROOT / "docs" / "_ext" / "kernel_api.py")
CONSTANTS, METHODS = api.constants("Cells"), api.methods("Cells")
FACES, EDGES, NODES = api.methods("Faces"), api.methods("Edges"), api.methods("Nodes")
FIELD, SIDE_TRACES = api.methods("Field"), api.methods("SideTraces")

#: Methods of cell views that kernels outside Tack should not call: storage, the filters'
#: tables, and the steps of locating a point.
INTERNAL = {
    "cell", "contour_count", "contour_edge", "control_box", "entity_value", "entry",
    "face_slot", "gather_points", "gathered_map", "get", "get_box", "get_box_at",
    "get_box_ijk", "get_ijk", "locate_by_winding", "locate_from", "locate_held_from",
    "mvc_value", "point_box", "point_box_index", "cell_box_index", "cell_box_ijk",
    "point_index", "point_value", "quadratic_coefficient", "tet_face", "tet_jacobian",
    # A box set's face numbering.
    "box_cell", "cells_along", "face_axis", "local_face",
    # A higher-order geometry's own polynomials and numbering.
    "dof_index", "dof_value", "lagrange_derivatives", "lagrange_second_derivatives",
    "lagrange_values", "node_gradient", "node_hessian", "node_parametric", "node_weight",
    "quadratic_face_dof", "simplex_alpha", "simplex_face_dof", "simplex_factors",
    "simplex_factors2", "simplex_gradient", "simplex_hessian", "simplex_weight",
    "tensor_edge_dof", "tensor_face_dof", "tensor_factors", "wedge_alpha", "wedge_factors",
    "wedge_factors2", "wedge_gradient", "wedge_hessian", "wedge_weight",
}

#: Methods a kernel could use, not documented because nobody has decided to keep them as
#: they are. Document one, or move it to INTERNAL.
UNDECIDED = {
    "cell_point", "curved_to_parametric", "face_point", "geometry_curvature", "index",
    "interpolate_point", "jacobian", "locate", "nearest_point",
    "quadratic_function", "quadratic_gradient", "quadratic_hessian", "quadratic_node",
    "shape_hessian", "winding_number", "world_to_parametric",
}


# ── The meshes ──────────────────────────────────────────────────────

def _mixed():
    """A unit cube and, beside it, a wedge that shares its x = 1 face."""
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1],
                       [1, 1, 1], [0, 1, 1], [2, 0, 0], [2, 0, 1]], np.float32)
    return td.DataSet(td.UnstructuredTopology(
        types=np.array([shapes.HEXAHEDRON, shapes.WEDGE], np.uint8),
        offsets=np.array([0, 8, 14]),
        connectivity=np.array([0, 1, 2, 3, 4, 5, 6, 7, 1, 8, 2, 5, 9, 6]), num_points=10), points)


def _one_cell(shape):
    n = shape.NUM_POINTS
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32)[:n]
    return td.DataSet(td.UnstructuredTopology(
        types=np.array([int(shape.ID)], np.uint8), offsets=np.array([0, n]),
        connectivity=np.arange(n), num_points=n), points)


@tack.kernel
def _node_positions(nodes, positions):
    for i in nodes:
        for j in range(nodes.node_count(i)):
            positions[nodes.node_dof(i, j)] = nodes.node_position(i, j)


def _curved(make, order):
    """The mesh with a geometry of this order: other parts make up its view."""
    data = make()
    space = td.H1(data, order=order)
    positions = tack.zeros((space.size,), tack.vec3(tack.f32))
    td.for_each(_node_positions, data, space, positions)
    return td.DataSet(data.topology, td.Field(space, positions))


def _box_set(dims):
    """Two boxes of an AMR hierarchy as one dataset."""
    def box(first):
        lower = [first] + [0] * (len(dims) - 1)
        positions = ta.UniformCoordinates((*dims, 1)[:3], [*lower, 0][:3], (1, 1, 1))
        return td.DataSet(td.StructuredTopology(dims, offset=tuple(lower)), positions)
    return td.AMRDataSet([[box(0), box(dims[0] - 1)]]).box_set()


def _polygons():
    return td.DataSet(td.PolygonalTopology([0, 4], np.arange(4)),
                      np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32))


def _polylines():
    return td.DataSet(td.PolylineTopology([0, 3], [0, 1, 2]),
                      np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0]], np.float32))


MESHES = {
    "image 3D": lambda: td.uniform_grid((3, 3, 3)),
    "image 2D": lambda: td.uniform_grid((3, 3)),
    "image 1D": lambda: td.uniform_grid((3,)),
    "mixed shapes": _mixed,
    "tetrahedra": lambda: td.tetrahedralize(td.uniform_grid((3, 3, 3))),
    "triangles": lambda: td.triangulate(td.uniform_grid((3, 3))),
    "hexahedra, order 3": lambda: _curved(lambda: td.uniform_grid((3, 3, 3)), 3),
    "tetrahedra, order 2": lambda: _curved(
        lambda: td.tetrahedralize(td.uniform_grid((3, 3, 3))), 2),
    "tetrahedra, order 3": lambda: _curved(
        lambda: td.tetrahedralize(td.uniform_grid((3, 3, 3))), 3),
    "mixed shapes, order 2": lambda: _curved(_mixed, 2),
    "AMR box set 3D": lambda: _box_set((3, 3, 3)),
    "AMR box set 2D": lambda: _box_set((3, 3)),
    "pyramid": lambda: _one_cell(shapes.Pyramid),
    "line": lambda: _one_cell(shapes.Line),
    "vertex": lambda: _one_cell(shapes.Vertex),
    "polyhedra": lambda: td.as_polyhedra(_mixed()),
    "polygons": _polygons,
    "polylines": _polylines,
}


def _views(data):
    """``(view, group, incidence)`` of each group of cells, without incidence and with it."""
    for group in data.launch_groups("cells"):
        if not group.count:
            continue
        asked = [()]
        if group.shape.NUM_FACES or not group.shape.REFERENCE:
            asked.append(("faces",))          # a mesh of lines or vertices has none to ask for
        if group.shape.NUM_EDGES:
            asked.append(("edges",))
        for incidence in asked:
            view = data.domain_view("cells", group, incidence=incidence)
            # A curved geometry reads its nodes through the cells' faces and edges, so its
            # view has them unasked.
            has = {name for name, part in (("faces", views._FaceIncidence),
                                           ("edges", views._EdgeIncidence))
                   if name in incidence or isinstance(view, part)}
            yield view, group.shape, has


def _available(scope, shape, incidence):
    """Whether a method of this scope is on a view of these cells."""
    faces = shape.NUM_FACES > 0 or not shape.REFERENCE
    asked = "faces" in incidence or shape in (shapes.Polyhedron, shapes.Polygon)
    return {
        "every cell": True,
        "every cell but vertices and lines": faces,
        "cells with a shape": shape.REFERENCE,
        "polyhedra, polygons and polylines": not shape.REFERENCE,
        "polylines": shape is shapes.PolyLine,
        'every cell but vertices and lines, with ``incidence="faces"``': faces and asked,
        '2D and 3D cells with a shape, with ``incidence="faces"``':
            shape.NUM_FACES > 0 and "faces" in incidence,
        '2D and 3D cells with a shape, with ``incidence="edges"``':
            shape.NUM_EDGES > 0 and "edges" in incidence,
    }[scope]


# ── Each method is where its page says ──────────────────────────────

@pytest.mark.parametrize("mesh", list(MESHES))
def test_a_cell_view_has_the_methods_its_page_says(mesh):
    for view, shape, incidence in _views(MESHES[mesh]()):
        where = f"{shape.__name__}, incidence={incidence}"
        found = template_func_owners(type(view))
        for name, method in METHODS.items():
            assert (name in found) == _available(method.scope, shape, incidence), (name, where)
            if name in found:
                func, _, static = found[name]
                parameters = list(inspect.signature(func.func).parameters)
                assert len(parameters) - (not static) == len(method.args), (name, where)
        unknown = {n for n in found if not n.startswith("_")} - set(METHODS) - INTERNAL - UNDECIDED
        assert not unknown, f"{where}: document these, or list them here: {sorted(unknown)}"
        for name in CONSTANTS if shape.REFERENCE else ("DIMENSION",):
            assert isinstance(int(getattr(view, name)), int), (name, where)


def test_the_lists_of_undocumented_methods_do_not_overlap():
    assert not set(METHODS) & (INTERNAL | UNDECIDED)
    assert not INTERNAL & UNDECIDED


# ── Each example gives what its text says ───────────────────────────

#: By method: the example's cube and wedge (or, for a polyline, its one line).
EXPECTED = {
    "entity_id": [8, 6],
    "point_id": [0, 1],
    "num_points": [8, 6],
    "line_num_points": [2],
    "line_point_id": [1 + 2 ** 0.5],
    "corner_position": [0.5, 4 / 3],
    "point_position": [0.5, 4 / 3],
    "position": [0.5, 4 / 3],
    "geometry_jacobian": [1, 1],
    "parametric_center": [0.5, 0.5],
    "parametric_point": [1, 1],
    "shape_function": [0.5, 1 / 3],
    "shape_gradient": [1, 1],
    "interpolate": [0.5, 2],
    "is_inside": [1, 0],
    "num_faces": [6, 5],
    "side_num_points": [24, 18],
    "side_point_id": [7, 8],
    "side_position": [1, 0.5],
    "face_id": [6, 5],             # every face's value is 1
    "face_side": [6, 3],           # the shared face's normal points into the wedge
    "face_position": [24, 18],     # every corner's value is 1
    "face_orientation": [0, 1],
    "edge_id": [12, 9],
    "edge_sign": [8, 1],
    "face_corner": [7, 2],
    "face_num_points": [0, 2],
    "face_shape": [6, 3],
    "edge_corner": [1, 2 ** 0.5],
}


def _example(entry, tmp_path):
    path = tmp_path / f"example_{entry.name}.py"
    path.write_text("import tack\n\n\n" + entry.example, encoding="utf-8")
    return _load(path).example


@pytest.mark.parametrize("name", list(METHODS))
def test_each_example_gives_what_it_says(name, tmp_path):
    scope = METHODS[name].scope
    data = {"polylines": _polylines,
            "polyhedra, polygons and polylines": lambda: td.as_polyhedra(_mixed())}.get(
                scope, _mixed)()
    incidence = "faces" if '"faces"' in scope else ("edges" if '"edges"' in scope else ())
    extra = []
    if name in ("face_id", "face_side"):
        extra = [tack.ones((data.topology.faces().num_faces,))]
    elif name == "face_position":
        extra = [tack.ones((data.topology.faces().num_faces, 4))]
    elif name in ("edge_id", "edge_sign"):
        extra = [tack.ones((data.topology.edges().num_edges,))]
    out = tack.full((data.num_cells,), -99.0)
    td.for_each(_example(METHODS[name], tmp_path), data, "cells", *extra, out, incidence=incidence)
    np.testing.assert_allclose(out.numpy(), EXPECTED[name], rtol=1e-6)


@tack.kernel
def _inside(cells, points, tol, out):
    for c in cells:
        for p in range(len(points)):
            out[p] = 1 if cells.is_inside(points[p], tol) else 0


@pytest.mark.parametrize("mesh, inside", [
    ("line", lambda p: p[:, 0] <= 1),
    ("triangles", lambda p: p[:, 0] + p[:, 1] <= 1),
    ("image 2D", lambda p: p[:, :2].max(1) <= 1),
    ("tetrahedra", lambda p: p.sum(1) <= 1),
    ("image 3D", lambda p: p.max(1) <= 1),
    ("pyramid", lambda p: p.max(1) <= 1),
])
def test_is_inside_looks_at_the_shapes_own_coordinates(mesh, inside):
    points = np.random.default_rng(2).random((200, 3)).astype(np.float32) * 1.5
    out = tack.empty((200,), tack.i32)
    td.for_each(_inside, MESHES[mesh](), "cells", tack.array(points, tack.vec3()), 0.0, out)
    np.testing.assert_array_equal(out.numpy(), inside(points))
    edge = tack.array(np.array([[-0.01, 0, 0]], np.float32), tack.vec3())
    for tol, expected in ((0.0, 0), (0.02, 1)):
        td.for_each(_inside, MESHES[mesh](), "cells", edge, tol, out)
        assert out.numpy()[0] == expected


# ── Faces, edges, fields and nodes ──────────────────────────────────

#: Methods of a shape that a face or an edge has too; its page links to the cells' entries.
SHAPE = {"position", "geometry_jacobian", "parametric_center", "parametric_point",
         "shape_function", "shape_gradient", "interpolate", "is_inside"}

#: Methods of field and node views that only Tack's own algorithms call.
INTERNAL_FIELD = {
    "cell_point_value", "dofs_into", "face_point_value", "tet_parametric_gradient", "tet_value",
    "tet_value_from", "value_from", "world_gradient", "world_jet", "node_place", "node_steps",
}

#: As UNDECIDED, for field views.
UNDECIDED_FIELD = {"flatness", "parametric_hessian", "parametric_jet"}

SPACES = {
    "H1": lambda d: td.H1(d),
    "H1, order 2": lambda d: td.H1(d, order=2),
    "H1, order 3": lambda d: td.H1(d, order=3),
    "L2, order 1": lambda d: td.L2(d, order=1),
    "L2, order 2": lambda d: td.L2(d, order=2),
    "Constant": lambda d: td.Constant(d),
    "Values": lambda d: td.Values(d, "cells"),
    "HDiv": lambda d: td.HDiv(d),
    "HCurl": lambda d: td.HCurl(d),
}


def _check(view, documented, available, where):
    """Each documented method is there when it should be, with its arguments."""
    found = template_func_owners(type(view))
    for name, entry in documented.items():
        assert (name in found) == available(entry.scope), (name, where)
        if name in found:
            func, _, static = found[name]
            parameters = list(inspect.signature(func.func).parameters)
            assert len(parameters) - (not static) == len(entry.args), (name, where)
    return {n for n in found if not n.startswith("_")} - set(documented)


@pytest.mark.parametrize("mesh", list(MESHES))
@pytest.mark.parametrize("domain", ["faces", "edges"])
def test_a_face_or_edge_view_has_the_methods_its_page_says(mesh, domain):
    if mesh in ("line", "vertex", "image 1D") or (domain == "edges" and mesh in (
            "polyhedra", "polygons", "polylines")):
        pytest.skip(f"no {domain} to loop over")
    data = MESHES[mesh]()
    documented = {"faces": FACES, "edges": EDGES}[domain]
    checked = 0
    for group in data.launch_groups(domain):
        if not group.count:
            continue
        checked += 1
        view, shape = data.domain_view(domain, group), group.shape
        rest = _check(view, documented, lambda scope, shape=shape: {
            "every face": True, "every edge": True,
            "faces of polyhedra": shape is shapes.Polygon}[scope], (mesh, shape.__name__))
        if shape.REFERENCE:
            assert SHAPE <= rest and int(view.NUM_POINTS) == shape.NUM_POINTS
        unknown = rest - set(METHODS) - INTERNAL - UNDECIDED
        assert not unknown, (mesh, shape.__name__, sorted(unknown))
    assert checked


def _on_cells(space, shape):
    """What a field of this space offers on cells of this shape, by its page's words."""
    family = space.split(",")[0]
    basis = family in ("H1", "L2", "Constant")
    return {
        "``H1`` and ``L2`` fields on a shape, and ``Constant`` fields":
            basis and (shape.REFERENCE or family == "Constant"),
        "``H1``, ``L2`` and ``Constant`` fields": basis,
        "``H1``, ``L2`` and ``Constant`` fields on a shape": basis and shape.REFERENCE,
        "``Values`` fields": family == "Values",
        "``HDiv`` and ``HCurl`` fields": family in ("HDiv", "HCurl"),
        "``HDiv`` fields": family == "HDiv",
        "``HCurl`` fields": family == "HCurl",
    }


def _spaces_of(mesh):
    if mesh == "polyhedra":
        return ["H1", "Constant", "Values"]
    if mesh in ("image 3D", "tetrahedra"):
        return list(SPACES)
    return [s for s in SPACES if not s.startswith("H") or s.startswith("H1")]


@pytest.mark.parametrize("mesh", ["image 3D", "tetrahedra", "triangles", "mixed shapes",
                                  "polyhedra"])
def test_a_field_view_has_the_methods_its_page_says(mesh):
    for name in _spaces_of(mesh):
        data = MESHES[mesh]()
        space = SPACES[name](data)
        field = td.Field(space, tack.zeros((space.size,)))
        for group in data.launch_groups("cells", [field]):
            if not group.count:
                continue
            where = (mesh, name, group.shape.__name__)
            view = field.view(group)
            rest = _check(view, FIELD, _on_cells(name, group.shape).__getitem__, where)
            unknown = (rest - set(METHODS) - set(NODES) - INTERNAL - UNDECIDED
                       - INTERNAL_FIELD - UNDECIDED_FIELD)
            assert not unknown, (where, sorted(unknown))
            if "dof" in template_func_owners(type(view)):
                assert int(view.NODES) > 0, where


@tack.kernel
def _outside(cells, u, n, wrong):
    for c in cells:
        low, high = u.value_range(c)
        count = 0
        for i, j, k in tack.ndindex(n, n, n):
            pc = tack.vec3(float(i), float(j), float(k)) / float(n - 1)
            value = u.value(c, pc)
            if value < low - 1e-4 or value > high + 1e-4:
                count += 1
        wrong[cells.entity_id(c)] = count


@pytest.mark.parametrize("name", ["H1", "H1, order 2", "H1, order 3", "L2, order 2", "Constant"])
def test_value_range_holds_the_field_inside_the_cell(name):
    data = _pair()
    space = SPACES[name](data)
    values = np.random.default_rng(5).random(space.size).astype(np.float32)
    wrong = tack.full((data.num_cells,), -1, tack.i32)
    td.for_each(_outside, data, "cells", td.Field(space, tack.array(values)), 9, wrong)
    assert not wrong.numpy().any()


@pytest.mark.parametrize("name, nodes", [("H1", 8), ("H1, order 2", 27), ("H1, order 3", 64),
                                         ("L2, order 2", 27), ("Constant", 1)])
def test_nodes_is_the_number_of_stored_values_of_a_cell(name, nodes):
    data = td.uniform_grid((3, 3, 3))
    space = SPACES[name](data)
    field = td.Field(space, tack.zeros((space.size,)))
    group = next(g for g in data.launch_groups("cells", [field]) if g.count)
    assert int(field.view(group).NODES) == nodes


@pytest.mark.parametrize("name", ["H1", "H1, order 2", "L2, order 2", "Constant", "Values"])
def test_a_node_view_has_the_methods_its_page_says(name):
    data = MESHES["mixed shapes" if name != "H1, order 2" else "image 3D"]()
    own = not name.startswith("H1")
    for view in data.node_views(SPACES[name](data)):
        rest = _check(view, NODES, lambda scope: {
            "every space with nodes": True,
            "spaces whose nodes are each a cell's own": own}[scope], name)
        assert not {n for n in rest if n.startswith("node_")} - INTERNAL - INTERNAL_FIELD


#: The example's values on two unit cells side by side: x = 0 to 2, y and z = 0 to 1.
PAIR_FACES = {
    "num_points": [0] * 11, "corner_position": [1] * 11, "num_sides": [0] + [1] * 10,
    "side_cell": [0] * 10 + [2],
}


def _pair():
    return td.uniform_grid((3, 2, 2))


@pytest.mark.parametrize("name", list(FACES))
def test_each_face_example_gives_what_it_says(name, tmp_path):
    data = td.as_polyhedra(_pair()) if name == "point_position" else _pair()
    n = data.topology.faces().num_faces
    assert n == 11
    ids, first = tack.empty((n, 4), tack.i32), tack.empty((n, 2), tack.i32)
    td.for_each(_face_rows, data, "faces", ids)
    td.for_each(_face_sides, data, "faces", first)
    ids, sides = ids.numpy(), first.numpy()
    expected = dict(
        PAIR_FACES, entity_id=[4] * n, point_id=sorted(ids.max(1)),
        point_position=sorted(data.positions()[ids[:, 0], 2]), side_local=sorted(sides[:, 1]))
    extra = [tack.array([1.0, 3.0])] if name == "side_cell" else []
    out = tack.full((n,), -99.0)
    td.for_each(_example(FACES[name], tmp_path), data, "faces", *extra, out)
    np.testing.assert_allclose(sorted(out.numpy()), expected[name], rtol=1e-6)
    # side_local is the number by which the cell's own view knows the face.
    known = tack.full((data.num_cells, 6), -1, tack.i32)
    td.for_each(_cell_faces, data, "cells", known, incidence="faces")
    if name == "side_local":
        assert (known.numpy()[sides[:, 0], sides[:, 1]] == np.arange(n)).all()


@tack.kernel
def _face_sides(faces, rows):
    for f in faces:
        rows[faces.entity_id(f), 0] = faces.side_cell(f, 0)
        rows[faces.entity_id(f), 1] = faces.side_local(f, 0)


@tack.kernel
def _cell_faces(cells, known):
    for c in cells:
        for f in range(cells.num_faces(c)):
            known[cells.entity_id(c), f] = cells.face_id(c, f)


def test_the_edge_examples_give_what_they_say(tmp_path):
    data = td.uniform_grid((2, 2, 2), spacing=(1.0, 2.0, 3.0))
    ids = tack.arange(8, dtype=tack.f32)
    for name, extra, expected in (("entity_id", [], [1] * 12),
                                  ("point_id", [ids], [1] * 4 + [2] * 4 + [4] * 4),
                                  ("corner_position", [], [1] * 4 + [2] * 4 + [3] * 4)):
        out = tack.full((12,), -99.0)
        td.for_each(_example(EDGES[name], tmp_path), data, "edges", *extra, out)
        np.testing.assert_allclose(sorted(out.numpy()), expected, rtol=1e-6, err_msg=name)
    assert len(EDGES) == 3


@tack.kernel
def _fill(nodes, values):
    for i in nodes:
        for j in range(nodes.node_count(i)):
            x = nodes.node_position(i, j)
            values[nodes.node_dof(i, j)] = x[0] + 2.0 * x[1]


@pytest.mark.parametrize("name", ["value", "corner_value", "parametric_gradient", "dof",
                                  "dof_index", "node_parametric", "value_range"])
@pytest.mark.parametrize("space", ["H1", "H1, order 2", "L2, order 1", "Constant"])
def test_each_field_example_gives_what_it_says(name, space, tmp_path):
    data = _pair()
    made = SPACES[space](data)
    values = tack.empty((made.size,))
    td.for_each(_fill, data, made, values)                     # x + 2 y: 1.5, 2.5 at centres
    out = tack.zeros((made.size if name == "dof_index" else data.num_cells,))
    td.for_each(_example(FIELD[name], tmp_path), data, "cells", td.Field(made, values), out)
    flat = space == "Constant"
    count = {"H1": 8, "H1, order 2": 27, "L2, order 1": 8, "Constant": 1}[space]
    if name == "dof_index":
        assert out.numpy().sum() == 2 * count
        assert out.numpy().max() == (2 if space.startswith("H1") else 1)
        return
    expected = {"value": [1.5, 2.5], "corner_value": [1.5, 2.5] if flat else [3, 4],
                "parametric_gradient": [0, 0] if flat else [1, 1], "dof": [1.5, 2.5],
                "node_parametric": [count / 2] * 2,
                "value_range": [0, 0] if flat else [1, 1]}[name]
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5)


def test_the_examples_of_values_and_vector_fields(tmp_path):
    data = _pair()
    out = tack.empty((2,))
    td.for_each(_example(FIELD["at"], tmp_path), data, "cells",
                td.Field(td.Values(data, "cells"), tack.array([1.0, 3.0])), out)
    assert out.numpy().tolist() == [2, 6]
    hdiv, hcurl = td.HDiv(data), td.HCurl(data)
    for name, space in (("parametric_value", hdiv), ("parametric_value", hcurl),
                        ("parametric_divergence", hdiv), ("parametric_curl", hcurl)):
        rng = np.random.default_rng(3)
        field = td.Field(space, tack.array(rng.random(space.size).astype(np.float32)))
        out, world = tack.empty((2,)), tack.empty((2,))
        td.for_each(_example(FIELD[name], tmp_path), data, "cells", field, out)
        kernel = {"parametric_divergence": _divergence, "parametric_curl": _curl}.get(
            name, _hdiv if space is hdiv else _hcurl)
        td.for_each(kernel, data, "cells", field, world)       # the same on a unit cell
        np.testing.assert_allclose(out.numpy(), world.numpy(), rtol=1e-5, err_msg=name)


@tack.kernel
def _hdiv(cells, u, out):
    for c in cells:
        out[cells.entity_id(c)] = td.hdiv_value(cells, u, c, cells.parametric_center())[0]


@tack.kernel
def _hcurl(cells, u, out):
    for c in cells:
        out[cells.entity_id(c)] = td.hcurl_value(cells, u, c, cells.parametric_center())[0]


@tack.kernel
def _divergence(cells, u, out):
    for c in cells:
        out[cells.entity_id(c)] = td.hdiv_div(cells, u, c, cells.parametric_center())


@tack.kernel
def _curl(cells, u, out):
    for c in cells:
        out[cells.entity_id(c)] = td.hcurl_curl(cells, u, c, cells.parametric_center()).norm()


def test_the_examples_of_side_traces(tmp_path):
    from tack.dataset.algorithms.project import project
    data = _pair()
    cells = td.Field(td.Constant(data), tack.array([1.0, 3.0]))
    traces = project(data, cells, td.SideTraces(data))
    group = next(g for g in data.launch_groups("faces", [traces]) if g.count)
    _check(traces.view(group), SIDE_TRACES, lambda scope: True, "SideTraces")
    for name, expected in (("trace", [0] * 10 + [2]), ("value", [1] * 6 + [3] * 5)):
        out = tack.empty((11,))
        td.for_each(_example(SIDE_TRACES[name], tmp_path), data, "faces", traces, out)
        np.testing.assert_allclose(sorted(out.numpy()), expected, rtol=1e-6, err_msg=name)


@pytest.mark.parametrize("name", list(NODES))
def test_each_node_example_gives_what_it_says(name, tmp_path):
    data = _pair()
    space = td.L2(data, order=1) if name == "node_parametric_point" else td.H1(data)
    out = tack.zeros((space.size,))
    td.for_each(_example(NODES[name], tmp_path), data, space, out)
    expected = {"node_count": [1] * 12, "node_dof": [1] * 12,
                "node_position": data.positions()[:, 2], "entity_id": np.arange(12),
                "node_parametric_point": [0] * 8 + [1] * 8}[name]
    got = out.numpy()
    np.testing.assert_allclose(sorted(got) if space.size == 16 else got, expected)


@pytest.mark.parametrize("name", ["H1, order 2", "L2, order 1", "Constant"])
def test_a_kernel_over_faces_refuses_other_fields(name, tmp_path):
    data = _pair()
    space = SPACES[name](data)
    field = td.Field(space, tack.zeros((space.size,)))
    with pytest.raises((TypeError, NotImplementedError)):
        td.for_each(_example(SIDE_TRACES["value"], tmp_path), data, "faces", field,
                    tack.empty((11,)))


# ── What the entries claim beyond their examples ────────────────────

@tack.kernel
def _face_rows(faces, rows):
    for f in faces:
        for j in range(faces.num_points(f)):
            rows[faces.entity_id(f), j] = faces.point_id(f, j)


@tack.kernel
def _wrong_places(cells, rows, wrong):
    for c in cells:
        count = 0
        for f in range(cells.NUM_FACES):
            for k in range(cells.face_num_points(f)):
                at = cells.face_position(c, f, k)
                if rows[cells.face_id(c, f), at] != cells.point_id(c, cells.face_corner(f, k)):
                    count += 1
        wrong[cells.entity_id(c)] = count


@pytest.mark.parametrize("mesh", ["image 3D", "image 2D", "mixed shapes", "tetrahedra"])
def test_face_position_finds_the_point_in_the_faces_own_order(mesh):
    _check_face_positions(MESHES[mesh]())


def test_face_position_on_an_image_of_quads(backend):
    # A branch these faces never take made Intel's compiler get this kernel wrong.
    _check_face_positions(td.uniform_grid((9, 7)))


def _check_face_positions(data):
    rows = tack.full((data.topology.faces().num_faces, 4), -1, tack.i32)
    td.for_each(_face_rows, data, "faces", rows)
    wrong = tack.full((data.num_cells,), -1, tack.i32)
    td.for_each(_wrong_places, data, "cells", rows, wrong, incidence="faces")
    assert not wrong.numpy().any()
