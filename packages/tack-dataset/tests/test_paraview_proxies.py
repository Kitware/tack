# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""``tack.interop.paraview``: the proxies' XML, and the proxies driven as ParaView
drives them -- every property's command called with its default, then the
values set -- against the wrappers given the same values. Nothing here needs
ParaView; loading them in ParaView is checked by hand (pvpython, against
ParaView's own filters)."""

from xml.dom.minidom import parseString

import numpy as np
import pytest

import tack
import tack.dataset as td

vtk = pytest.importorskip("vtkmodules.all")
from tack.interop import paraview as pv
from tack.interop.paraview import _generate
from tack.interop.vtk import algorithms as ta

#: Every test but the one running each proxy (compiling most of tack.dataset's
#: kernels) is in the quick tier.
quick = pytest.mark.quick

#: Commands every proxy has from VTK's algorithm, not from the generator.
_VTK_COMMANDS = {"SetInputConnection", "SetInputArrayToProcess"}


@pytest.fixture(autouse=True)
def cpu():
    tack.set_default_device("cpu")
    yield
    tack.set_default_device("cpu")


def _wavelet():
    """The wavelet, with a vector, a 9-component and two particle fields beside RTData."""
    source = vtk.vtkRTAnalyticSource(whole_extent=(-8, 8, -8, 8, -8, 8))
    source.Update()
    image = source.GetOutput()
    points = np.array([image.GetPoint(i) for i in range(image.number_of_points)])
    n = len(points)
    image.point_data["v"] = vtk.vtkFloatArray(
        np.c_[points[:, 1], -points[:, 0], 0.1 * points[:, 2]].astype(np.float32))
    image.point_data["g9"] = vtk.vtkFloatArray(
        np.tile(np.eye(3).ravel(), (n, 1)).astype(np.float32))
    image.point_data["h"] = vtk.vtkFloatArray(np.full(n, 1.5, np.float32))
    image.point_data["mass"] = vtk.vtkFloatArray(np.ones(n, np.float32))
    return image


def _surface(image):
    return vtk.vtkDataSetSurfaceFilter()(image)


def _lines(image):
    return vtk.vtkFeatureEdges()(_surface(image))


def _points(image):
    """The image's points as vertices, with its point fields."""
    n = image.number_of_points
    cloud = vtk.vtkPolyData()
    cloud.points = vtk.vtkPoints(
        data=np.array([image.GetPoint(i) for i in range(n)], np.float64))
    cloud.verts = vtk.vtkCellArray(offsets=np.arange(n + 1, dtype=np.int64),
                                   connectivity=np.arange(n, dtype=np.int64))
    for name in image.point_data.keys():
        cloud.GetPointData().AddArray(image.GetPointData().GetArray(name))
    return cloud


def _proxy_element(cls):
    return parseString(cls._pvsm_proxy_xml).getElementsByTagName("SourceProxy")[0]


def _properties(cls):
    """The proxy's property elements, in order (not the ones in groups)."""
    return [node for node in _proxy_element(cls).childNodes
            if node.nodeType == node.ELEMENT_NODE and node.tagName.endswith("Property")]


def _as_paraview(cls, data):
    """A proxy of ``cls`` on ``data`` with every property at its default, set as
    ParaView sets it: a field to the first array of its width (an optional one to
    none), a repeated property to none, an empty string as None; an information-only
    one is read by ParaView, never set. A proxy property is left for the test."""
    algorithm = cls()
    algorithm.SetInputDataObject(0, data)
    domains = {d.getAttribute("name"): d
               for d in _proxy_element(cls).getElementsByTagName("InputArrayDomain")}
    for prop in _properties(cls):
        command = prop.getAttribute("command")
        if prop.tagName in ("InputProperty", "ProxyProperty") or prop.getAttribute(
                "repeat_command") or prop.getAttribute("information_only") == "1":
            continue
        if command == "SetInputArrayToProcess":
            index = int(prop.getAttribute("default_values").split(";")[0])
            width = domains[f"input_array_{index}"].getAttribute("number_of_components")
            none = prop.getElementsByTagName("ArrayListDomain")[0].getAttribute("none_string")
            algorithm.SetInputArrayToProcess(index, 0, 0, 0, none or {"3": "v", "9": "g9"}.get(
                width, "RTData"))
            continue
        values = prop.getAttribute("default_values")
        if prop.tagName == "StringVectorProperty":
            getattr(algorithm, command)(values or None)
            continue
        convert = {"IntVectorProperty": int, "DoubleVectorProperty": float}[prop.tagName]
        getattr(algorithm, command)(*[convert(v) for v in values.split()])
    return algorithm


def _run(algorithm):
    assert algorithm.Update(), algorithm.error
    assert algorithm.error is None, algorithm.error
    return algorithm.GetOutputDataObject(0)


def _with_input(algorithm, data):
    algorithm.SetInputDataObject(0, data)
    return algorithm


def _plane(origin=(0, 0, 0), normal=(1, 0, 0)):
    return vtk.vtkPlane(origin=origin, normal=normal)


@quick
def test_every_panel_makes_a_proxy():
    assert set(pv.__all__) == {f"Tack{name}" for name in pv._panels.PANELS}
    for name in pv.__all__:
        cls = getattr(pv, name)
        assert issubclass(cls, ta.TackAlgorithm)
        assert cls.__module__ == "tack.interop.paraview"


@quick
def test_every_wrapper_has_a_proxy_but_those_named():
    """A new wrapper needs a panel, or a place on this list with the reason."""
    wrappers = {name for name in ta.__all__
                if isinstance(getattr(ta, name), type)
                and issubclass(getattr(ta, name), ta.TackAlgorithm)
                and getattr(ta, name) is not ta.TackAlgorithm}
    without = {"Interpolate",   # its function is a @tack.func
               "Composite",     # its fields are in order, which a list cannot say
               "SlicePlane"}    # Slice with a Plane
    assert wrappers - set(pv._panels.PANELS) == without


@quick
@pytest.mark.parametrize("name", pv.__all__)
def test_the_xml_names_what_the_class_has(name):
    """The XML parses; the class it names is this one; every command and every
    property a group or a domain names exists; names are unique."""
    cls = getattr(pv, name)
    proxy = _proxy_element(cls)
    assert proxy.getAttribute("class") == f"tack.interop.paraview.{name}"
    assert proxy.getAttribute("si_class") == "vtkSIPythonSourceProxy"
    properties = _properties(cls)
    names = [p.getAttribute("name") for p in properties]
    assert len(names) == len(set(names))
    for prop in properties:
        for attribute in ("command", "set_number_command"):
            command = prop.getAttribute(attribute)
            if command and command not in _VTK_COMMANDS:
                assert callable(getattr(cls, command, None)), (name, command)
    for node in proxy.getElementsByTagName("Property"):
        # A group's member, or a domain's required property.
        assert node.getAttribute("name") in names, (name, node.getAttribute("name"))
    for node in proxy.getElementsByTagName("PropertyWidgetDecorator"):
        if node.getAttribute("property"):
            assert node.getAttribute("property") in names, (name, node.toxml())
    hints = proxy.getElementsByTagName("ShowInMenu")
    assert [h.getAttribute("category") for h in hints] == ["Tack"]


#: The input each proxy runs on at its defaults, where not the wavelet.
_INPUTS = {"SurfaceNormals": _surface, "FeatureEdges": _surface, "Triangulate": _surface,
           "AsPolygons": _surface, "EdgeLengths": _surface, "FaceCenters": _surface,
           "FaceGeometry": _surface, "MergePoints": _surface, "Tubes": _lines,
           "GhostPoints": _points, "ConnectedComponents": _points, "Outliers": _points,
           "PointNormals": _points, "VoxelDownsample": _points, "SphDensity": _points,
           "Deposit": _points, "Glyphs": _points}

#: What a proxy needs set beyond its defaults: an implicit function, a transform, a
#: field of the right kind, a box.
_SETUP = {
    "Clip": lambda a: a.SetClipFunction(_plane()),
    "Slice": lambda a: a.SetCutFunction(_plane()),
    "ExtractGeometry": lambda a: a.SetImplicitFunction(_plane()),
    "ExtractPoints": lambda a: a.SetImplicitFunction(_plane()),
    "ImplicitValues": lambda a: a.SetImplicitFunction(vtk.vtkSphere(radius=4.0)),
    "Transform": lambda a: a.SetTransform(vtk.vtkTransform()),
    "ExtractExtent": lambda a: a.SetVOI(0, 4, 0, 4, 0, 4),
    "Voxelize": lambda a: a.SetSamplingDimensions(9, 9, 9),
    "Deposit": lambda a: a.SetSamplingDimensions(9, 9, 9),
    "Magnitude": lambda a: a.SetInputArrayToProcess(0, 0, 0, 0, "v"),
    "Dot": lambda a: (a.SetInputArrayToProcess(0, 0, 0, 0, "v"),
                      a.SetInputArrayToProcess(1, 0, 0, 0, "v")),
}

#: Proxies this test does not run: a second input, time steps, an AMR hierarchy, an
#: input of a kind the wavelet is not (a unit, polyhedra, a cell set, halos).
_NOT_RUN = {"Probe", "SphInterpolate", "Streamlines", "Advect", "Advection", "Pathlines",
            "Streaklines", "RunningStatistics", "TimeDerivative", "AverageDown",
            "DualGrid", "HaloCatalog", "Convert", "CheckWinding", "ExtractCells",
            "Contour"}


@pytest.mark.parametrize("name", [n for n in pv.__all__ if n[4:] not in _NOT_RUN])
def test_runs_at_paraviews_defaults(name):
    """Every proxy, its properties at their defaults as ParaView sets them, runs on
    an input of its kind (Contour has no values by default: its own test)."""
    short = name[4:]
    algorithm = _as_paraview(getattr(pv, name), _INPUTS.get(short, lambda i: i)(_wavelet()))
    _SETUP.get(short, lambda a: None)(algorithm)
    out = _run(algorithm)
    assert out is not None


@quick
def test_a_device_named_on_the_panel_is_the_filters_device(monkeypatch):
    algorithm = pv.TackShrink()
    assert algorithm.device is None
    # Saved device IDs must work on servers with different sets of backends.
    for backends in (("cpu", "metal"), ("cpu", "cuda", "hip", "metal")):
        monkeypatch.setattr(_generate, "DEVICES", ("(input's)", *backends))
        entries = parseString(_generate._device_xml()).getElementsByTagName("Entry")
        menu = {e.getAttribute("text"): int(e.getAttribute("value")) for e in entries}
        assert menu["metal"] == 4
        algorithm.SetDeviceIndex(menu["metal"])
        assert algorithm.device == "metal"
    algorithm.SetDeviceIndex(0)
    assert algorithm.device is None


@quick
def test_contour_values_as_paraview_sets_them():
    image = _wavelet()
    algorithm = _as_paraview(pv.TackContour, image)
    assert _run(algorithm).GetNumberOfCells() == 0      # no values, no surface
    algorithm.SetNumberOfContours(2)
    algorithm.SetValue(0, 120.0)
    algorithm.SetValue(1, 200.0)
    out = _run(algorithm)
    expected = _run(_with_input(ta.Contour(field="RTData", value=(120.0, 200.0)), image))
    assert out.GetNumberOfCells() == expected.GetNumberOfCells() > 0
    # ParaView's default: an image's points as floats.
    assert out.GetPoints().GetDataType() == vtk.VTK_FLOAT
    algorithm.SetOutputPointsPrecision(1)
    assert _run(algorithm).GetPoints().GetDataType() == vtk.VTK_DOUBLE


@quick
def test_clip_by_a_function_ignores_the_value_paraview_fills_in():
    image = _wavelet()
    algorithm = _as_paraview(pv.TackClip, image)
    algorithm.SetClipFunction(_plane())
    algorithm.SetValue(157.0)       # what the range domain fills in, once it can
    out = _run(algorithm)
    expected = _run(_with_input(ta.Clip(by=td.Plane((0, 0, 0), (1, 0, 0)), inside=True),
                                image))
    assert out.GetNumberOfCells() == expected.GetNumberOfCells() > 0
    assert out.GetBounds()[1] == 0.0
    algorithm.SetClipFunction(None)     # Scalar, a null proxy
    algorithm.SetValue(150.0)
    by_field = _run(algorithm)
    expected = _run(_with_input(ta.Clip(by="RTData", value=150.0, inside=True), image))
    assert by_field.GetNumberOfCells() == expected.GetNumberOfCells() > 0


@quick
def test_a_function_changed_in_place_runs_the_filter_again():
    """ParaView sets the plane's origin on the plane: the filter watches it."""
    image = _wavelet()
    algorithm = _as_paraview(pv.TackSlice, image)
    plane = _plane()
    algorithm.SetCutFunction(plane)
    assert _run(algorithm).GetBounds()[0:2] == (0.0, 0.0)
    plane.SetOrigin(2.5, 0, 0)
    assert _run(algorithm).GetBounds()[0:2] == (2.5, 2.5)
    # A function replaced is no longer watched.
    algorithm.SetCutFunction(_plane((1, 0, 0)))
    before = algorithm.GetMTime()
    plane.SetOrigin(3.5, 0, 0)
    assert algorithm.GetMTime() == before


@quick
def test_slice_offsets_as_paraview_sets_them():
    image = _wavelet()
    algorithm = _as_paraview(pv.TackSlice, image)
    algorithm.SetCutFunction(_plane())
    algorithm.SetNumberOfContours(3)
    for i, offset in enumerate((-2.0, 0.0, 2.0)):
        algorithm.SetValue(i, offset)
    out = _run(algorithm)
    expected = _run(_with_input(ta.Slice(function=td.Plane((0, 0, 0), (1, 0, 0)),
                                         value=(-2.0, 0.0, 2.0)), image))
    assert out.GetNumberOfCells() == expected.GetNumberOfCells() > 0


class _ParaViewBox(vtk.vtkBox):
    """A ``vtkBox`` the conversion takes for ParaView's ``vtkPVBox``."""

    def GetClassName(self):
        return "vtkPVBox"


class _ParaViewCylinder(vtk.vtkCylinder):
    def GetClassName(self):
        return "vtkPVCylinder"


def _turned_cylinder(center, radius, scale=1.0):
    """A cylinder along x through ``center``, as ``vtkPVCylinder`` makes one: VTK's
    along y, turned about its center by a transform from world to its space."""
    cylinder = _ParaViewCylinder()
    cylinder.SetCenter(*center)
    cylinder.SetRadius(radius)
    turn = vtk.vtkTransform()
    turn.Translate(*center)
    turn.RotateWXYZ(-90, 0, 0, 1)
    turn.Scale(scale, 1, 1)
    turn.Translate(*[-c for c in center])
    turn.Inverse()
    cylinder.SetTransform(turn)
    return cylinder


def _placed_box(rotation=None):
    """A unit box placed as ``vtkPVBox`` places it: scaled, (turned,) moved, the
    transform from world to the box's space."""
    box = _ParaViewBox()
    box.SetBounds(0, 1, 0, 1, 0, 1)
    place = vtk.vtkTransform()
    place.Translate(-2, -1, 0)
    if rotation:
        place.RotateWXYZ(*rotation)
    place.Scale(4, 3, 2)
    place.Inverse()
    box.SetTransform(place)
    return box


def _vtk_box(rotation=None):
    """``_placed_box`` as VTK's own ``vtkBox``."""
    paraviews = _placed_box(rotation)
    box = vtk.vtkBox()
    box.SetBounds(paraviews.GetBounds())
    box.SetTransform(paraviews.GetTransform())
    return box


@quick
def test_paraviews_box_and_cylinder_as_tacks():
    """ParaView's vtkPVBox and vtkPVCylinder reach a Python algorithm as VTK's vtkBox
    and vtkCylinder, named as their own classes: the wrappers take them as those."""
    image = _wavelet()
    by_paraview = _run(_with_input(ta.ExtractGeometry(function=_placed_box()), image))
    by_tack = _run(_with_input(ta.ExtractGeometry(function=td.Box((-2, -1, 0), (2, 2, 2))),
                               image))
    assert by_paraview.GetNumberOfCells() == by_tack.GetNumberOfCells() > 0
    # Turned, as VTK's box with the same transform.
    turned = _run(_with_input(ta.ExtractGeometry(function=_placed_box((30, 0, 0, 1))), image))
    by_vtk = _run(_with_input(ta.ExtractGeometry(function=_vtk_box((30, 0, 0, 1))), image))
    assert turned.GetNumberOfCells() == by_vtk.GetNumberOfCells() > 0
    assert turned.GetNumberOfCells() != by_paraview.GetNumberOfCells()
    cylinder = _turned_cylinder((1, 2, 0), 3.0)
    by_paraview = _run(_with_input(ta.ExtractGeometry(function=cylinder), image))
    by_tack = _run(_with_input(ta.ExtractGeometry(
        function=td.Cylinder((1, 2, 0), (1, 0, 0), 3.0)), image))
    assert by_paraview.GetNumberOfCells() == by_tack.GetNumberOfCells() > 0


@quick
def test_an_optional_field_left_at_none_is_none():
    cloud = _points(_wavelet())
    algorithm = _as_paraview(pv.TackGlyphs, cloud)
    # Only an optional slot interprets the menu's "None" entry.
    algorithm.SetInputArrayToProcess(0, 0, 0, 0, "None")
    assert algorithm._input_array(0) == ("None", "points")
    algorithm.SetInputArrayToProcess(0, 0, 0, 0, "v")
    unscaled = _run(_with_input(ta.Glyphs(vectors="v"), cloud))
    assert _run(algorithm).GetNumberOfPoints() == unscaled.GetNumberOfPoints()
    np.testing.assert_allclose(_run(algorithm).GetBounds(), unscaled.GetBounds())
    algorithm.SetInputArrayToProcess(1, 0, 0, 0, "h")
    scaled = _run(_with_input(ta.Glyphs(vectors="v", scale_by="h"), cloud))
    np.testing.assert_allclose(_run(algorithm).GetBounds(), scaled.GetBounds())


@quick
def test_zero_leaves_an_optional_number_to_the_function():
    algorithm = pv.TackConnectedComponents()
    algorithm.SetRadius(0.0)
    assert algorithm.radius is None
    algorithm.SetRadius(1.5)
    assert algorithm.radius == 1.5
    algorithm.SetMinSize(0)
    assert algorithm.min_size is None


@quick
def test_an_empty_string_is_none():
    algorithm = pv.TackProject()
    algorithm.SetResultArrayName(None)      # ParaView's empty string
    assert algorithm.name is None
    algorithm.SetResultArrayName("p")
    assert algorithm.name == "p"


@quick
def test_deposit_onto_the_inputs_bounds():
    """The sampling grid over the input's bounds, as Resample To Image makes it."""
    cloud = _points(_wavelet())
    algorithm = _as_paraview(pv.TackDeposit, cloud)
    algorithm.SetSamplingDimensions(9, 9, 9)
    out = _run(algorithm)
    grid = vtk.vtkImageData(origin=(-8, -8, -8), spacing=(2, 2, 2), dimensions=(9, 9, 9))
    expected = _run(_with_input(ta.Deposit(grid=grid), cloud))
    assert out.GetDimensions() == (9, 9, 9)
    np.testing.assert_array_equal(np.asarray(out.cell_data["deposit"]),
                                  np.asarray(expected.cell_data["deposit"]))
    algorithm.SetUseInputBounds(0)
    algorithm.SetSamplingBounds(0, 8, 0, 8, 0, 8)
    assert _run(algorithm).GetBounds() == (0, 8, 0, 8, 0, 8)


@pytest.mark.parametrize("method, lower, upper", [
    (0, 100.0, 200.0), (1, float("-inf"), 100.0), (2, 200.0, float("inf"))])
@quick
def test_threshold_methods(method, lower, upper):
    image = _wavelet()
    algorithm = _as_paraview(pv.TackThreshold, image)
    algorithm.SetLowerThreshold(100.0)
    algorithm.SetUpperThreshold(200.0)
    algorithm.SetThresholdMethod(method)
    expected = _run(_with_input(ta.Threshold(field="RTData", lower=lower, upper=upper),
                                image))
    assert _run(algorithm).GetNumberOfCells() == expected.GetNumberOfCells() > 0


@quick
def test_a_required_parameter_needs_a_property():
    with pytest.raises(TypeError, match="Streamlines.seeds is required"):
        _generate.proxy("TackBroken", ta.Streamlines, _generate.Panel())


@quick
def test_a_default_without_a_kind_needs_a_panel():
    class Odd(ta.Shrink):
        factor = ta.Parameter({"a": 1}, "a default no property takes")

    with pytest.raises(TypeError, match="Odd.factor"):
        _generate.proxy("TackOdd", Odd, _generate.Panel())


@quick
def test_slice_offsets_default_to_zero_given_bounds():
    # As ParaView's Slice: offsets range about 0 by the bounds' magnitude, so their
    # default is 0 once ParaView knows the input's bounds (a bounds domain in its
    # default mode gave the middle of the x bounds, and the slice missed the data).
    values = [p for p in _properties(pv.TackSlice) if p.getAttribute("name") == "ContourValues"]
    domain = values[0].getElementsByTagName("BoundsDomain")[0]
    assert domain.getAttribute("mode") == "magnitude"


@quick
@pytest.mark.parametrize("name", ["TackStreamlines", "TackAdvect", "TackPathlines"])
def test_seeds_are_chosen_from_paraviews_seed_sources(name):
    # As Stream Tracer's "Seed Type": a point cloud or a line about the input, made
    # with the filter, so the panel shows the seeds (an optional plain port does not).
    seeds = [p for p in _properties(getattr(pv, name)) if p.getAttribute("name") == "Seeds"]
    assert seeds[0].tagName == "InputProperty"
    assert seeds[0].getAttribute("label") == "Seed Type"
    assert seeds[0].getAttribute("port_index") == "1"
    groups = seeds[0].getElementsByTagName("ProxyListDomain")[0].getElementsByTagName("Group")
    assert [g.getAttribute("name") for g in groups] == ["seed_sources"]


@quick
def test_describe_gives_the_panel_without_paraview():
    # Another application's panel: menus with their labels and values, the field
    # parameters, the devices; nothing for what the panel shows by XML of its own.
    described = pv.describe(ta.Streamlines)
    assert described["field"].kind == "field"
    assert described["integrator"].kind == "enum"
    assert ("Runge-Kutta 4", "rk4") in described["integrator"].choices
    assert described["device"].choices[0] == ("(input's)", None)
    assert ("cpu", "cpu") in described["device"].choices
    sliced = pv.describe(ta.Slice)
    assert list(sliced)[:2] == ["function", "value"] and list(sliced)[-1] == "device"
    assert sliced["function"].kind == "proxy" and sliced["function"].label == "Slice Type"
    assert [name for _, name in sliced["function"].proxies] == [
        "Plane", "Box", "Sphere", "Cylinder"]
    assert sliced["value"].repeat and sliced["value"].range == ("bounds", "magnitude")
    assert sliced["value"].default == (0.0,)
    assert pv.describe(ta.Contour)["value"].default == ()
    assert sliced["fields"].default is None
    assert sliced["subdivision"].default == ta.Slice.subdivision.default
    assert sliced["fields"].kind == "fields" and not sliced["fields"].advanced
    assert sliced["subdivision"].kind == "int" and sliced["subdivision"].advanced
    # From td.slice's docstring, its Parameters section.
    assert sliced["subdivision"].doc == ("The lattice steps a curved cell is cut into, as "
                                         "contour takes it.")
    assert pv.describe(ta.Clip)["value"].range == ("field", "by")
    assert pv.describe(ta.Streamlines)["seeds"].hidden       # a port's


@quick
def test_a_parameters_own_choices_make_a_menu():
    class Around(ta.TackAlgorithm):
        FUNCTION = None
        around = ta.Parameter("cylinder", "the outside", choices=("box", "cylinder"))
        fit = ta.Parameter("tight", "how", choices=(("Tight fit", "tight"), ("Loose", "loose")))

    described = pv.describe(Around)
    assert described["around"].kind == "enum"
    assert described["around"].choices == (("Box", "box"), ("Cylinder", "cylinder"))
    assert described["fit"].choices == (("Tight fit", "tight"), ("Loose", "loose"))


@quick
def test_describe_marks_what_it_cannot_say_advanced():
    class Cut(ta.TackAlgorithm):
        FUNCTION = None
        origin = ta.Parameter([0.0, 0.0, 0.0], "a list: no property inferred")
        around = ta.Parameter("box", "the outside", choices=("box", "cylinder"))

    described = pv.describe(Cut)
    assert described["origin"].kind == "any" and described["origin"].advanced
    assert described["around"].kind == "enum" and not described["around"].advanced


@quick
def test_describe_hides_what_only_a_hierarchy_given_whole_takes():
    # The wrappers run an AMR hierarchy box by box, so one level, each cell's level
    # and each box's surface never apply; Subdivide's level is its subdivision's.
    contour = pv.describe(ta.Contour)
    assert contour["level"].hidden and contour["level_field"].hidden
    assert pv.describe(ta.ExtractSurface)["each_box"].hidden
    level = pv.describe(ta.Subdivide)["level"]
    assert not level.hidden and level.kind == "int"
    names = [p.getAttribute("name") for p in _properties(pv.TackContour)]
    assert "LevelField" not in names and "Level" not in names


@quick
def test_dual_grid_takes_a_hierarchy():
    domain = _proxy_element(pv.TackDualGrid).getElementsByTagName("DataTypeDomain")[0]
    assert [d.getAttribute("value") for d in domain.getElementsByTagName("DataType")] == [
        "vtkOverlappingAMR", "vtkNonOverlappingAMR"]


@quick
def test_the_proxys_documentation_is_the_wrappers_description():
    """The wrapper's summary and description, not its Parameters section."""
    doc = _proxy_element(pv.TackClip).getElementsByTagName("Documentation")[0]
    assert doc.getAttribute("short_help") == "Runs td.clip in a VTK pipeline."
    assert "Parameters" not in doc.firstChild.data
