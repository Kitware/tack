# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""ParaView proxies made from ``tack.interop.vtk.algorithms``' wrappers.

A proxy is a subclass of a wrapper with a setter for each property and its
ServerManager XML as ``_pvsm_proxy_xml``, which ParaView's Python plugin loader
collects from the plugin module's namespace (``get_plugin_xmls``). Its class is
named in the XML by its module, ``tack.interop.paraview``, which every process
running the filter imports. Nothing here imports ParaView.

A property is inferred from the wrapper's parameter: its default's type gives its
kind (a bool a check box, an int or a float a number, a tuple of numbers that
many), a field parameter (``FIELDS``) an array menu. A ``Panel`` gives what the
parameters cannot: ParaView's names, labels and widgets, choices, parameters
hidden, properties of its own (with the methods they call, in a mixin).

A property may also hold a ParaView proxy (``proxies``): an implicit function
(Plane, Box, Sphere, Cylinder, with their widgets) or a transform. The filter
watches the object it is given, since ParaView changes it in place; the wrappers
convert ParaView's own functions (``vtkPVBox``, ``vtkPVCylinder``) as VTK's.
"""

import importlib.util
import inspect
import re
import weakref
from dataclasses import dataclass, field, replace
from xml.sax.saxutils import escape, quoteattr

from tack.interop.vtk.algorithms import Parameter

#: The module ParaView imports a proxy's class from.
MODULE = "tack.interop.paraview"

#: Parameters no panel shows unless it says so: the fields a filter carries
#: (every one by default) and what only higher-order cells use.
HIDDEN = frozenset({"fields", "subdivision", "tolerance", "exact"})

#: Parameters of what only an ``AMRDataSet`` given whole uses (one level, each
#: output cell's level, each box's surface): the wrappers run a hierarchy box by
#: box, so neither a proxy nor ``describe`` shows them unless a panel says so.
AMR_ONLY = frozenset({"level", "level_field", "each_box"})

_UNSET = object()

#: The entry of an optional field's menu that chooses no field.
NO_FIELD = "None"

#: ParaView's implicit functions a filter offers, by default.
FUNCTIONS = ("Plane", "Box", "Sphere", "Cylinder")


@dataclass
class Property:
    """A property of a panel, setting a wrapper's parameter.

    Anything left ``None`` is inferred from the parameter. ``describe`` gives
    these, completed; a panel (``Panel.properties``) gives them as far as the
    parameter cannot say. The fields are documented where they are declared.
    """

    #: ParaView's name for it, by default the parameter's in CamelCase.
    name: str = None
    label: str = None
    #: ``"bool"``, ``"int"``, ``"double"``, ``"string"``, ``"enum"`` or ``"field"``.
    kind: str = None
    #: The number of elements (a point is 3).
    count: int = None
    default: object = _UNSET
    #: An enumeration's entries: ``(text, value the parameter takes)``.
    choices: tuple = ()
    advanced: bool = False
    doc: str = None
    #: XML put inside the property: domains, hints.
    domain: str = ""
    #: The label of the property group it goes in.
    group: str = None
    #: A field's: ``"point"`` or ``"cell"`` where it must be one, and its number of
    #: components where it must have so many; ``optional`` adds an entry for none.
    attribute: str = None
    components: int = None
    optional: bool = False
    #: A number that means the parameter's ``None`` (what the function works out).
    unset: object = None
    #: A proxy property's proxies, ``(group, name)``: the object ParaView makes of
    #: the one chosen is the parameter's value.
    proxies: tuple = ()
    #: ParaView's ``panel_widget``: the widget it is edited with.
    widget: str = None
    #: Facts ``describe`` gives another application (a ParaView panel says them in its
    #: XML): ``hidden``, a parameter the panel does not show (a port's, as the seeds);
    #: ``repeat``, a list of values (Slice's offsets, Contour's values); ``range``,
    #: what a number's useful values are, ``("field", parameter)`` for the range of the
    #: field another parameter names, ``("bounds", mode)`` for the input's bounds
    #: (``"normal"``, ``"magnitude"``, ``"scaled_extent"``).
    hidden: bool = False
    repeat: bool = False
    range: tuple = None


@dataclass
class Panel:
    """What a proxy's panel takes from ParaView where the wrapper cannot say.

    The fields are documented where they are declared.
    """

    label: str = None
    #: ``{parameter: Property}``, or ``None`` to hide one; ``{name: str}`` for a
    #: property of the panel's own, its XML whole (its commands the mixin's).
    properties: dict = field(default_factory=dict)
    #: The order of the properties, by those keys; the rest follow in the wrapper's.
    order: tuple = ()
    #: The input ports' names, after ``"Input"``.
    ports: tuple = ()
    #: Ports (by name) whose input is chosen from ParaView's seed sources, a point
    #: cloud or a line about the input, made with the filter as Stream Tracer's
    #: "Seed Type" is (the ``seed_sources`` group); any source may still be given.
    seed_ports: tuple = ()
    #: XML in the proxy's ``<Hints>``.
    hints: str = ""
    #: XML after the properties (``PropertyGroup``s with a widget).
    groups: str = ""
    #: Classes put before the wrapper, for what the panel's own properties call.
    mixins: tuple = ()
    #: The data types input port 0 takes, by ParaView's names; by default datasets
    #: (``INPUT_TYPES``).
    input_types: tuple = None


def available_devices():
    """The device types whose packages (or, for Level Zero, runtime) are present.
    Nothing is initialized: a device is made only when a filter runs on it."""
    import ctypes

    found = ["cpu"]
    for device, module in (("cuda", "cuda.bindings"), ("hip", "hip"), ("metal", "Metal")):
        try:
            if importlib.util.find_spec(module) is not None:
                found.append(device)
        except (ImportError, ValueError):
            pass
    for library in ("libze_loader.so.1", "ze_loader.dll"):
        try:
            ctypes.CDLL(library)
            found.append("level_zero")
            break
        except OSError:
            pass
    return found


#: The devices a proxy offers, the first meaning "where the input's memory is".
DEVICES = ("(input's)", *available_devices())


# ServerManager saves enum values in state files. Keep them stable across machines.
_DEVICE_IDS = {"(input's)": 0, "cpu": 1, "cuda": 2, "hip": 3, "metal": 4, "level_zero": 5}


def _camel(name):
    return "".join(part[:1].upper() + part[1:] for part in name.split("_"))


def _words(name):
    """A label from a parameter's or a ParaView name: ``step_size``, ``StepSize`` →
    ``Step Size``."""
    if "_" in name or name.islower():
        return " ".join(part.capitalize() for part in name.split("_"))
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)


def _text(doc):
    """A docstring as plain text for ParaView: reST's literals unquoted, lines joined."""
    return " ".join((doc or "").replace("``", "").split())


def _description(doc):
    """A NumPy-style docstring's summary and extended description, without its
    sections (``Parameters``, ``Raises``, ...)."""
    lines = inspect.cleandoc(doc or "").splitlines()
    for i in range(len(lines) - 1):
        if lines[i].strip() and set(lines[i + 1].strip()) == {"-"}:
            return "\n".join(lines[:i])
    return "\n".join(lines)


def _values(value):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (tuple, list)):
        return " ".join(_values(v) for v in value)
    return str(value)


def _element(tag, attrs, inner=""):
    text = "".join(f" {k}={quoteattr(str(v))}" for k, v in attrs.items() if v is not None)
    return f"<{tag}{text}>{inner}</{tag}>"


def _parameters(wrapper):
    """The wrapper's parameters, the function's in its order, then the class's own;
    not ``device`` and ``world``, which every proxy handles alike."""
    names = list(getattr(wrapper, "_ARGUMENTS", ()))
    for klass in reversed(wrapper.__mro__):
        for name, value in vars(klass).items():
            if isinstance(value, Parameter) and name not in names:
                names.append(name)
    return [n for n in names if n not in ("device", "world")]


def _infer(wrapper, parameter, given):
    """``given`` (a ``Property``, or ``None`` for one to infer) completed from the
    parameter; ``None`` where it shows nothing."""
    prop = replace(given) if given is not None else Property()
    declared = inspect.getattr_static(wrapper, parameter)
    default = declared.default
    if not prop.choices and declared.choices:       # the parameter's own
        prop.choices = tuple(c if isinstance(c, tuple) else (_words(str(c)), c)
                             for c in declared.choices)
    # A number that stands for None gives the kind of a parameter None by default.
    sample = prop.unset if default is None and prop.unset is not None else default
    if prop.kind is None:
        if parameter in getattr(wrapper, "FIELDS", ()):
            prop.kind = "field"
        elif prop.proxies:
            prop.kind = "proxy"
        elif prop.choices:
            prop.kind = "enum"
        elif given is None and (parameter in HIDDEN or parameter in AMR_ONLY
                                or default is None):
            return None
        elif isinstance(sample, bool):
            prop.kind = "bool"
        elif isinstance(sample, int):
            prop.kind = "int"
        elif isinstance(sample, float):
            prop.kind = "double"
        elif isinstance(sample, str):
            prop.kind = "string"
        elif (isinstance(sample, tuple) and sample
              and all(isinstance(v, (int, float)) for v in sample)):
            prop.kind = "double"
        else:
            raise TypeError(f"{wrapper.__name__}.{parameter}: no property for a default "
                            f"of {default!r}; give the panel one")
    if prop.count is None:
        prop.count = len(default) if isinstance(default, tuple) else 1
    if prop.default is _UNSET:
        if default is None and prop.unset is not None:
            prop.default = prop.unset
        elif prop.kind == "enum":
            values = [value for _, value in prop.choices]
            prop.default = values.index(default) if default in values else 0
        else:
            prop.default = default
    if prop.name is None:
        prop.name = _camel(parameter)
    if prop.label is None:
        prop.label = _words(prop.name)
    if prop.doc is None:
        prop.doc = inspect.getattr_static(wrapper, parameter).__doc__
    return prop


def _watch(algorithm, parameter, value):
    """``value`` (a VTK object, or ``None``) as ``parameter``'s, the algorithm modified
    whenever it is: ParaView sets an implicit function's or a transform's properties
    on the object itself."""
    watched = algorithm.__dict__.setdefault("_watched", {})
    old = watched.pop(parameter, None)
    if old is not None:
        old[0].RemoveObserver(old[1])
    if value is not None:
        owner = weakref.ref(algorithm)

        def modified(caller, event):
            algorithm = owner()
            if algorithm is not None:
                algorithm.Modified()

        watched[parameter] = (value, value.AddObserver("ModifiedEvent", modified))
    setattr(algorithm, parameter, value)


def _setter(parameter, prop):
    """The method ParaView calls with the property's elements."""
    if prop.kind == "proxy":
        def set_value(self, value):
            _watch(self, parameter, value)
    elif prop.kind == "bool":
        def set_value(self, value):
            setattr(self, parameter, bool(value))
    elif prop.kind == "enum":
        choices = [value for _, value in prop.choices]

        def set_value(self, index):
            setattr(self, parameter, choices[int(index)])
    elif prop.kind == "string":
        # ParaView sends an empty string as None: the parameter's None.
        def set_value(self, value):
            setattr(self, parameter, None if value is None or value == "" else str(value))
    else:
        convert = int if prop.kind == "int" else float
        unset = prop.unset
        if prop.count == 1:
            def set_value(self, value):
                value = convert(value)
                setattr(self, parameter, None if unset is not None and value == unset
                        else value)
        else:
            def set_value(self, *values):
                setattr(self, parameter, tuple(convert(v) for v in values))
    set_value.__name__ = f"Set{prop.name}"
    return set_value


def _property_xml(prop, index=None):
    """A property's XML; ``index`` is a field's ``SetInputArrayToProcess`` index."""
    doc = _element("Documentation", {}, escape(_text(prop.doc)))
    common = {"name": prop.name, "label": prop.label,
              "panel_visibility": "advanced" if prop.advanced else None}
    if prop.kind == "proxy":
        proxies = "".join(_element("Proxy", {"group": group, "name": name})
                          for group, name in prop.proxies)
        return _element("ProxyProperty", {**common, "command": f"Set{prop.name}"},
                        _element("ProxyListDomain", {"name": "proxy_list"}, proxies)
                        + prop.domain + doc)
    if prop.kind == "field":
        domain = _element("ArrayListDomain", {
            "name": "array_list",
            "attribute_type": "Vectors" if prop.components == 3 else "Scalars",
            "input_domain_name": f"input_array_{index}",
            "none_string": NO_FIELD if prop.optional else None},
            '<RequiredProperties><Property name="Input" function="Input"/>'
            "</RequiredProperties>")
        # An optional field's default names none: ParaView would choose the active
        # array of its kind.
        defaults = {"default_values": f"{index};0;0;0;{NO_FIELD}",
                    "default_values_delimiter": ";"} if prop.optional else {
                        "default_values": index}
        return _element("StringVectorProperty", {
            **common, "command": "SetInputArrayToProcess", "number_of_elements": 5,
            "element_types": "0 0 0 0 2", **defaults, "animateable": 0},
            domain + prop.domain + doc)
    kind = {"bool": "IntVectorProperty", "int": "IntVectorProperty",
            "enum": "IntVectorProperty", "double": "DoubleVectorProperty",
            "string": "StringVectorProperty"}[prop.kind]
    domain = prop.domain
    if prop.kind == "bool":
        domain = '<BooleanDomain name="bool"/>' + domain
    elif prop.kind == "enum":
        entries = "".join(_element("Entry", {"text": text, "value": i})
                          for i, (text, _) in enumerate(prop.choices))
        domain = _element("EnumerationDomain", {"name": "enum"}, entries) + domain
    return _element(kind, {
        **common, "command": f"Set{prop.name}", "number_of_elements": prop.count,
        "default_values": _values(prop.default), "panel_widget": prop.widget},
        domain + doc)


def _device_xml():
    entries = "".join(_element("Entry", {"text": name, "value": _DEVICE_IDS[name]})
                      for name in DEVICES)
    return _element("IntVectorProperty", {
        "name": "Device", "command": "SetDeviceIndex", "number_of_elements": 1,
        "default_values": 0, "animateable": 0},
        _element("EnumerationDomain", {"name": "enum"}, entries)
        + "<Documentation>The device Tack runs the filter on: where the input's "
          "memory is, or one named. The input moves there once.</Documentation>")


def _set_device_index(self, index):
    index = int(index)
    for name, device_id in _DEVICE_IDS.items():
        if device_id == index:
            self.device = None if index == 0 else name
            return
    raise ValueError(f"Unknown Tack device ID {index}")


def _none_for_no_field(cls, optional_indices):
    """``cls``'s ``_input_array``, ``None`` where an optional field's menu says none."""
    def _input_array(self, index):
        value = super(cls, self)._input_array(index)
        name = value[0] if isinstance(value, tuple) else value
        return None if index in optional_indices and name == NO_FIELD else value

    return _input_array


#: What an input port takes unless its panel says: datasets, and composite data of
#: them (``composite_data_supported``). A name ParaView does not know would drop the
#: whole domain.
INPUT_TYPES = ("vtkDataSet",)


def _inputs_xml(wrapper, panel, fields):
    """The input ports' properties, port 0's with the field parameters' domains."""
    required = wrapper.INPUTS if wrapper.REQUIRED_INPUTS is None else wrapper.REQUIRED_INPUTS
    names = ("Input", *panel.ports)
    xml = []
    for port in range(wrapper.INPUTS):
        kinds = (panel.input_types if port == 0 and panel.input_types is not None
                 else INPUT_TYPES)
        inner = ('<ProxyGroupDomain name="groups"><Group name="sources"/>'
                 '<Group name="filters"/></ProxyGroupDomain>'
                 '<DataTypeDomain name="input_type" composite_data_supported="1">'
                 + "".join(f'<DataType value="{kind}"/>' for kind in kinds)
                 + "</DataTypeDomain>")
        if port == 0:
            for index, prop in enumerate(fields):
                inner += _element("InputArrayDomain", {
                    "name": f"input_array_{index}", "attribute_type": prop.attribute,
                    "number_of_components": prop.components,
                    "optional": 1 if prop.optional else None})
        name = names[port] if port < len(names) else f"Input{port}"
        if port > 0 and name in panel.seed_ports:
            xml.append(_element("InputProperty", {
                "name": name, "label": "Seed Type", "command": "SetInputConnection",
                "port_index": port},
                '<ProxyGroupDomain name="groups"><Group name="sources"/></ProxyGroupDomain>'
                '<ProxyListDomain name="proxy_list"><Group name="seed_sources"/>'
                '</ProxyListDomain>'))
            continue
        if port >= required:
            inner += "<Hints><Optional/></Hints>"
        xml.append(_element("InputProperty", {
            "name": name, "command": "SetInputConnection", "port_index": port}, inner))
    return xml


#: What ``describe`` gives the parameters a ParaView panel hides (``HIDDEN``): what
#: only higher-order cells use, advanced; the fields carried, a selection of them.
_HIDDEN_KINDS = {"subdivision": "int", "tolerance": "double", "exact": "bool",
                 "fields": "fields"}


def describe(wrapper, panel=None):
    """Gives what a panel shows of a wrapper's parameters, without ParaView.

    For an application other than ParaView that edits the filters of
    ``tack.interop.vtk.algorithms`` (a web interface, say): each parameter is
    inferred as a proxy's property is, with what the XML of a ParaView panel
    says another way spelled out.

    Parameters
    ----------
    wrapper : type
        A ``TackAlgorithm`` subclass, such as ``tack.interop.vtk.algorithms.Clip``.
    panel : Panel, optional
        The panel; by default ``PANELS``' for the wrapper, or an empty one.

    Returns
    -------
    dict
        ``{parameter: Property}``, in the panel's order, then the wrapper's.
        Each has a ``kind``, ``label``, ``doc``, ``default``, ``choices`` (an
        enumeration's ``(label, value)`` pairs; its ``default`` is an index),
        ``optional`` (a field menu with an entry for none), ``attribute`` and
        ``components`` (what a field must be), ``advanced``, ``range`` (a
        number's useful values: ``("field", parameter)``, the range of the
        field another parameter names, or ``("bounds", mode)``), ``repeat`` (a
        list of values, Slice's offsets) and ``hidden`` (a parameter the panel
        does not show: a port's, as the seeds).

    Notes
    -----
    Besides ParaView's kinds (``"bool"``, ``"int"``, ``"double"``,
    ``"string"``, ``"enum"``, ``"field"``):

    - ``"proxy"``, an implicit function or a transform: ``proxies`` names
      the ParaView types offered (``("implicit_functions", "Plane")``, ...);
    - ``"fields"``, the fields a filter carries: a selection of the input's,
      ``None`` for every one;
    - ``"any"``, a parameter nothing says more of (``None`` by default),
      advanced.

    What ParaView's panels hide for higher-order cells (``subdivision``,
    ``tolerance``, ``exact``) is advanced; what only a hierarchy given whole
    uses (``AMR_ONLY``) is hidden. ``device`` comes last, an ``"enum"`` of the
    devices found here, ``None`` first (where the input's memory is). A
    ``doc`` the panel does not give is the function's own description of the
    parameter.
    """
    if panel is None:
        from ._panels import PANELS

        panel = PANELS.get(wrapper.__name__, Panel())
    names = _parameters(wrapper)
    by_name = {}                      # ParaView's names, for the ranges of fields
    out = {}
    for parameter in names:
        given = panel.properties.get(parameter, _UNSET)
        if given is None or (given is _UNSET and parameter in AMR_ONLY):
            out[parameter] = Property(name=_camel(parameter), label=_words(parameter),
                                      hidden=True, default=inspect.getattr_static(wrapper, parameter).default)
            continue
        if isinstance(given, str):
            prop = _from_xml(given)
        else:
            try:
                prop = _infer(wrapper, parameter,
                              None if given is _UNSET else given)
            except TypeError:     # a default no property is inferred from
                prop = None
            if prop is None:
                kind = _HIDDEN_KINDS.get(parameter, "any")
                prop = Property(name=_camel(parameter), label=_words(parameter),
                                kind=kind, advanced=kind != "fields",
                                default=inspect.getattr_static(wrapper, parameter).default)
                if parameter == "fields":
                    prop.label = "Fields to copy"
                    prop.doc = ("The input's fields the output carries: a selection of "
                                "them, every one when none is made.")
        if prop.doc is None or prop.doc.startswith("``td."):    # the wrapper's own
            prop.doc = _doc_from_function(wrapper, parameter)
        prop.doc = _text(prop.doc) if prop.doc else None
        by_name[prop.name] = parameter
        out[parameter] = prop
    for prop in out.values():
        prop.range = prop.range or _range_from_xml(prop.domain, by_name)
    order = [k for k in panel.order if k in out]
    out = {k: out[k] for k in order + [k for k in out if k not in order]}
    if isinstance(inspect.getattr_static(wrapper, "device", None), Parameter):
        out["device"] = Property(
            name="Device", label="Device", kind="enum", default=0, advanced=True,
            choices=((DEVICES[0], None), *((d, d) for d in DEVICES[1:])),
            doc="Where the filter runs: where the input's memory is, or a device.")
    return out


def _from_xml(xml):
    """What a panel's own XML for a parameter says: its kind, label, documentation, a
    list of values (``repeat_command``) and its domain."""
    from xml.dom.minidom import parseString

    root = parseString(xml.strip()).documentElement
    kinds = {"DoubleVectorProperty": "double", "IntVectorProperty": "int",
             "StringVectorProperty": "string", "ProxyProperty": "proxy"}
    prop = Property(name=root.getAttribute("name"),
                    label=root.getAttribute("label") or _words(root.getAttribute("name")),
                    kind=kinds.get(root.tagName, "any"),
                    repeat=root.getAttribute("repeat_command") == "1",
                    domain=xml)
    if prop.repeat:
        convert = {"double": float, "int": int, "string": str}[prop.kind]
        prop.default = tuple(convert(v) for v in root.getAttribute("default_values").split())
    docs = root.getElementsByTagName("Documentation")
    if docs:
        prop.doc = " ".join(n.data for n in docs[0].childNodes if n.nodeType == n.TEXT_NODE)
    if prop.kind == "proxy":
        prop.proxies = tuple((p.getAttribute("group"), p.getAttribute("name"))
                             for p in root.getElementsByTagName("Proxy"))
    return prop


def _range_from_xml(domain, by_name):
    """A ``range`` from a ParaView domain: an ``ArrayRangeDomain`` over the field a
    property selects, ``("field", parameter)``; a ``BoundsDomain``, ``("bounds",
    mode)``."""
    if not domain:
        return None
    found = re.search(r'<ArrayRangeDomain.*?<Property name="(\w+)" '
                      r'function="ArraySelection"', domain, re.S)
    if found and found.group(1) in by_name:
        return ("field", by_name[found.group(1)])
    found = re.search(r'<BoundsDomain[^>]*mode="(\w+)"', domain)
    if found:
        return ("bounds", found.group(1))
    return None


def _doc_from_function(wrapper, parameter):
    """The wrapper's function's description of ``parameter``: its entry in the
    docstring's ``Parameters`` section, else the first sentence naming it (as
    ````parameter````); ``None`` without either."""
    if getattr(wrapper, "FUNCTION", None) is None:
        return None
    try:
        doc = inspect.getdoc(wrapper._function()) or ""
    except AttributeError:
        return None
    entry = _parameter_entry(doc, parameter)
    if entry:
        return entry
    text = " ".join(doc.split())
    for sentence in re.split(r"(?<=[.;:])\s+(?=[A-Z`(])", text):
        if f"``{parameter}``" in sentence:
            return sentence
    return None


def _parameter_entry(doc, parameter):
    """The description under ``parameter : type`` in a NumPy-style docstring's
    ``Parameters`` section, or ``None``."""
    lines = doc.splitlines()
    try:
        start = next(i for i in range(len(lines) - 1) if lines[i].strip() == "Parameters"
                     and set(lines[i + 1].strip()) == {"-"}) + 2
    except StopIteration:
        return None
    found, entry = False, []
    for line in lines[start:]:
        if line and not line[0].isspace():
            if found:
                break
            if set(line.strip()) == {"-"}:     # the next section's underline
                break
            names = line.split(":")[0]
            found = parameter in (n.strip() for n in names.split(","))
            continue
        if found:
            entry.append(line.strip())
    return " ".join(e for e in entry if e) or None


def proxy(name, wrapper, panel):
    """Makes a ParaView proxy class of a wrapper.

    Parameters
    ----------
    name : str
        The class's name, which is also the proxy's (``"TackContour"``).
    wrapper : type
        The ``TackAlgorithm`` subclass.
    panel : Panel
        What the panel takes from ParaView where the parameters cannot say.

    Returns
    -------
    type
        A subclass of ``panel.mixins`` and ``wrapper``, with a setter for each
        property, ``SetDeviceIndex``, and its ServerManager XML as
        ``_pvsm_proxy_xml``; its module is ``tack.interop.paraview``.

    Raises
    ------
    TypeError
        If a required parameter has no property, or no property can be
        inferred from a parameter's default and the panel gives none.
    """
    entries, fields_by_index = {}, {}
    for parameter in _parameters(wrapper):
        given = panel.properties.get(parameter, _UNSET)
        if given is None:
            continue
        if isinstance(given, str):
            entries[parameter] = given
            continue
        prop = _infer(wrapper, parameter, None if given is _UNSET else given)
        if prop is None:
            if parameter in getattr(wrapper, "_REQUIRED", ()):
                raise TypeError(f"{wrapper.__name__}.{parameter} is required, and "
                                "the panel shows no property for it")
            continue
        entries[parameter] = prop
    for key, given in panel.properties.items():
        if isinstance(given, str) and key not in entries:
            entries[key] = given
    order = [k for k in panel.order if k in entries]
    order += [k for k in entries if k not in order]

    namespace = {"__module__": MODULE, "__qualname__": name,
                 "__doc__": wrapper.__doc__, "SetDeviceIndex": _set_device_index}
    properties, groups = [], {}
    for key in order:
        entry = entries[key]
        if isinstance(entry, str):
            properties.append(entry)
            continue
        if entry.kind == "field":
            index = wrapper.FIELDS.index(key)
            properties.append(_property_xml(entry, index))
            fields_by_index[index] = entry
        else:
            properties.append(_property_xml(entry))
            namespace[f"Set{entry.name}"] = _setter(key, entry)
        if entry.group:
            groups.setdefault(entry.group, []).append(entry.name)
    # The fields' domains by SetInputArrayToProcess's index, which names them.
    fields = [fields_by_index.get(i, Property(kind="field"))
              for i in range(len(wrapper.FIELDS))]

    properties.append(_device_xml())
    groups.setdefault("Tack", []).append("Device")
    group_xml = "".join(
        _element("PropertyGroup", {"label": label},
                 "".join(f'<Property name="{n}"/>' for n in names))
        for label, names in groups.items())
    label = panel.label or f"Tack {_words(wrapper.__name__)}"
    hints = _element("Hints", {}, '<ShowInMenu category="Tack"/>' + panel.hints)
    text = _text(_description(wrapper.__doc__))
    short = text.split(". ")[0].rstrip(".") + "."
    doc = _element("Documentation", {"short_help": short}, escape(text))
    body = (doc + "".join(_inputs_xml(wrapper, panel, fields)) + "".join(properties)
            + group_xml + panel.groups + hints)
    xml = _element("ServerManagerConfiguration", {}, _element(
        "ProxyGroup", {"name": "filters"}, _element(
            "SourceProxy", {"name": name, "class": f"{MODULE}.{name}", "label": label,
                            "si_class": "vtkSIPythonSourceProxy"}, body)))
    cls = type(name, (*panel.mixins, wrapper), namespace)
    optional_indices = {i for i, prop in enumerate(fields) if prop.optional}
    if optional_indices:
        cls._input_array = _none_for_no_field(cls, optional_indices)
    cls._pvsm_proxy_xml = xml
    return cls
