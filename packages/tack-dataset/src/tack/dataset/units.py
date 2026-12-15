# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Physical units of fields: plain strings, checked and combined by unyt.

A field's unit (``Field.unit``) is meaning, not storage: arrays and kernels
never see one. ``None`` is unknown and ``"dimensionless"`` (``"1"`` on the way
in) is a pure number; nothing derived from an unknown unit is guessed. A
dataset's spatial unit (``DataSet.unit``) is its geometry field's, and its
``origin`` is in it.

Units are stored as unyt's canonical spelling, so ``"m/s"``, ``"m*s**-1"`` and
``"m/s^1"`` are one unit: ``^`` is read as a power, as LLNL units and VTK
write it. Code units are scaled units (``"3.0857e21*cm"``), which need no
registry of their own. Tack's registry is unyt's plus the US survey foot,
``ftUS`` (1200/3937 m), which State Plane coordinates and older LiDAR use and
which differs from the international foot by 2 parts per million.

Derived units (``derived``) are products of powers of units; ``None`` in gives
``None`` out. Units with an offset zero (degrees Celsius and Fahrenheit) are
not multiplied: a difference of them, as a gradient, a jump or a variance
takes, is in kelvin (Rankine), the same size of degree with zero at zero
(``delta``). ``named`` shows a derived unit by its SI name (``Pa*m**3`` as
``J``) where a filter names what it computes.

Parameters take quantities (``quantity``, ``magnitude``): a string such as
``"10 cm"``, a pair ``(value, unit)`` (the value a number or an array), or a
unyt or pint quantity. A plain number is in the unit the parameter is in (the
geometry's for a length, the field's for an isovalue), as before.

unyt (with sympy) is imported on first use, so a program that gives no unit
pays nothing; nor does a pure number (``"dimensionless"``, ``"1"``), which
Tack's own filters give their results. Tack hands out strings only, never unyt objects.
"""

import math
import re
from functools import lru_cache

import numpy as np

__all__ = ["canonical", "check", "compatible", "conversion", "delta", "derived",
           "magnitude", "named", "quantity", "same", "same_dimensions"]

_registry = None

#: Spellings of a pure number, answered without unyt: Tack's own filters label
#: their results with it (normals, fractions, qualities), and importing unyt with
#: sympy for that cost a program that gives no unit half a second.
_PURE = {"dimensionless": "dimensionless", "1": "dimensionless"}


def _unyt():
    """The unyt module and Tack's registry, made on first use."""
    global _registry
    import unyt

    if _registry is None:
        registry = unyt.UnitRegistry()
        registry.add("ftUS", 1200 / 3937, unyt.dimensions.length, tex_repr=r"\rm{ftUS}")
        _registry = registry
    return unyt, _registry


@lru_cache(maxsize=1024)
def _parsed(text):
    uniform("unit arithmetic", text)
    unyt, registry = _unyt()
    try:
        return unyt.Unit(text.replace("^", "**"), registry=registry)
    except Exception as error:                # unyt raises several kinds
        raise ValueError(f"{text!r} is not a unit: {error}") from None


def canonical(unit):
    """Gives a unit in unyt's canonical spelling.

    Parameters
    ----------
    unit : str or None
        The unit, or ``None`` for unknown.

    Returns
    -------
    str or None
        The canonical spelling, or ``None``.

    Raises
    ------
    TypeError
        If ``unit`` is not a string or ``None``.
    ValueError
        If ``unit`` is empty or no unit.
    """
    if unit is None:
        return None
    if not isinstance(unit, str):
        raise TypeError(f"a unit is a string such as 'm/s', or None, not {unit!r}")
    if not unit.strip():
        raise ValueError("an empty unit: give 'dimensionless' for a pure number, or None "
                         "for unknown")
    pure = _PURE.get(unit)
    return pure if pure is not None else _spelled(unit)


@lru_cache(maxsize=1024)
def _spelled(text):
    """``text``'s canonical spelling, kept: unyt spells a unit through sympy's
    printer, about 5 us, and every field made (thousands for an AMR hierarchy's
    boxes) asks."""
    return str(_parsed(text))


def for_components(unit, width):
    """Canonical unit of a field, or an ordered tuple when its columns differ."""
    if not isinstance(unit, (tuple, list)):
        return canonical(unit)
    if len(unit) != width:
        raise ValueError(f"expected {width} component units, got {len(unit)}")
    labels = tuple(canonical(label) for label in unit)
    return labels[0] if all(same(labels[0], label) for label in labels[1:]) else labels


def uniform(what, unit):
    """Require one unit before an operation combines components numerically."""
    if isinstance(unit, tuple):
        raise ValueError(f"{what} requires one common unit for its components, got {unit!r}")
    return unit


# Operations that use a common spatial metric for distances, normals or derivatives.
_METRIC_GEOMETRY = frozenset("""
    advect advection cell_geometry cell_quality cylindrical divergence edge_lengths face_centers face_geometry
    feature_edges finite_differences flow_quantities ghost_points glyphs gradients halo_catalog
    integrate outliers perot point_elevation point_normals probe sph_density
    sph_interpolate spherical streamlines surface_normals tubes upwind_flux voxel_downsample
""".split())


def check_geometry(operation, unit):
    """Check the coordinate units before an operation uses a spatial metric."""
    if isinstance(unit, tuple) and operation.split()[0] in _METRIC_GEOMETRY:
        uniform(f"{operation} on this geometry", unit)


def conversion(source, target):
    """Gives the conversion from one unit to another.

    Parameters
    ----------
    source : str
        The unit converted from, known.
    target : str
        The unit converted to, known, of the same dimensions.

    Returns
    -------
    tuple of float
        ``(factor, offset)``: a value in ``source`` is
        ``factor * value + offset`` in ``target``.

    Raises
    ------
    ValueError
        If a unit is unknown or no unit, or their dimensions differ.
    """
    if source is None:
        raise ValueError("the unit is unknown: give the field a unit before converting it")
    if target is None:
        raise ValueError("convert to which unit? None is unknown")
    a, b = _parsed(source), _parsed(target)
    if not a.same_dimensions_as(b):
        raise ValueError(f"cannot convert {source!r} to {target!r}: {a.dimensions} and "
                         f"{b.dimensions} differ")
    factor, offset = a.get_conversion_factor(b)
    # unyt's offset is subtracted after scaling.
    return float(factor), 0.0 if offset is None else -float(offset)


def same(a, b):
    """Tells whether two units are one unit.

    Parameters
    ----------
    a : str or None
        A canonical unit, or ``None`` for unknown.
    b : str or None
        Another.

    Returns
    -------
    bool
        Whether they are equal, or both known and one a relabelling of the
        other (factor 1, no offset). Unknown is the same only as unknown.
    """
    if a == b:
        return True
    if isinstance(a, tuple) or isinstance(b, tuple):
        return (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b)
                and all(same(x, y) for x, y in zip(a, b)))
    if a is None or b is None:
        return False
    a, b = _parsed(a), _parsed(b)
    if not a.same_dimensions_as(b):
        return False
    factor, offset = a.get_conversion_factor(b)
    return factor == 1.0 and offset is None


def same_dimensions(a, b):
    """Tells whether two units have the same dimensions, in any scale or offset.

    ``"kPa"`` and ``"psi"`` have, and ``"degC"`` and ``"K"``.

    Parameters
    ----------
    a : str or None
        A canonical unit.
    b : str or None
        Another.

    Returns
    -------
    bool
        Whether they have; true if either is ``None``, which cannot be
        checked.
    """
    if isinstance(a, tuple) or isinstance(b, tuple):
        return _compare_components(same_dimensions, a, b)
    return a is None or b is None or _parsed(a).same_dimensions_as(_parsed(b))


def _compare_components(compare, a, b):
    """Compare labels in storage order, broadcasting a shared unit to every column."""
    if not isinstance(a, tuple):
        a = (a,) * len(b)
    if not isinstance(b, tuple):
        b = (b,) * len(a)
    return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))


def compatible(a, b):
    """Tells whether two units may meet.

    Parameters
    ----------
    a : str or None
        A canonical unit.
    b : str or None
        Another.

    Returns
    -------
    bool
        Whether they are one unit, or either is unknown (which cannot be
        checked, so it is not refused).
    """
    if a is None or b is None or a == b:
        return True
    if isinstance(a, tuple) or isinstance(b, tuple):
        return _compare_components(compatible, a, b)
    return same(a, b)


def common(what, units):
    """Gives the one unit of several.

    Parameters
    ----------
    what : str
        What the units are of, for the error (``"the pieces' geometry"``,
        say).
    units : sequence of str or None
        Canonical units, or ``None`` for unknown.

    Returns
    -------
    str or None
        The unit, or ``None`` if any is unknown.

    Raises
    ------
    ValueError
        If two known units differ.
    """
    units = list(units)
    widths = {len(u) for u in units if isinstance(u, tuple)}
    if widths:
        if len(widths) != 1:
            raise ValueError(f"{what} has inconsistent numbers of component units")
        width = widths.pop()
        rows = [u if isinstance(u, tuple) else (u,) * width for u in units]
        labels = [common(f"{what}, component {i}", column)
                  for i, column in enumerate(zip(*rows))]
        return for_components(labels, width)
    known = [unit for unit in units if unit is not None]
    for unit in known[1:]:
        if not same(known[0], unit):
            raise ValueError(f"{what} is in {known[0]!r} and {unit!r}: convert one first "
                             "(tack.dataset.convert)")
    return known[0] if known and len(known) == len(units) else None


def check(what, a, b):
    """Refuses two units that may not meet (``compatible``).

    Parameters
    ----------
    what : str
        What the units are of, for the error.
    a : str or None
        A canonical unit.
    b : str or None
        Another.

    Raises
    ------
    ValueError
        If they may not meet.
    """
    if not compatible(a, b):
        raise ValueError(f"{what}: {a!r} and {b!r} differ; convert one first "
                         "(tack.dataset.convert)")


def delta(unit):
    """Gives the unit of a difference of values in a unit.

    Parameters
    ----------
    unit : str or None
        The unit.

    Returns
    -------
    str or None
        The unit itself, or for a unit with an offset zero, the absolute unit
        of the same size (kelvin for degrees Celsius, Rankine for Fahrenheit);
        ``None`` stays ``None``.
    """
    if isinstance(unit, tuple):
        return for_components(tuple(delta(label) for label in unit), len(unit))
    if unit is None:
        return None
    parsed = _parsed(unit)
    if not parsed.base_offset:
        return unit
    for absolute in ("K", "R"):
        if math.isclose(parsed.base_value, _parsed(absolute).base_value, rel_tol=1e-12):
            return absolute
    return canonical(f"{parsed.base_value!r}*K")


def derived(*terms):
    """Gives the unit of a product of powers.

    Parameters
    ----------
    *terms : tuple of (str or None, float) or str or None
        ``(unit, exponent)`` pairs; a bare unit is to the first power.

    Returns
    -------
    str or None
        The unit, or ``None`` if any unit is unknown, or if a logarithmic unit
        (``dB``, ``B``, ``Np``) is raised to a power or multiplied by another:
        such a product has no unit (a gradient of decibels is not decibels per
        metre). A logarithmic unit alone is itself.

    Raises
    ------
    ValueError
        If a unit has an offset zero (take its ``delta`` first, or convert).
    """
    terms = [t if isinstance(t, tuple) and len(t) == 2 and isinstance(t[1], (int, float, np.number))
             else (t, 1) for t in terms]
    for unit, _ in terms:
        uniform("derived unit", unit)
    if any(unit is None for unit, _ in terms):
        return None
    factors = []
    has_logarithmic = False
    for unit, exponent in terms:
        parsed = _parsed(unit)
        if parsed.base_offset:
            raise ValueError(f"{unit!r} has an offset zero, so its values do not multiply: "
                             "convert to an absolute unit (K) first")
        if _contains_logarithmic(unit):
            has_logarithmic = True
        elif exponent == 0 or (parsed.is_dimensionless and parsed.base_value == 1.0):
            continue
        factors.append((parsed, exponent))

    if has_logarithmic:
        if len(factors) == 1:
            parsed, exponent = factors[0]
            _, unscaled = parsed.expr.as_independent(*parsed.expr.free_symbols, as_Add=False)
            if exponent == 1 and unscaled.is_Symbol:
                return str(parsed)
        return None

    result = None
    for parsed, exponent in factors:
        power = parsed if exponent == 1 else parsed ** exponent
        result = power if result is None else result * power
    if result is None or (result.is_dimensionless and result.base_value == 1.0):
        return "dimensionless"
    return canonical(str(result))


@lru_cache(maxsize=1024)
def _contains_logarithmic(unit):
    """Check the symbols because unyt accepts compound spellings such as dB/m
    and dB/Np. The latter's dimensions even cancel."""
    from unyt.dimensions import logarithmic

    return any(_parsed(str(symbol)).dimensions == logarithmic
               for symbol in _parsed(unit).expr.free_symbols)


#: SI derived units a filter may name its result by (``named``), leaving out
#: names that share dimensions with others (Hz and Bq, Gy and Sv).
_NAMED = ("N", "Pa", "J", "W", "C", "V", "Ω", "F", "Wb", "T", "H")


def named(unit):
    """Gives a unit by the SI derived unit of its dimensions and size, if there is one.

    ``"Pa*m**3"`` is ``"J"`` and ``"kg*m/s**2"`` is ``"N"``. Only the
    dimensions and the size decide, never how the unit was written.

    Parameters
    ----------
    unit : str or None
        The unit.

    Returns
    -------
    str or None
        The SI derived unit, or ``unit`` unchanged.
    """
    if isinstance(unit, tuple):
        return tuple(named(label) for label in unit)
    if unit is None:
        return None
    parsed = _parsed(unit)
    for name in _NAMED:
        candidate = _parsed(name)
        if parsed.dimensions == candidate.dimensions and \
                math.isclose(parsed.base_value, candidate.base_value, rel_tol=1e-12):
            return name
    return unit


def dimensionless_or_none(what, unit):
    """Gives the unit of a pure number, refusing anything with dimensions or a scale.

    A logarithm of metres, or of kilometres per metre, depends on the unit.

    Parameters
    ----------
    what : str
        What the unit is of, for the error.
    unit : str or None
        The unit.

    Returns
    -------
    str or None
        ``"dimensionless"`` for a pure number, ``None`` for unknown.

    Raises
    ------
    ValueError
        If ``unit`` has dimensions or a scale.
    """
    if unit is None:
        return None
    if unit in _PURE:
        return "dimensionless"
    parsed = _parsed(unit)
    if parsed.is_dimensionless and parsed.base_value == 1.0:
        return "dimensionless"
    raise ValueError(f"{what} takes a pure number, not values in {unit!r}: convert to "
                     "'dimensionless' (divide by a reference) first")


_NUMBER = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


def quantity(value):
    """Reads a quantity's magnitude and unit.

    Parameters
    ----------
    value : object
        A string ``"10 cm"``, a pair ``(value, unit)`` with ``unit`` a string,
        or a unyt or pint quantity (``.units`` and ``.value`` or
        ``.magnitude``). A string with a number and no unit is a pure number.

    Returns
    -------
    tuple or None
        ``(magnitude, unit)``, or ``None`` for anything else (a plain number,
        an array; a field's name is not parsed here).
    """
    if isinstance(value, str):
        match = _NUMBER.match(value)
        if match is None:
            return None
        number, unit = match.groups()
        return float(number), canonical(unit or "dimensionless")
    if isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[1], str) \
            and not isinstance(value[0], str):
        return value[0], canonical(value[1])
    units_of = getattr(value, "units", None)
    if units_of is not None:
        number = getattr(value, "value", None)
        if number is None:
            number = getattr(value, "magnitude", None)
        if number is not None:
            if np.ndim(number) == 0:
                number = float(number)
            return number, canonical(str(units_of))
    return None


def magnitude(value, unit, what):
    """Gives a value as a number (or numbers) in a unit.

    Parameters
    ----------
    value : object
        A quantity (``quantity``), converted, scale and offset; a sequence of
        quantities, each converted; or anything else, taken to be in ``unit``
        already and given back as it is.
    unit : str or None
        The unit to convert to.
    what : str
        The parameter's name, for the error.

    Returns
    -------
    float or sequence of float or object
        The value in ``unit``.

    Raises
    ------
    ValueError
        If a quantity is given and ``unit`` is unknown, or its dimensions
        differ.
    """
    found = quantity(value)
    if isinstance(unit, tuple):
        if found is not None and np.shape(found[0]) == (len(unit),):
            values, label = found
            return np.asarray([magnitude((v, label), u, what) for v, u in zip(values, unit)])
        if found is None and isinstance(value, (tuple, list)) and len(value) == len(unit):
            return type(value)(magnitude(v, u, what) for v, u in zip(value, unit))
    if found is None:
        if isinstance(value, (tuple, list)) and any(quantity(v) is not None
                                                    for v in value):
            return type(value)(magnitude(v, unit, what) for v in value)
        return value
    number, given = found
    if unit is None:
        raise ValueError(f"{what} is given in {given!r}, but what it is compared with has "
                         "no unit: give the dataset (or field) a unit, or pass a plain "
                         "number")
    factor, offset = conversion(given, unit)
    if factor == 1.0 and offset == 0.0:
        return number
    if isinstance(number, (int, float)):
        return factor * number + offset
    return np.asarray(number, np.float64) * factor + offset


def number_and_unit(value):
    """Reads a parameter that may bring its own unit, such as a mass or a velocity.

    Parameters
    ----------
    value : object
        A quantity, or a plain value.

    Returns
    -------
    tuple
        ``(number, unit)``: a quantity's magnitude and unit, else the value as
        given and ``None``.
    """
    found = quantity(value)
    return (value, None) if found is None else found


def time_unit(unit):
    """Gives a unit of time in its canonical spelling.

    Parameters
    ----------
    unit : str or None
        The unit.

    Returns
    -------
    str or None
        The canonical unit.

    Raises
    ------
    ValueError
        If ``unit`` is not a unit of time.
    """
    unit = canonical(unit)
    if unit is not None:
        unyt, _ = _unyt()
        if _parsed(unit).dimensions != unyt.dimensions.time:
            raise ValueError(f"{unit!r} is not a unit of time")
    return unit

