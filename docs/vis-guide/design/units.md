# Physical units

A field's numbers mean little until you know what they measure: a temperature
in kelvin or in degrees Celsius, positions in metres or in US survey feet.
Tack records a physical unit on every field and keeps it through filters. A
filter that computes a new quantity derives its unit, and two known units that
disagree are refused where they meet. This page records how that is built,
the decisions behind it, the measurements that chose the unit library and
shaped the VTK interop, and what was considered and not done.

The user's view is in [Coordinates, units and
time](../../data/units-coordinates-time.md#units-on-fields-and-positions), and
every rule for what keeps, derives and refuses a unit is in the [units
reference](../reference/units.md). A field's *kind*, what its values are
beside the unit they are in, has its own plan:
[Field quantities](../../design/plans/field-quantities.md).

## The parts

- **A unit on each field.** `Field(space, values, unit=None)` stores the unit
  as a string, `Field.unit`. `None` means unknown. A pure number is
  `"dimensionless"`, and `"1"` is read as that.
- **The spatial unit is the geometry's.** `DataSet.unit` is the geometry
  field's unit, and the dataset's `origin` is in it. The grid and point cloud
  constructors take it as `unit=`. Assigning new positions as values keeps the
  spatial unit; assigning a geometry `Field` brings that field's unit.
- **One module does the algebra.** `tack.dataset.units` parses, compares,
  converts and combines units with [unyt](https://unyt.readthedocs.io). It
  stores every unit in unyt's canonical spelling (`canonical`), so `"m/s"`,
  `"m*s**-1"` and `"m/s^1"` are one string. Its registry is unyt's with the US
  survey foot added, `ftUS`, exactly 1200/3937 m.
- **Comparisons.** `same` tells whether two units are one unit, a relabelling
  with factor 1 and no offset (`"km"` and `"1000*m"`). `compatible` is true
  when they are the same or either is unknown. `check` and `common` raise when
  two known units differ, naming both and `convert`. `same_dimensions` is the
  looser test that kinds use.
- **Derivations.** `derived((unit, power), ...)` gives the unit of a product of
  powers. `delta` gives the unit of a difference. `named` shows a derived unit
  by its SI name. `dimensionless_or_none` refuses anything but a pure number.
  `_common._measure_unit` gives the unit of cells' measures and
  `_common._time_unit` the unit of a particle's time.
- **Conversion.** `convert(data, unit, field=None)`
  (`algorithms/convert.py`) converts a field, or a dataset's field or its
  geometry, to another unit of the same dimensions. Values are scaled and
  offset on the device by one kernel, `_scaled`.
- **Quantities as parameters.** `units.quantity` reads `"10 cm"`, a pair
  `(value, unit)`, or a unyt or pint quantity. `units.magnitude` converts one
  to the unit a parameter is compared with, and `units.number_and_unit` reads
  a mass or a velocity that brings its own unit. In the algorithms,
  `_common._length` converts to the spatial unit and `_in_unit_of` to a
  field's.
- **The VTK interop.** `_units_label` reads an array's `UNITS_LABEL` and
  `_label` writes one (`tack/interop/vtk/__init__.py`).

## The decisions

**Units on fields, not on arrays.** An array is storage and a field is
meaning, and a unit is meaning. So tack-core has no units at all. Kernels,
devices, implicit arrays and DLPack never see one, and no variant is keyed by
a unit.

**The spatial unit is the geometry field's unit.** Positions are a field, so
they have a unit like any other, and the origin is in it. Nothing else has to
carry the spatial unit through a pipeline: a filter that keeps the geometry
keeps its unit. VTK, where points are not a field, would have to propagate a
spatial unit through its points and its pipeline separately.

**Unknown is not dimensionless.** `None` is unknown and `"dimensionless"` is a
pure number. Anything derived from an unknown unit is unknown. Nothing is
guessed, and nothing defaults to a unit. A filter that makes a `Field` and
forgets to pass a unit gives `None`, so a missed case gives "unknown", never a
wrong unit.

**Unknown is not refused.** `compatible` lets an unknown unit meet any other,
because it cannot be checked. Refusing it would refuse every dataset that
arrives without units, which is most data.

**One unit per field.** Mixed components, such as positions with a time beside
them or a conserved state of density, momentum and energy, are several
quantities stored together. The field quantities plan splits such a field into
one field per quantity rather than giving a field a unit per component (its
D3). VTK 9.7.1 keeps one `UNITS_LABEL` per array, so the interop loses nothing.

**Plain strings in canonical spelling.** A unit is a string everywhere outside
`units.py`, and Tack never hands out a unyt object. So the library stays
replaceable, a unit compares with `==` in the common case, and a field's
`repr` and VTK's labels show it directly. The canonical spelling of each
string is cached (`_spelled`), since unyt prints a unit through sympy in about
5 µs and an AMR hierarchy makes a field for each of thousands of boxes.

**Code units are scaled units.** A simulation's code units are written as a
scaled unit, `"3.0857e21*cm"`, which unyt parses with no registry of its own.
A dataset therefore carries no registry, and two outputs whose code length
differs simply have different strings. The only addition to unyt's registry is
the US survey foot. State Plane coordinates and older LiDAR are in survey
feet, and it differs from the international foot by 2 parts per million:
8 feet at 4 million feet from the datum.

**unyt is required, and imported on first use.** It is a dependency of
tack-dataset, not tack-core. A required library means a derived unit never
depends on what is installed: with an optional one, the same filter would give
`J` on one machine and an unknown unit on another. The import is lazy
(`_unyt`), so a program that gives no unit pays nothing for it. Tack's own
filters label many results as pure numbers (normals, fractions, qualities),
and those spellings are answered without unyt (`_PURE`). Importing unyt and
sympy only for that cost such a program about half a second
(`test_a_pure_number_needs_no_unyt`).

**`^` is a power.** LLNL's units library, and VTK's labels after it, write
powers as `^`. unyt reads only Python's `**`, so `_parsed` replaces `^` by
`**` before parsing. In a unit `^` cannot mean anything else.

**A difference of offset units is in the absolute unit.** Degrees Celsius and
Fahrenheit have a zero that is not zero, and unyt refuses to divide or
multiply them. A gradient, a jump, a variance and a standard deviation are
built on differences, so they use `delta`, which maps an offset unit to the
absolute unit of the same size: kelvin for Celsius, Rankine for Fahrenheit. A
gradient of a Celsius field is in `K/m`. unyt's own delta units
(`delta_degC`) would work in Tack, but kelvin is a unit every library reads,
and LLNL's units does not know `delta_degC`. A product that would multiply an
offset unit is refused: `derived` raises and asks for kelvin first.

**SI names only where a filter names its result.** `named` turns `Pa*m**3`
into `J` and `kg*m/s**2` into `N`. It decides by the unit's dimensions and
its size alone, so the result never depends on how the unit was written or on
the order of operands. It chooses from a fixed list, `_NAMED`, which leaves
out names that share dimensions with another (hertz and becquerel, gray and
sievert) and the siemens, which unyt does not know. A unit of another size,
such as `dyn*cm`, keeps its compound name. Filters call `named` where they
name what they compute (`dot`, `cross`, `upwind_flux`), never on every
product. A torque and an energy both fold to `J`; telling them apart is the
field quantities plan's.

**Mismatched units are refused, not converted.** Positions compared or moved
between datasets must be in one spatial unit, just as they must be relative to
one origin. A probe's points, `voxelize`'s image, `sph_interpolate`'s target,
the pieces of a `PartitionedDataSet`, the boxes of an `AMRDataSet` and an
octree's probe points are refused in a second known spatial unit
(`relative_positions`, `units.check`, `units.common`). Values a filter adds
together are refused the same way: `composite`'s components, and a field
combined over pieces or boxes by `integrate`, `statistics`, `deposit` or
`probe`. The message names both units and `convert`. Converting silently would hide a mistake in the data, and an
explicit `convert` costs one line.

**Units of pieces are agreed over every rank in one gather.** A rank with no
piece has no unit to give, and if each rank checked alone, ranks would
disagree about whether to raise. `partitioned._agreed_units` and the AMR
constructor gather every rank's units and compare the whole list on each rank,
so every rank raises alike.

**Converting the geometry converts the origin.** `convert(data, "m")` scales
the stored positions on the device and the origin in double precision on the
host, so survey coordinates in feet become metres without losing digits. An
image stays an image (its corner and spacing scale) and a rectilinear grid
keeps its axes. A spatial unit with an offset is refused. An integer field
converts only when the conversion is a relabelling, since its values cannot
hold the scaled ones. The geometry is the dataset's to convert: converting the
geometry field alone would leave the origin in the old unit.

**A plain number is in the parameter's unit.** A parameter that is a length,
a threshold or a step size takes a quantity and converts it, offsets included,
so `"20 degC"` works on a field in kelvin. A plain number is never touched,
as before units existed. A quantity given where the dataset or field has no
unit is refused, since there is nothing to convert to. A string that names a
field is the field, not a quantity.

**A user's kernel states its result's unit.** Tack infers no unit through a
kernel. A user who makes a field from a kernel passes `unit=`, and
`interpolate(..., unit=)` asks for the unit, since a function's code does not
say it.

## What the unit libraries cost

Parsing or combining a unit with unyt takes tens of microseconds, which is
nothing for metadata read once per filter call. Importing unyt takes about
0.3 s once its files are cached (sympy about 0.17 s, unyt about 0.11 s), and
about 2.4 s the very first time. Hence the lazy import and the strings answered
without it.

Three libraries were compared:

| | unyt | pint | LLNL `units-llnl` |
|---|---|---|---|
| form | pure Python, on numpy and sympy | pure Python, light dependencies | a compiled extension |
| Python | 3.11 and later | 3.12 and later | 3.10 and later |
| parse or combine a unit | 40–60 µs | 3–6 µs | |
| scaled units (`"3.0857e21*cm"`) | yes | refused: code units need a registry per dataset | |
| `^` | no | yes | yes |
| US survey foot | no | yes | no (reads `ftUS` as the international foot) |

unyt runs on every platform Tack does, supports Python 3.11 as Tack does,
and its scaled units let code units be plain strings. yt, which reads RAMSES
and SPH data, is built on it, and that is the data Tack's point cloud, SPH,
AMR and octree filters read too. Its gaps each cost a line: `^` is translated, and the survey foot
is one registry entry. pint is faster and reads `^` and survey feet natively,
but needs Python 3.12 and cannot write a scale factor in a unit, so two
outputs with different code lengths would each need a registry carried with
the dataset. pint and its dependencies install in about 5 MB against sympy's
56 MB, which alone did not outweigh that. LLNL's package is a compiled
extension whose wheels did not cover every platform Tack runs on (Linux
aarch64 and macOS x86_64 were missing when it was compared).

## How units cross to and from VTK

VTK 9.7.1 keeps one unit per array, the free-text information key
`UNITS_LABEL`. The interop reads and writes it on point and cell data, on the
points' array, on a rectilinear grid's axes, and on a HyperTreeGrid's arrays
and axes. An image has nowhere to keep its spatial unit, so it is lost on the
way to VTK and unknown on the way back.

- **A label that is no unit is dropped with a warning.** VTK's labels are free
  text. `_units_label` keeps a label only if it parses, and otherwise makes
  the unit unknown and warns, rather than guess.
- **Tack writes its canonical spelling** (`kg*m**2/s**2`, `°C`), which LLNL's
  units library reads.
- **The label goes on the stored array.** VTK's `point_data[name] = array`
  stores a copy without the array's information, so `_label` sets the label on
  the array VTK holds after the assignment.
- **The key's own calls.** Reading the key through the information object
  resolves an overloaded call on every kind of key, about 3 µs a call, and an
  AMR hierarchy reads thousands. `_units_label` calls the key's `Has` and
  `Get` directly, and the AMR reader asks `HasInformation` first, since
  `GetInformation` makes an information object an array lacks.

The unit strings themselves were compared between LLNL's units library, which
VTK's own unit work uses in C++, and Tack's `tack.dataset.units`. On 95 common
units (SI with prefixes, derived SI, imperial, CGS, astronomy, compound units,
temperatures) they agree on SI and prefixed units, compound units, `degC` and
`degF` with their offsets, and LLNL's valid simplifications such as `Pa*m^3`
to `J`. The differences are of three kinds:

- **Strings LLNL writes that unyt cannot read:** `h` for the hour (unyt:
  `hr`), a number glued to a unit for units without a name (`1852m`,
  `1e-05N`), and names unyt lacks (`S`, `gal`, `mi`, `ppm`, `Gy`). Tack drops
  these with a warning.
- **Strings both read with different meanings, silently:** `kt` (unyt's knot,
  LLNL's kilotonne), `yr` (unyt's Julian year of 365.25 days, LLNL's 365), and
  so `ly`, `ftUS` (LLNL reads the international foot), and `mol` (a count in
  unyt, the SI base unit in LLNL).
- **Units only one side knows:** `Msun` and the other astronomical units, and
  `delta_degC`, are unknown to LLNL.

Over all of unyt's 145 symbols, 76 agree, 24 are unknown to LLNL, 22 LLNL
reads with other dimensions (it reads an unfamiliar name as a product of the
symbols it finds), 8 with other values, and 15 were not checked. pint's 1,071
names show the same pattern: 553 agree, 264 unknown, 161 other dimensions,
75 other values. So a check at the boundary must compare dimensions as well as
factors.

## Considered and not done

- **A check of each label against VTK's own conversion.** For each unit read
  from VTK, ask VTK's unit conversion for the factor and dimensions of its
  string, compare with unyt's, and make the unit unknown with a warning on a
  mismatch. That would catch every silent mismatch above with no table. VTK
  9.7.1 has no unit conversion to ask, so this waits for VTK's per-array
  units ([Units in VTK](https://discourse.vtk.org/t/units-in-vtk-proposal/16618)),
  along with a small translation table (`h` to `hr` on the way in) and a
  shared list of test units for both projects. Until then, a label that both
  sides read differently passes silently.
- **A unit per component.** VTK's proposed per-array units allow one per
  component. Tack splits such a field into one field per quantity instead; see
  the field quantities plan.
- **pint, LLNL's library, or an algebra of Tack's own.** See the comparison
  above. An algebra of Tack's own (SI base exponents and a scale) has no
  platform risk but is more work, and unyt with one registry entry gives most
  of it.
- **The library optional.** Derived units would then differ between machines.
- **Folding to SI names on every product.** It would rename units the user
  wrote, and a reduction that depends on operand order gives different names
  for one unit. `named` runs only where a filter names its result. It does not
  run on integrals: `integrate` of a pressure over a volume stays `Pa*m**3`.
- **Converting mismatched units silently.** Refused, as above.
- **Units inferred through users' kernels.** A pass over Tack's IR could
  carry units from a kernel's parameters to its result, as VTK's calculator
  carries a stack of units through its bytecode. Not needed yet: a user's
  kernel states its result's unit.
- **Logarithmic units.** Radar reflectivity (dBZ), sound levels (dB SPL), RF
  power (dBm), pH and astronomical magnitudes appear in data Tack visualizes,
  and no library handles them well. unyt knows only `dB`, `B` and `Np`, with
  no reference levels, and LLNL's library converts several of them wrongly.
  In Tack a logarithmic unit is a label: it is kept where the quantity is
  kept, and a filter that would derive a unit from it fails, since unyt
  refuses to multiply it. Making derived results unknown, and converting a
  short tested list (dBZ, dBm and dBW, dB SPL, pH, AB magnitudes) to linear
  units with Tack's own code, are not done.
- **Coordinate reference systems.** A CRS is more than a unit (a datum, a
  projection), and pyproj owns the transformations. The survey foot is the
  only part units need.
- **UDUNITS strings** (`m s-1`, `kg m-3`, as CF metadata writes them).
  Neither unyt nor pint reads them, and Tack has no reader that meets them.
- **`^` and the survey foot in unyt itself.** Both are small additions to
  unyt that would let Tack drop its translation and its registry entry. They
  are not made.
