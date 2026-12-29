# Units and quantities reference

A field's values are numbers; what they measure is its **unit**. Tack keeps
units on fields, not arrays: an array is storage and a field is meaning, so
kernels, devices and implicit arrays never see a unit. A unit is a string such
as `"m/s"`, `"K"` or `"Msun/kpc**3"`, kept in [unyt](https://unyt.readthedocs.io)'s
canonical spelling, so `"m/s"`, `"m*s**-1"` and `"m/s^1"` are one unit. `None`
is **unknown**, which is not the same as `"dimensionless"`: nothing derived
from an unknown unit is guessed.

A vector field can carry an ordered tuple of units. `field.component(i)`
reads column `i` with its unit. Geometry uses the same convention for
coordinates and the dataset origin. For example, `data.axis_units` can be
`("m", "m", "s")` for easting, northing and travel time.

## Where units come from

- `Field(space, values, unit=)`; `DataSet(..., unit=)`, `uniform_grid`,
  `rectilinear_grid` and `point_cloud` take `unit=` for the geometry, and
  `point_cloud(..., units={name: unit})` for its fields. A geometry `Field`
  brings its own unit.
- `OctreeDataSet(..., units={name: unit})` (and `from_cells`): octree fields
  are arrays, so their units are a mapping; the spatial unit is the roots'.
- The VTK interop reads and writes `UNITS_LABEL` on field arrays and on
  the array of point coordinates. For rectilinear grids and HyperTreeGrid
  root coordinates, Tack reads the X axis label as the geometry unit. Export
  writes that unit on every axis without converting coordinate values. An
  image loses its spatial unit on export. An unrecognized VTK label gives a
  warning and an unknown unit. Tack reads `^` as a power.

Code units are scaled units, `"3.0857e21*cm"`, which need no registry of
their own. Besides unyt's units, Tack knows the US survey foot, `ftUS`
(1200/3937 m): State Plane coordinates and older LiDAR use it, and it differs
from the international foot by 2 parts per million, metres at survey
coordinates.

## What keeps a unit

Filters carry fields through `carry`, so every field a filter takes along
keeps its unit: clip, slice, threshold, extracts, contour (with
`contour_value` in the contoured field's unit), tetrahedralize, shrink, warp,
transform, probe, pieces, ghost cells, merging and `to_device`. So do the
filters whose result is the same quantity: `project`, `values_at_centers`,
traces, `magnitude`, `voxel_downsample`'s means, SPH interpolation, and
`cell_centers` and `face_centers` (positions, in the spatial unit).

Cylindrical and spherical coordinates give an unknown spatial unit, since an
angle and lengths are no one unit.

## Derived units

Filters that compute a new quantity derive its unit from their inputs':

| Filter | Unit |
|---|---|
| `gradients` | the field's per spatial unit; `flow_quantities`' divergence and vorticity the gradient's, the Q-criterion its square |
| `jump` | the field's |
| `dot`, `cross` | the product of the two, by its SI name where it has one (`N` times `m` is `J`) |
| `composite` | each input field's unit, in component order |
| `log_values` | a pure number, of a pure number (a dimensioned field is refused) |
| `cell_geometry` | measures in the spatial unit to the cells' dimension (`m**3`, `m**2`, `m`), centroids in it |
| `face_geometry`, `edge_lengths` | areas in the spatial unit to the faces' dimension (an edge's length on a surface), unit normals pure numbers; lengths in it |
| `net_flux`, `divergence`, `perot` | the flux's; it over the cells' measure; the faces' components' |
| `statistics` | `Statistics.unit` and `weight_unit`, and `unit_of(name)` for each number: the mean, extremes and deviations in the field's unit, the variances in its square, `sum` times the weights', skewness and kurtosis pure numbers |
| `deposit` | counts pure numbers, sums, means and extremes in the field's; `per_volume` over the cells' measure (`1/m**3`, `kg/m**3`) |
| `sph_density`, `sph_interpolate` | the mass per volume; the field's, times `m / (rho L^d)` (a pure number for consistent units) |
| `halo_catalog`, `outliers`, `point_normals` | masses in the mass field's, radii and centres and mean distances in the spatial unit; normals pure numbers |
| `advect`, `streamlines` | `time` in the spatial unit over the velocity's |
| `interpolate(..., unit=)` | what the caller says: a function's code does not say its unit |

A difference of values with an offset zero -- degrees Celsius or Fahrenheit --
is in the absolute unit of the same size, kelvin or Rankine: gradients, jumps,
variances and deviations. Such values are not multiplied (`dot` refuses them):
convert to kelvin first. Labels, ids, flags and counts that are not
quantities (`region`, `cell_ids`, `outlier`, `neighbors`) have no unit, and a
result computed from a bare number -- `upwind_flux`'s constant velocity, a
mass given as one number, the potential's `G` -- is unknown.

A gradient of a field in decibels still computes its values. Its unit is
unknown (`None`), as for other products or nontrivial powers of logarithmic
units (`dB`, `B`, `Np`). Multiplication by a pure number preserves the
logarithmic unit.

## Quantities as parameters

A parameter in a unit takes a quantity: a string such as `"10 cm"`, a pair
`(value, unit)` (the value a number or an array), or a unyt or pint quantity.
It is converted to what the parameter is compared with; a plain number is
taken to be in that unit already, as before.

| Parameter | Converted to |
|---|---|
| `voxel_downsample`'s size; `radius=` of `outliers`, `connected_components`, `point_normals`, `ghost_points`; `periodic=` boxes; `PointLocator`'s bin size and `neighbors`' radius; SPH smoothing lengths given as one number; the halo catalogue's softening; `slice_plane`'s origin and distances | the spatial unit |
| `threshold`'s and `threshold_points`' bounds, `contour`'s values, `clip`'s value by a field | the field's unit, offsets included (`"20 degC"` on a field in kelvin) |
| `advect`'s and `streamlines`' step size | the spatial unit over the velocity's |
| a mass or density given as one number to SPH or the halo catalogue, `upwind_flux`'s velocity | none: the quantity brings its unit, so the result has one (`mass=(1e10, "Msun")` makes densities in `Msun/kpc**3`) |

A quantity needs a unit to convert to: one given for a dataset or field of
unknown unit is refused, as is one for an implicit function's values, which
have none. A string that names a field (`smoothing_length="h"`) is the
field.

## Mismatches are refused

Positions compared or moved between datasets must be in one spatial unit, as
they must be relative to one origin: probe's points, pieces of a
`PartitionedDataSet`, the boxes of an `AMRDataSet` and an octree's probe
refuse two known units, naming both and `convert`. An unknown unit cannot be
checked, so it is not refused.


## Kinds

A field's kind (`Field.kind`, a `td.Kind`) is what its values are, beside
the unit they are in; see [what the values are](../../data/units-coordinates-time.md#what-the-values-are-kinds)
for the parts and an example. Kinds and units meet in three places:

- **Each registered kind has a reference unit** (`Kind.reference_unit`), the
  registry's: Pa for a `Pressure`, m/s for a `Velocity`. A field's unit must
  have its dimensions, `units.same_dimensions(unit, kind.reference_unit)`, so
  any unit of pressure will do. An unknown unit is not checked.
- **Converting changes the unit and keeps the kind**: `convert(data, "psi",
  "p")` rescales a `Pressure` field and leaves it a `Pressure`.
- **Quantities as parameters do not involve kinds.** A parameter such as
  `"10 cm"` is converted to the unit of the field or positions it applies to,
  whatever their kind.

The registry (`tack.dataset.kinds`) is seeded with CGNS's data names and
their units, the same names tack.expr's `fx.cgns()` reads, and a few
extensive totals the densities integrate to (`kinds.density_of("Density")`
is `Kind("Mass")`). `kinds.add(name, unit, rank, ...)` registers another.
Flux densities (`MagneticFluxDensity`, `CurrentDensity`, `HeatFlux`, the
`Momentum` density) have no variance yet: they turn as `HDiv` fields do, by
the contravariant Piola map, which needs a density weight a kind does not
record.

Filters keep a kind where they keep the values (see [What keeps a
unit](#what-keeps-a-unit)): `carry` keeps a carried field's kind where it
still fits the field, `project` keeps it, and so do `to_device` and
`convert`. `ghost_cells` keeps each piece's; `merge_pieces` and an
`AMRDataSet`'s box set have the one kind their pieces share, unknown where a
piece's is, and refuse two known ones. A derived unit's kind is unknown: a gradient of a `Pressure` has
no kind. `units.named` still folds a unit by its dimensions alone, so a
torque in `N*m` shows as `J`; telling them apart by kind is planned
(`docs/design/plans/field-quantities.md`).

For conversion, see [Connect Simulation Data](../../data/connect-simulation-data.md).
