### Added

- `Field.from_components` exposes scalar and vector quantities from a packed
  array as fields sharing its storage, each with its own unit and optional kind.
- Fields and dataset geometry accept ordered component units, including
  `("m", "m", "s")` for survey coordinates. `Field.component` selects a
  column with its unit, and `convert` accepts a target unit per axis.
