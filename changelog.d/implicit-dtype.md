### Added

- `scalar_dtype` on implicit arrays (`tack.arrays`): the type of one component of
  their values, as on a `tack.Array` (#824).

### Changed

- **Breaking:** `dtype` of an implicit array whose values are vectors is the vector
  type, as a stored array's is: `UniformCoordinates((2, 2, 2)).dtype` is
  `tack.vec(3, tack.f32)`, not `tack.f32`. Use `scalar_dtype` for the component type.
