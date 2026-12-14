### Fixed

- A unit derived from a logarithmic unit (`dB`, `B`, `Np`) raised to a power or
  multiplied by another, as a gradient of a field in decibels makes, is unknown
  (`None`). It raised unyt's `InvalidUnitOperation` (#619).
