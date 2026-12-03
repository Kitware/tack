### Changed

- `average_down` sums an extensive cell field (`Field.kind.extent`) onto the
  coarse cells it covers, where it averaged it, and refuses an extensive point
  field: the coarse points take the fine points' values at their places, which
  loses the amounts between (#467).
