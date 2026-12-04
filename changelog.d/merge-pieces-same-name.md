### Fixed

- `td.merge_pieces` merges a point field and a cell field of one name (keyed
  `(name, space)`, as a VTK dataset's point and cell arrays of one name
  arrive): it raised a `KeyError`, since the fields' messages were keyed by
  the text of the pair.
