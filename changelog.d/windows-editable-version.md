### Fixed

- On Windows an editable install's version was read from its metadata, not its
  `pyproject.toml`: the `file:///C:/...` URL's path does not open there.
