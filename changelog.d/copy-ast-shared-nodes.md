### Fixed

- A kernel compiled after an error in an IPython or Jupyter cell no longer
  fails with `RecursionError`: IPython's traceback leaves `parent` links on the
  syntax nodes Python shares between all trees, which copying a kernel's tree
  followed without end.
