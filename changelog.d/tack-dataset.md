### Changed

- **Breaking:** the `tack-vis` package is `tack-dataset`, and is on PyPI beside
  `tack-core`, released with it at one version: `pip install tack-dataset`.
  Imports are unchanged (`tack.dataset`, `tack.interop`). `tack-vis` was never
  on PyPI; an install from the repository names the new package and its
  directory (`#subdirectory=packages/tack-dataset`).
- The field expressions developed as the `tack-expr` package are `tack.expr`,
  in tack-dataset.

### Deprecated

- `import tack_expr`: use `import tack.expr`. The old name imports `tack.expr`
  with a `TackDeprecationWarning` until 0.9.
