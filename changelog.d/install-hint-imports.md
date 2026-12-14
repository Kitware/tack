### Fixed

- With tack-core installed alone, `import tack.dataset`, `from tack import
  dataset` and their submodules (and `tack.interop`, `tack.expr`,
  `tack.rendering`) say which package to install, as the attribute did, through a
  finder tack-core puts last on `sys.meta_path` (#539). The attribute
  (`tack.dataset`) now raises that `ModuleNotFoundError` rather than an
  `AttributeError`, so the `from` form can say it too.
