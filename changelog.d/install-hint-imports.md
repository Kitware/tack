### Fixed

- With tack-core installed alone, `import tack.dataset`, `from tack import
  dataset` and their submodules (and `tack.interop`, `tack.expr`,
  `tack.rendering`) say which package to install, as the attribute did, through a
  finder tack-core puts last on `sys.meta_path` (#539).
  `importlib.util.find_spec("tack.dataset")` still gives `None` for a package
  not installed.

### Changed

- With tack-dataset or tack-rendering not installed, the attribute
  (`tack.dataset`, `tack.rendering`, ...) raises `ModuleNotFoundError`, with the
  install hint, rather than `AttributeError`, so `from tack import dataset` can
  say it too: `hasattr(tack, "dataset")` and `getattr(tack, "dataset", None)`
  raise it as well. Ask `importlib.util.find_spec("tack.dataset")` instead (#539).
