### Added

- `tack.expr.compile_many` takes `parameters`, numbers the expressions use by name, whose values can be
  given again at each call without compiling, and with `rates=True` also gives the derivatives with
  respect to them, in up to three directions a call.
