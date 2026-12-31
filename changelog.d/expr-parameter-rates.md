### Added

- `tack.expr.compile_many` takes `parameters`, numbers the expressions use by name, whose values can be
  given again at each call without compiling, and with `rates=True` also gives the derivatives with
  respect to them, in up to three directions a call.
- `tack.expr.compile_vjp`: the derivatives of weighted sums of expressions over a dataset's points with
  respect to all their parameters, and to the scalar fields they read, from one launch.
- `tack.expr.compile_many(outputs=)`: `grad()` and the other derivatives take the name of an expression before
  them, as they take that expression written out.
