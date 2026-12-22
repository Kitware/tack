# Derivatives of expressions by their parameters

**Status: proposed.** Issue [#734](https://github.com/Kitware/tack/issues/734),
2026-12-19. An implementation is in review beside it, so that each decision can
be judged on code and measurements; any of them can still change.

## Summary

`tack.expr` differentiates an expression in space (`grad`, `div`, `curl`), but
not by the numbers in it. This plan names those numbers as **parameters**, and
gives two derivatives with respect to them:

- **forward**: the rate of change of each value as some parameters change, at
  every point;
- **reverse**: the derivatives of a weighted sum over the points with respect
  to all the parameters, from one launch however many there are (a
  vector-Jacobian product).

It stays inside `tack.expr`. Kernels written by hand are not differentiated.

## Why

- **Shape design.** An implicit body is an expression of its dimensions. A
  flow solver's adjoint ends with a weight at each mesh point near the wall,
  `dJ/dd`, and needs `sum(dJ/dd * dd/dp)` for every dimension `p`. trame-cad's
  front wing has 26 of them.
- **Differences fall short.** Evaluating the body twice per parameter costs two
  launches each, and in single precision a step small enough to be accurate is
  lost in rounding.
- **Fitting.** The constants of a material law or a closure, fitted to data,
  need the same weighted sum.
- **Values that change often.** A parameter given at each call needs no
  parsing, where a number in the text does. This part is useful without any
  derivative.

## What exists today

- `_derivative.Derivative` compiles an expression so that each scalar carries
  a 3-vector, its gradient, and each vector a matrix. `_second.Second` adds
  Hessians, for `grad()` inside a derivative.
- Numbers in the text are scalar arguments of the kernel, or one array past 256
  of them, so expressions that differ only in their numbers share a kernel.
- `compile_many(..., outputs=)` lets an expression use the names before it,
  each computed once.

## D1. Named parameters

**Recommendation:** `compile_many(expressions, data, parameters={"r": 0.5})`.
An expression reads `r` by name, and a call can give other values:
`compiled(data, parameters={"r": 0.6})`. The kernel reads them from one array.
A parameter hides a field of the same name, as an output's name does.

They are numbers without units. An expression with units or a field dictionary
refuses parameters, as it refuses `outputs`.

## D2. Forward: rates

**Recommendation:** `compile_many(..., parameters=..., rates=True)`, then
`compiled(data, rates=[{"r": 1}, {"a": 1, "b": -2}])`. Each entry is a
direction, the rate of change of some of the parameters. Beside each scalar
`d` the result has a 3-vector field `rate(d)`, one entry a direction.

Three directions a call, because the rules of `Derivative` then serve as they
are, with parameters in place of `x, y, z`. The cost is an unusual limit. The
alternative is a rule set of its own for any number of directions, or a loop
over launches inside the call, which can be added without changing the form.

## D3. Reverse: `compile_vjp`

**Recommendation:** a function of its own:

```python
back = fx.compile_vjp({"d": "mag(coords - {a, 0, 0}) - r"}, data, {"r": 0.5, "a": 0.0})
slopes, fields = back(data, {"d": weights})     # {"r": ..., "a": ...}, {}
```

`fields=["f"]` also gives the derivative by a scalar field's value at each
point. That is how the chain goes on into what computed the field, such as a
kernel written by hand with its own derivative.

It is separate from `compile_many` because it takes weights and returns sums
instead of fields. The expression's operations go onto a tape while it is
compiled, and one kernel computes a point's values and walks back over them, so
no tape is stored.

A call is more than that launch:

1. **The derivative kernel**, one launch. Points add into copies of the sums, to
   keep few writes to one place at once: 4096 copies of each parameter's, fewer
   when they would take more than 8 MiB together, or when there are fewer points,
   and always at least one.
2. **The reduction**, on the device (`segment_reduce`), to one number a parameter.
   It needs its own offsets and scratch, and reads back a small count to choose
   its path for long segments.
3. **The readback** of the result, one number a parameter, which is where the call
   waits.

So the copies of the sums take 8 MiB at most wherever one copy of each parameter's
fits in it, and the result read back is one number a parameter: for 1,000
parameters in double precision, 1048 copies and 8 KB. Each name in `fields`
adds an output of one value a point, which stays on the device.

## D4. Corners and zeros

**Recommendation:** at `min`, `max`, `abs` and conditions, the derivative of the
side the value took. At the zero of a length or a square root, 0.

The second is what a box's distance needs: `mag(max(q, 0))` is 0 everywhere
inside, and dividing by it would make every interior derivative NaN. It holds at
exactly zero: for any positive `a`, however small, `sqrt(a)` has `0.5 / sqrt(a)`.
`grad()` keeps what it does today, NaN at such a zero, with and without rates.

## D5. What the first version leaves out

**Recommendation:** refuse, with an error that says so:

- rates and weights of vectors and tensors (index them instead);
- the reverse pass at cells, faces and nodes: it runs at points;
- derivatives by a parameter of `div`, `curl`, `laplacian` and `qcrit`, and of
  `grad` of a field. `grad` of an expression of coordinates, parameters and
  constants is supported, as the distance to a gyroid divides by its own slope.

Naming an intermediate keeps its derivative. With `q = a * coordsX` before it,
`grad(q)[0]` is `grad(a * coordsX)[0]`: the same value, rate and reverse
derivative. The named expression is compiled again with its derivative, once
however often it is read. This holds for `compile_many(outputs=)` without
parameters as well.

## D6. Only expressions, for now

**Recommendation:** keep this to expressions, whose operations are few and
known. Differentiating any `@tack.kernel` is a much larger piece of work in
tack-core (loops, stores, atomics, memory for the tape), and nothing here
stands in its way: `compile_vjp` could be rebuilt on it with the same form.

## Measurements

The frame of trame-cad's drone: 57 expressions, 2,500 constants, of which 270
move with its 10 dimensions. One million points, RTX 4070 SUPER.

| | Double precision | Single precision |
|---|---|---|
| Reverse, all 10 dimensions | 64 ms | 7 ms |
| Forward, three directions | 58 ms | 6 ms |
| First call, compiling | 7 s | 8 s |

These are whole calls, the median of 25: the reverse ones include the reduction on
the device, the wait and the readback, with weights already there; the forward ones
include reading the rates back. In double precision the derivative kernel alone,
waited for, is 63 of the 64 ms.

A sum of 1,000 terms with a parameter each, over the same million points, takes
147 ms in double precision and 57 ms in single. A workspace of 32 MiB, enough for
all 4096 copies, makes neither faster.

## How it is checked

- Each function's rate against central differences in double precision.
- The reverse pass against the weighted sum of the rates, for the same
  expressions, to rounding.
- Closed forms: a sphere by its radius and center, a box by its sides, inside
  and out.
- Zero by itself, as the two modes could agree and both be wrong: at `a = 0`,
  `sqrt(a)` and `mag({a, 0, 0})` give exactly 0 in each mode, and `0.5 / sqrt(a)`
  for `a` down to 1e-36 in single precision and 1e-300 in double.
- `grad` of a name against `grad` of its expression written out, in each mode.
- A thousand parameters from one launch.
