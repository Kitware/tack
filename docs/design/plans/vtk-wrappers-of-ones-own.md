# VTK wrappers of one's own filters

**Status: proposed.** Issue [#546](https://github.com/Kitware/tack/issues/546),
2026-12-06.

## Summary

[Write a filter](../../visualization/write-a-filter.md) promises that a filter of
one's own can do anything Tack's built-ins do, with the same public names.
[The VTK guide](../../visualization/vtk.md#write-your-own-vtk-algorithm) shows how
to make one a VTK algorithm: subclass `TackAlgorithm` and write `compute`.

Tack's own wrappers are mostly shorter than that. They name their function
(`FUNCTION = "threshold"`), and the class gets a parameter for each of the
function's arguments and a `compute` that calls it. Three bases do the rest:
- a filter that adds fields to its input (the output is the input with them),
  run box by box on an AMR hierarchy;
- a filter whose function takes a partitioned dataset whole;
- a filter of particles, whose seeds come from port 1.

None of this is open to a filter of one's own. `FUNCTION` must name a
`tack.dataset` function, and the three bases are private (`_FieldAlgorithm`,
`_Whole`, `_Seeded`). A library of filters on Tack that wants VTK wrappers
overrides a private method and subclasses private classes, or rewrites what they do.

This plan opens them:
- `FUNCTION` takes the function itself;
- the three bases become `FieldAlgorithm`, `WholeAlgorithm` and `SeededAlgorithm`;
- `Parameter` joins `__all__`, as the guide's example already imports it.

Nothing existing changes behaviour.

## What exists today

All in `tack/interop/vtk/algorithms.py`:

- **`TackAlgorithm` (public).** A class with `FUNCTION` set gets a `Parameter` for each argument but the data (`__init_subclass__`, through `_function()`, which is `getattr(tack.dataset, FUNCTION)`), and its `compute` calls the function. `FIELDS`, `IMPLICIT`, `DATASETS` and `EXCLUDE` say how arguments are read.
- **`Parameter`.** The descriptor a wrapper's parameters are: a default, a doc string, and the algorithm marked modified when set. Not in `__all__`, but imported by the guide's example.
- **`_FieldAlgorithm(TackAlgorithm)`.** The output is the input, shallow-copied, with the function's result added as fields (`new_fields`). On an AMR hierarchy it runs box by box. 22 built-in wrappers derive from it directly.
- **`_Whole(TackAlgorithm)`.** `execute` gives the whole partitioned dataset to `compute` rather than one piece at a time (7 built-in wrappers, and `_Seeded`).
- **`_Seeded(_Whole)`.** `seeds`, or where that is unset the points of the data on input port 1 (`SetSourceConnection`), as `vtkStreamTracer` takes its seeds (2 built-in wrappers).

## Decisions

### D1. `FUNCTION` takes a function

`FUNCTION` is a `tack.dataset` function's name, as now, or the function itself. Every
use goes through `_function()`, so the change is one line there, and the generated
parameter docs name the function by its `__qualname__`:

```python
class Lambda2(FieldAlgorithm):
    FUNCTION = staticmethod(my_filters.lambda2)    # a function of one's own
    FIELDS = ("velocity",)
```

`staticmethod` keeps a plain function from binding as a method when read from an
instance. A bare function also works: Tack reads it through the class.

**Recommendation: yes.** The alternative, a `MODULE` naming where `FUNCTION` lives,
is a second attribute that says less than the function itself.

### D2. The three bases, public

`_FieldAlgorithm`, `_Whole` and `_Seeded` become `FieldAlgorithm`, `WholeAlgorithm`
and `SeededAlgorithm` in `__all__`, documented as `TackAlgorithm` is. The
built-in wrappers use the public names. The private names stay as aliases for one
release, then go.

**Recommendation: yes.** Each is what a filter of one's own of that kind needs, and
none can be written outside Tack without copying its handling of AMR boxes, pieces
and the converted-dataset cache.

### D3. `Parameter` in `__all__`

`Parameter` is already in the guide's example. It joins `__all__`, so type checkers
and the reference pages treat it as public.

**Recommendation: yes.**

### D4. The guide

"Write your own VTK algorithm" in the VTK guide gains a second checked example. It
wraps a function of one's own from Write a filter as a `FieldAlgorithm`, by
`FUNCTION`, on an image and on a partitioned dataset. The guide also gets one paragraph
on each base: when each is the right one, and what it does with pieces and AMR.

**Recommendation: yes.**

## Tests

In `test_vtk_algorithms.py`:
- **Function of one's own:** a `FUNCTION` callable gives the class one parameter per argument, with the function's defaults, and the class runs it.
- **`FieldAlgorithm`:** adds its field to an image, to each piece of a partitioned dataset and to each box of an AMR hierarchy.
- **`SeededAlgorithm`:** takes its seeds from port 1.
- **Old names:** the private aliases still work.
- **Docs:** the reference page and the guide's checked example cover the new names.

## Not in this plan

- Temporal wrappers (`CONTINUE_EXECUTING` over time steps) for streamed filters of one's own. Tack's temporal filters' wrappers are built differently, and would be a plan of their own if wanted.
- A registry of third-party wrappers for ParaView's plugin generator.

## Work

One pull request after this plan is accepted: D1-D4, the tests and a `changelog.d`
entry.
