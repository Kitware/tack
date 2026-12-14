# Expressions

`tack.expr`, in the `tack-dataset` package, computes fields from formulas
over fields: text in the syntax of VTK's calculator (`vtkArrayCalculator`,
ParaView's Calculator), or the same expression written with Python's
operators on fields. It checks the expression's types and units and compiles
it to one Tack kernel, which runs wherever the dataset lives.
[Compute with expressions](../../visualization/expressions.md) teaches it;
this page lists what it exports, from their docstrings.

```python
import tack.expr as fx

speed = fx.evaluate("mag(velocity)", data, at="points")            # text
q = fx.evaluate(fx.qcrit(fx.ref("velocity")), data, at="cells")      # Python
```

It began as the package `tack-expr`, imported as `tack_expr`. That name still
imports `tack.expr`, with a `tack.TackDeprecationWarning`, until 0.9.

## The syntax

| Kind | Written |
|---|---|
| Numbers, names | `2.5e-3`, a field's name, `"a name with spaces"` in quotes |
| Arithmetic | `+ - * / % ^` (`^` is a power, right-associative) |
| Comparisons | `< <= > >= == != <>` (`=` is `==`), giving 1 or 0 |
| Logic | `and or not`, `&& \|\| !`, `& \|` |
| Choice | `condition ? a : b`, or `where(condition, a, b)` |
| Components | `velocity[0]`, `u_X`, `u_Y`, `u_Z`, a tensor's `T_XY` |
| Scalar functions | `abs sqrt exp ln log log10 sin cos tan asin acos atan sinh cosh tanh ceil floor sign sgn min max clamp` |
| Vectors | `vec dot cross mag mag2 norm outer`, `iHat jHat kHat` |
| Tensors | `trace det inv transpose sym skew dev ddot eigvals vonmises identity` |
| Derivatives | `grad div curl laplacian qcrit` |
| Between entities | `points cells owner neighbor fsum` |
| Complex values | `real imag conj arg phase`, `abs` for the modulus, `2j` |
| Names of the syntax | `coords coordsX coordsY coordsZ pi true false` |

The precedence, loosest first: `?:`, `or`, `and`, comparisons for equality,
the ordering comparisons, `+ -`, `* / %`, unary signs, `^`, `[ ]`.

**Units.** A field's unit comes from `td.Field.unit`. Functions such as `exp`
and `sin` take dimensionless arguments, a sum's terms must agree, and a bare
number takes the unit of what it meets. The result's unit is the field's
(`evaluate`'s `units=` and `fields=` say how to read fields without one).

**Where the result lives.** `at` is `"cells"`, `"points"`, `"faces"` or a
space: `L2` of any order evaluates at every node of every cell, `H1` needs
continuous fields (or `project=True`, which evaluates into `L2` and averages
into `H1` with `td.project`). A field with a basis is evaluated through it;
values on other entities need `points`, `cells`, `owner`, `neighbor` or
`fsum`.

**Invalid values.** `replace_invalid` replaces NaN and infinite results, and
may itself be NaN or an infinity: kernels take NaN and infinite constants on
every backend since 0.8.

## Evaluating

::: tack.expr.evaluate

::: tack.expr.evaluate_complex

::: tack.expr.compile_expression

::: tack.expr.Compiled

::: tack.expr.compile_many

::: tack.expr.clear_cache

::: tack.expr.ExprError

## Expressions as fields

An expression given where a filter takes a field is evaluated wherever the
filter reads it, in each piece of a `PartitionedDataSet` too.

::: tack.expr.field

::: tack.expr.Expression

::: tack.expr.ref

## In your own kernels

::: tack.expr.function

::: tack.expr.Function

::: tack.expr.for_each

## Expressions in Python

`fx.ref(name)` (or a `td.Field`) is an `Expr`: Python's operators, NumPy's
ufuncs and the functions below combine them into the expression the text
would give.

::: tack.expr.Expr

### Scalars

::: tack.expr.where

::: tack.expr.minimum

::: tack.expr.maximum

::: tack.expr.clamp

### Vectors

::: tack.expr.vec

::: tack.expr.dot

::: tack.expr.cross

::: tack.expr.mag

::: tack.expr.mag2

::: tack.expr.norm

::: tack.expr.outer

### Tensors

::: tack.expr.trace

::: tack.expr.det

::: tack.expr.inv

::: tack.expr.transpose

::: tack.expr.sym

::: tack.expr.skew

::: tack.expr.dev

::: tack.expr.ddot

::: tack.expr.eigvals

::: tack.expr.vonmises

### Derivatives

::: tack.expr.grad

::: tack.expr.div

::: tack.expr.curl

::: tack.expr.laplacian

::: tack.expr.qcrit

### Between entities

::: tack.expr.points

::: tack.expr.cells

::: tack.expr.owner

::: tack.expr.neighbor

::: tack.expr.fsum

### Complex values

::: tack.expr.real

::: tack.expr.imag

::: tack.expr.conj

::: tack.expr.arg

::: tack.expr.phase

### Names of the syntax

| Name | Is |
|---|---|
| `fx.coords` | each output location's position, the text's `coords` |
| `fx.pi` | π |
| `fx.identity` | the 3x3 identity tensor |

## The field dictionary

Names, units and aliases of fields as a code writes them, so an expression
reads a field by its standard name.

::: tack.expr.FieldDictionary

::: tack.expr.Entry

::: tack.expr.cgns
