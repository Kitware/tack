# Kernels

A kernel is a Python function decorated with `@tack.kernel` whose body holds
exactly one parallel loop. Every iteration of that loop runs at the same
time, on its own GPU thread or in a share of the CPU's threads. Inside it you
write ordinary Python arithmetic, conditions and loops. Tack reads the
source, checks it, and compiles it for the device of the arrays you pass.

<!-- tack-check: kernels-loops -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

@tack.kernel
def blur(u, out):
    for i, j in tack.ndindex((1, u.shape[0] - 1), (1, u.shape[1] - 1)):
        out[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])

@tack.kernel
def segment_max(offsets, values, result):
    for s in range(len(result)):
        best = -1.0e30
        for k in range(offsets[s], offsets[s + 1]):     # bounds read from an array
            if values[k] < 0.0:
                continue
            best = max(best, values[k])
        result[s] = best

u = tack.array(np.arange(16, dtype=np.float32).reshape(4, 4))
out = tack.zeros((4, 4))
blur(u, out)
assert out.numpy()[1, 1] == 5.0 and out.numpy()[0, 0] == 0.0
result = tack.empty(2)
segment_max(tack.array([0, 3, 5]), tack.array([1.0, -7.0, 4.0, 2.0, 0.5]), result)
assert result.numpy().tolist() == [4.0, 2.0]
```

## The parallel loop

- It is one `for` statement directly in the kernel's body, not inside an
  `if`, a `while` or another loop. Its range is `range(n)`,
  `range(start, stop)` or `range(start, stop, step)`, with bounds from scalar
  arguments, `len(a)` or `a.shape[k]`.
- `for i, j in tack.ndindex(h, w)` is one parallel loop over two or three
  dimensions, slowest index first. An argument is a size or a
  `(start, stop)` pair, so `tack.ndindex((1, h - 1), (1, w - 1))` visits the
  interior.
- Iterations run in no order. `continue` skips the rest of one iteration.
  `break` out of the parallel loop is refused. Two loops belong in two
  kernels: calls run in program order, each seeing what earlier calls wrote.
- Statements before or after the loop may run many times per launch. They
  may only assign locals, read arrays and declare `tack.local_array`s, and
  every iteration starts from the values they set.
- Loops inside the parallel loop run in order within one iteration: `for`
  over a `range` whose bounds may come from arrays, `while`, `break`,
  `continue`. A recurrence goes in a parallel loop of one iteration,
  `for _ in range(1):`.

## Arguments, types and arithmetic

Arguments are positional: arrays, Python or NumPy numbers, implicit arrays
from `tack.arrays`, and `@tack.device_class` objects. A scalar is a runtime
value, so a new value reuses the compiled kernel. A Python `float` is `f32`,
or `f64` when any array argument is `f64`. A Python `int` is `i32`, or `i64`
when it does not fit.

An array takes one index per dimension, `grid[i, j]`, or one flat row-major
index, `grid[k]`. Another count raises `TypeError` at the call. An index must
lie inside the array: a negative index does not count from the end in a
kernel, and only debug mode checks.

The types `tack.i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `f32`
and `f64` are also casts: `tack.f64(x)`, `tack.u32(bits)`. `float(x)` is
`f32` and `int(x)` is `i32`, truncating toward zero. A literal such as `0.1`
takes the precision of what it meets: `x[i] * 0.1` is `f64` for an `f64` `x`.

- `/` always divides as floating point: `7 / 2` is `3.5`, an `f32`. For an
  `f64` quotient cast first: `tack.f64(a) / b`.
- `//` rounds down and `%` takes the divisor's sign, as in Python: `-7 // 2`
  is `-4`, `-7 % 2` is `1`. For a cell index use `int(floor(x))`, since
  `int(-0.3)` is 0.
- Integers wrap at their width, and casts keep the low bits:
  `tack.u8(-1)` is 255.

Math builtins need no import: `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`,
`atan`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `exp2`, `log`, `log2`,
`log10`, `floor`, `ceil`, `abs`, `pow`, and `min`/`max` of two or more
values. `math.sqrt` and `math.pi` work too. `tack.math` adds `fract`, `mix`,
`clamp`, `saturate`, `step`, `smoothstep`, `sign`, `length`, `distance` and
`normalize`. Comparisons give 1 or 0. `and`, `or` and `a if c else b`
short-circuit, so `a[i - 1] if i > 0 else a[i]` never reads `a[-1]`.

## Vectors and matrices

In a kernel `tack.vec3(x, y, z)`, `tack.vec3(s)` and a list `[x, y, z]` build
vectors. `tack.mat3(row0, row1, row2)` and `tack.identity(3)` build matrices,
up to 4×4. On the host the same names are element types (see `arrays`).

- Components: `v.x`, `v.y`, `v.z`, `v.w`, `v[k]`, `m[i, j]`. They are
  writable on locals and on array elements (`p[i].x += 1.0`). A local is a
  copy: store it back.
- Operators and math builtins act per component, so `*` of two vectors is
  not a dot product. Methods: `dot`, `cross`, `norm`, `norm_sqr`,
  `normalized`, `sum`, `min`, `max`, `outer_product`.
- `A @ B` and `A @ v` multiply matrices. `A.transpose()` and `A.trace()`
  work on any matrix. `determinant()` and `inverse()` work on 2×2 and 3×3,
  and `inverse()` does not check for a zero determinant.
- A vector comparison is a mask. Use `any(mask)`, `all(mask)` or
  `tack.select(mask, a, b)`. `if mask:` is refused.

<!-- tack-check: kernels-vectors -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

@tack.kernel
def normals_and_solve(points, triangles, normals, matrices, x):
    for t in range(len(triangles)):
        ids = triangles[t]                           # a vec3 of i32
        a = points[ids.x]
        normals[t] = (points[ids.y] - a).cross(points[ids.z] - a).normalized()
        m = matrices[t]
        x[t] = m.inverse() @ [2.0, 2.0, 2.0] if abs(m.determinant()) > 1e-12 else tack.vec3(0.0)

points = tack.array(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), tack.vec3())
triangles = tack.array(np.array([[0, 1, 2]], np.int32), tack.vec3(tack.i32))
matrices = tack.array(np.diag([2.0, 4.0, 8.0]).astype(np.float32)[None], tack.mat3())
normals, x = tack.empty(1, tack.vec3()), tack.empty(1, tack.vec3())
normals_and_solve(points, triangles, normals, matrices, x)
assert normals.numpy().tolist() == [[0.0, 0.0, 1.0]]
assert np.allclose(x.numpy(), [[1.0, 0.5, 0.25]])
```

## Device functions and constants

`@tack.func` marks a helper that kernels and other device functions call.
Tack inlines it, so it costs nothing, and it adapts to the types each call
passes. It takes scalars, vectors, matrices and arrays (the caller's array,
not a copy) and returns one value or a tuple. Calling it from Python raises
`RuntimeError`.

Calls bind statically. A call must name a `@tack.func` found in the calling
function's module globals or closure: directly, imported, or as
`module.name`. Ordinary Python functions, NumPy, lambdas, methods of ordinary
objects and functions passed as arguments are refused, as are recursion and
`return` inside a loop.

A kernel does not see the Python variables around it. Declare fixed values
with `tack.constant(value)`, or `tack.constant(value, tack.u32)` with a type.
A tuple makes a vector or matrix constant. Values that change are arguments.
`tack.local_array(dtype, size)` gives each iteration a small private array
whose size is a literal, a constant or an array dimension, values unset.

<!-- tack-check: kernels-functions -->
```python
import numpy as np
import tack
from tack import math as tm

tack.set_default_device("cpu")

ORDER = tack.constant(3)
ORIGIN = tack.constant((0.5, 0.5))

@tack.func
def polar(p):
    d = p - ORIGIN
    return d.norm(), atan2(d.y, d.x)                 # two values

@tack.func
def horner(coefficients, x):                         # takes an array
    total = 0.0
    for k in range(ORDER):
        total = total * x + coefficients[k]
    return total

@tack.kernel
def evaluate(points, coefficients, radius, angle, value):
    for i in range(len(points)):
        r, theta = polar(points[i])
        radius[i] = r
        angle[i] = theta
        value[i] = tm.clamp(horner(coefficients, r), 0.0, 10.0)

points = tack.array(np.array([[1.5, 0.5], [0.5, 2.5]], np.float32), tack.vec2())
coefficients = tack.array([1.0, 0.0, 1.0])           # r * r + 1
radius, angle, value = tack.empty(2), tack.empty(2), tack.empty(2)
evaluate(points, coefficients, radius, angle, value)
assert np.allclose(radius.numpy(), [1, 2]) and np.allclose(angle.numpy(), [0, np.pi / 2])
assert np.allclose(value.numpy(), [2.0, 5.0])
```

## Atomics and returning a value

When several iterations update one element, use `tack.atomic_add(array,
index, value)`, `tack.atomic_min` or `tack.atomic_max`. Each returns the old
value, so `slot = tack.atomic_add(count, 0, 1)` claims a unique slot. They
order nothing else, and floating sums by atomics may differ in the last bits
between runs. Metal and Level Zero have atomics on `i32`, `u32` and `f32`
only. A kernel whose last statement, after the loop, is `return expr` hands
a value to Python, typed by the annotation: `-> int` (`i32`), `-> float`
(`f32`) or `-> tack.f64`.

<!-- tack-check: kernels-atomics -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

@tack.kernel
def histogram(values, bins, count, top) -> int:
    for i in range(len(values)):
        b = min(max(int(floor(values[i] * len(bins))), 0), len(bins) - 1)
        tack.atomic_add(bins, b, 1)
        tack.atomic_max(top, 0, values[i])
        if values[i] > 0.5:
            tack.atomic_add(count, 0, 1)
    return count[0]

values = tack.array([0.1, 0.6, 0.65, 0.9, 0.2])
bins = tack.zeros(4, tack.i32)               # atomics add to what is there
count = tack.zeros(1, tack.i32)
top = tack.full((1,), -1.0)
assert histogram(values, bins, count, top) == 3
assert bins.numpy().tolist() == [2, 0, 2, 1] and np.isclose(top[0], 0.9)
```

## Debug mode and print

Kernels do not check indices: a read past the end returns some other value.
`tack.set_debug(True)`, or `TACK_DEBUG=1` before importing Tack, compiles
kernels with bounds checks. A bad access is skipped and the call raises
`IndexError` naming it. Debug kernels are slow, so turn it off afterwards.
`print("label:", value)` in the loop prints on the CPU, CUDA and HIP and does
nothing on Metal. Guard it with `if i < 3:`.

<!-- tack-check: kernels-debug -->
```python
import tack

tack.set_default_device("cpu")

@tack.kernel
def forward_difference(a, out):
    for i in range(len(a)):
        out[i] = a[i + 1] - a[i]           # reads a[4] at the last i

tack.set_debug(True)
try:
    forward_difference(tack.arange(0.0, 4.0), tack.empty(4))
except IndexError as error:
    assert "index 4 is outside [0, 4)" in str(error)
else:
    raise AssertionError("debug mode missed the bad index")
tack.set_debug(False)
```

## Refused constructs and classic mistakes

At the first call Tack raises `UnsupportedSyntaxError` (a
`NotImplementedError`) or `NameError`, naming the kernel, line and column.
Lines count within the kernel's source, the decorator being line 1. Refused:
`try`, `with`, `raise`, `assert`, `import`, `in`, dicts, sets,
comprehensions, lambdas, nested `def`, strings outside `print`, keyword
arguments, and calls that are not builtins, `tack` intrinsics or `@tack.func`s.
Calling a kernel with keyword arguments raises `RuntimeError`.

```python
@tack.kernel
def reset(total, data):
    total[0] = 0.0                     # a store outside the loop
    for i in range(len(data)):
        tack.atomic_add(total, 0, data[i])
# UnsupportedSyntaxError: Kernel 'reset': store at line 3, column 5 is outside the
# parallel loop. ... move the store into the loop body

        out[i] = np.sqrt(a[i])         # NumPy or a plain Python function: use sqrt
# UnsupportedSyntaxError: ... unsupported Call at line 4, column 18: Call 'np.sqrt'
# is not a statically bound @tack.func or a supported kernel intrinsic

        out[i] = a[i] * SCALE          # SCALE = 2.0 at module level
# NameError: ... name 'SCALE' at line 4, column 25 is not a parameter and is never
# assigned. Kernels do not capture Python variables ... tack.constant(...)
```

- **A data race.** `total[0] += x[i]` in every iteration loses additions,
  silently. Use `tack.atomic_add`, `x.sum()` or a scan from `tack.algorithms`.
  A stencil that writes the array it reads sees half-updated neighbours: read
  one array, write another, swap the Python names. Nothing detects either.
- **A shape read in the body.** `out[i] = x[x.shape[0] - 1 - i]` compiles a
  new variant for every length of `x`. Pass the length as a scalar,
  `def reverse(x, out, n)`. `x.shape[d]` needs a literal `d`.
- **A vector as a condition.** `if v > 0.0:` raises `... has a 3-vector as
  its condition; reduce it with any(...) or all(...)`.
- **A loop variable after its loop** raises `NameError`. Copy it first.

## More

- https://kitware.github.io/tack/core/kernels/
- https://kitware.github.io/tack/core/control-flow-and-math/
- https://kitware.github.io/tack/core/vectors-and-matrices/
- https://kitware.github.io/tack/core/device-functions/
- https://kitware.github.io/tack/core/device-classes/
- https://kitware.github.io/tack/core/memory-and-correctness/
- https://kitware.github.io/tack/core/workgroups-atomics-textures/
- https://kitware.github.io/tack/reference/language-contract/
