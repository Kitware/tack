# Language

A kernel is written in Python, but only part of Python compiles. This page lists what
you can write, and the functions that belong to the language itself. The
[Kernels](../../core/kernels.md) page teaches it step by step.

## What you can write

| Construct | In a kernel |
|---|---|
| Loops | `for` over `range` or `tack.ndindex`, and `while`, with `break` and `continue`. The outermost `for` is the parallel loop |
| Conditions | `if`, `elif`, `else`, and `a if condition else b` |
| Arithmetic | `+ - * / // % **`, and `@` for vectors and matrices |
| Whole-number bits | `& | ^ ~ << >>` |
| Comparisons and logic | `< <= > >= == !=`, chains such as `0 <= x < n`, and `and`, `or`, `not` |
| Assignments | `x = ...`, `a[i] = ...`, `x += ...`, and several at once: `a, b = b, a` |
| Calls | the functions in this section, and your own [device functions](../../core/device-functions.md) |

These do not compile: `try`, `with`, `import`, `assert`, comprehensions, functions
defined inside the kernel, keyword arguments, and Python lists or dictionaries as
storage. The error names the line. The [language contract](../language-contract.md) has
the exact rules.

## Arrays

| You write | It means |
|---|---|
| `a[i]`, `a[i, j]` | an element, with one index for each dimension |
| `a[k]` on an array of several dimensions | the element at flat place `k`, with the last index fastest |
| `a[cell]` | the element whose indices are the components of the whole-number vector `cell` |
| `a[i][c]`, `a[i].x` | one component of an element that is a vector |
| `a.shape[0]` | the size of a dimension. The number must be written out, not a variable |

An index is not checked unless you turn on `tack.set_debug(True)`. Negative indices do
not count from the end.

## Number types

| You write | It gives |
|---|---|
| `int(x)`, `tack.i32(x)` | a 32-bit whole number, rounded toward zero |
| `float(x)`, `tack.f32(x)` | a 32-bit floating-point number |
| `tack.f64(x)` | a 64-bit floating-point number, which Metal does not have |
| `tack.i8`, `tack.i16`, `tack.i64` | a whole number of that many bits |
| `tack.u8`, `tack.u16`, `tack.u32`, `tack.u64` | a whole number without a sign |

Each works on a vector too, component by component.

## Constants

A kernel does not see ordinary Python variables outside it. Pass them as arguments, or
declare a number that never changes with `tack.constant`. These names
also work:

- `math.pi`, `math.e`, `math.tau`, `math.inf` and `math.nan`
- `np.pi`, `np.e`, `np.euler_gamma`, `np.inf` and `np.nan`

## Functions

<!-- kernel-api-index: language -->

## Reference

<!-- kernel-api-entries: language -->

## Where to go next

- [Math](math.md) and [Vectors and matrices](vectors.md) have the functions to compute with.
- [Memory and parallel correctness](../../core/memory-and-correctness.md) explains which
  iterations may write where.
