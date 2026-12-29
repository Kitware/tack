# Declared types in kernels

**Status: proposed.** Issue [#824](https://github.com/Kitware/tack/issues/824), 2026-12-29.

## Summary

A kernel's parameters and locals have no declared types: Tack infers them from
the arguments of each call. That stays the default. This plan lets a kernel, a
device function or a device class *say* a type where inference gives the wrong
one, or where a wrong argument should be an error:

```python
@tack.kernel
def bins(points, origin: tack.vec3, dims: tack.vec3(tack.i32), keys): ...

total: tack.f64 = 0          # a local of one type, whatever is assigned to it
total: x.dtype = 0           # ... that of the array x
y = out.dtype(data[i])       # a conversion to an array's type

@tack.device_class
class Plane:
    origin: tack.vec3        # a field: set to a tuple, read as a vector
```

One rule covers all of it: **a declared type is honoured or refused, never
ignored** (D1). Today annotations are ignored: a parameter annotated
`"nonsense"` is accepted, and so is a `vec2` given to `v: tack.vec3`.

The gain is correctness and clarity, not speed. A prototype of every step but
the last two gave the numbers here; the steps are draft pull requests (#829 to #834).

## Why

A survey of the three packages (at `fc84d587c`, by script, so approximate):

- **Typed zeros and conversions are written as arithmetic.** 432 expressions
  such as `x - x` and `x * 0` make a zero of an array's type. They are wrong for
  infinities and NaNs: `exclusive_scan([inf, 1, 2, 3])` gave four NaNs, because its
  zero was `dst[0] * 0`. Eleven kernels take an argument `one`, always 1.0, to
  convert by multiplying, and three modules pass cast functions around as
  attributes.
- **Vectors are passed as loose scalars.** About 59 kernels take `ox, oy, oz`, and
  18 device classes store them. The advection kernel has 34 parameters.
- **A scalar's type depends on its neighbours.** A float is f64 only if some array
  of the call is, so 16777217.0 passed beside i32 arrays arrives as 16777216. An
  integer past 2^31 compiles a second variant.
- **A dataclass's default is compiled in.** `@dataclass` with `@tack.device_class`
  works, but a field with a default is a class attribute, so a compile-time
  constant: five values of it are five builds.

## Decisions

**D1. A declared type is honoured or refused.** An annotation Tack does not
understand is an error, at the first call. *Recommendation: yes.* This is the
decision the others rest on: a type that is sometimes ignored is worse than none.
It breaks kernels with decorative annotations. The repository has 28 annotated
kernels and functions, mostly in tests, and the suites run so far still pass.

**D2. Two spellings: `name: type = value` for a local, `x.dtype(v)` for a value.**
The first gives the local that type for the whole function, so `+=`, tuple
unpacking and component stores all convert. The second is an expression.
`x.scalar_dtype` is a vector array's component type. *Recommendation: both.* The
second alone replaces the 432 zeros; the first is what an accumulator needs, since
an undeclared local's type is the join of everything assigned to it.

**D3. `x.dtype` in a kernel is what `x.dtype` is on the host**: for a vector array
the element type, so `total: v.dtype = 0` is a zero vector. *Recommendation: yes.*

**D4. `origin: tack.vec3` passes a vector by value.** The caller gives a tuple, a
list or a NumPy array; the kernel gets a vector; the compiled code gets three
scalars, as today. `tack.vec3` alone takes the call's float precision and
`tack.vec3(tack.i32)` fixes it. Matrices work too. *Recommendation: yes.* Without
an annotation a tuple stays refused, since its width would otherwise be guessed.

**D5. `a: float` and `n: int` check the kind and leave the width to inference.**
*Recommendation: yes*, so that ordinary Python hints mean something true. For a
local they are refused: `total: float` reads as f64 to a Python programmer. A
device class's field takes them the same way (decided 2026-12-29): `radius: float`
holding `5` is a float in the kernel, and `n: int` holding `5.0` is refused. The hint
alone does not make a constant a runtime value, so `N: int = 8` in a class that is no
dataclass can still size a local array.

**D6. An integer outside its declared type is refused at every call**, and so is a
float given to a declared integer. An integer given to a declared float converts.
*Recommendation: yes.* Kernel casts still wrap; this is about arguments.

**D7. A declared field is a runtime value, and so is every dataclass field, with a
default or not.** An unannotated class-level number stays a compile-time constant,
and `typing.ClassVar` keeps one constant in a dataclass. *Recommendation: yes.* It
changes what a dataclass default compiles to, not what it computes; code that
relied on it folding (a loop bound, a branch) runs with a runtime value.

**D8. A class as an annotation is checked** (`mesh: Mesh`, by `isinstance`).
*Recommendation: yes.* It is the cheapest honest meaning.

**D9. Make implicit arrays' host `.dtype` the element type.** On the host,
`UniformCoordinates(...).dtype` is f32 where a stored vector array's `.dtype` is
`vec(3, f32)`. Kernels in the prototype see the element type for both, so host and
kernel disagree for implicit arrays. *Recommendation: change the host, before
1.0*, with `scalar_dtype` for the component type, deprecated for one release.

**D10. Constraints on array parameters** (`x: tack.array(tack.f32)`, say) come
later, if at all. *Recommendation: after 1.0.* They only check, and they need a
spelling that implicit arrays, SOA arrays and views all satisfy. Declared
interfaces (a shape, a sampler) wait for the same reason.

**D11. No default of i64 for integers.** *Recommendation: keep inference.* Metal
emulates 64-bit arithmetic, and most counts fit in 32 bits.

## What the prototype showed

**The generated code does not get worse.** Instructions of the optimized CPU
code, before and after converting the library's own kernels:

| Kernel | Before | After |
|---|---:|---:|
| `stats._squares`, f32 to f64 | 84 | 74 |
| `stats._squared_diffs`, f32 to f64 | 94 | 84 |
| `scan._scan_serial`, f32 to f64 | 84 | 84 |
| `locator._point_bins` | 86 | 86 |

**Undeclared kernels cost nothing more to call.** Warm calls on the CPU backend
of an M1 Max, best of 15 batches:

| Call | Before | After |
|---|---:|---:|
| Two arrays, two scalars, undeclared | 6.6 us | 6.6 us |
| The same, both scalars declared | | 6.9 us |
| Nine loose scalars | 8.7 us | 8.7 us |
| The same nine as three vectors | | 9.9 us |
| A `Plane` (two vector fields) | 11.6 us | 12.0 us |

**Signatures get shorter.** `_point_bins` went from 12 parameters to 6 and
`_test_points` from 23 to 17, and six clamped bin indices became two lines.

**It is mostly additions.** Three new modules (`kernel_types.py`, `signature.py`,
`lowering/declared.py`) and one new field on a cast node, `like`, gone before
code generation, so no generator changed.

**Checked on the CPU only**: tack-core's suite, tack-dataset's quick tier, debug
mode and the disk cache. CUDA, HIP, Metal and OpenCL sources are generated and the
OpenCL is compiled by Clang, but nothing has run on a GPU.

## What breaks

- Annotations that name no type, on kernels and device functions (D1).
- Integers beyond an existing `tack.i32` annotation, and floats given to one (D6).
- Dataclass defaults used as compile-time constants (D7).
- Fields hinted `float` or `int` that hold another kind of value, `None` included (D5).
- `Plane.ox` ... `Plane.nz` become `Plane.origin` and `Plane.normal`, if the
  library's own classes are converted (step 5).

## Not covered

- A matrix as a device-class field: refused, with a message.
- A field's other hints, `bool` or a class: not read.
- `x.dtype` of a texture or of a table of arrays: refused.
- The result of a call as the base of `.dtype`: bind it to a name first.
- Static type checkers do not accept `x.dtype` or `tack.vec3`, a function, as an
  annotation. How much of that `py.typed` stubs can hide is open.

## Steps

1. Locals and conversions (D2, D3), with the scan and `stats` kernels on them.
2. Kernel and device-function parameters (D1, D4, D5, D6, D8).
3. Device-class fields (D7) and types held as attributes.
4. The language contract and the guide; D9's deprecation.
5. Convert the library: the typed zeros first, then the split vectors, a module per
   pull request, comparing generated code. Not a rename for its own sake: a kernel
   changes when its zeros are unsafe or its signature shrinks.

Steps 1 to 3 are one pull request each and need a run on every GPU backend before
they merge.
