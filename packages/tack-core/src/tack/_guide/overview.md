# Tack overview

Tack runs Python functions as parallel kernels on a CPU or a GPU. You write a
kernel as an ordinary Python function with one `for` loop, decorate it with
`@tack.kernel`, and call it with Tack arrays. Tack compiles it for the device
the arrays live on: the CPU through LLVM, or an Apple, NVIDIA, AMD or Intel
GPU. This topic says what Tack is made of, how devices work, and what a call
compiles. The other topics teach the kernel language and the arrays.

<!-- tack-check: overview-first -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")             # or "metal", "cuda", "hip", "level_zero"

@tack.kernel
def scale(x, out, factor):
    for i in range(len(x)):                # the parallel loop: one iteration per element
        out[i] = factor * x[i]

x = tack.array(np.arange(5, dtype=np.float32))   # a copy of NumPy data, on the device
out = tack.empty_like(x)                         # storage on x's device, not zeroed
scale(x, out, 2.0)                               # compiles on the first call, then launches
assert np.allclose(out.numpy(), [0, 2, 4, 6, 8]) # numpy() copies back to the host
```

## The packages and the `tack` namespace

Tack ships as three packages that share the `tack` namespace.

| Package | Gives | Main names |
|---|---|---|
| `tack-core` | Kernels, arrays, types, devices | `tack.kernel`, `tack.func`, `tack.array`, `tack.empty`, `tack.vec3`, `tack.device` |
| | Library algorithms | `tack.algorithms`: scans, sorts, segmented reductions, statistics |
| | Implicit arrays, math helpers, random numbers | `tack.arrays`, `tack.math`, `tack.random` |
| | The compiled-kernel cache, distributed blocks | `tack.cache`, `tack.communication` |
| `tack-dataset` | The data model and its filters | `tack.dataset`, `tack.dataset.algorithms` |
| | Exchange with VTK, MFEM and Warp | `tack.interop.vtk`, `tack.interop.mfem`, `tack.interop.warp` |
| | Field expressions in VTK's calculator syntax | `tack.expr` |
| | Readers of AMReX plotfiles and openPMD series | `tack.io.amrex`, `tack.io.openpmd` |
| `tack-rendering` | Volume rendering by a Tack kernel | `tack.rendering` |

`import tack` is enough to reach all of them but the readers, which you
import (`import tack.io.amrex`). A submodule loads the first time you use it,
so `tack.algorithms.argsort` works without a separate import.
`from tack.algorithms import argsort` works too.

Code has two sides. *Host code* is ordinary Python: it makes arrays, calls
kernels and library functions, and reads results. *Device code* is the body
of a `@tack.kernel` or `@tack.func` function. Tack reads its source and
compiles it, so it may use only the kernel language (see the `kernels`
topic). Device code never runs in the Python interpreter, on the CPU either.

## Devices

A *device* is one CPU or one GPU, as a Python value. `tack.device(spec)`
returns it, and asking twice gives the same device. Options make a new
device on each call, such as `tack.device("cpu", num_threads=1)`.

| Spec | Device |
|---|---|
| `"cpu"` | The CPU's cores |
| `"metal"` | The GPU of an Apple silicon Mac |
| `"cuda"`, `"cuda:1"` | An NVIDIA GPU, by number |
| `"hip"`, `"hip:1"` | An AMD GPU, through ROCm |
| `"level_zero"`, `"level_zero:1"` | An Intel GPU |
| `"warp"` | NVIDIA Warp's device, a prototype (the `warp` extra) |

These calls choose where work goes:

- `tack.set_default_device(spec)` sets the process's default device and
  returns it. With none set, the default is the CPU.
- `tack.get_default_device()` returns it.
- `with tack.device(spec):` makes a device the default inside the block, on
  the current thread.
- Every array constructor takes `device=`, and the `*_like` constructors use
  the prototype's device.

Every array records its device as `a.device`. A kernel call runs on the
default device if that device can address all of the call's arrays. Otherwise
it runs on the arrays' own device. Arrays on two devices that cannot address
each other's memory raise `ValueError`. `a.to_device(spec)` returns the array
itself when the target can address it, and otherwise a copy there. Library
calls such as `a.sum()` and `tack.algorithms.argsort(a)` run on their input's
device.

<!-- tack-check: overview-devices -->
```python
import tack

tack.set_default_device("cpu")

@tack.kernel
def add(a, b, out):
    for i in range(len(a)):
        out[i] = a[i] + b[i]

a = tack.ones(4)
b = tack.full((4,), 2.0)
out = tack.empty(4, device=a.device)
assert str(a.device) == "cpu" and a.device == tack.get_default_device()

serial = tack.device("cpu", num_threads=1)     # a second CPU device, same memory
with serial:
    c = tack.zeros(4)                           # made on serial
    add(a, b, out)                              # serial addresses a and b: runs there
assert c.device == serial and a.to_device(serial) is a
assert out.numpy().tolist() == [3.0, 3.0, 3.0, 3.0]
```

Changing the default device moves no array and invalidates no compiled
kernel. Arrays keep their device.

**Ask a device what it supports, instead of testing its name.**
`tack.runtime.dispatch.backend_of(device)` returns its backend, whose
`supports_f64`, `supports_workgroups`, `supported_dtypes` and
`supported_atomic_dtypes` say what kernels may use there. Apple GPUs have no
`f64`: making an `f64` array on Metal raises `TypeError`, and a kernel that
computes in `f64` is refused. Some Intel GPUs lack `f64` too. The CPU has no
workgroups, so `tack.shared`, `tack.barrier`, `tack.thread_id` and the block
reductions are refused there. `tack.device_count("cuda")` counts the GPUs of
one kind, and returns 0 where that backend cannot start.

**GPU calls are queued.** On the CPU a kernel call returns when the kernel
has finished. On a GPU it returns once the launch is queued, and launches run
in program order. Every host read waits for the launches before it:
`numpy()`, `a[i]`, `a.sum()`, a scan's total and a DLPack export. So results
are always complete when you read them, and most programs never wait
explicitly. Call `tack.sync()` before timing GPU work, and before another
library reads memory it shares with Tack without going through Tack. An
error inside a queued launch is raised at the next wait.

## What a call compiles

The first call of a kernel compiles it. That takes tens of milliseconds on
the CPU and can take seconds with a GPU's compiler. Later calls with the same
kinds of arguments reuse the compiled code, a *variant*. Tack also stores
variants on disk, so the next process starts warm. Editing a kernel or a
device function it calls compiles it again.

| Compiles a new variant | Reuses the variant |
|---|---|
| An array of another element type (`f32` to `f64`, `f32` to `vec3`) | New values in the same arrays |
| A scalar argument of another type (`2.0` then `2`, or an int past `i32`) | A new scalar value of the same type |
| Another value of a dimension the kernel reads inside its loop body | Another length of the parallel loop's range |
| Another row length of a 2-D array the kernel indexes as `a[i, j]` | Another number of rows |

The dimension cases are the ones to watch. `for i in range(x.shape[0])` alone
does not specialize, but `x[x.shape[0] - 1 - i]` in the body compiles once
per length. Pass the length as a scalar argument when shapes change from
call to call. The `kernels` topic shows both.

Tack compiles from source text. A kernel must be defined where Python can
read its source back: a module, a script, a notebook cell, or code an
application loads after registering its text with `linecache` (applications
that load generated algorithm files do this). One made with a bare `exec()`
or typed into a plain REPL raises `RuntimeError: Cannot read the source of
kernel ...` at its first call. `tack.inspect(kernel, *args, mode="source")`
returns the generated code for those arguments without running it.

Set `TACK_CACHE=off` in the environment to time a cold compile. The cache
lives in `~/.cache/tack` on Linux and `~/Library/Caches/tack` on macOS, and
`TACK_CACHE_DIR` moves it.

## Where to look things up

The guide has these topics:

- `kernels`: the kernel language. The parallel loop, types, vectors and
  matrices, device functions, atomics, returning a value, debug mode, and
  the classic mistakes with the errors they raise.
- `arrays`: making arrays, element types, moving values in and out,
  reductions, `tack.algorithms`, and sharing memory with NumPy and DLPack.
- `datasets`, `filters` and `vtk`: the topics of the tack-dataset package,
  for `tack.dataset` and VTK.

Public functions document their arguments in docstrings:
`help(tack.empty)`, `help(tack.algorithms.segment_reduce)`. Error messages
name the kernel, the line and the remedy, so read them before changing code.

## More

- https://kitware.github.io/tack/core/how-programs-run/
- https://kitware.github.io/tack/core/choose-a-device/
- https://kitware.github.io/tack/core/kernel-cache/
- https://kitware.github.io/tack/core/share-arrays/
- https://kitware.github.io/tack/reference/language-contract/
