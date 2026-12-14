# The Warp backend

NVIDIA Warp is a Python framework whose kernels run on NVIDIA GPUs and on the
CPU. Programs built on Warp may want Tack's filters, and a library that must
build on Warp may want `tack.dataset` and `tack.communication`. Tack serves
both with a sixth backend, `tack.device("warp")`, beside the CPU, Metal, CUDA,
HIP and Level Zero. Every Tack kernel on that device is written as a Warp
kernel, compiled by Warp and launched on Warp's stream, and its arrays are
Warp's arrays. `tack.interop.warp` shares arrays with Warp code and exchanges
datasets with warp-simdata, NVIDIA's simulation-data library on Warp.

The backend is a **prototype**. It runs the dataset package unchanged, but it
lacks parts of the backend contract (listed in
[What the prototype does not do](#what-the-prototype-does-not-do)), and its
interface may change. This page records how it is built, the decisions and the
measurements behind them, and what was considered and not done.

The user's view is in [Choose a device](../core/choose-a-device.md) and
[MFEM, Warp and others](../visualization/mfem-warp-and-others.md#share-arrays-and-datasets-with-warp).
The capability tables are in [Backends](../reference/backends.md). How the
other five backends compile and launch is in
[Backend Implementations](backend-implementations.md).

## A backend, not an adapter

A program could run on Warp in two ways. One is a stand-in `tack` written in
Warp's language, so that the dataset package's kernels become Warp kernels.
The other is a backend that takes Tack's typed IR, as the CUDA and Metal
generators do, and writes Warp source from it. Tack has the second.

The dataset package uses the whole kernel language: about 300 kernels and 350
device functions, device classes composed from mixins at run time, implicit
arrays through `__getitem__` and `__len__`, constants and vectors. Warp 1.18's
language lacks several of these:

| Tack needs | Warp 1.18 |
|---|---|
| Untyped kernel parameters | no ("Incomplete argument annotations"); `typing.Any` works |
| Methods on device classes | no: a struct method called in a kernel is an undefined symbol |
| Mixins and subclasses | no: "Warp structs must be defined as base classes" |
| Duck-typed objects, per-type specialization | yes, through `Any` and generic kernels |

A stand-in would have to flatten class hierarchies, turn methods into free
functions, rewrite the parallel loop and annotate every type. That is what
Tack's template rewrite and lowering already do. It would also tie the dataset
package to Warp's devices, CUDA and the CPU, and lose Metal, HIP and Level
Zero.

By the time IR reaches a backend, none of that is left. Templates are
expanded, vectors are scalarized, and every expression has a type. What
remains are loops, branches, loads, stores, atomics and calls, and Warp has
all of them. So the backend sits where the other code generators sit:

```text
@tack.kernel
  → Tack: source check, template rewrite, lowering, inlining
  → Tack IR → resolve, infer types, optimize, annotate types
  ──────────── the backend boundary ────────────
  → warp_gen.py: typed IR → the Python source of a @wp.kernel
  → Warp: parses that source, writes C++ or CUDA
  → clang (CPU) or NVRTC (GPU) → wp.launch on Warp's current stream
```

## The parts

**The runtime** (`runtime/warp_backend.py`). `WarpBackend` subclasses
`GPUBackend`, so `execute`, variant resolution and the per-call checks are the
shared ones. It drives Warp's default device, its first CUDA GPU or else its
CPU (`wp_device`). Its `memory_domain` is `("warp", <Warp's device>)`, so a
launch never mixes its arrays with those of Tack's own CUDA backend on the same
GPU. DLPack moves arrays between the two. It overrides
`_build_variant` (annotate, verify and compile, with no scalar packing),
`_compile_kernel`, `_launch` and `_launch_guard`.

`WarpBuffer` holds a flat `wp.array` of scalars made by `wp.empty`. Warp's
allocator owns the memory. A vector or matrix array is a `wp.array` of its
components, since vectors are scalarized before the backend sees them.
`_WarpVariant` holds the compiled `wp.Kernel`, its generated source
(`tack_source`) and its constant tables.

**The code generator** (`codegen/warp_gen.py`). `WarpCodeGen` turns one
typed `IRFunction` into a Python module: `import warp as wp`, the helpers the
kernel calls, and the `@wp.kernel`. `generate_warp_source` returns the source,
the entry name and the constant tables. Tack's names get a `v_` prefix
(`_v`), and the entry name comes from `kernel_entry_name`, as on every
backend.

**The interop** (`tack.interop.warp`, in the dataset package). `from_warp` and
`to_warp` share arrays. `to_simdata` and `from_simdata` exchange datasets with
warp-simdata.

**The tests.** `test_warp.py` covers the backend: Python's division,
loops, atomics, `ndindex`, local arrays, tables, device classes with methods
and subclasses, C++ keywords as names, one test for each semantic difference
below, `wrap_ptr`, debug mode and workgroups. `test_warp_interop.py` and
`test_simdata_interop.py` cover the interop. All three skip without Warp, or
fail with `TACK_REQUIRE_WARP` set. CI's `warp` job sets it and runs them on
Warp's CPU device, since no runner has a GPU, and runs the interop tests again
with i64 ids. The pytest plugin `tests/_warp_default.py` runs any suite with
Warp as the default device:

```bash
PYTHONPATH=packages/tack-core/tests uv run pytest -p _warp_default packages/tack-dataset/tests -m quick
```

## What Warp receives

A kernel calling a device class's method, and floating `//`:

```python
@tack.device_class
class Scaled:
    def __init__(self, values, scale):
        self.values = values
        self.scale = scale

    @tack.func
    def get(self, i):
        return self.values[i] * self.scale

@tack.kernel
def halve(view, out):
    for i in range(out.shape[0]):
        out[i] = view.get(i) // 2.0
```

reaches Warp as this module (the division helper shortened):

```python
import warp as wp

@wp.func_native('return reinterpret_cast<const wp::float32*>(p)[i];')
def tack_load_f32(p: wp.uint64, i: wp.int64) -> wp.float32:
    ...

@wp.func
def tack_floordiv_f32(a: wp.float32, b: wp.float32) -> wp.float32:
    r = wp.mod(a, b)
    ...

@wp.func_native('reinterpret_cast<wp::float32*>(p)[i] = v;')
def tack_store_f32(p: wp.uint64, i: wp.int64, v: wp.float32):
    ...

@wp.kernel(module="unique", module_options={"fuse_fp": False})
def tack_kernel_a_halve(v_out: wp.uint64, v___tmpl_view_values__: wp.uint64,
                        v___tmpl_view_scale__: wp.float32, __n__: wp.int64):
    v_i = wp.int64(wp.tid())
    v_____tmpl_view_get___i_0__ = v_i
    ...
    v_____tmpl_view_get___ret_0__ = (tack_load_f32(v___tmpl_view_values__, v_____tmpl_view_get___i_0__) * v___tmpl_view_scale__)
    tack_store_f32(v_out, v_i, tack_floordiv_f32(v_____tmpl_view_get___ret_0__, wp.float32(2.0)))
```

The device class is gone: its array and its scalar are parameters, and `get`
is inlined. Every operand has its type spelled out, `//` is a helper with
Python's rules, and arrays are addresses read through native helpers.

## The decisions

**Typed IR in, Warp source out.** The generator writes text, which Warp reads
through `inspect`, parses into its own AST and compiles. So `_compile_kernel`
registers each source with `linecache` under a name of its own
(`<tack-warp-N>`). The text route costs compile time: about 100 ms a variant
with clang on an M1 Max's CPU, once per machine, because Warp caches compiled
modules by content. The alternatives are below, under
[Considered and not done](#considered-and-not-done).

**Every operand converted, every local declared.** Warp promotes nothing, so
each operand is converted to the type the annotator gave its operation
(`wp.float32(x)`). Warp also refuses a second assignment of another type, and
a name first bound in a branch must exist after it. So `_declare_locals`
declares each local once, as a typed zero. A local is declared in the
narrowest block that holds all its uses, not at kernel scope. Warp merges
every variable an `if` assigns with a `wp::where` after it, so locals at
kernel scope multiplied the merges. The probe's search from the points had
4433 locals, 12,973 `wp::where` and 79,000 lines of CUDA, and NVRTC took 7.5
to 28 s on it, or 220 to 305 s in about four runs of ten. Declared in their
blocks, the kernel is 31,588 lines with 543 `wp::where`, and NVRTC takes 2.2
to 3.7 s, where Tack's own CUDA source of the same kernel takes 6 s. With
every local at kernel scope, the dataset package's quick tier took 34.5
minutes on Warp's CUDA. With locals in their blocks it takes under 4.

**Names are prefixed.** Warp copies Python names into C++ unchanged, so a
kernel parameter called `short` failed Warp's C++ build. The prefix `v_` makes
no keyword, and no Tack name collides with a generated one, which begin with
`__`.

**Arrays by address, through native helpers.** Array parameters are
`wp.uint64` addresses. Loads, stores and atomics are one-line C++ helpers
(`_memory_helper`, `@wp.func_native`) at a 64-bit index, as Tack linearized
it. A `wp.array` argument costs a stride from the argument block and a 64-bit
multiply at every access, and Warp indexes it with a 32-bit `int`. One cell
geometry kernel took 0.71 ms with `wp.array` arguments, 0.42 ms by address,
and 0.39 ms on Tack's own CUDA backend (an RTX 4060 Ti). Atomics use
`wp::atomic_*` on the pointer, the same functions Warp's arrays use.

This means part of every kernel is C++ that Tack writes, not Python that
Warp's front end parses. Warp still compiles and launches everything. Most of
the backend's speed comes from this choice.

**Constant tables are array arguments.** A constant table read at a runtime
index (`IRTableLoad`, a contour's triangle cases) becomes a `wp.array` made
once per variant and passed after every other argument (`_table_load`,
`_WarpVariant.tables`). As a `wp.constant` vector, Warp built the table as a
local in every thread: 15 KB of local memory for a hexahedron's triangles. A
warm contour of a million hexahedra on an RTX 4060 Ti took 204 ms that way and
takes about 11 ms as an array.

**One module a distinct source, named by its content.** Each kernel is
`@wp.kernel(module="unique")`, so Warp names its module by content and finds
it in its cache in every process. A module named per variant compiled twice
for two variants with the same code. `_compile_kernel` defines each distinct
source once (`_kernels`): defining the same kernel again replaced the first in
its module, and face derivations then failed their orientation checks.
Variants with the same code but different tables share the kernel and keep
their own tables, since the source names a table, not its contents (a
hexahedron's faces and a voxel's read the same code).

**Defined in a thread of its own.** `_define_apart` runs the generated module
in a short-lived thread. Warp 1.18's `wp.func` and `wp.func_native` keep their
own frame in a reference cycle, and a frame keeps its callers' frames. Run in
the caller, that chain reached the call compiling the kernel, and its
arguments, a dataset's arrays among them, lived until the next cycle
collection. A thread's frames chain to nothing of the caller's. The cost is a
thread a new kernel. A cycle collection after each kernel also freed them, but
took 24 ms.

**No scalar packing and no launch lock.** Warp takes scalars as kernel
arguments, so `_build_variant` packs nothing. Every launch passes all its
arguments, so nothing is shared between calls and `_launch_guard` holds no
lock. Launches go in blocks of 256 lanes, Tack's workgroup size and Warp's
default. Backward (adjoint) code is off (`wp.config.enable_backward = False`):
Tack differentiates nothing, it is compile time spent, and it failed to
compile for one kernel.

**Tack's semantics where Warp's differ.** Without the helpers below, 72 of
tack-core's semantics tests gave different answers on Warp than on Tack's CPU
backend. Each cause has a helper in the generator, and a test in
`test_warp.py`:

- Warp's integer `//` rounds down, but its `%` truncates like C: -7 // 2 is
  -4 and -7 % 2 is -1, which disagree. `_division_helper` gives Python's `%`.
  Floating `//` and `%` follow `float_division.py`, signs of zero included.
- Signed overflow is undefined in Warp's C++, and clang folded `(x * y) // y`
  to `x`. `+`, `-`, `*`, `<<`, negation, `abs` and power run in an unsigned
  carrier of at least 32 bits (`_wrapping_helper`, `_power_helper`), as
  `integer_ops.py` does in C.
- Warp's `range` takes 32-bit bounds, and a wrapped 64-bit bound ran nearly
  forever. Sequential loops count their trips in unsigned 64-bit arithmetic
  and step before the body, so `continue` steps too (`_sequential_for`).
- Warp's float negation gives +0.0 for 0.0, as `0 - x` would. Negation is a
  product with -1.
- Floating `min` and `max` prefer a number to NaN, as C's `fmin` does.
- `pow` narrowed the exponent to the base's type, so a u8 base with a u16
  exponent of 300 used 44. The exponent keeps its own type.
- Warp writes every operation as a statement of its own, so NVRTC fused a
  named product into a later sum. Tack rounds a named value once (Tack's CUDA
  backend emits `__fmul_rn` for this). Contraction is off for the module
  (`fuse_fp: False`).

The rules themselves are in [Numerical Semantics](numerical-semantics.md).
With these helpers, Warp's CUDA agrees with Tack's CPU bit for bit on the
dataset checks used (gradients, contour, threshold, point elevation). The
probe differs by 1.79e-7, as Tack's own CUDA backend does.

**Workgroups on CUDA only.** Shared arrays, barriers, the lane index and block
reductions are native CUDA helpers (`_shared_helper`, `_cuda_helper`,
`_block_reduce`), guarded by `__CUDA_ARCH__` because Warp compiles every
helper for the host too. `supports_workgroups` is true only when Warp's device
is a GPU. With it, scans and sorts take their tile paths, and agree bit for
bit with Tack's CUDA backend.

**Host reads and writes as one copy on the stream.** On CUDA,
`WarpBuffer.read_range` copies the range with Warp's `wp_memcpy_d2h` on the
device's stream and waits for that stream alone. `wp.array.numpy()` made a
host array, copied, and waited for the whole device: 110 µs for one element,
against 42 µs this way and 38 µs on Tack's CUDA backend. `from_numpy` is one
`wp_memcpy_h2d` likewise: 84 µs for 1000 elements, against 140 µs through a
CPU `wp.array` and `wp.copy`, and 66 µs on Tack's CUDA backend. Both reach
into Warp's private runtime (`warp._src.context.runtime`). On Warp's CPU an
empty range returns an empty NumPy array, since Warp refuses an empty slice.

**Memory handed outside Tack completes its launches.** As on the other GPU
backends, `wrap_ptr` and DLPack export mark a buffer `_shared`, and a launch
using it completes before returning
([Launches are queued](backend-implementations.md#launches-are-queued)).
`wrap_ptr` takes an address on Warp's device, or a NumPy array on Warp's CPU,
without a deleter. `addresses_dlpack` lets `tack.from_dlpack` keep a tensor on
the Warp device when that is the default and the tensor is on Warp's GPU, or
in host memory when Warp's device is its CPU.

**Debug mode works.** `IRBoundsCheck` calls one helper per kernel
(`_in_bounds_helper`), which records the first violation by an atomic add, as
`codegen/bounds.py` does in C.

**`tack.inspect` is not offered.** `Backend.supports_inspect` is false on
Warp, and `tack.inspect` refuses it in every mode, naming another device to
inspect on. The plugin skips the tests that reach it.

## Speed against Tack's CUDA backend

Warm, on an RTX 4060 Ti, with 100k and 1M hexahedra and tetrahedra:

| Filters | Warp's time over Tack's CUDA |
|---|---|
| one kernel (cell centers, gradient, volume, point to cell, cell to point) | 1.03–1.13 (one outlier, a gradient on 1M tetrahedra, 1.45) |
| many launches (contour, slice, threshold, external faces) | 1.15–1.21 |

What remains is a fixed cost of about 40 µs a launch inside `wp.launch`.
With tables as `wp.constant` vectors and arrays as `wp.array` arguments, the
multi-launch filters took 4.7 to 14 times Tack's CUDA, and a contour of a
million hexahedra 31 times.

The cold cost is compiling. A variant goes through Tack's lowering, the
generator, Warp's code generation and then NVRTC or clang. The dataset
package's quick tier compiles about 1400 Warp modules. Warp's kernel cache
answers on the next run: 45 modules loaded in 0.06 s together, and first calls
were then faster than Tack's CUDA backend with its disk cache off.

## Arrays shared with Warp

**The arrays are Warp's.** A Tack array on the Warp device is a `wp.array`
from Warp's allocator, used on Warp's stream, with no copy anywhere. The
`wp.array` inside it is flat and scalar, so reaching it directly gives the
wrong type, and `wp.from_dlpack` of a `vec3` array gives `(n, 3)` floats,
since DLPack has no vector types.

**`from_warp` and `to_warp` map the types.** `from_warp(wp_array)` wraps a
contiguous `wp.array` on Warp's default device as a Tack array.
`to_warp(array)` gives a `wp.array` at the array's logical shape. Both map
`wp.vec3` to `tack.vec(3, tack.f32)` and `wp.mat33` to
`tack.mat(3, 3, tack.f32)`, and `to_warp` gives Warp's named type where it has
one (`_warp_dtype`), because Warp code compares those by identity.

**Each side keeps the other alive.** `from_warp` holds the `wp.array` on the
buffer (`_owner`). `to_warp` passes a `deleter` that holds the Tack array
until Warp frees the result.

**Not shared, but written outside Tack.** On one device and one stream, Tack's
launches need not complete before returning, so neither function marks the
memory `_shared`. Both mark the buffer `_external_writes`. Results Tack keeps
by an array's revision, such as a dataset's answer to "are any cells hidden",
are then not kept for that array, since Warp writes it without Tack seeing.
`test_marks_warp_writes_are_read_again` checks this with ghost marks.

**Streams.** Tack launches on the device's current Warp stream, the one a
caller's `wp.launch` uses, so the two are ordered. Under `wp.ScopedStream`
Tack follows the scope's stream too.

**What has no single `wp.array`.** An array on another Tack device goes to
Warp through DLPack, whose export completes its queued launches. An implicit
array is materialized first. A structure-of-arrays array is refused: its
components go one at a time. Warp has no read-only flag, so a read-only Tack
array given to Warp can be written there.

**Living beside Warp in one process.** Two problems appear only with Warp
loaded. Warp sets the prototype of `ctypes.pythonapi.PyCapsule_IsValid`
differently from Tack, and that object is shared by the whole process, so
each library broke the other's DLPack capsule destructor. Tack binds its
own prototypes (`_c_api` in `lang/dlpack.py`). And Warp makes the CUDA
primary context current without restoring the previous one, which is one
reason Tack's CUDA backend uses the primary context
([Backend Implementations](backend-implementations.md#cuda)).

## Datasets with warp-simdata

warp-simdata's `to_vtk_data_model` reduces any of its models to one of four
VTK-shaped ones: image data, structured grids, polydata and unstructured
grids. Those four map to Tack's topologies as VTK's do, so the exchange is
built on them. Its points are f32 `wp.vec3f`, its ids i32 and its cell types
u8 in VTK's numbering. Where Tack's arrays are of those types and on the Warp
device, they are shared.

| warp-simdata | Tack |
|---|---|
| `image_data` (origin, spacing, extent) | a uniform grid, `offset=` the extent's minimum |
| `structured_grid` | a structured topology with explicit positions |
| `polydata` (verts, lines, polys) | vertex cells, a polyline or a polygonal topology |
| `unstructured_grid`, polyhedra as faces and face locations | an unstructured or a polyhedral topology |
| `NODE` and `ELEMENT` fields | `H1` fields of order 1 and `Constant` fields |
| `DatasetCollection` | `PartitionedDataSet` |

**Image data's origin is where index 0 is,** as in VTK. A Tack grid with an
offset extent starts at its first point, so `to_simdata` moves the origin back
by the offset. A rotated grid, or a rectilinear one, goes as a structured grid
with its points materialized.

**Other models come across as they are.** `to_vtk_data_model` copies most
models element by element. `from_simdata` takes point clouds, curves, surface
meshes, OpenFOAM meshes and boundary patches, CGNS sections of linear
elements (one shape, MIXED, `NGON_n` and `NFACE_n`), EnSight parts of one kind
and corner-point grids without it (`_direct_topology`, `_more_direct`). Their
arrays become Tack's. Where they need translating, implicit arrays do it
lazily. CGNS's 1-based ids are a `Transform`. A MIXED section's types are two
`Permutation`s over its connectivity, and its points are found by a binary
search (`_MixedPoints`). A corner-point grid's positions are computed where
they are read (`_CornerPoints`), and its inactive cells are hidden. A million
cell CGNS section of hexahedra imports in 0.44 ms warm this way, against 7.51
ms through `to_vtk_data_model` (130 ms against 1801 ms cold), with the same
contour.

**Polyhedra keep their shared faces.** Going out, Tack's shared faces become
warp-simdata's global faces, and it orients each cell's windings itself.
Coming back, when the faces are shared, a kernel reads warp-simdata's face
orientations into the topology's sides, and only faces no cell sees outward
are reversed, into a new array. Faces that are each cell's own copies, as VTK
files keep them, are matched by point set on the host
(`PolyhedralTopology.from_cell_faces`).

**FLASH data is an AMR dataset.** warp-simdata's axisymmetric FLASH model
becomes an `AMRDataSet` whose boxes are revolved (r, z) blocks, refined by
(2, 2, 1). Its positions (`_Revolved`) and cell values (`_Repeated` over a
`View` of the source) are computed, not stored. Boxes on the axis have
degenerate hexahedra where warp-simdata has wedges, and a full turn repeats
the seam's points.

**The cell types present are found on the device.** `_present_types` sets a
flag per type in a kernel and reads 256 flags to the host, not every cell's
type.

**What is left behind.** Going to warp-simdata:

- f64 positions and Tack's origin. Positions there are absolute f32, so far
  coordinates lose the precision the origin kept.
- Ids that do not fit i32, which raise `ValueError`.
- Higher orders. An `H1` field of order 2 gives its values at the points, as
  the VTK interop does, and `L2` fields are left out.
- Face and edge fields, sets, ghost marks, global ids, units and time, AMR and
  octrees.

Coming to Tack, warp-simdata's acceleration structures stay behind (Tack's
locators build their own), and its quadratic cells have no Tack shape.
Polydata mixing vertices, lines and polygons is refused, because no one Tack
topology holds them.

## What the prototype does not do

- **`tack.inspect`**: not offered, and not planned.
- **Textures**: the generator raises `NotImplementedError` for a texture
  parameter.
- **`print`** in kernels: the generator refuses it.
- **Device reductions**: `supports_device_reductions` is false, so
  `Array.sum`, `min` and `max` read the array and reduce it with NumPy.
- **Tack's disk cache of variants**: the backend has no `cache_target`. Warp's
  own kernel cache keeps compiled modules across processes.
- **Workgroups on Warp's CPU**: shared memory, barriers and block reductions
  need Warp's CUDA device.
- **Launches of more than 2³¹ − 1 iterations**: `wp.tid()` is a 32-bit index
  (`_max_launch`).
- **One device**: Warp's default device only. `tack.device("warp:1")` is
  refused, and the device takes no options.
- **Warp's CPU is for testing.** Warp runs CPU kernels serially on the calling
  thread, without Tack's thread pool. Its arrays have no guard pages either: a
  kernel writing past an array's end there corrupted the process, not just the
  test.
- **Calling each other's functions**: Tack kernels cannot call a user's
  `@wp.func`, and Warp kernels cannot call a `@tack.func`.

## Considered and not done

- **A stand-in `tack` in Warp's language.** Reimplements the template rewrite
  and lowering, and makes the dataset package CUDA and CPU only (above).
- **Building Warp's IR directly.** Skips the text, Warp's parse and
  `linecache`, but Warp's internals are not a public API.
- **The whole kernel as C++ through `wp.func_native`.** Faster to compile,
  but Warp would then compile and launch code it never reads, and "on Warp"
  would be nominal. The backend keeps native C++ to memory access and
  workgroups.
- **Arrays as `wp.array` arguments.** Keeps every kernel Warp's own language,
  at a stride load and a 32-bit index per access, and with no workgroups.
- **Constant tables as `wp.constant` vectors.** A local table per thread
  (above).
- **Every local at kernel scope.** Simpler, and NVRTC took up to 300 s on the
  largest kernel (above).
- **Recorded launches** (`wp.launch(..., record_cmd=True)`). The next thing
  to try against the 40 µs a launch. Not done yet.
- **Marking shared arrays `_shared`.** It would make every launch on them
  complete before returning, which one device and one stream do not need.
- **One `wp.array` for a structure-of-arrays array.** It has none: a tuple of
  arrays would be another type to handle. `to_warp` refuses it.
- **Tack kernels calling warp-simdata's `@wp.func`s** (its implicit functions
  and interpolation). Possible later: the generated module can import them.

## Comparing Tack's filters with warp-simdata's

`benchmarks/warp_compare/run.py` runs Tack and warp-simdata on the operators
both have: contour, slice, external faces, cell centers, point-to-cell and
cell-to-point averaging, and probe. It uses the VTK comparison's meshes,
fields, contour value and plane. For each mesh and operator it checks the two
outputs against each other, then times both, warm (the same dataset each call)
and fresh (a new dataset each call). Probe tolerances differ: Tack's is 0.1%
of a cell's diagonal, as `vtkProbeFilter`'s, and warp-simdata's is a
world-space 1e-6, so Tack may accept points just outside the mesh.

On an RTX 4060 Ti with Warp 1.18.0 and warp-simdata 0.2.0, hexahedra from 10k
to 5M cells, the outputs agreed on 55 of 56 checks. Ratios are Tack's time
over warp-simdata's, so below 1 Tack is faster:

| Operator | Warm | Fresh |
|---|---|---|
| slice | 0.75–0.90 | 0.75–0.90 |
| external faces | 0.03–0.28 | 0.85–1.16 |
| cell centers | 1.05–1.10 | 1.00–1.10 |
| point to cell | 1.1–1.2 | 1.05–1.17 |
| cell to point | 1.13–1.82 | 3.0–6.5 |
| contour | 1.32–1.51 | 1.31–1.50 |
| probe, 100k points | 6.8–8.2 | 1.2–2.3 |

Most times are flat from 10k to 5M cells, so they measure host work and
launch counts, not GPU work. External faces' warm lead is Tack's cache on the
topology. Fresh cell to point rebuilds the point links. Tack's probe made 57
launches and about 10 ms of host work a call, most of it two radix sorts
grouping the points by cell. Tack's filters change faster than this table,
so run the benchmark again for current numbers.

On the CPU, Warp runs kernels serially on the calling thread and Tack uses its
thread pool, so CPU ratios compare more than the two libraries' designs.
