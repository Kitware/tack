# Design and Implementation

This section explains how Tack works and why it is built the way it is. It
is written for contributors, and for advanced users who want to understand
what happens between a `@tack.kernel` call and the machine code that runs.

Each page covers one part of the system at three levels:

- **Design**: the problem, the approach taken, the alternatives that were
  rejected, and the tradeoffs accepted.
- **Implementation**: the modules, classes, functions, data structures and
  algorithms involved, and the order in which they run. Source locations
  are given as file paths plus function or class names.
- **Contract**: what the part guarantees, what it requires of callers, and
  what happens when a requirement is violated (which exception, raised
  where).

## How this section relates to the others

| Section | Answers | Use it when |
|---------|---------|-------------|
| [Contracts](../contracts/index.md) | **What** is guaranteed: the kernel language contract, backend capabilities, the runtime API, and how conformance is tested | you need to know whether a behavior can be relied on |
| **Design and Implementation** (this section) | **Why** it is designed this way and **how** it is implemented | you need to understand, review or change a part of the system |
| [Developer's Guide](../developers-guide/index.md) | **How to** carry out a task: module layout, each compiler stage, adding a feature | you are about to make a change and want a walkthrough |

Where a design page and the normative
[kernel language contract](../reference/language-contract.md) disagree,
the contract states the intended behavior and the code shows the current
behavior. The design pages describe the code and point out such gaps.

## Reading order

Start with **Principles**; most later decisions follow from it. Then read
**Compilation Pipeline** and **Specialization and Caching** together:
between them they describe the life of every kernel call. The remaining
pages can be read in any order, as the topic requires.

```mermaid
flowchart LR
    P[Principles] --> CP[Compilation Pipeline]
    CP --> SC[Specialization and Caching]
    SC --> NS[Numerical Semantics]
    SC --> PE[Parallel Execution]
    SC --> MA[Memory and Aliasing]
    PE --> CT[CPU Threading Policy]
    MA --> BI[Backend Implementations]
    BI --> VW[Vendor Workarounds]
    BI --> IO[Interoperability]
    IO --> DA[Dataset API]
    DA --> PH[Polyhedra]
```

## Pages

**[Array API](array-api.md).** Typed backend storage, element dtypes, logical
array shape, NumPy transfer semantics, and the distinction from dataset fields.

**[Principles](principles.md).** The ideas the rest of the system follows:
Python syntax with Tack's own semantics; translate or reject, never
silently drop; one kernel source with backend capabilities declared rather
than probed; specialization with a cache key that names everything
specialized on; correctness by default, with faster paths only where a
per-call check justifies them; runtime policies measured rather than
hard-coded; and independent oracles as the definition of correctness. Each
principle comes with its costs.

**[Compilation Pipeline](compilation-pipeline.md).** The end-to-end path
from `Kernel.__call__` through `resolve_variant`, template rewrite, source
validation, the AST transform and device-function inlining, the immutable
IR template, the per-variant passes, verification at every pass boundary,
code generation and native compilation, to dispatch. For each stage: its
input and output, the invariants it establishes, what it rejects and with
which exception, and whether it runs on a cache hit.

**[Specialization and Caching](specialization-and-caching.md).** What a
compiled variant is and exactly what goes into its key: argument types and
categories, vector widths, texture extents, template structure and
constants, the shape signature of dimensions baked into code, and the CPU
disjoint-arrays bit, and how debug mode's checked kernels are kept apart.
It covers cache structure, lifetime and thread safety, the dispatch fast
path that skips key derivation for a repeated call, the correctness
argument behind the key, worked examples of which calls reuse a variant
and which recompile, how to avoid unnecessary variants, and the disk cache
that keeps lowered and compiled kernels across processes.

**[Numerical Semantics](numerical-semantics.md).** How Tack implements its
numerical rules: fixed-width integer types and promotion, division and
power, floating-point precision and exceptional values, the compiler
settings that keep fast math off, and reductions.

**[Parallel Execution](parallel-execution.md).** The execution model: one
top-level parallel iteration space, sequential inner loops, ordering
within an iteration, workgroups, barriers, block reductions and atomics,
and how each backend maps them onto threads or grids.

**[Memory and Aliasing](memory-and-aliasing.md).** Arrays, views and
imported storage that may share memory; why generated code makes no
unconditional no-alias promise; and how the CPU's disjoint-arrays
specialization recovers performance safely.

**[CPU Threading Policy](cpu-threading.md).** How the CPU backend decides,
per dispatch, whether to run a loop range serially or spread it across its
thread pool, a pool JIT'd from LLVM IR, using measured per-kernel cost
and measured fan-out cost rather than a fixed threshold.

**[Backend Implementations](backend-implementations.md).** How each of the
five backends (CPU through LLVM, Metal, CUDA, HIP and Level Zero) turns the
shared IR into native code, allocates and moves memory, and launches work
(queued in order on the GPU backends), along with the device-specific
fallbacks each one needs.

**[Vendor Workarounds](vendor-workarounds.md).** Each place generated code
or a runtime call is shaped around a defect in a vendor compiler, driver or
binding rather than by the language contract: the symptom, the workaround,
the test that guards it, and when it can go.

**[The Warp Backend](warp-backend.md).** The prototype sixth backend on NVIDIA
Warp: typed IR written as Warp kernels, Tack's semantics carried where Warp's
differ, arrays and datasets shared with Warp and warp-simdata, and what it does
not yet do.

**[Interoperability](interoperability.md).** Sharing memory with other
libraries and frameworks without copying: wrapping external pointers,
DLPack, exported device memory, and VTK interop.

**[The Communication Layer](communication-layer.md).** `tack.communication`:
blocks with global ids, the world that moves messages (one process or MPI,
staged or GPU-aware), exchanges, plans, routing points to blocks, and the sort
over every block.

**[Plans](plans/index.md).** Work with decisions in it, proposed and
reviewed before the code: each plan's status, decisions and, once done, how it
came out.

The design records of `tack.dataset` are kept with the
[Visualization Guide](../visualization/index.md):

**[Dataset API](../vis-guide/design/dataset-api.md).** The design record of `tack.dataset`: how
its data model (topologies, spaces, fields, sets), its algorithms and its
partitioned data and ghost marks were reasoned out. The API as it stands is the
[Dataset API reference](../vis-guide/reference/dataset-api.md).

**[Polyhedra](../vis-guide/design/polyhedra.md).** The design record of the polyhedral path in
`tack.dataset`: faces shared between cells, their orientation, and the
algorithms that run on arbitrary polyhedra.

**[Polyhedral Interpolation](../vis-guide/design/polyhedral-interpolation.md).**
Values, derivatives, integrals and locating inside a polyhedron, by
sub-tetrahedra, and what happens in cells that are not star-shaped.

**[Higher Order](../vis-guide/design/higher-order.md).** Bases and spaces of
any order, curved cells, and the cuts of high-order data: bounds, subdivision,
exact crossings.

**[The Coefficient Layout of L2 Fields](../vis-guide/design/coefficient-layout.md).**
Blocks or cell-fastest, chosen per device, and the measurements behind it.

**[Units](../vis-guide/design/units.md).** Physical units on fields: what is
kept, what is derived and refused, and how units cross to and from VTK.

**[Partitioned Data and Ghosts](../vis-guide/design/partitioned-data.md).**
Pieces, ghost marks, global ids, one owner for every cell and point, and the
algorithms over pieces.

**[AMR](../vis-guide/design/amr.md).** Block-structured AMR hierarchies, their
marks, ghost fills and `average_down`, and what makes many boxes cheap.

**[Point Clouds and SPH](../vis-guide/design/point-clouds.md).** Points as
vertex cells on an origin of their own, the point locator, and the point and
particle algorithms.

**[Temporal Filters](../vis-guide/design/temporal-filters.md).** A dataset is one
step; filters fed one step at a time, from statistics to particle paths and
trajectories.

**[VTK Algorithms](../vis-guide/design/vtk-algorithms.md).** Tack's filters as
VTK algorithms in VTK pipelines: shared memory, trees, AMR, MPI, time and
devices.
