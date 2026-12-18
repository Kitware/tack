# Prepared launches

**Status: proposed.** 2026-12-18.

## Summary

A solver step is a fixed sequence of kernel launches on the same arrays, run
thousands of times. On a GPU each launch costs about 17 µs of host time, and for a
step of small kernels that host time is the step's time: the octree lattice
Boltzmann solver in tack-solve queues 134 launches a step and 282 a step of its
adjoint, and both are bound by the host. This plan adds `Kernel.prepare(*args)`,
which does once what a launch does on every call, and returns a launch that queues
the kernel again for about 3 µs.

## Where the time goes

A 12-argument kernel (8 arrays, 4 scalars, 20,000 items) on CUDA, measured on a
DGX Spark (GB10) with Tack 0.8.0:

| | µs a launch |
|---|---|
| `k(*args)` | 17.2 |
| `cuLaunchKernel` with a parameter block built once | 2.2 |
| the same inside the device scope and the residency lock | 2.3 |
| `dispatch.launch_backend` | 0.5 |
| comparing 12 arguments with the last call's (identity, equality) | 0.65 |

A profile of `k(*args)` divides the rest roughly as:

- writing the packed scalars: two pageable host-to-device copies, one per scalar
  type, on every launch, whether or not a value changed (about 30%);
- building the ctypes parameter block (`CompiledCUDAKernel.__call__`, about 25%);
- the fast path's signature, variant lookup and per-call checks (about 15%);
- the rest of `GPUBackend.execute` and `Kernel.__call__`.

None of this depends on anything but the arguments, so for the same arguments it
can be done once.

## Decisions

### D1. The call

**Recommendation: `launch = k.prepare(*args)` resolves the variant, compiles it if
it is new, and builds the launch; `launch()` queues it.**

`prepare` takes what a call takes and refuses what a call refuses, with the same
messages, since it runs the same resolution. It queues nothing. A `PreparedLaunch`
names its kernel in its repr.

### D2. Arguments that change

**Recommendation: arrays are fixed; scalars may be passed again by name,
`launch(speed=0.03)`.**

A solver changes a few scalars between steps (a ramped inlet speed, a time) and
swaps arrays (two distribution buffers, read and written in turn). A new scalar
value resolves the variant again (an int for a float is another variant), writes
the launch's own scalar buffers and builds the launch again, about what a call
costs; a scalar that changes every launch gains nothing from preparing. Arrays the kernel's argument names
cannot change: a different array is a different launch, prepared once (two for a
pair of swapped buffers). Passing an array or an unknown name raises `TypeError`.
A scalar a device-class argument holds is fixed with it.

### D3. What a prepared launch owns

**Recommendation: its own scalar buffers and array table, and references to its
arguments.**

The variant's scalar buffers are shared by every call of that variant, so a
prepared launch that used them would have to write them on every launch. Its own
are written once and again only when D2 changes a value. It holds its arrays, so
they live as long as the launch does.

### D4. Spilling

**Recommendation: a spill makes every prepared launch read its arrays' pointers
again before its next launch.**

The parameter block holds raw pointers. A spill frees an array's device memory, and
its restore allocates new memory. Each spill (and each `share()`, which can make a
launch one that must complete) advances a counter in `residency`; a prepared launch
that sees a new value rebuilds its block under the residency lock, restoring and
pinning its arrays as a call does (`holding`). A prepared launch stamps its roots'
use as a call does, so least-recently-used spilling sees it.

### D5. What it shares with a call

**Recommendation: everything a call checks or records per launch, a prepared
launch does too.**

That is: refusing a store to a read-only or sealed array and counting the store on
the others (`check_writable_arrays`), holding the residency lock from the pointer
reads to the queueing, the device scope, and completing before return when an
argument is shared memory.

### D6. Backends

**Recommendation: on every GPU backend, through two hooks on `GPUBackend`; on the
CPU a prepared launch makes the call.**

`GPUBackend.prepare` does D1 to D5. The backend supplies `_launch_block(compiled,
kernel_args, loop_end, extents)`, what it queues again, and `_queue(block)`. By
default the block is the arguments of `_launch`, which saves the resolution and the
scalar writes; CUDA's is the parameter block itself, which saves the ctypes
conversion too. HIP can follow CUDA's form; Metal and Level Zero keep the default.
On the CPU, where a launch runs rather than queues, `launch()` calls the kernel.

### D7. What it refuses

**Recommendation: a kernel that returns a value, and textures; in debug mode and
inside `run_on`, a prepared launch makes the call.**

A returned value needs its epilogue launch and a read, which a prepared launch
would have to carry for no gain. A texture binds a snapshot at each call. Debug
mode adds hidden arguments and a check per launch, and `run_on` replaces arrays by
copies per call; in both a prepared launch calls the kernel with its arguments,
which is correct and no faster.

## Not done

- **A cache of recent launches inside `k(*args)`.** It needs no new API, but every
  call still pays the dispatch and a comparison of its arguments with each cached
  launch's (0.65 µs for 12 arguments), and it must hold its arrays weakly and guess
  how many launches to keep. It would bring a launch to about 5 µs, against about
  3 µs here.
- **CUDA graphs.** A step's prepared launches are what a graph capture needs; one
  graph launch a step would remove most of what remains. That is a later plan.
