# AMR box sets over per-box arrays: tables of addresses

**Status: proposed.** Issue [#583](https://github.com/Kitware/tack/issues/583), 2026-12-10.

## Summary

The box set ([#549](https://github.com/Kitware/tack/pull/549) and its PRs) runs a
filter over every box of an AMR hierarchy at once. It reads each field as one
array: the boxes' values end to end. Where the boxes are views of one buffer, as
`vtk_to_dataset` and the sources lay them out, that array is a view and nothing is
copied. Where each box holds its own array, the box set joins them with a copy.
That is the in situ case: AMReX keeps one allocation a box (a FAB, with its ghost
layers), as do Conduit Blueprint domains, and `vtk_to_dataset(..., copy=False)`
shares VTK's arrays box by box. The copy is paid every time step, and on a GPU it
doubles the field's memory.

The box-set plan left this for a plan of its own (D4: "pointer tables"). This plan
reads the boxes' arrays where they are, through a table of their addresses: a new
kind of kernel argument (D1), read by box and index (D2, D3), on every backend but
WebGPU (D4), made by the box set where it would have copied (D5).

## Where things stand

A study prototyped it on the CPU, Metal and CUDA (local branch
`study/box-set-table`, on [#579](https://github.com/Kitware/tack/pull/579)'s;
measurements in [#583](https://github.com/Kitware/tack/issues/583)):

- **`tack.indirect_load(table, box, index, like)`:** a load through an i64 array of
  addresses (a new IR node). The CPU reads host addresses; CUDA device pointers;
  Metal GPU addresses (`MTLBuffer.gpuAddress` plus the array's offset), with the
  boxes' buffers made resident.
- **Tables as implicit arrays** (`_TableScalars`, `_TableVec3`, and FAB-like
  variants reading inside arrays grown by ghost layers): the box set made one where
  it would have joined by a copy.
- **Box-aware reads:** a read by global id finds its box first, through the box
  set's buckets, and in a FAB-like box divides by the box's dimensions to find the
  cell. Reading by the cell's box and (i, j, k), which the box set's views already
  know, removes both.

AMR-Wind (183M cells in 15,598 boxes, a scalar and a 3-vector cell field, f32): one
time step is the join, then `threshold`, `magnitude`, `integrate` and `project` once
each.

| Boxes held as | CPU: copy | CPU: table | Metal: copy | Metal: table | CUDA: copy | CUDA: table |
|---|---:|---:|---:|---:|---:|---:|
| Separate arrays | 1.8 s | 1.2 s | 3.1 s | 1.9 s | 3.5 s | 0.9 s |
| Separate arrays with a ghost layer | 4.7 s | 1.6 s | 7.1 s | 2.0 s | 10.6 s | 0.8 s |
| One array for every box (reference) | 1.1 s | — | 1.6 s | — | 0.64 s | — |

- **The join is what the table removes:** on CUDA 3.1 s for separate arrays and 9.5 s
  with ghost layers, against 0.4 s to build a table; with no memory beside the
  boxes' own (3.1 GiB, against 5.8 GiB for the copy).
- **Reads by box are what make it free.** By global id, `threshold` over FAB-like
  boxes took 1.13 s on the CPU; by box, 0.21 s, a single array's time.
- **Metal's residency:** declaring the boxes' 31,000 buffers on every launch cost
  15-20 ms a launch; a residency set added to the queue once costs nothing a launch.
- **Every result was bit for bit the copy's**, on all three devices.

Two findings on the way, outside this plan: the box set's kept-join check
([#572](https://github.com/Kitware/tack/pull/572)) reads every box's revision on each
call, 120 ms for 15,598 boxes held through an implicit array (6 ms for stored ones).
A second suspicion, that CUDA's out-of-memory retry not trimming the stream-ordered
pool made large requests fail, did not hold: the pool hands freed memory to larger
requests and the driver trims it for allocations outside it
([#610](https://github.com/Kitware/tack/issues/610)); the study's failures were memory
in use.

## Decisions

### D1. A table of arrays is a kind of kernel argument

**Recommendation: `tack.ArrayTable(arrays)`, a list of stored 1-D arrays of one
element type on one device, passed to a kernel like an array: `table[b, k]` reads
element `k` of array `b`. Dispatch knows it, so the checks it makes on arrays it
makes on the table's arrays.**

The prototype's `indirect_load` takes an i64 array of addresses, which dispatch sees
as integers. That skips everything dispatch does for arrays:

- **Debug bounds checks:** a table carries its arrays' lengths, and debug mode checks
  `k` against array `b`'s (as `__tack_extents__` does for arrays).
- **Writes:** a table is read-only in this plan (D2), so a kernel storing through
  one is refused at lowering, and a read-only array (a DLPack import) may be in a
  table.
- **The CPU's alias check:** a table's arrays are read, so they may overlap each
  other; a kernel that writes an array overlapping a table's array compiles without
  `noalias`, as for any read array (`arrays_disjoint` walks the table's ranges, once
  a call, kept with the table).
- **Variants:** the variant key has the table's element type and that it is a table,
  never its length: one compiled kernel for any number of boxes.
- **Residency and lifetimes:** the table holds its arrays, so they outlive the
  launches that read them; on Metal, the table owns their residency (D5).
- **Borrowed memory:** for arrays over memory Tack did not allocate (a DLPack import,
  `wrap_ptr`: a simulation's FABs), holding the `Array` keeps nothing alive, and the
  simulation may free or regrid the FAB after the step. A table over borrowed arrays
  is valid for one in situ execution (one Catalyst `execute`) and is made again each
  step; the box set never keeps one across calls (D6: it keeps no table whose arrays
  are borrowed, `arrays._outside`).

Alternatives: keep `indirect_load` on raw addresses (the prototype), with the
checks in the box set (none of dispatch's checks, and every caller repeating
them); or an implicit array of `Concatenate`'s kind holding each array as a
template attribute (one kernel parameter an array: 15,598 parameters and a variant
for each box count).

### D2. Reads only

**Recommendation: tables are read; writes through them are a later plan.**

Every filter on the box set's list writes a new array (or a field `with_field`
puts back on the boxes as views of one array). Writing into the boxes' own arrays
(a ghost fill in place, `average_down` into a simulation's FABs) is the in situ
step after analysis; it needs the alias check to treat a table's arrays as written,
and atomics through tables. Nothing in D3 to D6 depends on it.

### D3. Reading by box and index

**Recommendation: the box set's views read a table by the entity's box and (i, j, k)
in it (`get_box_cell`, beside `get_box_ijk` for points), through an addressing
mixin as points are read; and the filters that loop over entity ids get a by-box
path.**

- **Views:** `Constant` fields read `get_box_cell(point_box(c), cell_index(c))` where
  the storage has it (the prototype's `_BoxConstantField`); point fields
  `get_box_ijk`, as positions already do. Every filter that reads through views
  (`threshold`, `cell_quality`, `gradients`, ...) gets it unchanged.
- **Filters with flat loops** over ids: elementwise ones (`magnitude`, `dot`,
  `cross`, `log_values`, ...) loop over the box set's cells by box where a field is a
  table; chunked reductions (`integrate`'s weighted sums, `statistics`) find each
  chunk's first box and (i, j, k) once and step through the rest, in the same order,
  so the same sums. `project`'s cell means at points and across faces read by box.
- **A read by global id** (anything not converted) stays correct, at the bucket
  lookup's cost.

### D4. Layouts: boxes with ghost layers

**Recommendation: a table's arrays are each box's extent, its own cells or the box
grown by `layers` (as `AMRDataSet.layers` and its `_extents` already describe a
hierarchy of grown boxes); a read takes the box's own (i, j, k) and offsets it by
the layers inside the grown array.**

A FAB holds its box grown by its ghost layers; a hierarchy given grown boxes
(`layers=n`) describes exactly that, and the box set's cells stay the boxes' own.

**Components: a table entry carries its array's component stride.** AMReX stores a
FAB's components slowest (`Array4`'s `(i, j, k, n)`): a 3-component velocity is three
blocks of the box's extent in one allocation, not interleaved 3-vectors. Each entry
records the elements between one component and the next: 1 for Tack's interleaved
vectors, the box's (grown) point or cell count for a FAB. Component `c` of element `k`
is then element `k + c * stride` of the box's array, so one table reads a
multi-component FAB in place, with no table a component and no copy. The stride is
per entry, beside the length (D1), never in the variant key.
The prototype's `_FabCells` (an implicit array a box, per-box dimensions read on
every access) goes; so does the `_revision` cost of an implicit part (above).

### D5. Backends

**Recommendation: CPU, CUDA, HIP and Level Zero read tables of addresses directly;
Metal through a residency set; WebGPU and Warp join (copy), as today.**

- **CPU:** host addresses (`NumpyBuffer.address`).
- **CUDA and HIP:** device pointers, a view's offset included (`address`).
- **Level Zero:** USM device pointers; the kernel sets indirect device access, as
  [#480](https://github.com/Kitware/tack/pull/480)'s array table does.
- **Metal:** GPU addresses, the buffers in an `MTLResidencySet` the table makes and
  adds to the backend's queue while it lives (macOS 15); before macOS 15, declared
  on every launch with `useResources` (15-20 ms a launch on AMR-Wind).
- **WebGPU** has no pointers in shaders: the box set joins there, as it does today.
  **Warp** (a prototype backend) joins too until its generator reads tables.

### D6. Where tables come from

**Recommendation: the box set makes a table where it would have copied: the boxes'
arrays a view of one buffer stay a view; separate stored arrays on a backend of D5
become a table; anything else (implicit values, mixed types) is joined as today.
`arrays.materialize` passes a table through, so filters that materialize implicit
inputs read it in place.**

A table sees writes into the boxes' arrays, so the kept box set needs no revision
check for it. `materialize` passing tables through is the one change to the array
protocol: a table reads as cheaply as an array, so filters that copy implicit
inputs (112 calls in `tack.dataset`, `_converted` among them) need not copy it.

## Not in this plan

- Writes and atomics through tables (D2).
- Tables over MPI: each rank's box set holds its own boxes as before; the halos the
  face filters receive are copies already.
- Tables outside the box set (pieces of a `PartitionedDataSet`, octree leaves):
  `ArrayTable` serves them too, but no filter needs it yet.

## Validation

- **Bit for bit with the copy:** every filter on the box set's list, over a hierarchy
  of separate arrays and of boxes grown by ghost layers, against the same hierarchy
  joined; CPU in the suite, and the GPU backends by the backend fixtures.
- **Checks:** debug mode refuses an index past one of a table's arrays; a kernel
  writing through a table is refused; a written array overlapping a table's array
  compiles without `noalias`.
- **Components:** boxes whose vector fields are stored components slowest, as FABs
  are, read in place and give the joined interleaved field's results bit for bit.
- **Borrowed memory:** a box set over DLPack-imported boxes makes its table again on
  each call.
- **AMR-Wind on each backend:** the study's numbers as the baseline (above), on the
  CPU, Metal, CUDA and HIP.
- **In situ:** the pyAMReX solver's FABs read in place on the CPU, then a GPU AMReX
  build's on CUDA.

## Order

Each step a pull request:

1. **`ArrayTable` on the CPU** (D1, D2): the argument type, its loads, debug checks
   and the alias check.
2. **GPU backends** (D5): CUDA, HIP and Level Zero; then Metal with its residency set.
3. **The box set's tables and box-aware views** (D3, D6), for separate arrays.
4. **Flat-loop filters by box** (D3).
5. **Boxes with ghost layers** (D4), and the in situ example.
