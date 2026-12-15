# Writing Tack code

Tack's own code follows a few rules that a reader of the compiler chapters
would not guess. Work runs in kernels on the device, not in NumPy on the host.
The API adds only what a caller cannot write in a loop. The dataset API decides
the shape of new features. This page states each rule with the reason for it,
for anyone adding an algorithm, a filter or an API to Tack.

Here is the shape most library code takes. A kernel flags the values to keep,
a scan turns the flags into output positions and returns one count, and a
second kernel writes the kept values. The data never visits the host:

<!-- tack-check: writing-code-compact -->
```python
import numpy as np
import tack
from tack.algorithms import exclusive_scan

tack.set_default_device("cpu")

@tack.kernel
def flag_positive(values, flags):
    for i in range(values.shape[0]):
        flags[i] = 1 if values[i] > 0.0 else 0

@tack.kernel
def write_kept(values, flags, slots, kept):
    for i in range(values.shape[0]):
        if flags[i] == 1:
            kept[slots[i]] = values[i]

values = tack.array(np.sin(np.arange(1000, dtype=np.float32)))
n = values.shape[0]
flags = tack.empty((n,), tack.i32)       # unfilled: the kernel writes every element
slots = tack.empty((n + 1,), tack.i32)
flag_positive(values, flags)
count = exclusive_scan(flags, slots, n, close=True)   # one integer comes back
kept = tack.empty((count,), tack.f32)
write_kept(values, flags, slots, kept)

host = np.sin(np.arange(1000, dtype=np.float32))
np.testing.assert_array_equal(kept.numpy(), host[host > 0])
```

The host reads back one integer, the size to allocate. Everything per element
stays on the device.

## Compute in Tack, not NumPy

Work goes in Tack kernels on the device. Use NumPy only where it is much
faster than doing the same work in Tack, and measure it to show that.

NumPy work costs twice. The data goes to the host, and what NumPy makes goes
back to the device. On a GPU those transfers are the cost. On the CPU device,
NumPy runs on one thread where a kernel uses every core.

- **Per-element work belongs on the device.** That covers work per element,
  per cell, per point and per pair. Write it as kernels, and use
  `tack.algorithms` for the common patterns: scans, sorts (`argsort`,
  `sort_by_key`), `unique`, `reduce_by_key` and segmented reductions. See
  [Reductions, scans and sorts](../core/reductions-scans-sorts.md).
- **The host keeps small, replicated metadata.** Examples are an AMR
  hierarchy's box lists gathered across ranks, the offsets needed to slice a
  view, and the sizes read back to allocate.
- **An error check reads back one flag or count, never the data.** A kernel
  counts the bad entries into a small array, and the host reads that.
- **Say what crosses to the host.** When you describe a change, say what still
  goes to the host and how much.

An example of the difference: an `AMRDataSet` used to make every box's marks on
the host and upload them. Now only the box lists are on the host. The pairs of
boxes that meet are found by binning the boxes on the device, and the marks are
made there too. On AMR-Wind's five levels (15,598 boxes, CPU device) the
constructor went from 4.0 s to 0.8 s, with the marks the same bit for bit.

## Add functionality, not convenience

Tack is a functionality layer, not a convenience layer. An operation earns a
place in the API when its answer needs something a caller cannot do in a plain
loop:

- data from several pieces: reductions, ghost cells, merges;
- work on a device;
- compiled kernels.

Don't add containers or mapping helpers that only save the caller a loop. A
field spread over the pieces of a `PartitionedDataSet`, a helper that maps a
per-dataset algorithm over a list, or broadcasting a value across pieces are
all convenience. Convenience belongs in a layer above Tack.

## Let the dataset API decide

Work on `tack.dataset` is about getting its common API right: topologies,
spaces, fields, iteration and views. A feature is judged by what it teaches
about that API, and the API decides the feature's shape, not the other way
round.

The [Visualization Guide's design notes](../vis-guide/design/dataset-api.md)
record the API's decisions so far.

## Analyse real data in Tack

When a change is tried on a real dataset, every analysis step runs in Tack. VTK
only reads, writes and renders. Small NumPy work on Tack's outputs, such as
counts and bounds, is fine.

Where Tack lacks a step, record the gap in an issue rather than doing that step
in VTK. A run that falls back to VTK hides exactly what the run was meant to
find.

## Arrays

The array API follows NumPy, with three differences that bite in library code.

- **`tack.empty` leaves its contents unspecified**, on every device. Only
  `zeros`, `ones` and `full` fill. A kernel that adds into an array needs one
  of those. A read before a write often passes on a developer's machine,
  because a Mac's fresh pages, Metal's new buffers and most first allocations
  are zeros. It then fails on Linux, where glibc hands back used memory. Run with `TACK_FILL_NEW=0xFF` to find such
  reads: every new array is filled with that byte, so a float read before it
  is written is NaN and a signed integer is -1. Debug mode fills new arrays the
  same way. See [Debug and time a kernel](../core/debug-and-time.md) and
  [Memory and aliasing](../design/memory-and-aliasing.md).
- **There is no `a[...] = x`.** Upload with `tack.copyto(dst, src)`, fill with
  `a.fill(value)`, and download with `a.numpy()` or `np.asarray(a)`. Writes of
  many values go through a kernel. See
  [Arrays and types](../core/arrays-and-types.md#move-values-in-and-out).
- **A slice of rows is a view.** `a[i:j]` shares memory with its array, and its
  writes count as writes to that array. A filter that works on many small
  pieces, such as AMR boxes, keeps them as views of one array per device. It
  then works on the whole stretch in a few launches rather than launching once
  per piece. See
  [Memory and parallel correctness](../core/memory-and-correctness.md#remember-that-views-share-storage).

## VTK

Tack requires VTK 9.7.1 or later and uses VTK's pythonic API in all its VTK
code: the interop, tests, examples and tools. That means keyword constructors,
properties, pipelines written with `>>`, and NumPy-compatible arrays in place
of `numpy_support`. The repository's `CLAUDE.md` lists the pythonic API's known
gaps in 9.7.1, with the classic call to use instead.

Tack's VTK algorithms (`tack.interop.vtk.algorithms`) keep Tack's array names,
not VTK's. Running VTK's own tests on them checks how robust Tack's filters
are, not whether they match VTK's output. Spend the effort on wrong numbers,
crashes and hangs, not on names or cell order. [VTK](../visualization/vtk.md)
shows the algorithms in a pipeline.

## Where to go next

- [Write a filter](../visualization/write-a-filter.md) rewrites built-in
  filters and shows what each must keep: origins, units, ghost marks.
- [Memory and parallel correctness](../core/memory-and-correctness.md) covers
  the patterns behind the example above: one writer per output, atomics, and
  count, scan and write.
- [Adding a New Feature](08-adding-features.md) walks through a change to the
  compiler itself.
