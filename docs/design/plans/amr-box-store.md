# AMR hierarchies as a table of boxes

**Status: proposed.** Issue [#821](https://github.com/Kitware/tack/issues/821), 2026-12-28.

## Summary

Tack's filters run over an AMR hierarchy as one box set
([the box-set plan](amr-box-sets.md)), but `AMRDataSet` still holds a `DataSet` for
every box: a topology, coordinates, fields and marks each, all Python objects.
The box set is then read back off those objects. With tens of thousands of
boxes, making and walking them is most of the time of anything whose kernels are
quick.

This plan makes the table the hierarchy: the boxes' rows, one array for each field,
and the marks. A box's `DataSet` is made when someone asks for it. Algorithms read
the table. Code that walks the boxes (`for level, box in amr`) works as it does now.

The box-set plan named this as its next step. The decisions are what the table holds
(D1), where it comes from (D2), what editing a box does (D3), which algorithms read it
(D4), and what happens over devices and ranks (D5).

## Where things stand

The test case is a synthetic hierarchy of 41,619 leaves completed to 58,598 boxes: 3
levels, 24.8M cells, about 420 a box, and two f32 fields (a scalar and a 3-vector).
It is harder on per-box costs than most data: AMR-Wind's `plt255900` has 15,598
boxes of about 12K cells. The CPU is an M1 Max, warm, with "Now" at
[#820](https://github.com/Kitware/tack/pull/820).

Its boxes are about 1.7 million Python objects, 276 MB beyond the arrays. Much of the
time is Python's cycle collector going over them.

A prototype
([`proto/amr-box-table`](https://github.com/berkgeveci/tack-fork/tree/proto/amr-box-table):
one process, one device, image boxes) gives the same boxes, marks and values, and
the same contour, to the bit:

| Seconds, medians of 3 to 5 | Now | Table |
|---|---:|---:|
| `from_leaves`, given `DataSet`s | 3.79 | 0.61 |
| `from_leaves`, given arrays (D2) | | 0.40 |
| `box_set()`, first call | 0.66 | 0.11 |
| `box_set()`, again | 0.14 | under 0.001 |
| Crack-free contour | 1.49 | 1.04 |
| `from_leaves` from arrays, then every box made | | 2.79 |

- **The 0.61 s leaves out a check.** The prototype does not check that the given leaves
  are alike (fields, units, one lattice), as `from_leaves` does, so expect somewhat
  more.
- **The contour's kernels take about 1.05 s either way.** Only the Python around them
  shrinks, from about 0.33 s to 0.10 s.
- **The last row is the worst case for a table:** code that walks every box. It is
  still quicker than now.
- **Bigger boxes gain less.** On an octree of 1,637 blocks of 16³ (1,867 boxes),
  `from_leaves` goes from 0.14 to 0.06 s and the contour stays at 0.06 s.

The prototype did not try GPUs, MPI ranks, rectilinear boxes, `ghost_cells` or the VTK
import.

## Decisions

### D1. What the table holds

**Recommendation: for each device, what a box set needs, and nothing a box.**

- **Rows, on the host:** each box's level and cell-index box, and its corner; each
  level's spacing.
- **Fields:** one array each, every box's values end to end in the hierarchy's order,
  with one space kind, unit and `Field.kind`.
- **Marks:** one array for cells and one for points.
- **Once for all boxes:** the element type, id type, origin, unit and time.

`AMRDataSet` already refuses boxes in different units or at different times. A
hierarchy the table cannot describe keeps a `DataSet` a box, as now: curvilinear
boxes, boxes with sets, global ids or different origins, fields some boxes lack, and
spaces other than cell or point values.

Rectilinear boxes, which `from_leaves` takes, come second: a row then holds where the
box's coordinates start in one array for each axis.

The table is internal. `_box_table.BoxTable`, the device-side search structure, stays
and is made from its rows, so the new one needs another name (`BoxStore` here).

### D2. Where the table comes from

**Recommendation: from arrays, through a new constructor, and from `DataSet`s where
their fields are copied anyway.**

- **`AMRDataSet.from_arrays(boxes, fields, spacing, origin=..., ratios=..., leaves=False)`**
  is public. `boxes` are each level's `(n, 2, 3)` cell-index boxes, and each field an
  array of every box's values end to end, not copied. With `leaves=True` the
  hierarchy is completed, as `from_leaves` does. A reader or a simulation that has
  arrays never makes a `DataSet`. Athena++'s files store equal-sized blocks as one
  array per field, so they fit directly.
- **`from_leaves`** already copies its fields into one array for each device, so it
  can always make a table.
- **The constructor** keeps the `DataSet`s it is given, and makes no table. It shares
  their fields, so a copy into one array would double the memory and lose the sharing.
  Step 1 tried making a table where the boxes' arrays are already views of one buffer,
  in order (`in_device_buffers`). Finding that out cost more than a few filters saved:
  the first contour took 4.5 s instead of 3.0 s.
- **`vtk_to_dataset`** already copies a `vtkOverlappingAMR`'s arrays into one array
  for each field. It hands over the table. With `copy=False` the arrays are separate
  and it keeps the boxes, which a box set reads through
  [address tables](box-set-tables.md).

### D3. What editing a box does

Today a box is the caller's to change: `box.fields["c"] = ...` on one box is seen by
the next filter. Three ways to treat that:

1. **Keep edits.** A box, once made, is kept. A reader of the table first checks that
   the boxes made so far still hold the table's fields and marks. If one does not, the
   hierarchy is read box by box, as now.
2. **Refuse edits.** A made box's fields are read-only, and `amr.with_field` is the way
   to add one. Simple, but it breaks code that works today.
3. **Forget edits.** Each request makes a new box. Edits vanish without a word.

**Recommendation: 1.** Nothing changes for the caller, and results stay right.

- **Cost of the check:** nothing where no box was made, and 0.04 s with all 58,598
  made.
- **Writing values in place** goes to the shared array, so the table and the box both
  see it.
- **A loop that adds a field to every box** loses the speed, not the result.
  `amr.with_field` keeps it. The guide says so, and a hierarchy read box by box after
  an edit says so in its `repr`.
- **Memory:** a walk leaves every box made, as much as today.

### D4. Which algorithms read the table

**Recommendation: in order of what they gain, each through one function that gives the
table or `None`, with the per-box path kept for `None`.**

1. The marks, `box_set` and what runs on it, the crack-free contour, and
   `average_down`: prototyped.
2. `ghost_cells`: 6.6 s on this hierarchy, the slowest of all. How much of that is
   per box is not measured yet. Its result is a table too, with the grown boxes'
   rows.
3. `statistics`, `probe`, advection and `voxelize`, which list the boxes to find their
   arrays.
4. `vtk_to_dataset`. `dataset_to_vtk` still makes a VTK block for each box, which is
   VTK's cost.

About 25 places in Tack list a hierarchy's boxes. A place not yet converted still
works: it makes the boxes.

### D5. Devices and ranks

**Recommendation: one table for each device a rank has boxes on, and every rank's box
lists on every rank, as now.**

A box's place in the hierarchy (level, index) maps to its device and its place there.
A rank without boxes has an empty table that still knows the fields' names and types,
which today has to be asked of the other ranks at each call.

## Not in this plan

- **`PartitionedDataSet` in general.** Unstructured pieces are few and large.
- **Dropping the per-box path.** Curvilinear boxes and `copy=False` need it.
- **Octrees**, which have [a layout of their own](octrees.md).

## Validation

- **Same results:** every AMR test runs with a table and with boxes, chosen by a
  fixture, and compares bit for bit where the kernels are the same.
- **Edits:** a field replaced, added or removed, new marks, values replaced, and values
  written in place, on one box and on all, each followed by a filter.
- **No boxes made:** the algorithms of D4 leave the number of boxes made at zero, so a
  new walk fails a test.
- **Ranks and devices:** the MPI cases on 2 and 3 ranks, one rank without boxes, and
  the two-device tests.
- **Timings:** this page's cases and AMR-Wind's `plt255900`, on the CPU, CUDA and HIP.
  Walking every box must not become slower than now.

## Order

Each step is a pull request:

1. **The table and boxes on demand** (D1, D3), made by `from_leaves`; read by the marks,
   `box_set`, the contour and `average_down`. Image boxes, one or more devices, over
   ranks (D5).
2. **`AMRDataSet.from_arrays`** (D2).
3. **`ghost_cells`**, after measuring where its time goes.
4. **`vtk_to_dataset`**, then the other algorithms of D4.
5. **Rectilinear boxes.**

Steps 1 and 2 come before the remaining steps of
[non-overlapping AMR](https://github.com/Kitware/tack/issues/640), its VTK conversion
and its Athena++ reader, so that both are written on the table from the start.
