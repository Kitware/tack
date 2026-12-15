# The coefficient layout of L2 fields

An `L2` field holds each cell's own values: no value is shared with a
neighbour. Where those values sit in `field.values` is the field's
*coefficient layout*. Tack has two, chosen per device, because CPUs and GPUs
want opposite ones above order 2. This page records that decision, the
measurements behind it, and what was considered and not done.

The user's view of the same thing is in
[Storage and layouts](../../data/storage-and-layouts.md#l2-layouts-blocks-or-cells).

## The two layouts

- **Blocks** (`layout="blocks"`): each cell's values together. Value `n` of
  cell `c` is at `offsets[c] + n`, `c * N + n` when every cell holds `N`.
  This is the layout of MFEM's L2 grid functions and element vectors and of
  VTK's cell grids.
- **Cell-fastest** (`layout="cells"`): value `n` of every cell together, at
  `n * C + c` for `C` cells. GPU threads working on neighbouring cells then
  read neighbouring addresses, so their loads coalesce.

## What the devices want

`benchmarks/coefficient_layout.py` runs both layouts through Tack's own
kernels on 48³ hexahedra, after checking that they give equal results:
evaluating a field and its gradient at a point in every cell (reads), and
writing every value (writes). The table gives cell-fastest time over blocks
time, so below 1 cell-fastest is faster.

| order | RTX 4060 Ti reads | RTX 4060 Ti writes | 32-thread CPU reads | 32-thread CPU writes |
|---:|---:|---:|---:|---:|
| 2 | 1.08–1.09 | 0.64 | 0.94–1.08 | 2.40 |
| 3 | 0.85–0.92 | 0.46 | 1.51–1.59 | 2.95 |
| 4 | 0.61–0.62 | 0.36 | 1.18–1.33 | 1.97 |
| 6 | 0.43 | 0.26 | 1.49–1.92 | 1.57 |

- **The GPUs want cell-fastest from order 3.** On the RTX 4060 Ti order 2 is
  a wash on reads and a gain on writes; at order 6 cell-fastest reads 2.3
  times and writes 3.6 times faster. An MI210 agrees: reads 1.13–1.20 and
  writes 0.60 at order 2, every operation faster from order 3 (value 0.71,
  gradient 0.44, write 0.21), and at order 6 value 0.51, gradient 0.26, write
  0.07. An Intel Max 1100 gains on writes from order 2 (0.38–0.59) and on
  reads at order 6 (value 0.66, gradient 0.79–0.83), and is within noise on
  reads at orders 3 and 4. On none of the three is anything slower
  cell-fastest at order 3 or more.
- **The CPU wants blocks at every order.** A thread walks one cell's values
  in order, and blocks keep them in one cache line. Cell-fastest costs 1.5 to
  1.9 times on reads and about 2 times on writes.
- **Apple silicon's GPU** reads about evenly (0.72–1.12) and writes faster
  (0.46–0.83) cell-fastest. One rule for every GPU is simpler than an
  exception for it.

So one fixed layout costs one kind of device about twice its time on
high-order fields.

## The decisions

**A layout parameter on `L2`.** `L2(data, order, layout=)` takes `"blocks"`,
`"cells"` or `"auto"`, the default. A space has one layout: the resolved value
is part of its parameters, so `L2(data, order=4)` on a GPU and on the CPU are
different spaces.

**What `"auto"` resolves to.** `"cells"` for a tensor basis of order 3 or more
on a GPU (CUDA, HIP, Level Zero, Metal, Warp), and `"blocks"` everywhere else:
the CPU, orders 0 to 2, and anything with no common stride. The threshold,
order 3, holds on all three GPUs measured. A mostly written order-2 field can
ask for `layout="cells"` itself.

**What is always blocks.** Corner values (orders 0 and 1, the `L2`
geometry's included), an order per cell, and `L2` on triangles, tetrahedra,
wedges and pyramids: cells holding different numbers of values have no common
stride. Asking for `"cells"` there raises.

**Moving between devices transposes.** `to_device` rebuilds the space on the
destination, which resolves `"auto"` again. When the layout changes, a kernel
on the destination transposes the values (`dataset._relaid`, `_transposed`:
blocks of one width, so a gather by index arithmetic). An explicit layout
never changes.

**Interop exchanges blocks.** MFEM's element vectors and grid functions and
VTK's cell grids are per cell, so a cell-fastest field is reordered on the way
in and out, through `space.indices()`. DLPack and `field.values` hand out the
storage as it is; `space.layout` says which it is, and `space.blocks(values)`
reads either as `(cells, values a cell)`.

**Everything that indexes `L2` storage goes through the space.** No code
outside the views computes `offsets[c] + n`. Every `L2` view has `dof_index(c,
n)`, and the cell-fastest views (`views._L2CellsField`,
`_L2CellsTensorGeometry`, `_TensorCellNodesCells`) give `n * cells + c`. The
filters that copy `L2` values (carrying a field through a filter, keeping
ghost cells, `shrink`, `project`'s cell nodes) copy in the field's own layout.
Finding every such place was most of the work.

**Both layouts are tested everywhere.** The environment variable
`TACK_L2_LAYOUT=cells` (or `blocks`) overrides `"auto"` for a whole run, so
the dataset tests run with every tensor `L2` field cell-fastest on the CPU,
and any code still assuming blocks fails. CI's "dataset tests with L2
cell-fastest" job does that on every change to the packages.

## Considered and not done

- **`H1` cell interiors cell-fastest too.** At order 6 a hexahedron's 125
  interior values are a per-cell block like `L2`'s, so the same choice
  applies in principle. Measured, it does not pay: an `H1` cell also reads its
  corners, edges and faces from shared arrays, so reads on the RTX 4060 Ti
  were 1.5–1.7 times slower at order 3 and even at order 6, and on the Max
  1100 1.3–2.8 times slower at orders 3 and 4. Only writes gained, from order
  4, and the MI210 read 0.75–0.86 at order 6 alone. Most `H1` filters read, so
  `H1` keeps one layout. The benchmark's `--family h1` remains, to measure it
  again if a write-heavy use of `H1` appears.
- **One layout, blocks, everywhere.** The simplest, and every interop is a
  copy, but GPUs pay about twice on high-order reads and 3.6 times on writes
  at order 6.
- **One layout, cell-fastest, everywhere.** The CPU pays 1.5–1.9 times on
  reads and about twice on writes, and every interop transposes.
- **Blocks in storage, with a cell-fastest copy made for each GPU kernel.** A
  transpose per launch, or a cached copy kept coherent with writes: more
  memory, and the same code paths to make layout-aware.
