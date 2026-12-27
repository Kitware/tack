# Cells

These are the methods a kernel can call on a dataset's cells. A kernel gets them
from its first parameter when `td.for_each` runs it over `"cells"` or over a set of
cells:

<!-- tack-check: kernel-api-cells -->
```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def mean_height(cells, out):
    for c in cells:
        total = 0.0
        for j in range(cells.NUM_POINTS):
            total += cells.corner_position(c, j)[2]
        out[cells.entity_id(c)] = total / cells.NUM_POINTS


data = td.uniform_grid((3, 3, 3))
heights = tack.empty((data.num_cells,))
td.for_each(mean_height, data, "cells", heights)
assert heights.numpy().tolist() == [0.5] * 4 + [1.5] * 4
```

The first parameter is a [view](../../visualization/views.md) of the cells. Pass the
loop variable `c` to its methods, and use `entity_id(c)` to index an array of your own.
To write such a kernel step by step, see
[Write a mesh algorithm](../../visualization/write-a-mesh-algorithm.md).

## Which cells have a method

Some methods depend on the kind of cell, or on what you ask `td.for_each` for. The
tables below use these words:

- **Every cell** means any cell of any dataset.
- **With a shape** means VTK's fixed shapes, from a vertex to a pyramid. They have a
  reference element, so they have parametric coordinates and the constants below.
- **Without a shape** means polyhedra, polygons and polylines. Their counts are
  methods, such as `num_points(c)`.
- **`incidence="faces"`** or **`incidence="edges"`** means that you pass it to
  `td.for_each`. Tack then works out how the cells share faces or edges.
  Polyhedra and polygons store their faces, so they need no `incidence="faces"`.

A kernel that calls a method its cells do not have fails to compile. The message names
the method.

## Constants

A loop over a constant has a length known at compile time. Tack compiles the kernel
once for each shape.

<!-- kernel-api-constants: Cells -->

## Methods

<!-- kernel-api-index: cells -->

## Reference

Positions and parametric coordinates always have three components. A cell of fewer
dimensions ignores the parametric coordinates it has no use for.

<!-- kernel-api-entries: cells -->

## Where to go next

- [Fields](fields.md) has what the kernel can ask of a field in the same loop.
- [Faces](faces.md) and [Edges](edges.md) are for loops over those instead.
- [Write a mesh algorithm](../../visualization/write-a-mesh-algorithm.md) builds six
  kernels from these methods.
