# Kernel API

Inside a [kernel](../../core/kernels.md) you can call only what Tack knows how to
compile. This section lists all of it, with an example for almost every function. The
same names work in [device functions](../../core/device-functions.md).

For the functions you call from ordinary Python, such as `tack.zeros` and
`td.for_each`, see the [API summary](../api.md) and the
[Dataset API](../../vis-guide/reference/dataset-api.md).

## Any kernel

| Page | What it has |
|---|---|
| [Language](language.md) | loops, array access, number types, local arrays, textures, `print` |
| [Math](math.md) | `sqrt`, `sin`, `min` and the rest, and the helpers in `tack.math` |
| [Vectors and matrices](vectors.md) | how to build them, their methods, comparisons |
| [Atomics and workgroups](parallel.md) | updates of shared elements, and cooperation on a GPU |
| [Random numbers](random.md) | `tack.random` |

## Kernels over a dataset

`td.for_each` runs a kernel over part of a dataset. The kernel's first parameter is a
[view](../../visualization/views.md) of that part, and each `Field` you pass becomes a
view of the field. This kernel uses both:

<!-- tack-check: kernel-api-views -->
```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def corner_mean(cells, u, out):
    for c in cells:
        total = 0.0
        for j in range(cells.NUM_POINTS):
            total += u.corner_value(c, j)
        out[cells.entity_id(c)] = total / cells.NUM_POINTS


data = td.uniform_grid((3, 3, 3))
field = td.Field(td.H1(data), tack.ones((data.num_points,)))
means = tack.empty((data.num_cells,))
td.for_each(corner_mean, data, "cells", field, means)
assert means.numpy().tolist() == [1.0] * 8
```

| You pass `td.for_each` | The kernel gets | Page |
|---|---|---|
| `"cells"`, or the name of a set of cells | a view of the cells | [Cells](cells.md) |
| `"faces"`, or the name of a set of faces | a view of the faces | [Faces](faces.md) |
| `"edges"`, or the name of a set of edges | a view of the edges | [Edges](edges.md) |
| a space, such as `td.H1(data, order=2)` | a view of the space's nodes | [Nodes](nodes.md) |
| a `Field`, among the other arguments | a view of the field | [Fields](fields.md) |

## See what a view has

The pages list the methods meant for your kernels. A view also has methods that Tack's
own algorithms use, which may change in any release. `tack.inspect_template` prints
everything a view has:

<!-- tack-check: kernel-api-inspect -->
```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")

data = td.uniform_grid((3, 3, 3))
group = next(g for g in data.launch_groups("cells") if g.count)
text = tack.inspect_template(data.domain_view("cells", group))
print(text)
assert "corner_position" in text
```
