# Edges

These are the methods a kernel can call on a dataset's edges. It gets them from its
first parameter when `td.for_each` runs it over `"edges"` or over a set of edges. A loop
over edges visits each one once, however many cells share it:

<!-- tack-check: kernel-api-edges -->
```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def lengths(edges, out):
    for e in edges:
        along = edges.corner_position(e, 1) - edges.corner_position(e, 0)
        out[edges.entity_id(e)] = along.norm()


data = td.uniform_grid((2, 2, 2), spacing=(1.0, 2.0, 3.0))
out = tack.empty((data.topology.edges().num_edges,))
td.for_each(lengths, data, "edges", out)
assert sorted(out.numpy().tolist()) == [1.0] * 4 + [2.0] * 4 + [3.0] * 4
```

An edge runs from its lower point id to its higher one. A mesh of polylines has no
edges to loop over. Loop over its cells and use
[`line_point_id`][kernel_api.Cells.line_point_id].

## Methods

<!-- kernel-api-index: edges -->

An edge is a line, so it also has `NUM_POINTS`, which is 2, and these methods, which
work as a cell's: [`position`][kernel_api.Cells.position],
[`geometry_jacobian`][kernel_api.Cells.geometry_jacobian],
[`parametric_center`][kernel_api.Cells.parametric_center],
[`parametric_point`][kernel_api.Cells.parametric_point],
[`shape_function`][kernel_api.Cells.shape_function],
[`shape_gradient`][kernel_api.Cells.shape_gradient],
[`interpolate`][kernel_api.Cells.interpolate] and
[`is_inside`][kernel_api.Cells.is_inside]. On a curved mesh they follow the
straight line between the edge's ends.

## Reference

<!-- kernel-api-entries: edges -->

## Where to go next

- [Cells](cells.md) has `edge_id` and `edge_sign`, to reach the edges from a cell.
