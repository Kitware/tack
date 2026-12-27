# Nodes

A field's stored values belong to its space's *nodes*. To fill a field, run a kernel
over the space itself. Each node is visited once, whether cells share it or not, so no
two iterations write the same value:

<!-- tack-check: kernel-api-nodes -->
```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def fill(nodes, values):
    for i in nodes:
        for j in range(nodes.node_count(i)):
            x = nodes.node_position(i, j)
            values[nodes.node_dof(i, j)] = x[0] * x[1]


data = td.uniform_grid((3, 3, 3))
space = td.H1(data, order=2)
values = tack.empty((space.size,))
td.for_each(fill, data, space, values)
data.fields["xy"] = td.Field(space, values)
assert values.numpy().max() == 4.0
```

`td.for_each` launches the kernel several times for one space: once over the points,
then over the edges, the faces and the cells if they have nodes of their own.

Two limits apply:

- The other arguments must be arrays and numbers. A `Field` raises `TypeError`, so pass
  `field.values`.
- `HDiv` and `HCurl` spaces, and values on faces or edges, have no nodes to loop over.
  On polyhedra, polygons and polylines only an order-1 `H1` space and values on points do.

## Methods

<!-- kernel-api-index: nodes -->

## Reference

<!-- kernel-api-entries: nodes -->

## Where to go next

- [Fields](fields.md#loop-over-a-cells-degrees-of-freedom) shows the loop over one cell's
  nodes, for reading.
- [Write a mesh algorithm](../../visualization/write-a-mesh-algorithm.md#fill-a-field-at-its-nodes)
  fills a field step by step.
