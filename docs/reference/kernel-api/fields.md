# Fields

These are the methods a kernel can call on a field. Pass a `Field` to `td.for_each`,
and the kernel gets a view of it in that place. The view answers for the cell the loop
is at:

<!-- tack-check: kernel-api-fields -->
```python
import numpy as np
import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def at_centers(cells, u, values, gradients):
    for c in cells:
        pc = cells.parametric_center()
        values[cells.entity_id(c)] = u.value(c, pc)
        gradients[cells.entity_id(c)] = td.world_gradient(cells, u, c, pc)


data = td.uniform_grid((3, 3, 3))
x, y, z = data.positions().T
field = td.Field(td.H1(data), tack.array((x + 2 * y).astype(np.float32)))
values = tack.empty((data.num_cells,))
gradients = tack.empty((data.num_cells,), tack.vec3())
td.for_each(at_centers, data, "cells", field, values, gradients)
assert values.numpy()[0] == 1.5
np.testing.assert_allclose(gradients.numpy(), [[1.0, 2.0, 0.0]] * 8, atol=1e-6)
```

## Which fields have a method

The field's [space](../../data/fields.md) decides:

| Space | What it holds | What a kernel reads |
|---|---|---|
| `H1` | point data, or a continuous field of higher order | values anywhere in a cell, and degrees of freedom |
| `L2` | a field that may jump between cells | the same |
| `Constant` | cell data | the same, with one value in each cell |
| `Values` | one value for each cell, face or edge, with no interpolation | `at` |
| `SideTraces` | a value on each side of each face | `trace` and `value` |
| `HDiv`, `HCurl` | vector fields from fluxes through faces or along edges | the `td.hdiv_` and `td.hcurl_` functions |

**On a shape** in the tables below means that the loop's cell, face or edge has a
[fixed shape](cells.md#which-cells-have-a-method). On polyhedra, polygons and polylines,
an `H1` field has only `corner_value`.

## Loop over a cell's degrees of freedom

A degree of freedom (dof) is one stored value of a field. Tack calls the place it
belongs to a *node*. This loop works for every order, because `NODES` belongs to the
field:

```python
for k in range(u.NODES):
    total += u.dof(c, k)
```

`cells.NUM_POINTS` is the number of corners, which is the same only at order 1. To set
each value of a field once, loop over the space's [nodes](nodes.md) instead.

<!-- kernel-api-constants: Field -->

## Fields over faces and edges

A kernel over faces can read an order-1 `H1` field, `Values` on faces, and `SideTraces`.
A kernel over edges can read an order-1 `H1` field and `Values` on edges. For any other
field, `td.for_each` raises an error. To read a higher-order or discontinuous field on
the faces of a 3D mesh, first
[project](../../vis-guide/reference/algorithms.md) it into
[`td.SideTraces(data)`][tack.dataset.SideTraces].

## Methods

`u` is the field's view. The functions that start with `td.` take the cells' view as well.

<!-- kernel-api-index: fields -->

A field view also has the ids and shape methods of its cells. Call those on the cells'
view, where they are documented.

## Reference

The functions that start with `td.` are described in the
[data model](../../vis-guide/reference/data-model.md).

<!-- kernel-api-entries: fields -->

## Where to go next

- [Nodes](nodes.md) is for filling a field.
- [Higher-order and finite-element data](../../data/higher-order.md) explains the spaces.
