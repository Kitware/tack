# Faces

These are the methods a kernel can call on a dataset's faces. It gets them from its
first parameter when `td.for_each` runs it over `"faces"` or over a set of faces. A loop
over faces visits each one once, also when two cells share it:

<!-- tack-check: kernel-api-faces -->
```python
import numpy as np
import tack
import tack.dataset as td

tack.set_default_device("cpu")


@tack.kernel
def mean_across(faces, values, out):
    for f in faces:
        total = values[faces.side_cell(f, 0)]
        for s in range(1, faces.num_sides(f)):
            total += values[faces.side_cell(f, s)]
        out[faces.entity_id(f)] = total / faces.num_sides(f)


data = td.uniform_grid((3, 2, 2))                     # two cells side by side
values = tack.array([1.0, 3.0])
out = tack.empty((data.topology.faces().num_faces,))
td.for_each(mean_across, data, "faces", values, out)
assert sorted(out.numpy().tolist()) == [1.0] * 5 + [2.0] + [3.0] * 5
```

A 2D mesh's faces are its edges, and a polyline's are its end points. A mesh of
separate lines or vertices has no faces.

## Methods

<!-- kernel-api-index: faces -->

A face with a shape (a triangle, a quad or a line) also has the shape's constant
`NUM_POINTS` and these methods, which work as a cell's:
[`position`][kernel_api.Cells.position],
[`geometry_jacobian`][kernel_api.Cells.geometry_jacobian],
[`parametric_center`][kernel_api.Cells.parametric_center],
[`parametric_point`][kernel_api.Cells.parametric_point],
[`shape_function`][kernel_api.Cells.shape_function],
[`shape_gradient`][kernel_api.Cells.shape_gradient],
[`interpolate`][kernel_api.Cells.interpolate] and
[`is_inside`][kernel_api.Cells.is_inside].

!!! note
    On a curved mesh, a face's `position` and `geometry_jacobian` use the face's
    corners alone, so they give a flat face. For a point on the curved face, loop over
    the cells and use the cell's `position`.

## Reference

<!-- kernel-api-entries: faces -->

## Where to go next

- [Fields](fields.md#fields-over-faces-and-edges) says which fields a kernel over faces
  can read.
- [Finite-volume data and fluxes](../../visualization/finite-volume.md) uses loops over faces.
