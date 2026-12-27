# Vectors and matrices

A kernel can hold a vector of 2 to 4 components, or a matrix up to 4×4, as one value.
An array can store them as its elements:

<!-- tack-check: kernel-api-vectors -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")


@tack.kernel
def reflect(directions, normal, out):
    for i in range(len(directions)):
        n = normal[0].normalized()
        d = directions[i]
        out[i] = d - 2.0 * d.dot(n) * n


directions = tack.array([[1.0, -1.0, 0.0], [0.0, -2.0, 1.0]], tack.vec3())
normal = tack.array([[0.0, 3.0, 0.0]], tack.vec3())
out = tack.empty((2,), tack.vec3())
reflect(directions, normal, out)
np.testing.assert_allclose(out.numpy(), [[1.0, 1.0, 0.0], [0.0, 2.0, 1.0]], atol=1e-6)
```

## Operators and components

| You write | It gives |
|---|---|
| `a + b`, `a - b`, `a * b`, `a / b` | each component with its partner. A scalar goes with every component |
| `m @ v` | the matrix times the vector |
| `m @ n` | the product of two matrices |
| `v[0]`, `v[c]` | a component |
| `v.x`, `v.y`, `v.z`, `v.w` | the first to fourth component |
| `m[i, j]` | the entry in row `i` and column `j` |
| `a < b`, and the other comparisons | 1 or 0 for each component. Use `any`, `all` or `tack.select` on it, since an `if` needs a single value |

The product `a * b` of two matrices is also component by component. Use `@` for the
matrix product.

## Functions

<!-- kernel-api-index: vectors -->

## Reference

<!-- kernel-api-entries: vectors -->

## Where to go next

- [Vectors and matrices](../../core/vectors-and-matrices.md) in the guide teaches them,
  with arrays of vectors.
- [Math](math.md) lists the functions that apply to each component.
