# Math

These functions compute with numbers inside a kernel. The first three groups need no
import. The helpers of the last group are in `tack.math`:

<!-- tack-check: kernel-api-math -->
```python
import numpy as np
import tack
from tack import math as tm

tack.set_default_device("cpu")


@tack.kernel
def wave(x, out):
    for i in range(len(x)):
        out[i] = tm.clamp(exp(-x[i]) * cos(x[i]), 0.0, 0.5)


x = np.linspace(0.0, 2.0, 5, dtype=np.float32)
out = tack.empty(x.shape)
wave(tack.array(x), out)
np.testing.assert_allclose(out.numpy(), np.clip(np.exp(-x) * np.cos(x), 0.0, 0.5), atol=1e-6)
```

Given a vector or a matrix, a function applies to each component. The result has the
precision of the argument. A whole number becomes an `f32` first, except in `abs`,
`min`, `max` and `pow`.

If your module has `from math import sqrt`, or you write `math.sqrt(x)`, a kernel
understands that too.

## Functions

<!-- kernel-api-index: math -->

## Reference

<!-- kernel-api-entries: math -->

## Where to go next

- [Vectors and matrices](vectors.md) has the methods of a whole vector, such as its length.
- [Control flow and math](../../core/control-flow-and-math.md) explains precision and
  how whole numbers divide.
