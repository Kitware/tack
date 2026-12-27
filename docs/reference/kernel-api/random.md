# Random numbers

`tack.random` draws random numbers in a kernel. Nothing is hidden: a kernel makes a
state from two whole numbers, and every draw returns a value and the next state.

<!-- tack-check: kernel-api-random -->
```python
import numpy as np
import tack
from tack import random

tack.set_default_device("cpu")


@tack.kernel
def scatter(points, frame):
    for i in range(len(points)):
        state = random.seed(i, frame)
        x, state = random.uniform(state)
        y, state = random.uniform(state)
        points[i] = [x, y]


points = tack.empty((1000,), tack.vec2())
scatter(points, 0)
first = points.numpy()
assert abs(first.mean() - 0.5) < 0.05

scatter(points, 0)
assert np.array_equal(points.numpy(), first)      # the same seed, the same numbers
```

The same two numbers give the same sequence on every device, whatever order the
iterations run in. Use the element's index for the first and something that changes
between runs, such as the time step, for the second.

Always keep the state a draw returns. Drawing twice from one state gives the same number
twice.

## Functions

<!-- kernel-api-index: random -->

The `np_` functions are for ordinary Python, not for kernels. They let you check a
kernel against NumPy.

## Reference

<!-- kernel-api-entries: random -->

## Where to go next

- [Use workgroups, atomics, textures and random numbers](../../core/workgroups-atomics-textures.md#draw-random-numbers)
  shows a kernel checked against NumPy.
