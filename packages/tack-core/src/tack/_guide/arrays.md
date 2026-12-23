# Arrays

A `tack.Array` is memory on one device with a shape and an element type, like
a NumPy array that may live on a GPU. Kernels read and write arrays. Host code
makes them, fills them from NumPy and reads results back. This topic covers
making arrays, element types, moving values, the ready-made parallel
algorithms of `tack.algorithms`, and sharing memory with other libraries.

<!-- tack-check: arrays-first -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

@tack.kernel
def add_one(source, out):
    for i, j in tack.ndindex(source.shape[0], source.shape[1]):
        out[i, j] = source[i, j] + 1.0

host = np.arange(6, dtype=np.float32).reshape(2, 3)
source = tack.array(host)                 # a copy, on the default device, keeps f32
out = tack.empty(host.shape)              # not zeroed: the kernel writes every element
add_one(source, out)
result = out.numpy()                      # a new NumPy array, a copy
assert result.shape == (2, 3) and np.array_equal(result, host + 1.0)
assert out[1, 2] == 6.0                   # one element, as a Python float
```

## Make arrays

Constructors take the shape first (an int or a tuple), then the element type,
then `device=`. Without a type a new array is `f32`.

| Call | Gives |
|---|---|
| `tack.empty(shape, dtype)` | Unset values, on every device |
| `tack.zeros`, `tack.ones`, `tack.full(shape, value, dtype)` | Filled |
| `tack.arange(start, stop, step, dtype=)` | A range, as NumPy's |
| `tack.array(values, dtype)` | A copy of a NumPy array, a list or a Tack array |
| `tack.asarray(values, dtype)` | The array itself if it already fits, else a copy |
| `tack.empty_like(a)`, `zeros_like`, `ones_like`, `full_like` | `a`'s shape, type and device |

`tack.arrays` adds implicit arrays, which compute values from the index
instead of storing them: `CountingArray(n, start, step)`,
`ConstantArray(value, n)`, `Permutation(ids, base)`, `View`, `Components`
and more. Kernels and `tack.algorithms` take them wherever they take arrays.

**`empty` is not zeroed.** It holds whatever was in memory, which often
happens to be zeros. Use it only when a kernel writes every element before
anything reads one. Accumulators for `atomic_add`, and arrays a kernel writes
only partly, need `zeros` or `fill`. Run with `TACK_FILL_NEW=0xFF` to fill
every new array with that byte: a float read before any write shows as NaN.

`tack.array` keeps a NumPy array's type, so NumPy's `float64` becomes `f64`
and its default `int64` becomes `i64`. A list of Python floats becomes `f32`
and a list of ints `i32`. Pass `dtype=` to choose.

The scalar types are `tack.i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`,
`u64`, `f32` and `f64`. NumPy types and strings such as `"float64"` work too.
`f32` and `i32` run everywhere and fastest. **Apple GPUs have no `f64`:** on
Metal, making an `f64` array raises `TypeError`, so convert while copying:
`tack.array(points_f64, tack.f32)`. Some Intel GPUs lack `f64` too.
`tack.set_default_float(tack.f64)` makes untyped arrays `f64` process-wide.

## Vector and matrix elements

An element can be a small vector or matrix: `tack.vec2()`, `tack.vec3()`,
`tack.vec4()`, `tack.vec(n)`, `tack.mat2()`, `tack.mat3()`, `tack.mat4()`,
`tack.mat(rows, columns)`. Components are `f32` unless you name a type:
`tack.vec3(tack.f64)`, `tack.vec(5, tack.i32)`. The shape counts elements.
On the host the components are extra trailing NumPy axes.

| Array | `shape` | `numpy().shape` |
|---|---|---|
| `tack.empty(n, tack.vec3())` | `(n,)` | `(n, 3)` |
| `tack.empty((h, w), tack.vec3())` | `(h, w)` | `(h, w, 3)` |
| `tack.empty(n, tack.mat3())` | `(n,)` | `(n, 3, 3)` |

`tack.array(points, tack.vec3())` reads an `(n, 3)` NumPy array as `n`
vectors. Without the element type it is an `(n, 3)` array of scalars, which
kernels index as `a[i, k]`, not as vectors. Components are stored together,
element after element. `tack.soa(x, y, z)` makes a vector array from three
separate component arrays without copying, and `layout="soa"` makes a new
one that way. Kernels index both layouts the same.

<!-- tack-check: arrays-vectors -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

@tack.kernel
def advance(positions, velocities, dt):
    for i in range(len(positions)):
        positions[i] += dt * velocities[i]

positions = tack.array(np.zeros((4, 3), np.float32), tack.vec3())
assert positions.shape == (4,) and positions.numpy().shape == (4, 3)
velocities = tack.empty(4, tack.vec3())
velocities.fill([1.0, 2.0, 3.0])                      # every element

x, y, z = (tack.zeros(4) for _ in range(3))
separate = tack.soa(x, y, z)                          # x, y and z are its components
advance(positions, velocities, 0.5)
advance(separate, velocities, 0.5)
assert np.allclose(positions.numpy(), [[0.5, 1.0, 1.5]] * 4)
assert np.allclose(y.numpy(), 1.0)
```

## Move values in and out

- `tack.copyto(a, values)` writes NumPy data, a scalar or another Tack array
  into `a`, converting to its type. The shape must match or broadcast, or it
  raises `ValueError`.
- `a.fill(value)` sets every element. A list fills vector elements.
- `a.numpy()` and `np.asarray(a)` return a new NumPy array, a copy.
- `a[i]`, `a[i, j]` and `a[-1]` read one element as a Python number (a
  NumPy array for a vector element), with one index per dimension. On a discrete GPU each read is a
  transfer, so read many values with `numpy()`.
- `a[i:j]` is a view of rows over the same memory. A step is refused.
- `a.copy()`, `a.astype(tack.f64)`, `a.reshape(rows, columns)` (a view),
  `tack.concat([a, b])`. Properties: `shape`, `dtype`, `size`, `ndim`,
  `device`, `scalar_dtype`.

**There is no slice or element assignment.** Build the values in NumPy and
call `tack.copyto`, use `fill`, or write them in a kernel.

```python
a[...] = 0.0          # and a[2] = 1.0, a[1:3] = values
# TypeError: arrays are not written by element from the host; build the values in a
# NumPy array and call tack.copyto(), use fill(), or write them in a kernel
for value in a: ...
# TypeError: an array is not iterated by element from the host; iterate over numpy()
```

<!-- tack-check: arrays-move -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

data = tack.empty(6)
tack.copyto(data, np.linspace(0.0, 1.0, 6, dtype=np.float32))
rows = data.reshape(3, 2)                 # a view: same memory
rows[1:2].fill(9.0)                       # a view of row 1, then fill it
assert data.numpy().tolist()[2:4] == [9.0, 9.0]
assert data[-1] == 1.0 and rows[2, 1] == 1.0
counts = tack.zeros(3, tack.i32)
tack.copyto(counts, [4, 0, 2])            # a list converts to i32
assert counts.numpy().dtype == np.int32 and counts.sum() == 6.0
```

## Reductions and `tack.algorithms`

`a.sum()`, `a.min()`, `a.max()` and `a.mean()` reduce every scalar component
and return a Python `float`, also for integer arrays. There is no axis
argument. An empty array's `min()` raises `ValueError`. On a GPU, arrays
other than `f32` are copied to the host and reduced with NumPy.

`tack.algorithms` runs common parallel steps as kernels on their input's
device. Integer results are exact and every function is deterministic, except
floating sums that combine partial results on a GPU.

| Function | Does |
|---|---|
| `exclusive_scan(counts, offsets, n, close=False)` | `offsets[i]` = sum of `counts[:i]`. Returns the total. `close=True` also writes it at `offsets[n]` (CSR offsets) |
| `inclusive_scan(values, out, n)` | Running sums including `values[i]`. Returns the total |
| `argsort(keys)` | The stable permutation that sorts integer keys (`i32`, `u32`, `i64`, `u64`) |
| `gather(values, indices)` | `values[indices[i]]`, a new array |
| `sort_by_key(keys, values)` | Sorted keys and values carried along, new arrays |
| `unique(sorted_keys)` | Each run's key and length |
| `reduce_by_key(sorted_keys, values, op="sum")` | Each run's key and its `"sum"`, `"min"` or `"max"` |
| `segment_reduce(values, offsets, op="sum")` | One value per CSR segment `values[offsets[k]:offsets[k + 1]]`. Also `"min"`, `"max"`, `"mean"` |
| `segment_scan(values, offsets)` | Running sums restarting at each segment |
| `segment_broadcast(per_segment, offsets, n)` | Each segment's value on each of its elements |
| `segment_ids(offsets, n)` | Each element's segment number |
| `copy(src, dst, n)`, `fill_value(dst, value, n)` | Copy or fill the first `n` elements |
| `var`, `std`, `norm`, `dot`, `absmax`, `count_nonzero`, `histogram` | Statistics |

The classic pattern is **count, scan, write**: one kernel counts each
input's outputs, `exclusive_scan` turns counts into write offsets and the
exact total, and a second kernel writes each input's outputs at its offset.
It keeps input order and sizes the output exactly, which `atomic_add` slots
do not. Scan into `i64` offsets when the total may pass 2^31 − 1.

<!-- tack-check: arrays-compact -->
```python
import numpy as np
import tack
from tack.algorithms import exclusive_scan

tack.set_default_device("cpu")

@tack.kernel
def count_positive(values, counts):
    for i in range(len(values)):
        counts[i] = 1 if values[i] > 0.0 else 0

@tack.kernel
def write_positive(values, offsets, out):
    for i in range(len(values)):
        if values[i] > 0.0:
            out[offsets[i]] = values[i]

values = tack.array([0.5, -1.0, 2.0, -3.0, 4.0])
counts = tack.empty(5, tack.i32)
offsets = tack.empty(5, tack.i32)
count_positive(values, counts)
total = exclusive_scan(counts, offsets, 5)
positive = tack.empty(total)
write_positive(values, offsets, positive)
assert positive.numpy().tolist() == [0.5, 2.0, 4.0]       # in input order
assert values.sum() == 2.5 and values.min() == -3.0
```

<!-- tack-check: arrays-group -->
```python
import numpy as np
import tack
from tack.algorithms import argsort, gather, reduce_by_key, segment_reduce, sort_by_key

tack.set_default_device("cpu")

keys = tack.array([5, 3, 5, 1])
values = tack.array([1.0, 2.0, 3.0, 4.0])
order = argsort(keys)                                     # stable
assert order.numpy().tolist() == [3, 1, 0, 2]
assert gather(values, order).numpy().tolist() == [4.0, 2.0, 1.0, 3.0]
sorted_keys, sorted_values = sort_by_key(keys, values)
distinct, sums = reduce_by_key(sorted_keys, sorted_values)
assert distinct.numpy().tolist() == [1, 3, 5] and sums.numpy().tolist() == [4.0, 2.0, 4.0]

offsets = tack.array([0, 2, 2, 4])                        # segment 1 is empty
means = segment_reduce(values, offsets, op="mean")
assert np.allclose(means.numpy(), [1.5, np.nan, 3.5], equal_nan=True)
```

## Share memory with other libraries

`tack.from_dlpack(x)` wraps a NumPy array, a PyTorch or CuPy tensor, or
anything with `__dlpack__`, without copying. A GPU tensor becomes an array
on its GPU. The memory must be C-contiguous, or it raises `ValueError`.
A read-only source makes a read-only array: a kernel that may store into it
raises `ValueError`, and `fill` or `copyto` into it raise `RuntimeError`.
Going out, `np.from_dlpack(a)`, `torch.from_dlpack(a)` and
`cupy.from_dlpack(a)` share a Tack array's memory.
`tack.array_from_ptr(address, shape, dtype)` wraps a raw pointer a
simulation owns, read-only unless you pass `writable=True`. Keep that memory
alive while Tack uses it.
Exchanging arrays and datasets with VTK is the `vtk` topic.

<!-- tack-check: arrays-share -->
```python
import numpy as np
import tack

tack.set_default_device("cpu")

@tack.kernel
def double(a):
    for i in range(len(a)):
        a[i] = 2.0 * a[i]

host = np.arange(4, dtype=np.float32)
shared = tack.from_dlpack(host)           # the same memory
double(shared)
assert host.tolist() == [0.0, 2.0, 4.0, 6.0]
view = np.from_dlpack(shared)             # back out, still no copy
assert view is not host and view[3] == 6.0
```

On a GPU, kernel calls are queued and return at once. Every host read waits
for the launches before it, so values you read are complete. `tack.sync()`
waits for every device: call it before timing, and before another library
reads memory it shares with Tack without asking Tack for it.

## More

- https://kitware.github.io/tack/core/arrays-and-types/
- https://kitware.github.io/tack/core/vectors-and-matrices/
- https://kitware.github.io/tack/core/reductions-scans-sorts/
- https://kitware.github.io/tack/core/memory-and-correctness/
- https://kitware.github.io/tack/core/share-arrays/
- https://kitware.github.io/tack/core/choose-a-device/
