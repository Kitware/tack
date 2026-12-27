# Atomics and workgroups

The iterations of a kernel run at the same time. These functions are for iterations
that must work together: to update the same element, or to share memory on a GPU.

Reach for an atomic when several iterations may write the same element, as when
particles deposit mass on a grid. Without it, one update can overwrite another:

<!-- tack-check: kernel-api-atomics -->
```python
import tack

tack.set_default_device("cpu")


@tack.kernel
def count(bins, counts):
    for i in range(len(bins)):
        tack.atomic_add(counts, bins[i], 1)


counts = tack.zeros((3,), tack.i32)
count(tack.array([0, 2, 2, 1, 2]), counts)
assert counts.numpy().tolist() == [1, 1, 3]
```

## Which devices have what

| | CPU | CUDA, HIP | Metal, Level Zero |
|---|---|---|---|
| Atomic updates | every number type | `i32`, `u32`, `i64`, `u64`, `f32`, `f64` | `i32`, `u32`, `f32` |
| Workgroup functions | no | yes | yes |

A workgroup is 256 iterations that run together on a GPU. A kernel that uses
`tack.barrier` or a `tack.block_` function must have a number of iterations that is a
multiple of 256, and every thread of the group must reach the call. The CPU refuses a
kernel with any workgroup function. To sum a whole array, use `a.sum()` or
[`tack.algorithms`](../../core/reductions-scans-sorts.md), which work on every device.

## Functions

<!-- kernel-api-index: parallel -->

## Reference

<!-- kernel-api-entries: parallel -->

## Where to go next

- [Use workgroups, atomics, textures and random numbers](../../core/workgroups-atomics-textures.md)
  has worked examples of each.
- [Memory and parallel correctness](../../core/memory-and-correctness.md) shows how to
  tell whether you need an atomic.
