# tack-dataset

Datasets and scientific visualization for [Tack](https://github.com/Kitware/tack):
`tack.dataset`, and field expressions over them, `tack.expr`.

`tack.dataset` holds meshes and the fields on them -- structured grids,
unstructured meshes, polyhedra, polygons and polylines --
and the algorithms that work on them: contour, slice, clip, threshold,
external faces, gradients, projections between spaces, streamlines and more.
Every algorithm is a Tack kernel, so it runs on every backend `tack-core`
supports -- CPU, Metal, CUDA, HIP and Level Zero -- from one source, within
each backend's capabilities. Your own kernels see a mesh the same way, through
`for_each`.

```python
import tack
import tack.dataset as td

tack.set_default_device("cpu")
data = td.wavelet(extent=10)                    # VTK's wavelet: 21^3 points
surface = td.contour(data, "RTData", 157.0)     # an isosurface, as triangles
print(surface.num_cells, "triangles")
```

## What's here

- **Data model** -- topologies, function spaces (H1, L2, constant, per-entity
  values, side traces), fields as a space plus values, named sets
- **Algorithms** -- contour, slice, clip, threshold, extraction, gradients and
  flow quantities, projections, probing, streamlines, transforms, statistics
- **Field expressions** (`tack.expr`) -- VTK calculator syntax compiled to
  one kernel: derivatives, units, vectors and tensors, complex values, over
  fields of any order
- **Interop** -- VTK datasets and arrays (zero-copy through DLPack where VTK
  supports it), MFEM meshes and grid functions

## Install

```bash
python -m pip install 'tack-core[cpu]'
python -m pip install tack-dataset
```

`tack-dataset` requires `tack-core` with its CPU backend (`tack-core[cpu]`):
the CPU is the default device, and the converters, sources and readers make
their datasets on it. Add a GPU extra for a GPU (`metal`, `cuda`, `hip`,
`level_zero`; see
[Install](https://github.com/Kitware/tack/blob/main/docs/install.md)). The VTK
and MFEM interop modules additionally need `vtk>=9.7.1` and `mfem` at runtime;
nothing else does. In a clone of the repository, `uv sync --extra cpu` installs
both packages from source.

BSD 3-Clause licensed.
