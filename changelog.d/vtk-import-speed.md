### Changed

- `vtk_to_dataset` of an unstructured grid stops its checks for inside-out cells
  and collapsed hexahedra once their kernels find none, as in nearly every mesh,
  and reads a grid of one cell type without spreading its type to every cell.
  1M tetrahedra on the CPU (two threads, M1 Max): 5.6 to 3.8 ms; 10k hexahedra
  0.45 to 0.40 ms. The rest of the time since 0.6 (3.2 and 0.27 ms) is those
  checks' one pass over the cells (#528).
