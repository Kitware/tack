### Changed

- tack-dataset requires tack-core's CPU backend (`tack-core[cpu]`): the default
  device is the CPU, and `vtk_to_dataset`, the sources and the readers make their
  datasets on it, so `pip install 'tack-core[cuda]' tack-dataset` gave a dataset
  user no CPU device and a failing first call (#538). tack-core alone stays
  installable with a GPU extra and no llvmlite.
