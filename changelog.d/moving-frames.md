### Added

- Moving frames for every volume renderer: `render(..., moving=True)` draws a proxy,
  the field resampled once by `probe` on an image of at most `proxy_cells` cells,
  with the renderer's unit of opacity and value range (`prepare_proxy`, `proxy`,
  `drop_proxy`). Over MPI ranks the proxy is rank 0's, probed over every rank's data
  at once, and a moving frame is drawn there alone (#711).
