### Added

- Moving frames for every volume renderer: `render(..., moving=True)` draws a proxy,
  the field resampled once by the renderer's own sampler (as a still frame reads
  it) on an image of at most `proxy_cells` cells, with the renderer's unit of
  opacity and value range (`prepare_proxy`, `proxy`,
  `drop_proxy`). Over MPI ranks the proxy is rank 0's, sampled by every rank in its
  own part at once, and a moving frame is drawn there alone (#711).
