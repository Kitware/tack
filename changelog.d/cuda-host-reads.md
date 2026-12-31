### Fixed

- Reading a CUDA array to the host touches the new host array's pages before the
  copy: on a GB10, copying 64 MB into untouched pages ran at 0.1 GB/s, and now
  takes 4 ms.
