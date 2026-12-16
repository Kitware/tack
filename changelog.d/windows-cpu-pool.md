### Changed

- The CPU backend's JIT'd thread pool runs on Windows too: its threads come
  from `CreateThread` and sleep on `WaitOnAddress`, woken by
  `WakeByAddressAll`, with the performance counter for its clock. Windows used
  the `ThreadPoolExecutor`, whose fan-outs (34-119 us, and the GIL's handoffs
  after them) lost to one thread on small meshes (#527).
