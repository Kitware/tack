### Added

- `tack.memory_info(device)`: the bytes Tack's arrays hold on a device (live,
  peak, copies), its caches, the driver's free and total, and whether its memory
  is the host's; `tack.reset_peak_memory` and `with tack.memory_peak() as peak:`
  for a block's peak (#469, the device-memory plan's step 1).
- `Array.on(device)`: an array's values on another device, read-only, through a
  copy Tack keeps with the allocation, counted on that device and made again
  after the array is written; on Apple silicon the CPU reads a Metal array's own
  memory. `to_device` copies on the device from a current copy, and
  `Array.touch()` counts a write Tack did not see (step 2).
- `with tack.run_on(device):` runs every launch in the block on `device`,
  reading arrays (and device classes' arrays) on other devices through their
  copies; new arrays are made on `device` (step 3).
