### Fixed

- `point_cloud` is built on the device of its `positions` or fields' values when
  they are Tack arrays and `device=` is not given, instead of on the default
  device, where it raised "arrays on two devices". `DataSet(...)` names itself in
  that error, not `__init__()` (#500).
- The errors for a write to a read-only array say it may come from a DLPack tensor
  its producer marks read-only as well as from `array_from_ptr`, and name a copy
  (`tack.from_dlpack(x, copy=True)`) as the remedy. The sharing guide names the
  exception host writes raise (#499).
- `DataSet.to_device` moves an `L2` field of implicit values (concatenated cell
  blocks, a view) to a device that lays it out cell-fastest, where it raised a
  `TypeError`. Every algorithm of the device sweep is held to the same answer on
  fields of implicit values (#443).
