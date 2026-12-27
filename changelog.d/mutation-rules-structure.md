### Added

- `Array.read_only()`: a view of the same memory that cannot write it, nor can
  any view made from it, while the array it was made from writes as before.
- A topology notices writes to the arrays it was given (through a writable
  original kept by their owner, a solver rewriting its mesh in place between
  steps): it derives its faces, edges, links and groups again when next asked,
  and checks the new ids in debug mode. A space laid out by the old structure
  (`H1` above order 1, `L2` above order 0, `HDiv`, `HCurl`, values on faces or
  edges), or a set of faces or edges, is refused until made again; what is kept
  with the mesh (`cell_geometry`, `face_geometry`, `surface_normals`) is made
  again. A read-only view given to a topology that has to convert it (another id
  type) warns: the topology keeps a copy, which the owner's writes do not reach
  (#323).
- `Array.modified()` reports a write made outside Tack (through memory shared
  by DLPack or `array_from_ptr`), on the array or any view of it, read-only
  ones included: what Tack derived from it is made again (#323).

### Fixed

- A set's flags, and the cells' subgroups by a set, follow its ids when they
  are written or reassigned; they stayed on the old members (#323).
- A locator's cell neighbours are kept by the topology, not the locator, so a
  locator made again for moved points no longer derives them again. They now
  stay as long as the topology does, after every locator is gone: six ids a
  cell, 1.1 GB on the M6 wing's 46.9M cells (#323).

### Changed

- **Breaking:** what a topology derives (faces, edges, point links, cell
  groups and points, a space's tables, an octree's tree) and the ids its
  constructor converts are sealed: no array over that memory writes, from the
  host or in a kernel, and DLPack 1.0 exports of it are flagged read-only. A
  copy writes (#323).
- **Breaking:** an array given to a topology's constructor and kept as given is
  handed over: read-only to whoever holds it, so writing it afterwards is
  refused, naming the remedy (write a copy, or give the topology
  `a.read_only()` and keep `a`). Fields' values are not handed over (#323).
- **Breaking:** an array sent through `Blocks.exchange` becomes read-only to
  its sender, on every transport; a receiver on the sender's rank gets a new
  array over the same memory. `exchange(..., keep=True)` keeps the sender's
  arrays writable, to send from one buffer step after step, and copies for a
  same-rank receiver instead (#323).
- **Breaking:** a `World` (`tack.communication`'s transport) takes
  `_exchange(messages, rank_of, device_of, keep)`: a transport of one's own
  must accept `keep`, whether a same-rank receiver gets a copy (#323).
- **Breaking:** `update_ghosts` refuses a field over a read-only array, whose
  ghosts are its owner's to refresh (#323).
- **Breaking:** a topology's attributes (`types`, `offsets`, `connectivity`,
  `num_points`, `num_cells`, `id_dtype`, `point_dims`, the polyhedral, polygon
  and polyline arrays) are read-only properties: reassigning one raises
  `AttributeError` (#323).
