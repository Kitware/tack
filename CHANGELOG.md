# Changelog

All notable changes to Tack are recorded here. Rules cited by name live in
[`docs/reference/language-contract.md`](docs/reference/language-contract.md).

## 0.9.0 — 2027-01-06

The headline: AMR hierarchies go through Tack's filters. `AMRDataSet.box_set()`
is a hierarchy as one set of image boxes, with its ghost layer where asked, and
over it these take a hierarchy whole, most of them over MPI ranks too:
`contour` (of a cell field, without cracks between levels) and `slice`,
`gradients` and `finite_differences` across box faces, `upwind_flux`,
`net_flux`, `divergence` and `perot`, `integrate` and `project`,
`connected_components`, `streamlines` and `advect`, `tetrahedralize`,
`subdivide` and the masks. `tack.io.amrex.read_plotfile` reads AMReX plotfiles
straight into a hierarchy, and `tack.io.openpmd.read_series` openPMD meshes and
particles.

A third package on PyPI, `tack-rendering` (`tack.rendering`), renders volumes by
a Tack kernel on every backend, AMR hierarchies spread over MPI ranks included.
Tack's filters run in ParaView through `tack.interop.paraview`, whose `describe`
gives the same panel facts to any other application.

Memory: `tack.memory_info` reports what Tack's arrays hold on a device. CUDA,
HIP and Level Zero spill to host memory when an allocation fails, or before a
budget set with `tack.set_memory_budget` is passed. `tack.ArrayTable` passes
many arrays to a kernel as one argument, `tack.arrays.Window` is a block of a
larger grid, and `Array.on(device)` and `tack.run_on(device)` read and run
across devices. Many filters, meshes' derived faces, edges and links, and the
cell locator work in less memory.

The data model guards its structure: what a topology derives, and the arrays it
keeps as given, are read-only, so a write that would corrupt it is refused with
the remedy. Higher orders gain pyramids of order 2 and up, in `H1` and `L2`, and
`from_nodal` for values at a producer's own nodes. Also new:
`tack.dataset.Trajectories` for particles over many steps, periodic boxes with
open axes, `PartitionedDataSet.to_device`, `stop_when` to stop a running
algorithm, `TACK_LOG_COMPILES`, a reference of everything a kernel can call, and
an agent guide in the wheels.

Wrong values fixed: on x86 CPUs, an LLVM bug could cut a vector to its first
element, without an error (seen in f32 point gradients of wedges on AMD's Zen 1
and Zen 2); kernels are now compiled so that it cannot. HIP compiles
through comgr, about four times faster, and works with ROCm 7.2.

Eight changes break code written for 0.8, and they lead the Changed section. Six
are the data model's guards: a topology's derived structure is sealed, the
arrays it keeps as given are handed over read-only, its attributes cannot be
reassigned, an array sent through `Blocks.exchange` becomes read-only to its
sender, a `World` transport's `_exchange` takes `keep`, and `update_ghosts`
refuses a field over a read-only array. The seventh is what a mesh's faces keep:
`rows`, `sides`, `side_slot` and `side_orientation` are computed as they are
read, without an array's `.shape` or slices, and the small numbers beside them
are `i8`, whose NumPy arithmetic can overflow. The eighth removes what 0.8
deprecated: `polyhedral="split"`, `polyhedral=True` and `False`, and
`import tack_expr`.

Validated on macOS (CPU, and Metal on an M1 Max) and Linux (CUDA on an A100, HIP
on an MI210, Level Zero on a Data Center GPU Max 1100 with compute runtime 26.44),
with each GPU also the default device of the dataset and rendering tests. The
CUDA, HIP and Level Zero rounds ran debug mode, every new array filled with
`0xFF`, 64-bit ids and the disk cache twice too. CI runs the suite on Linux's
CPU, over MPI included, and the quick tests on CUDA, HIP and Level Zero. Windows
was not part of this release's validation.

### Added

- `tack.expr` scales vectors with mixed component units and converts corresponding
  components when adding or subtracting them. A unit mismatch identifies the
  component that failed.
- Pyramids of order 2: VTK's 18-node pyramid (corners, edge middles, the base's
  centre and the triangle faces' centroids), whose functions hold every
  quadratic. `H1(data, order=2)` and `L2(data, order=2)` take meshes with
  pyramids, beside other shapes, and a geometry of order 2 curves them. An
  `H1` field keeps a value at a triangle face's centre where its other side
  is a pyramid or nothing; beside a tetrahedron or a wedge, which have no node
  there, the pyramid takes the quadratic's value of the face's corners and
  edges, so the field is continuous across the face. Bounds,
  probes, gradients, integrals, `extract_surface` (with #418's `L2` traces),
  and the cuts (`contour`, `slice`, `clip`, `threshold`, `subdivide`, at
  subdivision 1 or 2, into 6 pyramids and 4 tetrahedra) apply to them (#422).
- VTK cell grids: pyramids' `HGRAD C2`, the shape's or a field's, is read node
  by node into Tack's order 2, and written back as `C2`. It was left out.
- Pyramids of order 3 and up, `H1` and `L2`: Bergot, Cohen and Duruflé's space
  (VTK's modal `G` pyramid's), which holds every polynomial of that degree and
  contains the order-2 pyramid's, its values at the pyramid's lattice
  (equispaced; the default above order 2 on meshes with pyramids), `H1`'s shared
  by entity with tetrahedra, hexahedra and wedges. Probes, integrals, gradients,
  bounds, `project` and `jump` take it, and the cuts subdivide pyramids at any
  level: layer by layer into upright and upside-down pyramids and tetrahedra
  (#422).
- VTK cell grids: pyramids' `HGRAD G` attributes of any order, per cell, are read
  into Tack's pyramid of that order (resampled by VTK, exactly). They were left
  out.
- `connected_components(surface, feature_angle=)` splits a surface at its sharp
  edges, as CMB's "split face" split a model's faces: cells join only through
  shared edges where their normals are less than the angle apart, whatever the
  cells' winding. `min_size` counts the points each region's cells use, so a
  point on a split edge counts toward every region there. The VTK wrapper
  takes `feature_angle` too.
- `TACK_LOG_COMPILES=1`: every call that makes a new kernel variant writes one
  line to stderr naming what about the call made it new (an argument's type,
  a dimension the code bakes in such as a row stride, a device class's
  constant, or a class defined afresh), whether it was built or loaded from
  the disk cache, how many variants the kernel holds, and the host time of
  each stage. Calls that find their variant write nothing, and the warm
  dispatch path is unchanged (#325).
- An AMR hierarchy's box set: `AMRDataSet.box_set()` gives the hierarchy's image
  boxes as one `DataSet` over a new `BoxSetTopology`, every box's cells and points
  end to end, the fields and marks joined, refined cells masked, positions implicit,
  so any filter runs over every box in one launch. `threshold`, `magnitude` and
  `cell_centers` take an `AMRDataSet` and run over it, giving what they give box by
  box, joined in the boxes' order: on AMR-Wind's 183M cells over 15,598 boxes, a
  threshold takes 0.43 s against 13.6 s box by box on the CPU, 0.85 s against 86 s
  on Metal. Over MPI ranks each rank's box set holds its own boxes.
- What filters of an AMR hierarchy give back: `AMRDataSet.with_field(name, field)`
  puts a field of the hierarchy's box set (as `magnitude` or `cell_centers` of the
  hierarchy give it) on every box, each box's share a view of the field's array, in
  148 ms over AMR-Wind's 15,598 boxes; `level_field=True` gives each cell `threshold`
  makes its level, as a cell field `level`; `level=k` takes one level's boxes. Also
  on `amr.box_set(level=, level_field=)`.
  `amr.box_set(level=k, refined=True)` takes a level with the cells a finer level
  covers unmasked, to compare it with the finer data.
- `contour`, `slice` and `slice_plane` take an AMR hierarchy: each group of
  same-shaped boxes of its box set is stacked into one structured grid, the layers
  between boxes hidden, so flying edges runs on it; a slice leaves out the boxes its
  plane cannot cut. Each box's surface is what box by box gives. On AMR-Wind, a
  contour of the projected vorticity takes 1.0 s against 21 s box by box (the same
  21.8M triangles), a slice through the middle 0.14 s against 15.5 s. `level=` and
  `level_field=` as for `threshold`; over MPI ranks, one dataset a rank.
  The fields carried are read where they are, not copied (with six point fields on
  AMR-Wind, a peak of 1.3 GB above the input instead of 5.9).
- `project` takes an AMR hierarchy: over its box set, cell values go to points by
  index (each point the mean of its box's cells around it, with no point links)
  and point values to cells by their corners' mean, each box's own, bit for bit;
  the target space is a space's class (`td.H1`) or a space of the box set. With
  `with_field` and `contour`, a hierarchy's cell field contours in three calls.
- `gradients` (at the cells) and `flow_quantities` take an AMR hierarchy, over its
  box set: each box's own, bit for bit. With `project` across box faces, an AMR
  code's velocity on the cells gives its vorticity in three calls, with no seams
  between sibling boxes. A cell field itself, and gradients at the points, are
  refused, naming the remedy.
- `gradients` at the points of a 3D AMR hierarchy's point data, across box faces
  within each level: a point's cells are found in its level, a sibling's cell (on
  another MPI rank through a halo of its points) giving its gradient at the point
  as the sibling computes it, so boxes sharing a point give it one gradient. Inside
  a box, each box's own, bit for bit; scalar and vector fields.
- More filters take an AMR hierarchy, over its box set, each checked to give
  what it gives box by box: `dot`, `cross`, `log_values`, `implicit_values`,
  `point_elevation`, `values_at_centers`, `cell_geometry` and `cell_quality` (a
  field an entity, bit for bit, `level=` for one level), and `clip`, `isovolume`
  and `extract_surface` (one dataset of the boxes' cells, `level_field=True` for
  each cell's level). `extract_surface` of a 3D hierarchy is the hierarchy's
  boundary, not the faces between sibling boxes or around refined regions
  (AMR-Wind: 0.39M faces of the boxes' 36.7M, in 1.9 s); `each_box=True` gives
  every box's surface. A box set's surface is found by index, a group of
  same-shaped boxes at a time.
- `streamlines` and `advect` take an `AMRDataSet` of image boxes in one process:
  the particles go through every level at once, each step's velocity the finest
  box's at that point (as VTK's `vtkAMRInterpolatedVelocityField`), in one launch
  with no handoff from box to box. AMR-Wind's 1000 streamlines of 200 RK4 steps
  over its 15,598 boxes: 0.36 s on 8 CPU threads (VTK's `vtkStreamTracer`, one
  thread, 1.02 s; the boxes as pieces, 63.6 s with #555).
- A third package, tack-rendering (`tack.rendering`): volume rendering by a Tack
  kernel on every backend. `AMRRenderer` renders an `AMRDataSet`'s cell field by
  tent basis functions across levels, continuous where boxes and levels meet;
  `VolumeRenderer` and `march` render any device class with
  `sample(p, first, stop)`. Empty space is skipped by macrocells and divided
  macrocells; a frame's depth buffer ends the rays; `region` renders one box of
  the volume, a fragment to composite. Views are world-to-clip matrices
  (`perspective`, `vtk_view`); nothing imports VTK. `import tack` reaches
  `tack.rendering`, and names the package when it is not installed.
- `tack.dataset.Transformed`, an implicit function evaluated at positions moved
  by an affine map, and `tack.dataset.SelectionLoop`, the prism over a closed
  loop of points (VTK's `vtkImplicitSelectionLoop`). The VTK algorithms take
  VTK's implicit functions with a linear transform (`SetTransform`) and
  `vtkImplicitSelectionLoop` (#347).
- `tetrahedralize`, `subdivide`, `mask` and `mask_points` take an AMR hierarchy:
  `tetrahedralize` over its box set, each box's hexahedra in 5 by their parity in
  the box's level as the box alone splits them; `subdivide` box by box, joined;
  `mask` and `mask_points` every n-th cell or point of the box set (of each rank's,
  over MPI), not of each box.
- `gradients` at the points of a 2D hierarchy's point data, across box faces, as
  in 3D.
- `integrate` takes an AMR hierarchy, over its box set: each region counted once,
  at its finest level, the ranks' sums added over MPI (AMR-Wind: 0.18 s against
  3.2 s for its boxes as pieces). `extract_cells` (by the box set's cell ids),
  `extract_points` and `extract_geometry` take one too.
- `finite_differences` takes an AMR hierarchy: over its box set grown by
  `order // 2` ghost cells, so the stencils cross box faces instead of turning
  one-sided there, each box's points (cells) as the box grown by `ghost_cells`
  gives them (AMR-Wind: order 2 in 2.6 s, order 4 in 3.1 s, against 9.4 and 50 s
  box by box).
- `AMRDataSet.box_set(layers=n)`: the hierarchy's ghost layer as one box set,
  `ghost_cells`' boxes end to end, without a dataset a box (AMR-Wind: 1.7 s
  against 3.2 s).
- `PartitionedDataSet.to_device(device)`: a rank's unstructured pieces as one set on
  the device, each piece made of its views (positions, fields, marks and cell types a
  stretch of the set's; offsets and connectivity the set's less where the piece's
  corners and points start, read in place; types and offsets implicit where the cells
  are of one shape), so the device holds the mesh once and `advect` and `streamlines`
  use the set as it is; a piece's cells read the set's rows with an offset (with
  cells of several shapes, the set's rows by shape, gathered once), so a filter on a
  piece gathers no rows of its own. Other pieces move one by one, as before. The blunt fin on
  Metal: 76 MiB on the device in all, where moving the pieces and building the set
  took 160. A move keeps fields of one name in different spaces, implicit fields,
  each piece's id width and which ghost marks it has; an L2 field takes the layout
  its device chooses.
- `streamlines` and `advect` of an `AMRDataSet` spread over MPI ranks: each rank
  advects through its own boxes and a halo of parts of the other ranks' boxes
  (within the reach of a step's stages at the largest velocity component of every
  rank's values, received in one exchange), searching every rank's boxes by the
  levels' lattices, and `Routing` sends each particle to the rank of the finest
  leaf holding it. A whole step ending in the halo hands the particle on, and a
  point on a face between sibling boxes takes the first cell in lattice order, so
  a path is one process's: on 2 and 3 ranks the test hierarchy's paths are one
  process's bit for bit, however its boxes are dealt, and AMR-Wind's 1000 paths
  all are. `advect` returns each particle on the rank owning the leaf it ends in,
  and goes on from what it returned, as in one process.
- `tack.rendering.AMRRenderer` renders a hierarchy spread over MPI ranks: each rank
  renders its region of a kd-tree of the domain from the boxes that reach it
  (received once, when the renderer is made), and the ranks composite by direct
  send over `tack.communication` (`tack.rendering._ranks`, written for any
  renderer of regions). `render` gives the picture on rank 0. On 2 and 3 ranks
  the test hierarchy's pictures are within 0.0021 of one process's.
- Over MPI ranks, `AMRRenderer(..., balance=(table, lo, hi))` and
  `rebalance(table, lo, hi)` cut the regions by the cells a transfer function shows,
  each by its size squared, and `rebalance(measured=True)` by each rank's last
  march. AMR-Wind at 1280x800 on 4 ranks: frames 224 ms balanced by cells, 134 ms
  for the table, 110 ms after a measured step (the slowest march 204, 119, 94 ms).
- `tack.dataset.Trajectories`: particles a simulation gives step by step, each
  with an id, joined by id into a polyline per particle through the steps, as
  VTK's `vtkTemporalPathLineFilter`, on the device and across ranks: every point
  of a particle is sorted to one rank, so particles moving between ranks keep
  one trajectory. Ids of any integer type (AMReX's `idcpu`), copies in a step
  counted once, lines split at jumps (periodic boundaries), selections, and each
  line's points consecutive for `segment_reduce` over the line offsets (#605).
- `contour` of an `AMRDataSet`'s cell field no longer cracks between levels (#557):
  it contours the hierarchy's dual mesh (Wald 2020), whose points are the cells'
  centres with their values, joined across boxes and levels, making only the dual
  cells its values cross. The surface is a manifold: a crossing is made a point only
  where its value equals the level, so no triangle lands in a face two dual cells
  share (#560). It gave an empty surface before. `dual_grid(amr)` gives the whole
  dual mesh. One process, image boxes in 3D, every device.
- `contour` of an `AMRDataSet`'s cell field and `dual_grid` run over MPI ranks
  (#557, step 2): each rank makes the dual cells of its own cells, through a halo of
  the other ranks' boxes next to its own, received in one exchange, so the ranks'
  surfaces together are one process's, each dual cell on one rank and a crossing on
  a rank boundary on both ranks' surfaces. A rank with no boxes takes part and
  gives an empty surface.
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
- `Field.from_components` exposes scalar and vector quantities from a packed
  array as fields sharing its storage, each with its own unit and optional kind.
- Fields and dataset geometry accept ordered component units, including
  `("m", "m", "s")` for survey coordinates. `Field.component` selects a
  column with its unit, and `convert` accepts a target unit per axis.
- `tack.algorithms.histogram(..., weights=)`: each bin's sum of an f32 or f64
  weight per element, made in f64 wherever the device has it (f32 otherwise),
  the same bits on every backend (blocks summed in element order, then pairwise in
  a fixed tree, without atomics) (#582).
- `tack.io.amrex.read_plotfile` reads AMReX plotfiles directly into a Tack
  `AMRDataSet`, with field selection, level selection and distributed reads.
  `tack.interop.vtk.amrex.TackAMReXReader` exposes the same reader to VTK
  pipelines as a `vtkTackAMRDataSet` on builds with `vtkPythonDataObject`.
- `tack.io.openpmd.read_series` reads Cartesian and thetaMode meshes, refinement
  levels and particle species. `TackOpenPMDReader` exposes the native mesh as a
  `vtkTackAMRDataSet`. Both openPMD and AMReX readers accept `mode="particles"`
  to read point clouds by species, with one named entry per species in VTK.
  Native openPMD mesh and particle fields carry their record's SI unit.
- `tack.ArrayTable(arrays)`: many 1-D arrays allocated apart, of one element
  type, passed to a kernel as one argument and read as `table[b, k]`
  (element `k` of array `b`), with no copy and one compiled kernel for any
  number of arrays. Debug mode checks both indices; a write through a table
  is refused; the CPU's alias check counts a table's arrays as read. A table
  also holds windows of larger grids (`tack.arrays.Window`), read as
  `table[b, k]` or `table[b, i, j, k]`, and vectors whose components are stored
  apart (`tack.arrays.Components`), as an AMReX FAB holds them. On the CPU,
  CUDA, HIP, Level Zero and Metal (not Warp); the box-set tables plan (#583).
- `tack.arrays.Window(base, shape, start, size)`: a block of a larger grid's
  values, such as a simulation patch's own cells inside its ghost layers.
- Spilling to host memory on CUDA, HIP and Level Zero (#387, the device-memory
  plan's steps 4-6): when an allocation fails, Tack frees the device memory of
  the arrays it used least recently, keeping their values in host memory, and
  tries again; a launch that uses one restores it. Host reads and writes of a
  spilled array use its host memory. Not on integrated GPUs; `TACK_SPILL=0`
  turns it off.
- `tack.set_memory_budget(limit, device)`: spill before Tack's arrays pass a
  budget, in bytes or as a fraction of the device's free memory. Past it, where
  nothing more can be spilled (and on devices that do not spill), the
  allocation is made and counted.
- `tack.memory_info` reports `spilled`, `spills`, `restores`, `budget` and
  `over_budget`; `reset_peak_memory` zeroes the counts.
- `tack.dataset.from_nodal` reads an `L2` field from values at a producer's own
  nodes (a DG solver's solution points), given per shape and order as
  parametric coordinates, into Tack's `L2` space of the same polynomials:
  exact, on hexahedra, tetrahedra, wedges and pyramids (Bergot's space, in the
  18-node space at order 2), as well as segments, triangles and quads, with an
  order per cell. `to_nodal` gives a field's values back at those nodes, and
  `tack.dataset.nodal.nodal_modes` the orthogonal modes the matrices are built
  from. Hexahedra already at Gauss-Legendre points keep the producer's array.
- `tack.dataset.bases.l2_nodes`: where an `L2` space holds a cell's values, per
  shape, order and family.
- `L2` with an order per cell takes pyramids of order 2 and up.
- `vtk_to_dataset` reads more of VTK's cell types in a `vtkUnstructuredGrid`:
  poly vertices (`VTK_POLY_VERTEX`) as vertices and triangle strips
  (`VTK_TRIANGLE_STRIP`) as triangles, which take their cell's data; pentagonal
  and hexagonal prisms (`VTK_PENTAGONAL_PRISM`, `VTK_HEXAGONAL_PRISM`) as
  polyhedra; and convex point sets (`VTK_CONVEX_POINT_SET`) as the tetrahedra
  VTK interpolates them on. They were refused (#346).
- `connected_components` of an `AMRDataSet` over MPI ranks (#580, step 2): each rank
  labels its own boxes, a contact with another rank's cell is answered by that rank
  with its region there, and the regions that meet are joined, numbered as one process
  numbers the same boxes in the same order; `min_size` and `within` work as on one
  rank. AMR-Wind's vortex cores (183M cells, 7,631 regions) on two ranks sharing an
  RTX 4060 Ti: 0.60 s, against 0.47 s in one process.
- `connected_components` of an `AMRDataSet` (#580, step 1): two visible
  cells are connected where they touch, at a face, an edge or a corner, within a level
  or between levels, at any refinement ratio (a fine cell against a coarse face shares
  no point with it at a ratio of 4, which joining boxes at shared points missed). It
  gives the hierarchy's box set with `region` on its cells and points, regions
  numbered by their lowest cell in the hierarchy's order; `min_size` counts a region's
  finest-level cells, so a region's size is its volume; `within=(field, lower, upper)`
  labels only the cells in a range, a threshold's regions in one call. AMR-Wind's
  vortex cores (`mag_vorticity` >= 0.5, 11M of 183M cells): 7,631 regions in 0.86 s
  on an RTX 4060 Ti.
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
- A periodic box may leave axes open: `None` for a side, or for both of an axis's
  corners (`periodic=(None, None, span)` wraps z alone), in `PointLocator`,
  `connected_components`, `ghost_points`, `halo_catalog`, `outliers`,
  `point_normals` and the SPH algorithms. Along an open axis the bins cover the
  points, as without a box.
- An AMR hierarchy's box set has faces (#580, step 3): each box's own, numbered by
  index (its x faces, then y, then z, x fastest), a face two sibling boxes share in
  both, every normal along +x, +y or +z. Nothing is derived: `face_geometry` and
  `face_centers` of a box set are implicit arrays computed from each box's image, so
  `net_flux`, `divergence` and `perot` of a field on the faces give each box's
  answer over every box at once. AMR-Wind's 183M cells have 570M faces; on an RTX
  4060 Ti `divergence` takes 23 ms. A coarse cell beside a finer level uses its own
  faces (the reflux is step 4). The faces' `rows`, `kinds`, `sides`, `groups()` and
  `boundary()` are computed from a face's number too, so `jump`, `traces`,
  `upwind_flux`, kernels over faces and `extract_surface(faces=...)` take a box set,
  as they did before its faces were numbered by index.
- `upwind_flux`, `net_flux`, `divergence` and `perot` take an AMR hierarchy (#580,
  step 4), over its box set's faces. `upwind_flux` reads each face's cells across
  box faces through the hierarchy's ghost layer, so the two copies of a face sibling
  boxes share agree, over MPI ranks too. `net_flux`, `divergence` and `perot` reflux
  by default (`reflux=False` to turn it off): a coarse face against a finer level
  takes the sum of the fine faces over it (their mean for `perot`), so what leaves
  the fine region enters the coarse cell. The reflux takes properly nested levels,
  as AMReX makes them, without ghost layers, on one rank. `face_geometry` and
  `face_centers` take a hierarchy too. On AMR-Wind (183M cells) on an RTX 4060 Ti
  the reflux costs 84 ms.
- `TackAlgorithm.input_field(data, name=None)`: a subclass's own `compute` gets the
  field the user chose for one of its `FIELDS`, from the parameter or VTK's
  `SetInputArrayToProcess`, as a `Field`.
- `tack.dataset.stop_when(should_stop)` lets a caller stop a running algorithm
  from another thread, as an interface does when its user changes a parameter
  again: `advect` and `streamlines` call `should_stop()` between their GPU
  launches and between their rounds over pieces, and raise `tack.dataset.Stopped`
  once it says so. Over MPI ranks the decision is collective, so every rank
  stops at the same round. `check_stop()` and `stopping()` let a filter of one's
  own look too. Tack's VTK algorithms stop this way when VTK's abort flag is set
  on them or upstream (`SetAbortExecute`, `SetAbortExecuteAndUpdateTime`), and
  between the pieces of a partitioned dataset in one process, as they do under a
  `stop_when` around the pipeline's update, leaving an aborted output that VTK
  runs again on the next update. A temporal `Advection` (and
  `Pathlines`, `Streaklines`) update is not stopped part way.
- **Tack's filters in ParaView, at one go.** `tack.interop.paraview` makes a
  ParaView proxy, `Tack<Name>`, of every VTK algorithm wrapper but
  `Interpolate`, `Composite` and `SlicePlane` (82 filters), from the wrapper's
  parameters and a panel of ParaView's names, widgets and defaults: ParaView's
  implicit functions with their widgets for Clip, Slice, Extract Cells By
  Region, Extract Points and Implicit Values, its Transform for Transform,
  Resample To Image's sampling grid for Deposit and Voxelize, Contour's
  several isosurfaces, Threshold's methods, and a Device property. It imports
  no ParaView; `packages/tack-dataset/paraview/Tack.py` is a plugin that loads
  them all, in a ParaView started with an environment holding Tack.
- **`tack.interop.paraview.describe(wrapper)`** gives the same panel facts to
  another application that edits the filters without ParaView: each
  parameter's kind, label, documentation, default, menu, field, range, list,
  whether it is advanced or hidden, the panel's order and the devices found.
- **`Parameter(accepts=, choices=)`**: a VTK algorithm's parameter names the
  VTK class of the objects it takes (the implicit-function parameters take
  `vtkImplicitFunction`) and its few values, for an application that edits it.
- An agent guide in the wheels: `tack/_guide/` (overview, kernels, arrays) in
  tack-core and `tack/dataset/_guide/` (datasets, filters, vtk) in tack-dataset,
  short Markdown topics for an AI agent writing Tack code without the repository or
  the docs site. Their examples run in the tests (`test_agent_guide_core.py`,
  `test_agent_guide_dataset.py`) and in `docs/examples/validate.py`.
- `release_locator()` on a topology frees the cell locator it keeps for `probe`,
  `advect`, `streamlines` and `voxelize` (and the face neighbours kept for
  `neighbors=True`); the next call that needs one builds it again.
  `CellLocator.nbytes` gives what a locator keeps, which `tack.memory_info` counts.
- `UnstructuredTopology.release_groups()` drops the cell ids by type that `groups()`
  keeps, with the faces, edges and subgroups laid out by them; they are counted again
  when next needed.
- `release_faces()` and `release_edges()` on every topology drop the faces and edges
  it keeps; they are derived again, with the same ids, on the next call that needs
  them (#720, the filters' memory plan's D3).
- Reference: a **Kernel API** section with everything a kernel can call: the
  language's own functions, math, vectors and matrices, atomics and workgroups,
  random numbers, and the methods of the views of cells, faces, edges, fields and
  nodes. `value_range`, which bounds a field over a cell, and a cell's `interpolate`
  and `is_inside` are now public. Each entry has its arguments and, except for
  the elementary math functions, an example that the tests run.
- Examples in the docstrings of the functions kernels call (`tack.atomic_add`,
  `tack.local_array`, `tack.math`, `tack.random` and others), and docstrings for
  `tack.random`'s NumPy mirrors.
- `AMRDataSet.release_search()` frees the search structures filters keep on a
  hierarchy: the search through its levels' lattices of `probe`, `advect` and
  `streamlines`; over MPI ranks, every rank's boxes, the layout of advection's
  halo and the halo's values received for a velocity Tack wrote; and the table of
  every rank's boxes that `ghost_cells`, `contour`, `average_down`,
  `extract_surface`, `project` and the other box lookups share. They are counted
  by `tack.memory_info`, and the next call makes them again.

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
- **Breaking:** a topology's face arrays `rows`, `sides`, `side_slot` and
  `side_orientation` are computed as they are read (`tack.arrays`' implicit
  arrays), not stored: kernels index them as before, and `len`, `.numpy()` and
  the reductions work, but they have no `.shape`, slices, `.copy()`,
  `.reshape()`, `.astype()` or DLPack export. `tack.arrays.materialize(faces.rows)`
  is a stored array of the same values. `kinds`, `side_slot`, `side_orientation`
  and the edges' `side_sign` are also `i8`, not `i32`, so NumPy arithmetic on them
  can overflow where it did not: `faces.side_slot.numpy().astype(np.int32)`.
- **Breaking:** what 0.8 deprecated for removal in 0.9 is removed:
  `vtk_to_dataset(..., polyhedral="split")` (the default reads the polyhedra beside
  the shaped cells in one `UnstructuredTopology`), `polyhedral=True` and `False`
  (`"all"` and the default), and `import tack_expr` (`import tack.expr`).
- On a structured grid, `project` of cell values to points and `gradients` at the
  points (straight hexahedra of an image without a direction matrix, or of a
  rectilinear grid) take a point's cells as its neighbours by index, rather than
  through the point links and, for gradients, a gradient at every corner of
  every cell. The results are the same, bit for bit, with none of that memory.
  A 256³ image, warm: `project` 49 to 14 ms, `gradients` at points 437 to 278 ms
  with peak memory 6.3 to 1.2 GiB.
- `extract_surface` of a structured grid with hidden or refined cells finds
  each cell's open faces by index, rather than deriving every face of the grid
  (about three a cell): the same surface, array for array. A 256³ image with a
  tenth of its cells hidden: the first call 824 to 654 ms, peak memory 5.1 to
  2.2 GiB (later calls were already quick, the derived faces kept). Fields on
  faces still take the derived faces.
- HIP kernels compile through comgr, the library under hipRTC, with a
  header of Tack's own instead of hipRTC's: the same machine code in about a
  quarter of the time (median 84 ms against 307 over the HIP test suite's
  kernels on an MI210 host). Kernels that sample textures still compile
  through hipRTC; `TACK_HIP_COMPILER=hiprtc` sends every kernel there.
  Tack sets `AMD_COMGR_CACHE=0` unless it is set already.
- Where comgr cannot find clang's headers (`<ROCm>/llvm` pointing at another
  ROCm's LLVM), the HIP backend warns once and compiles through hipRTC.
- `probe` and `voxelize` of an AMR hierarchy of image boxes in one process find
  each point's cell by arithmetic on the levels' lattices, in one launch, and read
  the fields from the levels' arrays, instead of probing box by box through
  `tack.communication.Routing` (#358). The results are the same, bit for bit.
  200K points over 2,808 boxes: 4.2 s to 19 ms on the CPU (one grid of the same
  cells: 6 ms); 2M points over VTK's Enzo hierarchy (8 levels): 370 to 63 ms (its
  level 0 alone: 48 ms). Ghost layers, other box geometry, boxes on several
  devices and MPI ranks go box by box as before.
- `entropy` of an AMR hierarchy takes each level's extrema and histogram as one
  array per device, as `statistics` takes its moments, instead of a box at a
  time. The counts are the same (the same value without weights, the same to
  rounding with them). AMR-Wind's 15,598 boxes on the CPU: 6.0 s to 0.40 s, and
  7.5 s to 1.5 s with volume weights.
- `average_down` of cells finds the fine cells under each coarse cell a row of a
  box at a time, and only for the cells the hierarchy marks refined, trying the
  fine box of the last fine cell first. The result is the same, bit for bit.
  AMR-Wind's 15,598 boxes on the CPU: 7.3 s to 1.6 s.
- A filter that does not take an `AMRDataSet` refuses one by its name, saying which
  filters do and how to run it on the box set or box by box, instead of failing with
  an `AttributeError`. Tack-core's `on_inputs_device` asks a first argument whose
  class has `_check_call(obj, name)` before running a function.
- `project` of an AMR hierarchy's cell values to points reads across box faces
  within each level: a point's cells outside its own box are read in the sibling
  box of the same level holding them (over MPI ranks, through a halo one cell
  deep), so boxes that share a point give it one value and a contour of the
  projected field has no seams along box faces. Where every cell around a point is
  in its level, the value is a ghost layer's projection's, bit for bit, without
  copying the siblings' cells; at a coarse-fine face, the mean of the level's own.
- Under MPI, the kernel cache's default is `write` for a launch of at most 64 ranks
  (`SMALL_MPI_JOB`) when there is no bundle: rank 0 stores the kernels it
  compiles and the other ranks look them up, so a small job's second run starts
  warm. Before, every MPI run without a bundle compiled every kernel (AMR-Wind's
  streamlines on 2 ranks: a first call of 2.2 s against 0.69 s warm). A bundle,
  when there is one, is still read, and a larger launch, or one whose size no
  launcher tells (PMIx alone; under `srun --mpi=pmix` Slurm's step tells it),
  still compiles in memory without one, its ranks never looking in the cache
  directory for its mode, and `load_bundle(comm=...)`'s receiving ranks take the
  reader's mode with the bytes. `TACK_CACHE` keeps a mode given.
  `disk_cache.settings()` and `describe()` report the mode of the cache a process
  is using (a bundle packed since does not change it), and
  `python -m tack.cache --dir DIR info` the mode for `DIR`.
- On Metal, a host access of an array (`numpy()`, indexing, `fill`, an upload)
  waits only for the queued launches that use its memory, not for every launch
  queued: a thread's small uploads no longer wait for another thread's long
  launches, and a new array waits for nothing. A launch's error surfaces at a
  host access of any array it used (though a later launch using the array
  succeeded), or at `tack.sync()` and `tack.sync_async()`; not at a host access
  of a later array given the same memory from the pool. A reduction waits for
  the launches using its array, whichever device queued them, and a launch on
  another thread that writes the array afterwards waits for the reduction.
- On Metal, each thread launches on a command queue of its own, so one thread's
  launches run beside another's instead of in line behind them; a launch that
  uses an array another thread's queued launches use waits for them first,
  without holding up other threads' launches, and `tack.sync()` waits for every
  thread's. The buffer pool gives a thread a
  buffer another thread's queued launches still use only when it has no other.
  A thread that ends leaves its launches to the device, which commits them and
  lets their resources go.
- `average_down` sums an extensive cell field (`Field.kind.extent`) onto the
  coarse cells it covers, where it averaged it, integers included (a count stays
  exact; an integer field that is not extensive is still refused), and refuses an
  extensive point field: the coarse points take the fine points' values at their
  places, which loses the amounts between (#467).
- `clip` (and `isovolume`, which clips twice) reads each cell's corner values once,
  and a cell whose corners all lie strictly on one side of the value takes its
  case at once, before the test for corners at the value: the same output, 15 to
  25% faster on images, tetrahedra and masked grids.
- Whether a dataset's marks hold a bit (hidden or refined cells, which every
  filter asks) is kept with the marks until they change, rather than asked of
  every mark on every call.
- `cell_geometry` and `cell_quality` measure a straight hexahedron that is a box
  along the axes as a box, wherever it is held (an image, a rectilinear grid, an
  AMR box set or unstructured hexahedra): the volume its edges' product and the
  centroid its middle, the scaled Jacobian and Jacobian ratio exactly 1, the
  condition number and edge lengths from its edges, each taken so that it does
  not overflow or underflow where the result fits. The results differ from before
  by rounding alone; on AMR-Wind's 183M cells, 3.0 s to 0.14 s and 2.6 s to 0.12 s.
- `gradients` at the cells of a 3-vector field computes its three components in
  one pass (the same values, half the time).
- An AMR hierarchy keeps its box set's joined fields and marks, so a filter of the
  hierarchy no longer joins them again (0.2 s a call on AMR-Wind) while its boxes
  hold the same fields. A copied join is made again after any write Tack makes
  to the copy or the boxes' values. Sharing either through DLPack or importing
  storage with `vtk_to_dataset(copy=False)` also causes the join to be rebuilt.
- `extract_surface` of a structured grid with hidden or refined cells (an AMR
  box set's groups) counts and writes its faces a batch of cells at a time on the
  CPU, not a cell at a time: the same faces, on AMR-Wind's box set 1.56 s to
  1.22 s.
- `AMRDataSet.with_field` no longer waits for the device's queued work.
- `advect` and `streamlines` over a `PartitionedDataSet` advect a rank's pieces of
  unstructured cells as one mesh: particles cross them inside one launch, and rounds
  are left for crossings between ranks. Nothing is merged (a point two pieces share
  stays two points): on the CPU the set reads the pieces' arrays in place, implicit
  over them, and on a GPU it copies them once into one allocation each; the set is
  rebuilt when geometry or ghost marks change, including writes through shared
  memory. Without ghost cells the paths through a rank's pieces are now the whole
  mesh's, where they differed by about a step at each crossing. Each output piece
  holds the particles and stretches that end or start in it, so a stretch may run
  on through the rank's other pieces. Particle positions stay relative to the mesh
  origin across routing rounds, including on meshes with a nonzero origin. The
  blunt fin in water (1.3M hexahedra in 6 pieces), 1000
  streamlines of 2000 steps on 8 CPU threads: 338 to 130 ms in one process (110 copied), 267 to
  161 ms on 2 ranks.
- The API reference's docstrings are numpy style: every public function and
  class documents its parameters with their types, its result and what it
  raises, with edge cases in a Notes section.
- `clip` on structured grids of quads or hexahedra and on AMR box sets now
  numbers crossing points by grid edge. It preserves the general clipper's
  point and cell order. On a 160³ image clipped by a plane, warm CPU time fell
  from 74 ms to 41 ms. GPUs emit cut hexahedra in groups according to how many
  pieces they produce. `isovolume` uses the same path for its first clip.
- tack-dataset requires tack-core's CPU backend (`tack-core[cpu]`): the default
  device is the CPU, and `vtk_to_dataset`, the sources and the readers make their
  datasets on it, so `pip install 'tack-core[cuda]' tack-dataset` gave a dataset
  user no CPU device and a failing first call (#538). tack-core alone stays
  installable with a GPU extra and no llvmlite.
- With tack-dataset or tack-rendering not installed, the attribute
  (`tack.dataset`, `tack.rendering`, ...) raises `ModuleNotFoundError`, with the
  install hint, rather than `AttributeError`, so `from tack import dataset` can
  say it too: `hasattr(tack, "dataset")` and `getattr(tack, "dataset", None)`
  raise it as well. Ask `importlib.util.find_spec("tack.dataset")` instead (#539).
- `vtk_to_dataset` of an unstructured grid stops its checks for inside-out cells
  and collapsed hexahedra once their kernels find none, as in nearly every mesh,
  and reads a grid of one cell type without spreading its type to every cell.
  1M tetrahedra on the CPU (two threads, M1 Max): 5.6 to 3.8 ms; 10k hexahedra
  0.45 to 0.40 ms. The rest of the time since 0.6 (3.2 and 0.27 ms) is those
  checks' one pass over the cells (#528).
- `vtk_to_dataset` reads polyhedra through VTK's oriented face arrays
  (`GetOrientedPolyhedronFaces`, VTK 9.8) where VTK has them, on the host and
  on a device: a face two polyhedra share may be stored once, the second cell
  listing it as `-(n+1)`, face `n` reversed. VTK master's deprecated getters
  are no longer called, so reading polyhedra raises no `DeprecationWarning`.
  VTK 9.7's per-cell copies are read as before; `dataset_to_vtk` still writes a
  copy a cell, which every VTK reads (#523).
- `contour` of an `AMRDataSet`'s cell field makes the centres and values of the
  dual mesh's points the surface's dual cells use, not every cell's, and keeps
  its counts, starts and corners in 32 bits where they fit (#557, step 3): on
  AMR-Wind (183M cells) its peak above the input goes from 7.0 to 4.4 GiB, the dual
  mesh's own from 2.8 to 1.8 GiB, and it takes 0.56 s rather than 0.7 to 1.0 s on
  an RTX 4060 Ti.
- `streamlines`, `advect` and the advection filters on Metal finish their last
  4,096 moving particles (or all of them, when there are that few) in one CPU
  launch under `tack.run_on`, reading the mesh, its field and its locator in
  Metal's memory, without copies (#451). AhmedML (21.5M cells, M1 Max): 200
  seeds 1.8 s to 0.04 s, 2,000 seeds 4.3 s to 0.24 s, 20,000 seeds 5.9 s to 3.4 s.
- AMR `statistics` reduces floating-point fields in chunks on devices with f64.
  It reads ghost marks alongside the values and usually needs one pass.
  Merging chunks retains small differences on top of a large common offset. On
  AMR-Wind’s 160 million owned cells, both unweighted and volume-weighted
  statistics ran about 2.5 times faster on an M1 Max CPU. Integer fields and
  devices without f64 keep the two-pass reduction (#487).
- Weighted `entropy` bins its values with the weighted histogram on their own
  device; it copied values and weights to the host. A 7.2M-point wavelet on the
  CPU: 72 to 12 ms; AMR-Wind's weighted entropy (183M cells) on an RTX 4060 Ti,
  4.8 to 0.34 s, the same value to nine digits (#582).
- The AMReX reader refuses RZ and spherical plotfiles (the header's coordinate
  system 1 or 2), which it read as Cartesian; and by default reads 16 data files at
  once a node, shared among the node's MPI ranks, where it read 16 a rank (1,024 a
  node at 64 ranks, which a parallel file system's metadata server feels). A given
  `threads` is still each rank's.
- Both AMReX reader modes honor the per-rank I/O thread limit. Particle chunks
  from a file share one open handle and write directly to their output slices.
  The VTK reader exposes the limit through `SetNumberOfThreads`. Mesh reads
  group adjacent field components and reuse their host storage for CPU fields.
- The AMReX and openPMD readers deal boxes to MPI ranks by space by default
  (`read_plotfile(partition="space")`): a kd-tree of the domain balanced by cells,
  each rank the boxes of every level whose centres lie in its region, and the
  openPMD reader deals a refined series' chunks of every level together and cuts a
  single level into one block a rank. On AMR-Wind (15,598 boxes), a rank's halo of
  neighbouring boxes at 16 ranks is 104% of its own cells, against 565% dealt in file
  order (`partition="file"`, still available) and 242% by slabs.
- The volume renderer over ranks cuts its regions from whole boxes, the regions the
  readers deal by (`tack.dataset._kd`, shared by both), so a hierarchy they read
  moves 2-4 times less to the renderer: on AMR-Wind 55% of its cells at 16 ranks,
  against 143% dealt in file order. Balanced for a transfer function, the regions
  still spread each box's weight over its volume.
- `merge_pieces` gathers each piece's owned cells' points, through its global
  point ids, on the piece's device, and joins the pieces' cells as they come
  where they arrive in the merged order, where it gathered and reordered
  them on the host. 16M hexahedra in four pieces: 1.84 to 0.50 s, where VTK's
  `vtkMergeBlocks` takes 0.87 s (#313).
- A box set of boxes whose values are separate arrays (a simulation's patches,
  arrays shared box by box) reads them through a table of their addresses rather
  than joining them by a copy, whose memory it no longer needs: on AMR-Wind the
  first `box_set` went from 3.1 s and 2.7 GiB to 0.46 s and 10 MiB on CUDA, where
  the copy left `threshold` out of memory. So do boxes whose fields are windows
  of a simulation's grown arrays (FABs), read in place without their ghost
  cells. `tack.arrays.materialize` passes such a table through.
- `isovolume` of structured grids of hexahedra or quads and of AMR box sets clips
  in one pass rather than twice. Each cell is clipped at the end of the range its
  corners call for, through both ends' tables, and only the cells that cross the
  whole range are clipped again, at the upper end. Grids with duplicate ghost
  points or cells use the two clips to preserve ownership. The output is the two clips'
  cell for cell and bit for bit, in another order, carried once. On AMR-Wind's
  box set (183M cells) it took 3.7 s and 8.7 GB against the two clips' 9.2 s and
  13.2 GB, less than one clip (4.6 s); on a 384³ image 0.83 s against 3.1 s on the
  CPU and 82 ms against 265 ms on an RTX 4060 Ti (#573).
- On CUDA, `release_memory` (which a failed allocation calls before trying
  again) trims the device's memory pool, so a large allocation can use what
  the pool kept in smaller pieces.
- The HIP backend's warning that comgr cannot find clang's headers names the
  remedy, with the ROCm the loaded comgr came from: `LLVM_PATH=<ROCm>/lib/llvm`,
  or `ROCM_PATH=<ROCm>`, points comgr at its own LLVM where another ROCm's
  packages have redirected `<ROCm>/llvm`.
- `vtk_to_dataset(..., polyhedral="all")` reads a grid as the default reading
  does, the shapes beside the polyhedra, and then makes every cell a polyhedron
  (`as_polyhedra`): the shapes' faces come from their tables on the device and
  only the polyhedra's are matched, rather than every cell's faces matched on the
  host. The cells and their faces are the same; a cell type Tack has no shape for
  (VTK's pentagonal and hexagonal prisms) is still read by VTK's face tables.
  `merge_points` of polyhedra matches only the faces one cell holds (and the
  faces with a cell on each side that a copy could land on, which it refuses as a
  third cell), by kernels on the device, and
  each cell's distinct points (`cell_points()`, which `CellLocator` needs) are
  sorted cell by cell. Reading the AhmedML volume whole as polyhedra (21.5M
  cells), merging its points and locating its cells took 65.9 s on a 16-thread
  Xeon and now take 14.2 s (VTK's merge alone, `vtkStaticCleanUnstructuredGrid`,
  26 s); on its RTX 4060 Ti 3.8 s, where the locator ran out of memory before
  (#312).
- `contour` takes an integer field (a mask, labels), contoured as values of the
  geometry's floating type, as VTK's contour filters take one: a mask of zeros
  and ones at 0.5 is the surface between them. It raised `TypeError`. Every
  path takes one: the shape path, flying edges, polyhedra, lines and vertices,
  subdivision, a box set and a hierarchy's point field (by its boxes) and cell
  field (by its dual mesh).
- `PointLocator` (and every algorithm taking `periodic`) refuses a periodic box
  more than eight times the points' extent along an axis, naming the axis to
  leave open. Its bins tile the box, so a box of +-1e4 about data 20 across put
  200k points in a handful of bins: `connected_components` with a radius took
  4.7 s where a box the data's size took 0.03 s.
- Importing `tack.dataset` loads algorithm implementations on first use, reducing startup time for applications that only need the dataset types.
- `extract_cells`, `threshold`, `mask`, `extract_geometry` and the other filters that
  keep whole cells count the kept cells first, by chunks of 256 cells, and write them
  by chunk at their offsets: what they hold besides their output is a byte a cell
  and a byte a point, not ids for every cell and point (#720, the filters' memory
  plan's D6). Hidden and refined cells are left out as the flags are read, with no
  copy; `mask`'s flags are computed where they are read, and the others' are stored
  as bytes. Outputs are the same, bit for bit; of an AMR hierarchy whose boxes are
  of several shapes, the kept cells' types and offsets are now implicit, as for one
  shape. On a 320³ image, `extract_cells` of 1,000 cells peaks at 67 MB (783 before),
  `threshold` at 457 (1,172) and `mask` at 620 (1,368); on AMR-Wind, a rank's
  `extract_cells` and `threshold` at 102 MB (1,335 and 1,153).
- `extract_points`, `mask_points` and `threshold_points` gather the kept points the
  same way, with no id per point.
- A structured grid's (an image's, a rectilinear or curvilinear grid's) faces,
  edges, point links, cells' points and cell neighbours are computed from indices
  where they are read, as implicit arrays, and none of them is stored or kept on
  the topology. Face and edge ids, rows, sides, slots and orientations are numbered
  as before, so face and edge fields, and every filter's results, are unchanged.
  On a 320³ image, `boundary_faces` peaked at 6.3 GB and left 5.6 GB on the
  dataset, now 3 MB and nothing; `face_centers` 11.5 GB and 8.9 GB, now its 1.1 GB
  output and nothing; `edge_lengths` 4.1 GB and 3.7 GB, now its output and
  nothing; and none is slower.
- `Faces.boundary()` of a structured grid is made on each call rather than kept,
  so `boundary_faces` on one gives the same ids in a new array.
- `average_down` finds the coarse cells and points a finer level covers from the
  boxes alone, a pair of a coarse box and a finer box over it at a time, and sums
  each coarse cell's fine values where they are, writing the coarse value at once
  (the AMR filters' memory plan, #718, D6). It makes no table an entry per fine
  cell, and no weighted copies of the values or measures: only the fine values
  another device or rank holds are staged and sent. Boxes whose values are each
  their own array are read through an `ArrayTable` and written a box at a time,
  not copied. Outputs are the same, bit for bit. On AMR-Wind (183M cells, 4 ranks
  of 8 CPU threads) a rank's peak goes from 1,496-1,814 MB to 39-66 MB, and the
  call takes 2.4 s (0.9 s warm) rather than 9.7 s (7.0 s).
- `extract_surface` of a 3D AMR hierarchy decides which faces are on the hierarchy's
  boundary from the boxes and the cells' marks before it reads any field, and
  carries the fields once, for the faces and points it keeps: nothing is made for
  the faces between boxes or against another level (#718, the AMR filters' memory
  plan's D13). The output is the same, bit for bit, in one process and over MPI
  ranks. On AMR-Wind over 4 ranks, a rank's call with every field peaks at 4 to 8 MB
  (1,135 to 1,313 before) for an output of 3 to 6 MB, and takes 1.9 to 2.1 s warm
  (2.4 to 3.2); with no fields, at 21 to 24 MB (810 to 937), 18 of them the box
  tables the first call leaves on the hierarchy, as before.
- `finite_differences` and `upwind_flux` of an `AMRDataSet` read a stencil's (a
  face's) neighbours outside its box where they are, a sibling's or the coarser
  level's, by the rules `ghost_cells` fills ghosts with, through one neighbour
  reader (`tack.dataset._neighbours`), rather than on a box set grown by ghost
  layers (#718, D5): the same values, bit for bit, without the grown copy of the
  field and its fill's bookkeeping. Over MPI ranks they read a halo of the one
  field, received once. On AMR-Wind over 4 ranks a rank's peak goes from 2.4-2.8
  GB to 0.57-0.62 GB, for a 0.52 GB result; once compiled, `finite_differences`
  (order 2) takes 2.3-2.5 s rather than 6.6 s, `upwind_flux` 2.6-2.8 s rather
  than 5.7-5.8 s.
- `ghost_cells` of an `AMRDataSet` keeps its fill's bookkeeping (each ghost's
  target, source and place, and the compaction's flags) in 32-bit integers where
  every place fits, and frees the per-entry arrays once compacted: on AMR-Wind
  over 4 ranks a rank's peak goes from 2.7-3.0 to 1.9-2.1 GB, and the grown
  hierarchy (with the fills it keeps for `update_ghosts`) from 2.4-2.6 to 1.8-1.9
  GB.
- `entropy` reads the values a dataset or an AMR level owns where they are, with
  the ghost marks beside them: its extrema are taken by chunks and its histogram
  skips what the marks leave out, with no flag, id or copy an entry (the AMR
  filters' memory plan's D9, #718). Weighted bins go through the owned ids, now
  sized by their count. `owned_ids` and `owned_values` read the marks in place and
  count the owned entries by chunks first, storing only the ids. Image boxes'
  `weights="volume"` (entropy's and `statistics`') are a value a box, not one a
  cell. `extract_points` evaluates its implicit function into a byte a point,
  rather than storing the function's value at every point and then a flag.
  Outputs are the same, bit for bit. On AMR-Wind (4 ranks), a rank's `entropy`
  peaks at 0.4 MB (447 before; 165 ms, 740 before), weighted by volume at 148 MB
  (602), and `extract_points` of a sphere at 58 MB (247).
- The cell locator keeps half as much and builds in a fifth of the memory (#720, the
  filters' memory plan's D7). Its cell bins are built by counting, each leaf's cells
  in increasing id, with nothing stored per entry but the cell, and nothing per
  cell: a cell's box is read from its points where it is needed rather than kept
  (only a curved geometry's boxes are kept). Results are the same, bit for bit. On
  DLR's M6 wing (46.9M cells, on the CPU), the locator keeps 1,083 MB rather than
  2,156; its build peaks at 1,111 MB rather than 5,590; `streamlines` and `advect`
  peak at 1,111 MB rather than 5,590, `voxelize` at 1,404 rather than 5,783, and a
  first `probe` of 100,000 points at 365 MB rather than 1,437, leaving nothing
  rather than 1,073. Searches run within 2% of the time they took, `voxelize`
  within 5%, and the build takes 4.8 s rather than 4.2.
- An unstructured mesh's cells are read where they are stored, by shape, never sorted
  or copied (#720, the filters' memory plan's D4): `groups()` finds each type's cells
  by counting the types, by chunks, and lists their ids in increasing order; a shape's
  view reads a cell's points through the topology's own offsets and connectivity. Only
  the ids of types whose cells are not in one run are stored (4 bytes a cell); a mesh
  whose cells are grouped by type, or all of one type, stores nothing. Outputs are the
  same, bit for bit. On DLR's M6 wing (46.9M tetrahedra and wedges), the filters that
  left 1,117 MB of gathered rows and ids on the topology leave nothing, and their peaks
  fall by as much and the 750 MB sort: `contour` from 1,689 MB to 208, `slice` 1,751 to
  265, `threshold` 1,689 to 161, `extract_cells` 1,736 to 146, `gradients` 1,689 to 563,
  `cell_quality` 2,627 to 1,125, `clip` 3,605 to 2,488. Grouping takes 17 ms rather
  than 88, and the filters run as fast as before, warm.
- A mesh's faces, edges and point links are derived in less memory (#720, D3), the
  same ids, rows, sides, orientations and links as before, element for element:
  - the small numbers derived per face and per (cell, local face or edge) --
    `kinds`, `side_slot`, `side_orientation`, `side_sign` -- are `i8`, not `i32`;
  - edges are matched by buckets of their low points, as faces are, in place of a
    sort of every key; where their records would not fit the memory there is (the
    device's budget or free memory), they are made by ranges of points;
  - a face group lists its faces' ids, by chunks, and reads their rows and sides in
    place, made for each call rather than copied and kept;
  - point links are counted from the cells, without a key a corner, and derived for
    each call, not kept.

  On the M6 wing (47M cells), deriving the faces peaks at 4.5 GB and keeps 4.5 (9.3
  and 6.0 before), the edges 5.0 and 2.2 (12.2 and 3.2), the point links 1.0 and
  nothing (1.9 and 0.9); `face_geometry` peaks at 6.5 GB (12.6) and leaves 6.1
  (11.2), `face_centers` 6.1 and 4.5 (12.2 and 9.6), `edge_lengths` 5.0 and 2.2
  (12.2 and 3.2). The edges derive in 1.5-1.9 s (2.0-2.3); a face group takes 0.1 s
  a call, where the copies took 1.1 s once.
- `integrate` stores no weight for every corner: the points' weights it sums point
  data by are computed by batches of a million points where the sums read them,
  and dropped (#720's D8). A point's weight is the sum, in its point links' order,
  of what its cells' corners give it: on a structured grid from the corners of the
  cells around a batch's points, found by index, on a mesh summed on over
  stretches of cells. Polyhedra and polygons still store their corners. The cells'
  measures are `cell_geometry`'s, kept with the mesh as before, and read in place
  with no masked copy; an `AMRDataSet`'s box set, made for each call, computes its
  measures by batches instead and keeps nothing (#718's D7). The results are the
  same, bit for bit. A point vector's integral peaks at 531 MB rather than 1.6 GB
  on a 320³ image (the cells' geometry kept, 495 MB, included) and at 0.8 rather
  than 1.8 GB on the M6 wing; cell data integrates in half the time (0.06 to
  0.02 s on both); on AMR-Wind every field's integrals peak at 5 MB a rank rather
  than 920 MB. Point data takes about a tenth longer on the image and a fifth on
  the M6 (0.90 to 1.01 s, 2.80 to 3.36 s).
- `advect` and `streamlines` through an AMR hierarchy read its boxes' values
  and marks where they are, through a table of the boxes' arrays where each box
  holds its own, never joined into a copy. Over MPI ranks the halo of other
  ranks' boxes is exchanged whole where it fits the memory there is (a budget
  less what is live, else three quarters of the free memory), else in rounds
  into one array; the halo's layout is kept a part each, not a row each. The
  paths are the same, bit for bit. AMR-Wind's streamlines on 4 ranks, 1,000
  seeds of 200 steps: what the hierarchy keeps went from 31 to 6 MB a rank
  (52 to 6 with steps of 1 s) and a warm call from 1.20 to 1.06 s; under a
  budget that takes 4 rounds, the largest rank's peak went from 441 to 323 MB
  (1.37 s), and with steps of 1 s in 5 rounds from 894 to 613 MB (2.28 s).
- The table of boxes a hierarchy keeps for its filters is sized by the boxes:
  each level's bins cover its boxes' bounding box, at most 16 a box, not the
  level's domain. On AMR-Wind (15,598 boxes, 4 ranks) it went from 17.3 to 2.0
  MB a rank, and from 49 to 23 ms to make; the outputs and the searches' cost
  are unchanged.
- `contour` of an AMR hierarchy's cell field reads the boxes' values and marks
  where they are, with the halo of other ranks' boxes beside them, never joined
  into a copy. Over ranks it fetches the halo of the field it crosses alone,
  and the fields it carries only for the halo cells its surface uses. Its dual
  cells are counted in a byte a cell and placed by chunks of 256 cells, with no
  start or new id stored a cell. The surface is the same, bit for bit. A
  synthetic hierarchy of 37.7M cells with five fields: the peak went from 307 to
  91 MB in one process, and from 768 to 89 MB a rank on 4 ranks.
- `finite_differences` of an `AMRDataSet` at orders 4 and 6, and order 2's second
  derivatives, grows a few boxes at a time into a scratch of about 10 MB and takes
  their stencils from it, rather than finding a neighbour anew at every read
  outside a box (#752): the same values, bit for bit. On AMR-Wind over 4 ranks,
  once compiled, order 4's second derivatives take 7.1 s rather than 16.6 s
  reading in place (11.9 s on grown boxes, before #718's D5), order 6's 9.5 s
  rather than 29.2 s (18.6 s), for 9 MB more a rank at the peak. Their kernels
  compile faster too: a first call for the second derivatives of a point field at
  order 2 goes from 27 s to 2.5 s on the CPU.
- `probe` of an AMR hierarchy over MPI ranks searches each rank's boxes by their
  levels' lattices, as one process does, rather than probing box by box: the
  same values, bit for bit (AMR-Wind on 4 ranks, 100,000 points a rank: 0.24 s
  against 46 s).
- `voxelize` over ranks that all give the same image samples a share of its
  voxels on each rank and gathers the shares, rather than every rank sampling
  every voxel, and probes a hierarchy through its search prepared once, 2**20
  samples at a time: the same voxels, bit for bit (AMR-Wind on 4 ranks, a
  127x103x63 image: 14 s against 320 s, a peak of 168 MB a rank against 735).
- A mesh's faces are kept as a side map, as VTK's `vtkUnstructuredGridSideMap` keeps
  them (#720, the filters' memory plan's D3b): what is stored is each (cell, local
  face)'s face, `side_face`, and slot and orientation, a byte (`side_info`), each
  face's two half-sides, `half_sides`, a half-side's id `cell * 8 + local face` (a
  mixed mesh's polyhedral faces keep their sides stored too), and each face's
  `kinds`, a byte. `rows`, `sides`, `side_slot` and `side_orientation` are
  implicit arrays (`tack.arrays`)
  computed from them, the cells' points and their shapes' face tables: the same
  values as before, element for element, which filters read as they did, with the
  same outputs. A structured grid's faces are unchanged.

  On the M6 wing (47M cells, 105M faces) the faces keep 2.0 GB (4.7 before) and
  derive in 3.5 s warm, peaking at 4.5 GB (3.5 s, 4.7 GB). `face_geometry` and
  `face_centers` of an unstructured mesh read each face's points through the cell
  on its side 0, walking the cells in order (#780), and no longer make the faces'
  groups by shape: warm on 32 CPU threads, `face_geometry` takes 0.41 s (0.48) and
  `face_centers` 0.54 s (0.48), each peaking at its output's size (1.68 GB and
  1.26 GB, from 2.11 GB and 1.69 GB); `boundary_faces`, `jump` and `net_flux` take
  as long as before.
- `subdivide` numbers the lattice points by their keys without sorting them: where
  every cell holding a point gives it the same bits (no `L2` or other evaluated
  field; above level 1, no pyramid and an `H1` geometry), the keys used are flagged,
  a byte a key, and scanned, and nothing is stored per (cell, node) entry. The
  others, and contour's exact crossings, sort every entry's key as before. Outputs
  are the same, bit for bit. On a 320³ image `subdivide` peaks at 2.2 GB for its
  2.0 GB output (12.9 GB before) and a call takes 1.0 s (7.3) (#720, the filters'
  memory plan's D9).
- `subdivide` of an AMR hierarchy sizes its output first and writes each box's
  result into it as the box is cut: on AMR-Wind a rank peaks at its 3.1 GB output
  (6.3 GB before), in half the time (#718, the AMR filters' memory plan's D12).
  `box_set.appended` writes its pieces the same way (`box_set.Appending`).
- `tetrahedralize` and `triangulate` count the pieces that repeat a point by batches
  of 256, with nothing stored a piece, and `tetrahedralize` checks none on a
  structured grid or an AMR box set, whose cells' corners are distinct points. The
  pieces' ids are written in the type their topology keeps, not converted into it.
  On a 320³ image the peak is 3.2 GB for 2.5 GB of tetrahedra (5.2 before); on
  AMR-Wind, carrying one field, 7.9 GB a rank for 7.1 (11.3).
- `statistics` sums each power of the values without an array of each: on a GPU's
  f32 values as they are computed, elsewhere through one array reused for every
  power (three before, five with weights). The sums are the same bits.

### Fixed

- `connected_components` of pieces with ghost layers and `min_size` counted a
  point at the piece whose ghost-layer copy is lowest, where it may touch none of
  the region's cells, and so lost points of a region beside a ghost layer's
  edge: each copy's duplicate mark now goes to its partners, so a point counts
  where it is held unmarked.
- A polyhedron with no kernel (tangled, inside out, or with a face whose own fan
  folds over, which no point inside sees whole) held no points: a point inside
  one was found in a neighbour or nowhere, and a particle reaching one stopped,
  with a warning. Such a cell now holds a point by its winding number (the
  solid angles of its face triangles), and point data there is interpolated by
  mean value coordinates, which are exact for a linear field, as VTK's
  `vtkPolyhedron` interpolates. Probes, `CellLocator.find`, `advect` and
  streamlines take it. A polyhedron with no volume still holds no points. Of
  AhmedML's 21.5M cells 12 have no kernel when read as polyhedra; the default
  reading reads 10 of them as polyhedra and the other two as shapes (#334).
- Routing points over many blocks (`tack.communication.Routing`, under `probe`,
  `advect` and `streamlines` over pieces, and ghost exchange by positions) no
  longer costs time per box or per block for every block that asks:
  - the blocks' boxes are binned once a call and every block's points tested
    against them at once; it looped in Python over every rank's boxes for each
    block that asked (about 0.8 s a block over AMR-Wind's 15,598 boxes, 60 ms
    over 1,000), every round of a particle trace, however many ranks shared the
    blocks;
  - a block that receives nothing no longer scans every block's points to shape
    its empty result.
- `advect` and `streamlines` over pieces skip the pieces holding no particles in
  a round: no messages, no empty particle states. AMR-Wind's 1000 streamlines of
  200 steps over its boxes as pieces: 63.6 s, where they ran past 40 minutes.
- `Routing` no longer drops a point on the upper face of the blocks' boxes when
  they reach far below it (from -1e12, say): the grid's upper corner, found as
  its origin plus its extent, rounded below the face.
- Gradients at points and projections to points of an AMR hierarchy with ghost
  layers (`ghost_cells`) read each box's stored values from its own corner, not
  its grown one, so values across box faces were other points' (in 3D every
  point's gradient was wrong), and over MPI ranks read around each box's own
  extent rather than its grown one: they are now the one grid's.
- `box_set(level_field=True)` of boxes that have a field `level` refuses it,
  naming the clash, where it replaced theirs. A filter of a hierarchy over MPI
  ranks finds the clash, and the fields a rank without boxes makes, from what the
  boxes have when it runs, not when their box set was first made.
- A hierarchy whose boxes have a point field and a cell field of one name runs
  over MPI ranks: what a box set tells other ranks of its fields could not be sent.
  A rank without boxes makes both of two such `Values` fields, and either may be
  asked for.
- AMR filters report missing or ambiguous field names and inconsistent field
  layouts on every MPI rank before starting a halo exchange. Empty ranks honor
  concrete field spaces, including `H1`, `Constant`, and point or cell `Values`.
- `amr.box_set(fields=...)` accepts a single-pass iterator on first and cached calls.
- `AMRDataSet.with_field` replacing a field by name replaces every field of the
  name, on a rank without boxes too.
- A hierarchy's box set places a box with an origin of its own where it is, in
  the set's frame: filters over it (`mask`, `tetrahedralize`, the cuts) put such a
  box over the first's.
- `extract_points` of an `AMRDataSet` with `level_field=True` gives each vertex its
  box's level as a cell field `level`, as `mask_points` does; it gave none (#599).
  Both find each kept point's box on the device.
- On the MI300X (gfx942) with ROCm 7.0 or 7.1, kernels the compiler
  miscompiled no longer fault: high-order wedge gradients and point probes
  stopped with HIP error 700. Tack turns off the one compiler pass at fault
  (`SeparateConstOffsetFromGEP`) on gfx942 before ROCm 7.2.
- With tack-core installed alone, `import tack.dataset`, `from tack import
  dataset` and their submodules (and `tack.interop`, `tack.expr`,
  `tack.rendering`) say which package to install, as the attribute did, through a
  finder tack-core puts last on `sys.meta_path` (#539).
  `importlib.util.find_spec("tack.dataset")` still gives `None` for a package
  not installed.
- A CUDA variant is stored in the disk cache under the target of what it holds:
  PTX where the driver refused its CUBIN and it fell back (#384), or a CUBIN
  compiled before another thread's refusal switched the backend to PTX. A lookup
  tries the CUBIN's target, then PTX's, so a later process whose driver refuses
  CUBINs too loads the PTX without compiling (#524). Backends give the targets a
  variant may be found under (`cache_targets`) and the target of a compiled one
  (`artifact_target`).
- `extract_surface` keeps a 3D mesh's `H1` fields and curved geometry of any
  order at their order and basis on the surface, each face's nodes copied from
  its cell's, as `vtkUnstructuredGridGeometryFilter` keeps a higher-order
  cell's faces. Above order 2 they came out at order 1, with only the corners'
  values (#418), and an order-2 field lost its basis.
- `extract_surface` keeps a higher-order field's kind, and a higher-order field
  whose name another field shares is on the surface once, at its order, not
  also at order 1.
- A unit derived from a logarithmic unit (`dB`, `B`, `Np`) raised to a power or
  multiplied by another, as a gradient of a field in decibels makes, is unknown
  (`None`). It raised unyt's `InvalidUnitOperation` (#619).
- VTK examples fall back to actors on builds missing the views API used for rendering.
  The CPU guide validator runs Markdown examples that import VTK when passed `--vtk`
  and reports them as skipped otherwise.
- `ghost_cells` of an AMR hierarchy over MPI ranks took four times as long as
  in one process: making a fill's plan found the distinct sources other ranks
  hold with NumPy's unique of rows, which sorts rows as opaque values (12 s for
  11.6M sources on one of two ranks). It packs each source into one integer
  first. On AMR-Wind's 15,598 boxes, 14.2 to 3.3 s on 2 ranks and 15.4 to
  4.0 s on 4.
- `ghost_cells` of unstructured pieces sorted the identities of every point
  of a piece several times a round, to drop the points a piece already has.
  It keeps only the other pieces' identities its shared points carry; an
  identity naming the piece itself is always one of its points. It offers
  only the cells near points another piece shares, not those along the whole
  mesh's outer surface, and finds them, pairs the pieces' copies of a point
  and assembles the grown pieces on the pieces' device, where it copied every
  piece to the host. 16M hexahedra in four pieces: 14.2 to 1.0 s on an M1
  Max's CPU (VTK's `vtkGhostCellsGenerator`: 2.3-2.5 s), 50.4 to 1.8 s on an
  RTX 4060 Ti (#313).
- HIP could deadlock when a garbage collection ran inside its buffer cache
  (`BufferCache.take`, `give` or `clear`) and collected an array, whose buffer
  went back to the cache on the same thread while it held its lock; such a
  buffer is now kept once the lock is released (seen in illyad's HIP quick
  tier).
- `tack-core[cpu]` requires `llvmlite<0.48`, the last built on LLVM 20.
  llvmlite 0.48 to 0.50 (LLVM 22.1; 0.50 is the newest on PyPI and what PyMFEM's
  numba 0.68 brings in) aborted the process while compiling contour kernels on
  recent x86 CPUs and computed `cell_quality` wrongly where it vectorized with
  gathers.
  A numba release that needs llvmlite 0.48 or later can't be installed beside it
  (with PyMFEM, numba resolves to 0.65.1). The cap goes once a llvmlite built on
  LLVM 23, which fixes both, is out.
- `vtk_to_dataset` read linear pyramids beside order-2 cells with a zero on
  each triangle face two pyramids share, in the geometry and in every point
  field.
- `vtk_to_dataset` gave each vertex of a `vtkPolyData`'s poly vertex, and each
  triangle of its strips, the cell's global id; the cell global ids are now
  dropped where a cell splits.
- `vtk_to_dataset` gave the triangles of a `vtkPolyData`'s strips, and the
  vertices of its poly vertices, wrong values of a `vtkBitArray` cell field:
  it gathered the array's packed bytes, not its bits.
- `vtk_to_dataset` refused linear pyramids beside quad8, hex20 and wedge15
  cells (serendipity has no pyramids): the grid reads into the full order-2
  space.
- `vtk_to_dataset` read a cell grid's curved tetrahedra and wedges in VTK's
  enriched `F2` basis into Tack's complete order 2, losing their bubbles
  without a word: such a shape is refused, as the 19-node pyramid's was.
- A set's flags, and the cells' subgroups by a set, follow its ids when they
  are written or reassigned; they stayed on the old members (#323).
- A locator's cell neighbours are kept by the topology, not the locator, so a
  locator made again for moved points no longer derives them again. They now
  stay as long as the topology does, after every locator is gone: six ids a
  cell, 1.1 GB on the M6 wing's 46.9M cells (#323).
- `ghost_cells` of an AMR hierarchy marks hidden (`HIDDENCELL`, `HIDDENPOINT`) a
  ghost whose source is: a sibling's or the coarser level's hidden cell, or for a
  point any hidden point it is interpolated from. Its mark said only that it was a
  ghost, so a filter reading the ghost layer took a hidden cell's value.
- **A `vtkPlane`'s `Offset` and `AxisAligned`** are kept where a VTK wrapper
  takes it as an implicit function (they were ignored), and ParaView's
  `vtkPVBox` and `vtkPVCylinder` convert as the `vtkBox` and `vtkCylinder`
  they are.
- **A VTK wrapper whose new field takes the field's name** (`ValuesAtCenters`,
  `Project`) takes the name of the field `SetInputArrayToProcess` chose,
  instead of asking for one.
- On AMD's Zen 1 and Zen 2 CPUs (EPYC 7001 and 7002, Ryzen 1000 to 3000), the CPU
  backend compiles for `x86-64-v3` with the host's features rather than tuning for
  the CPU, which LLVM 20 gets wrong: `gradients` at the points of wedges in f32 was
  wrong there, without an error (#794). Kernels stored in the disk cache are
  compiled again on those CPUs.
- HIP: kernels compile with ROCm 7.2, whose comgr does not find clang's headers and
  whose hipRTC does not find `hip/hip_runtime.h`; every kernel failed with "file not
  found". Tack names the headers' directory itself.
- On x86 CPUs, kernels are compiled so that an LLVM bug cannot cut a vector to its
  first element when it is spilled, which gave wrong values without an error
  (llvm-project #240874; f32 point gradients of wedges on AMD's Zen 1 and Zen 2 were
  the case known, #794). Kernels stored in the disk cache are compiled again.
  `TACK_NO_ELEMENT_FENCE=1` turns it off.
- Dataset API reference: `H1`'s argument for higher orders on triangles,
  tetrahedra and wedges is `basis="equispaced"`, not `nodes=`.
- Reading a CUDA array to the host touches the new host array's pages before the
  copy: on a GB10, copying 64 MB into untouched pages ran at 0.1 GB/s, and now
  takes 4 ms.
- `tack.expr` splits an expression into tokens in time linear in its length; it
  copied the rest of the text at each token.
- On Level Zero in debug mode, `jump` of a point field on a 2D box set was wrong at
  the boxes' boundaries: Intel's compiler miscompiled the choice of a face's side.
  Results without debug mode were right.
- On Level Zero with recent Intel drivers (compute runtimes 26.40 and 26.44),
  `face_position` in a kernel over a 2D image or structured grid could give wrong
  places, or lose the device: Intel's compiler miscompiled a branch these faces
  never take. Structured grids no longer have it.
- `subdivide` no longer refuses outputs of 179 to 268 million hexahedra (to 537
  million tetrahedra): it gave its topology i32 ids, which the topology's 12 ids a
  cell passed.
- `vtk_to_dataset` reads a grid of f64 points with a device without f64 the
  default (Metal, Intel's Arc A770): `merge_points=True` compares the points by
  their bits there rather than holding them in f64, and on a discrete GPU without
  f64 the conversion runs on the host, as it does for polyhedra, rather than
  copying f64 points to the device. Both raised a `TypeError` (f64 arrays on a
  device without f64).

## 0.8.0 — 2026-12-06

The headline: Tack is two packages on PyPI, `tack-core` and `tack-dataset`
(tack-vis renamed, imports unchanged), released together at one version:
`pip install 'tack-core[cpu]' tack-dataset`. tack-dataset brings field
expressions, `tack.expr`: VTK's calculator syntax compiled to one kernel over any field,
with derivatives, units, tensors and complex values, and VTK's `Calculator` on
top (examples 54-56). Mixed cells: polyhedra and polygons sit beside shaped
cells in one `UnstructuredTopology`, through every algorithm, pieces and
ghosts included. Higher orders: `L2` with an order per cell, ghost cells,
ghost updates and merges of fields above order 1 and of curved cells, `L2`
fields carried to the surface, glyphs at cells, and `isovolume`. Clip cuts
exactly through mesh points and works in batches with less memory. AMR
hierarchies keep each level in one array per device, with their marks made on
the device and their boxes made in bulk. Search and flow gain a structured
locator, cheaper location in polyhedra, temporal advection over pieces and
`finite_differences`. In the core: array views (`a[i:j]`), arrays past a
device's argument limit read from a table, CUDA compiled to the device's own
code where NVRTC can, NaN and infinite constants, and `histogram` counted per
block on CPU threads. GPU backends no longer clear new arrays, which nothing
read; `TACK_FILL_NEW` fills them with a byte, to find a kernel reading memory
it never wrote. Deprecations now warn through one registry and are listed in
the documentation.

Three changes break code written for 0.7, and they lead the Changed section.
`vtk_to_dataset` of a grid with polyhedra, or with polygons, gives an
`UnstructuredTopology` with them beside the shaped cells (`polyhedral="all"`
reads them as before), and `tack-vis` is now `tack-dataset`.

Validated on Linux (CPU; CUDA on an RTX 6000 Ada; HIP on two MI210s; Level
Zero on an Intel Max 1100), macOS (CPU and Metal on an M1 Max) and Windows
(CPU, and CUDA on a T4 in TCC mode), one machine at a time with each machine's
fixes merged before the next started. Every round ran debug mode, every new
array filled with `0xFF`, both id widths of the dataset tests, the disk cache
twice and, on Linux, MPI, against VTK 9.7.1, VTK master and VTK builds holding
CUDA, HIP and Level Zero arrays, together with tack-examples' ports of
production datasets.

### Added

- Array views: `a[i:j]` is an array of rows `i` to `j` of `a`'s first
  dimension over the same memory, as in NumPy, on every backend (CPU, CUDA,
  HIP, Level Zero, Metal, Warp). Kernels, `fill`, `tack.copyto`, reductions,
  copies and DLPack take it as any array; writes through it land in `a`, and
  count as writes to all of `a`'s memory (`DeviceBuffer.version`). A view
  keeps `a` alive and is read-only if `a` is; a step is refused. Structure-of-
  arrays arrays slice component by component. `tack.copyto` between views that
  overlap (`copyto(a[1:], a[:-1])`) reads the source whole first, as NumPy's,
  copying it to new storage.
- Polyhedra beside shaped cells in one `UnstructuredTopology` (#307, phase 1):
  type 42 among the types, a polyhedron's connectivity its distinct points as
  VTK's is, and its faces in `polyhedra=(face_offsets, face_points,
  cell_face_offsets, cell_faces, cell_face_sides)`, each face stored once.
  `faces()` gives a face a polyhedron shares with a shaped cell once, with
  both as its sides; the polyhedral faces keep their ids, faces of more than
  four points are a `Polygon` group. `edges()`, `groups()` (the polyhedra a
  group of their own), `validate()`, `to_device`, `extract_cells`,
  `threshold`, `extract_geometry` and `mask` take such meshes, and
  `dataset_to_vtk` writes them. Every algorithm that does not take them yet
  refuses them by name. AhmedML's 21.5M cells (20.9M hexahedra, 508K
  polyhedra) read in 10 s with `merge_points` and `orient`, against 40-54 s
  as polyhedra (measured with the reading work that follows, the
  `perf/vtk-reading` branch).
- `Shape.REFERENCE`: whether a cell group has a reference element, so an
  algorithm can take the polyhedral path per group.
- Per-cell work on polyhedra beside shaped cells (#307, phase 2): `gradients`
  (at cells and points), `cell_centers`, `values_at_centers`, `integrate`,
  `project` between point and cell data, `cell_quality`, `traces`, `jump`,
  `upwind_flux`, `divergence`, `flow_quantities` and `interpolate` of point
  values take a mixed mesh, each shape group through its basis and the
  polyhedra as on a `PolyhedralTopology`; `point_links` covers the
  polyhedra. A mixed topology's `reference_cells` is false, so `H1` above
  order 1 and `L2` refuse it by name.
- Polygons beside triangles and quads in one `UnstructuredTopology` (#307):
  type 7 among the types, a polygon's connectivity its loop. Its edges are
  derived from the loops (`has_polygons`; `mixed` is true with polyhedra or
  polygons), and every algorithm that takes polyhedra beside shapes takes
  them. `dataset_to_vtk` writes them.
- Filters that build a topology take polyhedra beside shapes (#307, phase 3):
  `contour` and `slice` give the shapes' triangles beside the polyhedra's
  polygons, one surface whose crossings both share; `clip` keeps whole shapes
  as they are and makes every other kept cell the polyhedron of its kept part;
  `extract_surface` gives a polyhedron's faces of five points or more as
  polygons beside the triangles and quads; `tetrahedralize` cones each
  polyhedron from a point it adds, its quads split as a shape's are (so they
  conform) and its larger faces fanned from points they add; `merge_points`
  matches the polyhedra's faces again; `as_polyhedra`, `check_winding`,
  `as_polygons`, `triangulate`, `surface_normals` and `feature_edges` take
  them too.
- Cells by id on polyhedra or polygons beside shapes (#307, phase 4):
  `CellLocator`, `probe`, `voxelize`, `advect` and `streamlines` take a mixed
  mesh, each cell located by its type -- a shape by its parametric
  coordinates, a polyhedron or polygon in its fan, from a cell point moved
  into a concave polyhedron's kernel as before -- with no cost to meshes
  without them. On AhmedML, probes in polyhedra match the all-polyhedra
  reading to rounding.
- Pieces of polyhedra beside shapes (#307, phase 5): `ghost_cells`
  (a polyhedron sent with its faces, matched again where it lands, so a piece
  without polyhedra of its own takes them as ghosts), `update_ghosts`,
  `merge_pieces`, `generate_global_ids` and `connected_components` over
  pieces take mixed meshes, in one process and across MPI ranks.
- Every algorithm takes polyhedra beside shapes (#307, phase 6) but what needs
  a reference element in every cell (`H1` above order 1, `L2`, `shrink`,
  `subdivide`), which refuses the mesh as all polyhedra alike; every call runs
  on mixed meshes on every device, one without f64 too. On AhmedML, a pipeline
  of gradients, quality, integration, surface, slice, contour, clip, probe and
  streamlines takes 3.7 s warm on the mixed reading against 4.2 s as all
  polyhedra, after reading in 8.7 s against 32 s, at a peak of 25 GB against
  33 (measured with the reading and analysis work that follows, the
  `perf/vtk-reading` and `perf/analysis` branches; without them both readings
  are slower).
- Deprecations (`tack._deprecation`): a deprecated feature warns with
  `tack.TackDeprecationWarning`, a `DeprecationWarning`, at the line that uses
  it; a test fails once a release reaches a deprecation's removal, and the
  docs list the current ones (Reference, Deprecations). The CHANGELOG has a
  Deprecated section. A package built on Tack declares its own under the
  `tack.deprecations` entry point group.
- `tack.expr`, field expressions: VTK calculator syntax over `tack.dataset`
  fields, compiled to Tack kernels, with derivatives, units, a field
  dictionary, tensors and complex values. `tack.expr.field(text)` is a
  field argument for any algorithm, read on each dataset or piece; an
  expression names `normals`, `measures` and `centroids` where the dataset
  stores no field of the name.
- `tack.interop.vtk.algorithms.Calculator`: an expression in `vtkArrayCalculator`'s
  syntax as a VTK algorithm, at the points or the cells, through `tack.expr`.
- `tack.dataset.finite_differences` (#315): the gradient (`derivative=1`) or the
  second derivatives (`derivative=2`, the Hessian, 9 values per component) of a
  point or cell field on an image, a rectilinear or a curvilinear grid, by
  finite differences in index space taken to world axes through the grid's own
  differences. `order` is 2, 4 or 6; at order 2 the gradient is VTK's
  vtkGradientFilter's on structured data, first order at the edges as VTK's is,
  and orders 4 and 6 keep their order at the edges with one-sided stencils.
  Hidden points (for point data) and hidden cells (for cell data) bound the
  stencils as the grid's edges do, as VTK's do at order 2, and get NaN;
  refined cells of AMR boxes and ghost layers are differenced like the rest. A
  separate filter from `gradients`, which stays the one for finite element
  data; `flow_quantities` takes either.
- `L2` with an order per cell from 0 to 15 (p-adaptive DG fields), in any `L2`
  basis (Gauss-Lobatto, equispaced, Gauss-Legendre, Bernstein) on every shape
  that has that order: `L2(data, order=orders, basis=...)`. Each cell is read
  as the space of its order (`space.at_order(p)`), its values in blocks; the
  cuts subdivide to the highest order present, with their crossings at the
  field's roots, and `integrate`, gradients, `project`, `jump`, `subdivide`,
  `probe` and the cell filters take such fields (#423). Orders were limited to 0
  and 1.
- `tack.inspect_template(obj, name=None)` describes a device-class object
  (yours, an implicit array of `tack.arrays`, a dataset view) as a kernel
  sees it, as a string: what is compiled in and what is passed at each call,
  its arrays, the objects and device functions it holds, and every
  `@tack.func` method with the class that defines it and its file and line.
  A dataset view also lists the parts it is made of. Given a method's name,
  it shows that method's defining class, source and signature, and the calls
  in its source to other methods and device functions, each with what it
  resolves to. It runs nothing: no property, device read, launch,
  compilation or disk-cache lookup (#324).
- `UniformCoordinates.index_to_world`: an image's origin and its index axes'
  steps (its direction times its spacing), in f64 on the host, for code that
  maps between positions and index coordinates.
- `extract_surface` gives `L2` (DG) fields to the surface in the same space,
  each face holding its cell's trace, on every shape with a reference element
  and every basis (equispaced, Gauss-Lobatto, Gauss-Legendre, Bernstein), and
  on a 2D mesh's boundary edges; an order-0 field takes its cell's value. The
  space keeps the layout asked for, and a surface of no faces has the fields
  with no values. They were left behind, so a DG solution's surface had none of
  its fields (#418).
- `isovolume(data, by, lower, upper)`: the part of the cells where a point
  field or an implicit function lies in a range, cut at both ends (ParaView's
  Iso Volume), and its VTK algorithm `Isovolume`. A curved geometry or a field
  above order 1 is cut through subdivision, as `clip` cuts it, into
  `PartitionedDataSet([whole, part])`, and the crossings at both ends are at
  the field's roots: the second end's are found along the sub-cells' edges the
  first clip left (#419). A mesh of polyhedra beside shapes is cut as `clip`
  cuts one: every cut cell a polyhedron, whole cells as they are. A range of
  no width is refused, naming `contour`.
- `glyphs(..., at="cells")`: an arrow at each cell's centre (where the geometry
  maps the parametric centre), along the field evaluated there through its
  basis, the arrows carrying every field evaluated there (a field named in
  `fields` with no value at a centre, such as values on faces, is refused); the default for a DG
  (`L2`) or cell field, which has a value per cell. At the points (the default
  for point fields), `glyphs` takes `H1` fields of any order and curved
  geometries, read at their points; it refused them. A field's order never adds
  arrows (#420).
- `TACK_FILL_NEW=0xFF` (any byte) fills every new array with that byte on every
  backend, so a read before a write reads NaN floats, -1 signed integers and an
  unsigned type's largest value instead of zeros that hide it; debug mode fills
  with 0xFF unless it gives another byte or `off` (#386).
- `Field(..., kind=)` and `tack.dataset.Kind`: what a field's values are,
  beside their unit (the quantity's name, rank, extent, parity and variance),
  each part optional. A name fills the rest from `tack.dataset.kinds`' registry,
  seeded from CGNS's data names, and a field checks its kind against its unit's
  dimensions, its values' rank and, in `HDiv` or `HCurl`, its variance.
  `to_device`, `convert`, `project` and every filter that carries fields
  (`carry`: extracting, clipping, thresholding, shrinking) keep it; no filter
  reads it yet (#467).
- `units.same_dimensions(a, b)`: whether two units have the same dimensions.
- `merge_pieces` merges pieces with fields of higher order and curved cells at
  their order: `H1` fields above order 1, `L2` fields (an order per cell too) and
  a curved `H1` geometry travel as each owned cell's nodes, placed through the
  merged mesh's own numbering, so a node pieces share is one value. A field in
  different spaces on different pieces is refused. They were refused (part of
  #328; `ghost_cells` still refuses them).
- `ghost_cells` of unstructured pieces carries fields of higher order and a
  curved geometry: `H1` fields above order 1, `L2` fields (an order per cell
  too) and a curved `H1` geometry, each ghost cell with its nodes, placed
  through the grown piece's own numbering, so a node it shares with the piece's
  cells is one value, the piece's own (as its points keep theirs). An `H1`
  field numbered by an element-to-DOF table comes numbered by entity, as
  `merge_pieces` gives it. They were refused. Structured pieces carry them too,
  remade on the grown blocks with the ghosts' values from their owners (#328).
- `update_ghosts` refreshes fields of higher order on pieces `ghost_cells` made
  (`H1` above order 1, `L2`, an order per cell too): each value a piece holds
  but does not own from its owner, the lowest piece with a cell of its own that
  has it, so a node on an edge or face pieces share is owned with that edge's or
  face's points and the field stays one value along it. It refused them (#328).
- `CITATION.cff` and a "Citing Tack" section in the README, so GitHub offers
  a citation for the repository.

### Changed

- **Breaking:** `vtk_to_dataset` of a grid with polyhedra gives an
  `UnstructuredTopology` with the polyhedra beside the shaped cells, not a
  `PolyhedralTopology`. `polyhedral="all"` reads every cell as a polyhedron as
  before; the VTK algorithm wrappers do so for grids with
  polyhedra, so their filters keep their inputs.
- **Breaking:** `vtk_to_dataset` of a grid or `vtkPolyData` with polygons
  (`VTK_POLYGON`, or polygons of five points or more) gives an
  `UnstructuredTopology` with the polygons beside the triangles and quads (a
  polygon of three or four points read as a triangle or quad, as a
  `vtkPolyData`'s is), not a `PolygonalTopology`, so the reader changes once, in
  this release, for both.
  `polyhedral="all"` reads every cell as a polygon as before.
- **Breaking:** the `tack-vis` package is `tack-dataset`, and is on PyPI beside
  `tack-core`, released with it at one version: `pip install tack-dataset`.
  Imports are unchanged (`tack.dataset`, `tack.interop`). `tack-vis` was never
  on PyPI; an install from the repository names the new package and its
  directory (`#subdirectory=packages/tack-dataset`).
- `tack.arrays.Permutation(ids, base)` refuses ids that are not integers (or
  are vectors), with a `TypeError` naming the argument order: given the other
  way round, a base's floats were used as ids and read past the end (#376).
  The other implicit arrays refuse a float where a size, start, stride,
  offset, component or image size is meant, rather than truncating it with
  `int()`; NumPy integers serve as Python's do.
- `integrate` no longer extracts the cells that are not hidden or refined
  before summing: `owned_values` already leaves hidden, refined and duplicate
  cells out, so the sums are the same, bit for bit, without the copy and with
  the dataset's cell geometry kept (#404).
- `tack.communication.Routing` tests each point only against the boxes of its
  cell on a grid over the blocks' boxes, where it tested every point against
  every box on the host, and groups the points it sends by destination in one
  sort. The destinations and the order of what arrives are the same. A probe
  of 2M points over 64 pieces in one process (CPU, M1 Max) took 3.09 s, 2.6 s
  of it in the box tests; it takes 0.71 s. An AMR hierarchy is probed through
  it too: VTK's Enzo test hierarchy, 0.68 s to 0.43 s (#358).
- `clip`, `extract_surface`, `extract_edges`, `triangulate`, `feature_edges` and
  `glyphs` leave hidden and refined cells out in place, where they extracted
  the other cells first: a copy of every box below an AMR hierarchy's finest
  level, its positions stored, its fields copied, and its topology's faces or
  edges derived again on every call. The output is the extracted cells', the
  same cells and points; `extract_edges` and `triangulate` keep the input's
  points, as their docstrings have it. `clip`'s polyhedra and subdivided
  fields, `extract_surface` of order-2 fields, a 2D mesh or polyhedra, its
  pieces, `extract_edges` of an `L2` geometry, and `feature_edges` and
  `glyphs` of polygons or polyhedra still take the cells left (#405).
- `surface_normals` keeps hidden and refined cells, marked, as its output is on
  the input's cells: each has a zero normal, adds nothing at its points and
  joins no region for the winding. The other cells' normals and winding, and
  the normals at the points they use, are what extracting them gave, to the
  bit; before, the masked cells were dropped from the output (#405).
- `extract_surface` keeps the boundary it finds from a mesh's derived faces (a
  structured grid's, or an unstructured mesh's once its faces are derived) with
  the topology, as it keeps the one it finds from the cells alone, so a repeated
  call on the same mesh gives the same surface geometry and its normals are
  computed once.
- `vtk_to_dataset` reads AhmedML's 21.5M cells (`orient=True`,
  `merge_points=True`) in 2.4-2.6 s, from 9.1, at a peak of 13.4 GB, from 17.1:
  points of equal coordinates
  are merged by sorting their bits (no locator and no atomics; `merge_points`
  with no tolerance too, the same sets and numbering), the merge's gathers of
  point data and connectivity, the inside-out check of polyhedra and the
  screen for collapsed hexahedra are Tack kernels over VTK's arrays where they
  lie, not NumPy on one thread.
- Polyhedra's faces are matched by Tack kernels (each face keyed, radix sorted
  and compared point for point), 0.12 s for AhmedML's 4.5M polyhedral faces
  against 0.75 in NumPy; reading, `from_cell_faces`, `merge_points`,
  `ghost_cells` and `merge_pieces` of polyhedra all match faces this way.
- A field is copied from VTK once, not twice (no NumPy copy first when its
  type is kept), and a merged read takes over the point data the merge made
  rather than copying it again: AhmedML's 14 fields convert in under 0.15 s,
  from 0.36, and the read's peak is 1.9 GB lower.
- Reading a grid makes no copies it does not need: VTK's 64-bit offsets are
  not copied into 64 bits again, cells are not chosen through an index array
  when all are, inside-out cells are turned in a 32-bit copy of the
  connectivity (as the topology keeps it) rather than a 64-bit one, and points
  with no origin to subtract are copied once into the dataset's type rather
  than first into doubles. AhmedML's 21.5M cells convert in 5.3-5.7 s, from
  6.7-6.9, on jura; the dataset is the same bit for bit.
- Copying NumPy data into CPU arrays (`tack.array`, `tack.copyto`, a dataset's
  conversion from VTK) is done by up to eight threads for arrays of 32 MiB and
  more, and a conversion `same_kind` casting allows (64-bit ids into 32, f64
  into f32) happens in that copy rather than in a converted copy made first.
  On jura a GB copies at about 13 GB/s, from 3.5-5, and AhmedML's 21.5M cells
  convert in 4.1-4.2 s, from 5.3-5.7. `TACK_CPU_THREADS` bounds the copy's
  threads too.
- `to_device` from the CPU to a GPU copies an array's memory straight to the
  device, not first into a new NumPy array: AhmedML's dataset (about 3 GB)
  moves to CUDA in 0.6-0.8 s, from 1.6-1.9 (jura).
- `vtk_to_dataset` with CUDA, HIP or Level Zero the default device converts an
  unstructured grid of linear shapes and polyhedra there: VTK's arrays go to the
  device once, and the merge of equal points, the screen and repair of inside-out
  cells and the building and matching of polyhedra's faces run on it, with the same dataset as
  the host conversion bit for bit. AhmedML's 21.5M cells (`orient=True`,
  `merge_points=True`) reach CUDA in 2.1 s from a fresh process, against 6.7 s
  converting on the host and copying (12.8 before this release's other changes),
  at a host peak of 6.1 GB, from 12.4 (jura). The CPU and Metal convert on the
  host as before; what the device path does not do falls back to it.
- `tack.arange` of integers (i32 or i64, 65,536 values or more) is filled by a
  kernel where the array lives, not made by NumPy on the host and copied: 22M
  ids on CUDA in under a millisecond, from about 0.1 s, and on the CPU in
  parallel. Its values and type are NumPy's as before; floats keep NumPy's way.
- Faster analysis of large meshes, measured on AhmedML's 21.5M cells (warm,
  CPU; Metal faster again):
  - `integrate` of point and cell data is a weighted sum of their values,
    the weights (each point's shape function's integral, each cell's measure)
    made once for every field: 14 fields in 0.32 s, from 13.6. Quadrature that
    remains (higher orders) takes the fewest Gauss points exact for each shape,
    8 on a hexahedron rather than 64.
  - Point gradients: a straight hexahedron's corner Jacobians are its edges,
    and a 3-vector's (a velocity's) take one Jacobian inverse a corner for all
    three components: 0.47 s from 1.0 for a scalar, 0.9 s from 2.9 for
    `flow_quantities`.
  - `cell_quality` computes only the measures asked for, and a straight cell's
    corner edges from its points: the scaled Jacobian in 0.23 s, from 1.0.
  - `connected_components` and `surface_normals`' orientation set their
    "changed" flag once a pass, not by an atomic from every thread: 0.17 s
    from 0.96 for 10.7M cells (4.2 s the first time).
  - `clip` of polyhedra beside shapes skips polyhedra with nothing to keep:
    0.17 s from 0.30. The input's point and cell ids it carries through are
    counting arrays, not ranges made on the host and copied to the device:
    on CUDA 0.10 s from 0.33 (jura), on the CPU 0.83 from 1.07.
  - Deriving faces and edges: the bucket sort's scatter moves each key beside
    its index (`buckets.sorted_key_order`), so the sort and the runs read a
    bucket's keys together rather than at random, and the edges of polyhedra
    beside shapes go into arrays of their own rather than one split by copies:
    edges 0.81 s from 1.47, faces 0.93 from 1.06, the first time they are
    needed.
  - Corner gradients of straight hexahedra take the Jacobian's inverse
    transpose from its columns' cross products: a scalar's point gradient
    0.35 s from 0.40.
  - `integrate`'s measure is summed as its fields are, by chunks in f64 on the
    device, rather than every owned cell's measure copied to the host: on CUDA
    0.06 s from 0.17 for AhmedML (jura). A device without f64 sums it on the
    host as before.
  - A pure number's unit (`"dimensionless"`, `"1"`), which filters give
    their results (`cell_quality`, `surface_normals`, `voxelize`), is
    answered without unyt: a program that gives no unit no longer imports
    unyt and sympy at its first such filter, half a second
    (`cell_quality`'s first call on AhmedML 0.58 s to 0.25).
  - A mixed mesh's faces are matched by `_derive_bucketed`'s counting sort
    of the records themselves (each (cell, face) and each polyhedral face a
    shaped cell may share placed under its lowest point), not by a sort of
    keys whose runs were read through the permutation: the same faces, array
    for array. AhmedML's first `faces()` 1.19 s to 1.03, its memory
    6.7 GB to 2.0; crowded buckets keep the sorted path.
- Point gradients at bad corners of solid cells stay bounded, which changes
  point gradients on any mesh with such corners, not only on polyhedra. A cell
  folded over (a corner's scaled Jacobian below -1e-3) gives every corner its
  gradient as a polyhedron's, Green-Gauss over its faces, rather than inverting
  its map there, unless its signed volume is under a tenth of its parts'
  absolute volumes, where that grows without bound too: then its unfolded
  corners keep their own gradients and the folded ones are left out. A corner
  flat but for rounding (within 1e-3 of 0) is left out of the point's average,
  as an exactly flat one was; a point no other cell gives a gradient (a mesh's
  corner) takes the cell's Green-Gauss gradient instead of NaN. On AhmedML, whose 5,493
  tangled and nearly flat hexahedra gave point gradients to 2e9, the largest is
  1.7e3 (132 read as all polyhedra), median agreement 1e-4.
- A contour or slice of high-order data finds its exact crossings about three
  times faster. Along a sub-edge, an `H1` or `L2` field is a polynomial of known
  degree, so each crossing samples the field at that many Chebyshev points once
  and runs its root steps on their interpolant, the same polynomial, rather
  than evaluating the field at every step. The roots are the same to rounding.
  A field of another space, or of a degree above 8 along the sub-edge, is
  evaluated at every step as before. On 265k order-4 DG hexahedra the root
  finding went from 1.14 to 0.37 s for 3.4M crossings.
- A high-order `contour` refines only the fields it carries (`fields=`) and
  the one it cuts, not every field of the dataset.
- `integrate` integrates a field in a tensor basis (scalar or vector) on
  hexahedra and voxels by sum factorization: the cell's values contracted
  with the 1D basis one axis at a time, so a quadrature point costs as many
  multiply-adds as the basis has nodes along an axis rather than all of the
  cell's. On a curved geometry in a tensor basis the measure element is
  computed the same way: the cell's node positions read once and contracted
  with the 1D basis and its derivative, rather than every node read at every
  point. An order-4 DG field on 265k order-2 hexahedra: 1.02 s to 0.045 s a
  step for a scalar, 1.01 s to 0.064 s for a 3-vector; on Metal 0.12 s to
  0.037 s. Other cells and geometries are evaluated a point at a time as
  before.
- `Advection`, `Pathlines` and `Streaklines` integrate two steps on one mesh
  in one launch of the advection kernel `advect` and `streamlines` use, with
  the velocity blended in time between the steps, on the steps' device. On
  the host they probed both steps' meshes at every stage, about ten probes a
  substep. One mesh is the same topology, or a new one of the same arrays and
  positions, as a reader gives each step. On a 64 x 64 x 32 grid on the CPU,
  a step takes 1.4-1.9 ms with 100 particles (14-52 ms before) and 3.6-12 ms
  with 10,000 (13-121 ms before), the slower cases with ten substeps. The
  paths are the host's: a particle whose step would leave the mesh stops
  where it was, and one reaching the step's time pauses there. Steps on
  different meshes, and pieces, are still integrated on the host (#311).
- `Advection`, `Pathlines` and `Streaklines` over pieces on one mesh (as a
  reader gives each step) run each piece's advection kernel on the particles
  its own cells hold, whatever their rank, with the velocity blended in time,
  and send them back to their rank. A step that would leave its piece, or
  reach one of its ghost cells (whose copy of the velocity may not match the
  owner's), is taken on the host, which probes every piece once a stage for
  both steps' velocities (twice when the velocity moves between the cells and
  the points): the piece it ends in goes on, or the particle has left the
  mesh and stops where it was, as before. The paths are the host's. On a
  64 x 64 x 32 grid in eight pieces on the CPU, a step takes 75-99 ms with
  100 particles (126-1121 ms on the host) and 167-222 ms with 10,000
  (183-1769 ms), the slower cases with ten substeps. Steps
  with hidden or refined cells (`Ghosts.MASKED_CELLS`) are integrated on the
  host, since the kernel would search those cells (#311).
- CUDA kernels are compiled by NVRTC to the device's own code (CUBIN) where NVRTC
  knows its architecture, and the disk cache keeps that, not PTX: a process that
  finds its kernels in the cache loads them without the driver compiling them.
  The AhmedML sweep's 313 kernels from a warm Tack cache and a cold driver cache
  (CI, a fresh node, a container) in 2.1 s, from 10.6 (jura); a cold compile
  costs the same, NVRTC doing the work the driver did. A device NVRTC does not
  know still gets PTX.
- Cold compiles verify the IR twice, after lowering and before code
  generation, rather than at every pass. The final check repeats every
  earlier one but the GPU packing's, so a pass that breaks an invariant
  still stops before code generation. The stages between run in debug mode
  or with `TACK_VERIFY_ALL` set, as the test suite sets it, and then name the
  pass; the packing's own check, on the parameters alone, runs always. On AhmedML's analysis sweep (244 kernels, cold, CPU) verification went
  from 2.6 s to 1.1 s, and compiling from 15.5 s to 13.8 s (#322).
- Cold compiles are faster in Tack's own passes, with the generated code
  unchanged: lowering learns each inlined function's source once, the
  template rewrite each method's names once, the launch bounds without
  walking the body, and copy propagation is one walk that copies only what it
  changes. AhmedML's analysis sweep (244 kernels, cold, CPU) compiles in
  11.8 s, from 15.5 (#322).
- An `if` or conditional expression whose condition integer and Boolean
  constants decide (a device class's constants, `tack.constant`s,
  literals; comparisons, `not`, `&`, `|`, `^`, `and`, `or`) is resolved
  while lowering: only the arm it selects is lowered, as C++'s
  `if constexpr`. The condition is still evaluated and typed as before
  (its operands' bounds checks in debug mode, its literals' ranges and
  types). The other arm's source is still validated, but its
  device functions are not inlined, the workgroup primitives and atomics in
  it are not required, a name bound only there is unbound (the error names
  the condition), and a variable assigned in both arms has the arm taken's
  type rather than the join of the two. Half of the
  streamlines kernel's IR on AhmedML was such arms: its cold compile went
  from 1.9 s to 1.3 s, and the analysis sweep's from 11.8 s to 10.8 s.
- Generating GPU source is faster, the source unchanged: renaming a kernel's
  bindings encodes each name where it meets it and copies nodes without
  `copy.copy`'s generic protocol (CUDA, HIP, Level Zero and Metal), and the
  MSL generator finds stores in sequential loops in one walk and checks
  workgroup participation only for kernels with collectives. MSL for the
  301 kernels of AhmedML's sweep: 0.54 s from 0.86.
- A CPU kernel's wrapper for the thread pool is compiled in the kernel's own
  module and stored with it in the disk cache, rather than JIT'd as a module
  of its own at the kernel's first fan-out in every process (2-3 ms each,
  about 0.7 s over AhmedML's sweep). First calls with a warm cache: slice
  0.33 s from 0.43, clip 0.30 from 0.42; warm calls unchanged.
- `CellLocator` of an image (`UniformCoordinates`) or a rectilinear grid
  (`CartesianProduct`) builds nothing and finds a point's cell by arithmetic:
  its candidates from its index coordinates, or a binary search of each axis,
  each tested and ranked as the bins' candidates are, so `probe`, `advect`,
  `streamlines`, `voxelize` and resampling give the same cells, coordinates
  and values bit for bit. At 1M points on a 256^3 image (CPU, M1 Max) a warm
  `find` takes 17 ms against 113 ms, and the bins' 0.4 to 1 s build is gone.
  `streamlines` there starts 0.4 to 0.7 s sooner, with no bins to build, and
  `neighbors=True` changes nothing, as the search is as cheap as the walk.
  `levels=1` or `levels=2` still bins the cells; `levels` now defaults to
  `None` (#371).
- Locating a point in a polyhedron is cheaper: its sub-tetrahedra are first
  tested only for holding the point, and the one nearest it is sought only where
  none does and the caller can use it. A particle's check of the cell it was
  last in never can, and the search of a locator's bins stops seeking it once a
  cell holds the point. Results are unchanged, bit for bit. Streamlines on a
  4M-cell mesh of polyhedra take 113 ns a path point on the CPU (171 before) and
  about 260 on Metal (320); with every tenth cell of a hexahedral mesh a
  polyhedron, 98 (103) and 163 (186) (#451).
- `probe`, `advect`, `streamlines`, `voxelize` and temporal advection leave
  hidden and refined cells out in the cell search itself, where they used to
  extract the other cells into an unstructured copy (`ghosts.visible`) and
  build that copy a cell locator on every call -- every AMR box below the
  finest level did. The answers are the same, bit for bit; the dataset keeps
  its topology, its cached locator and, for an image or a rectilinear grid,
  the arithmetic search. `CellLocator.find` and its search take a query's
  marks (`hidden=data.ghosts.cells`), so one locator serves datasets of any
  marks, and a locator given to `probe`, `advect` or `streamlines` is taken on
  data with hidden cells instead of refused. A repeated probe of a 128^3
  image with a tenth of its cells refined (1M points, CPU, M1 Max) took about
  190 ms and 0.30 GB; it takes 31 ms and 0.05 GB (#402).
- `advect` and `streamlines` over a `PartitionedDataSet` take the velocity as an
  object whose `on(piece)` gives each piece's field (a field expression), as the
  reductions do, resolved once a piece.
- `contour` of a field named by its points keeps each triangle corner's point
  name alone (8 bytes), and each triangle's cell and level once, and computes
  each point's position, ends and weight once from its name after the merge: it
  carried them with every corner (40 bytes). The output is the same bits. On 5M
  tetrahedra (CPU) the peak fell from 32 to 23 MiB at one value (VTK: 28) and
  from 248 to 142 MiB at ten.
- `contour` of a structured grid of solid cells -- an image, a rectilinear or a
  curvilinear grid -- with a point field goes by flying edges, as VTK's
  `vtkFlyingEdges3D`: crossings counted along the grid's rows, numbered by a
  scan and written once, with no per-corner arrays and no sort. The triangles,
  points and carried values are the general path's, bit for bit, up to their
  order. On an 11M-cell image at ten values (CPU, M1 Max) the peak above the
  input fell from 2.24 to 0.32 GB and the time from 259 to 219 ms; on an
  80M-cell image at two values, from 1.32 to 0.30 GB and 346 to 263 ms (#316).
  Hidden and refined cells (an AMR box's) are left out in place: before, the
  rest were extracted into unstructured cells first. A 2D structured grid's
  contour lines go by flying edges too, the same lines as the general path,
  their orientation included: on a 4096^2 image at ten values the peak above
  the input fell from 14.1 to 0.18 GB, at one value from 2.01 to 0.02 GB and
  from 53 to 33 ms.
- `slice` of an image or a rectilinear grid by a `Plane` (`slice_plane`) goes
  by a plane cutter, as VTK's `vtkFlyingEdgesPlaneCutter`: flying edges over
  each row's stretch near the plane, found from the plane's equation, the
  distance computed where it is read. Only the cells near the plane are
  visited and nothing is stored for the others; the output is the general
  path's, bit for bit, up to its order. A plane through a 432^3 image (80M
  cells, CPU, M1 Max) took 177 ms and 0.71 GB above the input; it takes 14 ms
  and 0.03 GB. A curvilinear grid's planes visit every row, the distance still
  computed where read (a 256^3 grid: 47 to 7 ms), and hidden and refined cells
  are left out in place (an image of 256^3 with a tenth refined: 116 ms and
  1.49 GB to 12 ms and 0.01 GB).
- `clip` numbers the input points its cells keep through a map of one entry per
  input point, and sorts only the crossings on cut edges, as VTK's
  `vtkTableBasedClipDataSet` does: it made a record for every kept corner and
  sorted them all. The output is the same bits. On 5M cells (CPU) its peak fell
  from 364 to 256 MiB on tetrahedra and from 574 to 315 MiB on hexahedra, and a
  warm clip from 43 to 30 ms and from 61 to 54 ms.
- `clip` of polyhedra (a polyhedral topology, or polyhedra beside shapes) numbers
  the input points its clipped faces keep through a map of one entry per input
  point, and sorts only the crossings, as the shapes' clip now does: it named
  every kept face point and sorted them all. The output is the same bits; where
  it keeps most of the mesh, its peak fell from 3.8 to 4.5 times its output to
  2.5 to 3.4.
- `clip` counts and writes its cells in batches, as VTK's `vtkBatch` does: a mesh
  of one shape keeps nothing per cell (a batch is a thread's 256 cells, or with
  workgroups a workgroup's), and a mesh of several shapes, or a structured one,
  keeps 15 bytes a cell where it kept 40 (each cell's counts and starts of five
  kinds). The output is the same bits. On 5M cells (CPU) the counted peak fell
  from 256 to 80 MiB on tetrahedra and from 315 to 194 MiB on hexahedra, below
  VTK's 111 and 210, and a warm clip from 30 to 15 ms and from 54 to 42 ms.
- CUDA, HIP and Level Zero no longer clear every new array, which nothing
  promised (`tack.empty`'s contents are unspecified on every backend): each
  temporary was written once more than needed and `tack.zeros` cleared twice.
  Code that read an array before writing it, and worked on those GPUs by
  reading zeros, now reads whatever the allocator left (#386).
- On Metal an array dropped while launches that use it are queued gives its
  buffer back to the pool at once, for a later array to take in queue order,
  as CUDA's and HIP's stream-ordered pools do; it used to wait for the
  launches' command buffer to complete, so a 5M-hexahedra clip still held its
  19 MiB point map while it allocated its output (#483).
- `vtk_to_dataset(amr, copy=False)` of a `vtkOverlappingAMR` whose blocks' arrays
  lie end to end in memory -- a field read into one array, each block a view of
  it, as `dataset_to_vtk(amr, copy=False)` and a NumPy reader lay them out --
  shares each such field as one array, every box's values a view of it, over the
  same memory: the single-array form the AMR algorithms take as it is, with no
  copy. It is found from each block's address (about 1 us a block); a field
  whose blocks do not abut is shared box by box as before.
- An AMR hierarchy keeps its values in one array per device, levels in order
  and each box's a view of it (`array[i:j]`): the marks `AMRDataSet` makes, the
  fields `vtk_to_dataset` copies from a `vtkOverlappingAMR` and
  `amr_gaussian_pulse` makes (`tack.dataset.amr.in_device_buffers`), and the
  grown boxes `ghost_cells` makes. Writes through a box land in that array. `vtk_to_dataset(..., copy=False)`
  still shares VTK's arrays box by box.
- Many views of one array's consecutive rows are made in one pass
  (`Array._row_views`, private: the view class and the root's fields worked out
  once), as an AMR hierarchy's boxes' fields and marks are: 2.2 us a view
  against 2.7 by slicing on the CPU.
- The field expressions developed as the `tack-expr` package are `tack.expr`,
  in tack-dataset.
- `tack.algorithms.histogram` on the CPU counts each block of elements into a
  row of its own and sums the rows, instead of one atomic per element on one
  set of bins, which every worker contended for: about 6x faster on 8 cores of
  an M1 Max (256³ f32 values, 256 bins: 16.5 to 2.5 ms; VTK's
  `vtkImageHistogram` takes 6.9 ms). Counts are unchanged; GPUs still use
  atomics.

### Deprecated

- `vtk_to_dataset(..., polyhedral="split")` (#307, #337), to be removed in
  0.9: the default reading holds polyhedra beside the shaped cells in one
  topology, without the slivers between the two pieces' surfaces where a
  hexahedron and a polyhedron share a face that is not planar.
- `vtk_to_dataset(..., polyhedral=True)` and `polyhedral=False`, to be removed
  in 0.9: `polyhedral="all"` and the default (`None`) say the same, now that
  the option takes `"split"` too. Anything else is refused.
- `import tack_expr`: use `import tack.expr`. The old name imports `tack.expr`
  with a `TackDeprecationWarning` until 0.9.

### Fixed

- Tack's VTK filters (`tack.interop.vtk.algorithms`) run on an image given a
  device without f64 (Metal): VTK keeps an image's origin and spacing in
  doubles, so its geometry came in as f64 and the move to the device failed.
  There the geometry is now taken in f32, relative to the origin an f32
  conversion takes, so an image far from zero keeps its precision.
- Restore the Warp N-body example copyright date and full notice, include
  its upstream license verbatim, and retain Taichi example credits with
  pinned source provenance.
- Over MPI, an algorithm over pieces that refuses its pieces now raises on
  every rank. Before, only the ranks whose pieces failed the check raised, and
  the rest (ranks holding no pieces among them) waited forever in the next
  collective call. Affected: a missing field, or one of the wrong kind, width
  or space, a geometry or cells an algorithm does not take, pieces already
  ghosted. The checks of `advect`, `streamlines`, `probe`, `deposit`,
  `ghost_cells`, `update_ghosts`, `ghost_points`, `merge_pieces`,
  `extract_surface`, `connected_components`, `generate_global_ids`,
  `halo_catalog`, `statistics`, `entropy`, `integrate`, `voxel_downsample`,
  temporal advection, and the AMR hierarchy's `ghost_cells`, `update_ghosts`,
  `average_down` and constructor now run before the first collective, and
  every rank learns their outcome in a gather the algorithm already makes, or
  one more. The rank that found the error raises it; the others raise one of
  the same kind and message, with a note naming that rank (#364).
- The CPU backend keeps a kernel serial once threading it lost to
  contention (every thread on one atomic counter) unless a later threaded
  run is faster by the wall clock too. On a busy host its threads took
  turns, each meeting less contention, so their own rates said threading
  had won when it had not, and the kernel threaded again for a while.
- `tetrahedralize` of a structured grid with hidden or refined cells splits its
  other hexahedra in 5, alternating by parity, as without them; it extracted
  the other cells first, into unstructured hexahedra it split in 6, so every
  AMR box below the finest level split unlike the finest ones. Hidden and
  refined cells make no tetrahedra, left out in place, and the points stay
  all of the input's, as the docstring has it (#403).
- `probe`, `integrate`, `merge_pieces` and `ghost_cells` over a
  `PartitionedDataSet` compare their pieces' fields before combining them: the
  same names and element types on every piece and rank, one unit each (and one
  geometry unit for `integrate`'s measure). They took the first piece's as
  everyone's: a probe of pieces with different fields failed after its points
  were sent (over MPI, the other ranks waited forever), and values in metres
  and centimetres were summed or merged labelled metres. A mismatch is refused
  on every rank, before any exchange, as `units.common` refuses mixed units
  elsewhere; a field whose unit one piece leaves unknown comes out unknown
  (#411, found by a code review).
- Integers at the 64-bit edges keep their values (#412, found by a code
  review): an implicit array's integer operand is typed from its least and
  greatest values (`abs` of the i64 minimum wrapped, so it came out 0 in i32,
  and a u64 value past 2**63 came out negative in i64); `tack.arange` of
  integers is made in an integer type -- u64 for a range past i64 without a
  `dtype` -- where NumPy's rounded it through float64 (2**63 and 2**63 + 1 one
  value), and refuses ends no type holds; `CountingArray` computes in its
  declared type on the host and in kernels (a u64 start past 2**63 overflowed
  `numpy()` and mixed signed and unsigned in a kernel); and
  `from_dlpack(capsule, copy=True)` copies a raw capsule instead of failing.
- `extract_surface` of a mesh whose faces had not been derived gave a curved
  geometry (`H1` above order 1) a straight surface when no field was above
  order 1: tetrahedra lost their order-2 geometry, unless an earlier filter had
  derived the faces (#421).
- An f64 kernel could compute part of an expression in f32: the join of the
  locals' types gave up after eight rounds, passing a widened type one copy a
  round, so the last copies of a long chain (the temporaries of inlined
  functions, a value of literals alone passed through several of them) kept
  stale f32 types and their f64 values were truncated through them. A round
  now passes a widened type on at once, the join runs until it settles, and
  not settling is an internal error. Among Tack's own kernels, locating points
  in curved cells (`probe`, advection) computed parametric points in f32 in f64
  data (#427).
- Probing (and advecting through) a field above order 1 on a mesh of several
  cell shapes read each cell's value first through the view standing in for
  tetrahedra, at the cell's index in its own shape's group, past the end of
  that view's group when it was smaller (9 hexahedra read at index 32): the
  value was discarded, but the read was out of bounds, a bus error on a large
  enough mesh. Each cell is now read through its own shape's view only.
- Hiding cells by their hidden points (`hidden_by_points`, which
  `vtk_to_dataset` calls) compiles for polyhedra beside shaped cells.
- `Set.from_sides` takes polyhedra beside shapes; it read a `cell_offsets`
  a mixed topology does not have.
- `connected_components` over pieces of polyhedra (a `PolyhedralTopology`)
  finds their boundary points; it read face rows they do not have.
- `extract_surface` of a mesh whose order-2 geometry or field is numbered by an
  element-to-DOF table (`H1(order=2, dofs=...)`, as MFEM and VTK's cell grids store
  them) gathered the surface's values as if numbered by entity: wrong values, or a
  read past the end of the array (a crash on a large mesh). Such a field is renumbered
  first.
- `clip` of an `L2` field of order 0 or 1, or of orders 0 and 1 per cell, was
  refused ("clip takes point data"); it clips through subdivision, as higher
  orders do.
- With orders 0 and 1 per cell: `integrate` raised a `TypeError`, and the cuts
  of a curved mesh (`contour`, `clip`, `threshold`) lost the field in
  subdivision (`KeyError`) (#423).
- CUDA: an exportable array (`tack.empty(..., exportable=True)`, or the copy
  `export_memory` makes of any other) dropped while a launch, fill or copy on it
  was still queued faulted the context (`CUDA_ERROR_ILLEGAL_ADDRESS`); its
  memory is now released once Tack's stream is idle. And the first
  `export_memory` of an array a whole number of granules long handed out its
  handle while the copy into exportable memory could still be running; it now
  waits for it (#386).
- `clip` through mesh points oblique to the cells (a plane through a node, not
  along a layer of faces) cuts each edge from such a point at the point itself
  (#309). Before, the case tables named that crossing by its edge, as VTK's
  `vtkTableBasedClipDataSet` does: a point on top of the corner, pieces of no
  volume (some inside out) around it, and cells naming a place twice once
  `merge_points` merged them. Pieces that collapse to no volume are now dropped
  and the others become the shape they are (a tetrahedron, pyramid, wedge or
  triangle); a hexahedral piece that loses an edge is no shape and stays a
  hexahedron with that corner named twice, as VTK writes a collapsed
  hexahedron. The records for every case and set of corners at the value
  are generated (`packages/tack-dataset/tools/make_clip_snap_tables.py`).
- `clip` through a plane of mesh points keeps whole cells on one side and
  drops those on the other. Before, round-off in the nodes (a symmetry plane's,
  placed 1e-16 to either side of it by `cos(pi/2)`) had the case tables cut
  cells through a corner a hair on the dropped side: pieces of no volume, a
  diagonal split of the cell, and points twice, as VTK's
  `vtkTableBasedClipDataSet` makes them. A corner within a millionth of its
  cell's span of the value (1e-12 for f64 values) is now at the value (above it on either side, so the
  two sides of a clip fill each cell between them), the crossings on its edges
  are the corner itself, and a cell that only touches the value from the dropped
  side is dropped, as the polyhedral clip already did. The higher-order clip's
  cut cells, clipped this way, follow.
- A kernel whose arguments would pass the device's limit on their total size
  (2 KB on Level Zero's Intel GPUs, 4 KB on CUDA and HIP) reads its arrays'
  addresses from one table instead of taking each as an argument, so a
  kernel over many arrays builds on every GPU backend (#474).
- An array held by more than one device-class object (or by one object under
  two names) is one kernel parameter. Objects over the same space hold the
  same arrays, so tack.expr's divergence of a tensor on a quadratic grid
  passed 289 pointers, past Level Zero's 2 KB of kernel arguments; it now
  passes 35 (#474).
- A call that compiled a new variant kept its arrays until Python's next
  cycle collection: the IR traversals' recursive closures (`transform_ir`,
  `substitute_ir`) formed a reference cycle holding variant resolution's
  rewrite, and through it the call's arrays. They are now given back when
  dropped; a hexahedra contour at 5M cells peaked 14 MiB lower on the CPU
  (#318).
- The bucket sort under contour, slice and the point merges (`bucket_order`,
  `sorted_key_order`) reuses its counts as the scatter's fill, one array as
  long as the buckets fewer: 19 MiB less for a hexahedra contour or slice at
  5M points on CUDA, HIP and Level Zero (#318).
- On Warp a call that compiled a new kernel kept its arrays until Python's next
  cycle collection: Warp's `wp.func` and `wp.func_native` keep their own frame
  in a cycle, whose callers' frames reached the call. The Warp backend defines
  a generated module in a thread of its own, whose frames reach nothing of the
  caller's (#318).
- tack.expr keeps a field's unit through a component written `v_X` (as through `v[0]`), and
  gives the coordinates (`coords`, `coordsX`, `coords[0]`) the dataset's unit; both came out
  unknown unless something else in the expression had a unit.
- A negative `tack.constant` negated in a kernel (`-LOWEST`, with
  `LOWEST = tack.constant(-3.0e38)`) compiles on the GPU backends: their
  generators wrote `--3e+38f`, a decrement of a literal, which Metal's
  compiler (and any C compiler) refuses. The CPU was not affected.
- A NaN or infinite float constant in a kernel (`tack.constant(math.nan)`,
  `tack.constant(-math.inf, tack.f64)`) compiles on the GPU backends and Warp:
  the C-family generators wrote `nanf` and `inff` (and Warp's `nan`, `inf`),
  names no dialect declares. They now spell the value's bits, reinterpreted as
  each dialect does (`__int_as_float` on CUDA and HIP, `as_float` on OpenCL,
  `as_type<float>` on Metal, `wp.nan` / `wp.inf` on Warp). The CPU was not
  affected.
- `faces()` reads a cell face that names a corner twice in a row (the collapsed
  quadrilateral of a hexahedron, as `clip` writes it) as the polygon of its distinct
  corners. It is one face with the triangle of the neighbouring cell, so
  `extract_surface` and `boundary()` no longer show it as a boundary face. A face
  collapsed to an edge or a point is degenerate and is never a boundary face
  (#479, #481).
- The side of such a face has 8 added to its `side_orientation`, so the values now
  run from 0 to 15. `face_position` sends each repeated corner of the cell's face to
  the row's one point, so `traces` and the order 1 spaces read a collapsed cell's
  faces as its neighbour's (#479, #481).
- `H1`, `HDiv` and `HCurl` above order 1 refuse a mesh with such a face
  (`NotImplementedError`): the face is a triangle in the face table, whose values
  those layouts place as a quadrilateral's (#479, #481).
- An AMR hierarchy's boxes cost less again: `vtk_to_dataset` of a
  `vtkOverlappingAMR` makes each image box's topology, coordinates, fields and
  marks without their constructors' checks (as `ghost_cells` makes its grown
  boxes and the `AMRDataSet` constructor its marks), interns a space without
  parameters by a key worked out once, and reads VTK's information keys
  through the key's own `Has`/`Get` (3 us a call to `vtkInformation`'s). On
  AMR-Wind's five levels (15,598 boxes, CPU), `vtk_to_dataset(copy=False)` of
  the hierarchy a NumPy reader makes went from 1.65 to 0.90 s, copying VTK's
  reader's from 1.9 to 1.25 s, and `ghost_cells` from 2.2 to 2.0 s, the boxes
  the same.
- Making an AMR hierarchy's boxes costs less a box: `vtk_to_dataset` of a
  `vtkOverlappingAMR` and `ghost_cells` of an `AMRDataSet` assemble each box
  from the parts they just made, without the `DataSet` constructor's checks of
  each (about 12 us a box), and every dataset, field and image is cheaper to
  make (a unit's spelling kept rather than printed by unyt each time, origins
  and image parameters of plain numbers read without NumPy, one identity
  matrix for every unoriented image). On AMR-Wind's five levels (15,598 boxes,
  CPU) `vtk_to_dataset` went from 2.1 to 1.9 s and `ghost_cells` from 2.8 to
  2.2 s, the boxes the same.
- `vtk_to_dataset` of a `vtkOverlappingAMR` copies each box's arrays straight
  into its view of one array a field and a kind of ghost marks, instead of an
  array a box concatenated afterwards; boxes read no direction matrix (AMR
  boxes are axis-aligned), unoriented images share one identity matrix on
  their device instead of storing one each, and a topology's spaces are made
  without a `WeakValueDictionary` a call: on AMR-Wind's five levels (15,598
  boxes, CPU) the conversion went from 4.5 to 2.9 s.
- `statistics` of an AMR hierarchy reduces each level as one array, the
  level's own where its boxes are views of it, instead of box by box: on a
  hierarchy of 2,592 boxes (10.6M cells, CPU) volume-weighted statistics went
  from 0.68 to 0.05 s, plain ones from 0.37 to 0.03 s; on AMR-Wind's 15,598 boxes
  (183M cells), from 5.0 to 0.54 s on the CPU and from 111 to 0.31 s on Metal
  (#314). On a GPU the sums of an f32 array are partial sums of 256 values, each
  compensated, added in f64 on the host, since `Array.sum()` there adds with f32
  partials: a level's volume reduced as one array was 3e-4 off on Metal.
- `ghost_cells`, `update_ghosts` and `average_down` of an AMR hierarchy fill a
  device's boxes in place where they are one stretch of memory, instead of
  concatenating them and copying back, and `average_down` weighs and divides
  a device's cells in one launch each, not three a box: on 2,592 boxes (CPU)
  `average_down` went from 0.58 to 0.37 s.
- `AMRDataSet` makes its marks (`REFINEDCELL`, `REFINEDPOINT`, siblings'
  `DUPLICATEPOINT`) on the device, finding the boxes that meet by binning them
  on the device instead of on the host by a sweep along x, and checks overlaps
  and nesting the same way: on AMR-Wind's five levels (15,598 boxes, CPU) the
  constructor went from 4.0 to 0.8 s, the marks bit for bit the same.
- `ghost_cells` of an `AMRDataSet` makes the grown boxes' marks on the device
  too, one array a device as the constructor's, instead of on the host box by
  box: on AMR-Wind's five levels the marks went from 2.2 to 0.5 s and
  `ghost_cells` from 11.5 to 9.0 s, the marks bit for bit the same.
- `ghost_cells` and `average_down` of an `AMRDataSet` keep their fills' rows
  (targets, sources, weights) on the device, compacted there, instead of
  reading them back and assembling them in NumPy; only sources another device
  or rank holds come to the host, to make the exchange. On AMR-Wind's five
  levels `ghost_cells` went from 9.0 to 5.8 s, the values bit for bit the
  same.
- `ghost_cells` of an `AMRDataSet` places a device's boxes' own values in their
  grown arrays by one launch where they are views of one array (as
  `vtk_to_dataset` makes them), not one launch a box: on AMR-Wind's five
  levels 1.3 to 0.09 s, `ghost_cells` 5.8 to 4.4 s.
- `ghost_cells` of an `AMRDataSet` finds its ghosts' sources a row of a box's
  shell at a time, the siblings meeting the row found once, instead of
  decoding and searching for every entry: on AMR-Wind's five levels the
  kernels went from 2.3 to 0.8 s and `ghost_cells` from 4.4 to 3.0 s, the
  sources the same, entry for entry.
- `dataset_to_vtk(amr, copy=False)` shares an `AMRDataSet`'s memory as it does
  any dataset's: each block's arrays point at the box's own values (views of one
  array a field, at their offsets in it). It copied them, as it did a dict of
  datasets and the collection of levels a hierarchy VTK's AMR cannot hold
  becomes.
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
- `td.merge_pieces` merges a point field and a cell field of one name (keyed
  `(name, space)`, as a VTK dataset's point and cell arrays of one name
  arrive): it raised a `KeyError`, since the fields' messages were keyed by
  the text of the pair.
- `td.extract_surface` over pieces of shapes and polyhedra together matches a
  polyhedron's face of more than four points between pieces: such a face has no
  row in `faces()`, and its points were left out (a shape mismatch in NumPy).
- `contour` of a structured grid by flying edges compiled one of its kernels
  (`_points`) anew for every grid size, since it read its rows' count inside the
  loop, which bakes the length into the code. It takes the count as an argument
  now, so a grid of a new size compiles nothing new.
- On Windows a host copy of 32 MiB or more (on two or more threads) raised
  `AttributeError`: the copy pool registered a fork handler, which Windows
  does not have.
- On Windows an editable install's version was read from its metadata, not its
  `pyproject.toml`: the `file:///C:/...` URL's path does not open there.

## 0.7.0 — 2026-11-06

The headline: Tack's filters run inside VTK. Nearly every `tack.dataset`
filter is a VTK algorithm (`tack.interop.vtk.algorithms`), its
arguments the algorithm's parameters, taking trees of datasets, AMR
hierarchies and pieces over MPI ranks, and running on the device its
`device` names. Datasets cross between VTK and Tack without a copy
(`copy=False`): on the CPU, on Metal, and on CUDA, HIP and Level Zero with a
VTK that holds device arrays. Examples 47-53 are VTK pipelines with Tack's
filters in them, on real Exodus, OpenFOAM and AMR files. Higher orders:
bases of any order on every shape from segments to wedges, Bernstein and
serendipity spaces, `HDiv` and `HCurl` at order 1, curved geometries, and
contour, slice, clip, threshold, advection and integration of them, cut at
the field's roots; VTK's Lagrange, Bezier and quadratic cells, its
`vtkCellGrid` and more of MFEM, both ways, with galleries in the
Visualization Guide. Advection gains an adaptive RK45, a path length, a
terminal speed and a walk through face neighbours; `tack.algorithms` gains
segmented reductions and scans, the same bits on every backend. The
documentation site is rewritten around Tack's four layers, the repository
is now `github.com/Kitware/tack`, and tack-core is on PyPI
(`pip install 'tack-core[cpu]'`), with tack-vis installed from this
repository at the release tag.

Nine changes break code written for 0.6; they lead the Changed section. The
ones most programs meet: `data.fields` is a `Fields` mapping that refuses an
ambiguous name, `project` into `Constant` averages over each cell rather
than its corners, `extract_surface` keeps only the points its faces use, the
VTK algorithms of points, lines and surfaces give `vtkPolyData`, and a
kernel over cells that reads their faces or edges asks for them with
`incidence=`.

Validated on Linux (CPU; CUDA on an RTX 6000 Ada; HIP on two MI210s; Level
Zero on an Intel Max 1100) and macOS (CPU and Metal on an M1 Max), with
debug mode, both id widths of the dataset tests and MPI, against VTK 9.7.1,
VTK master and VTK builds holding CUDA, HIP and Level Zero arrays, together
with tack-examples' ports of production datasets. A targeted round after
the last fixes reran what they touched on every machine, and the disk cache
now settles: a second and third run of the quick tests add no entries.

### Added

- Segmented operations in `tack.algorithms`: `segment_reduce` (sum, min, max, mean),
  `segment_scan` (inclusive and exclusive sums, running min and max),
  `segment_broadcast` and `segment_ids`, over flat values and CSR offsets,
  empty segments kept -- each cell's points, each point's cells, sparse rows.
  A segment of up to 256 elements is one thread's; a longer one goes by
  chunks of 256, a segment over several chunks combined a level up, so one
  enormous segment is a few launches, not one thread's walk. On an M1 Max's
  GPU a 10M-element segment reduces in 4 ms (a thread per segment: 1.2 s), a
  skewed mix of 1M short segments and one of 5M in 3.7 ms (590 ms), and 2.5M
  segments of about 4 in 0.66 ms (0.59). No atomics in the arithmetic, so
  float sums are the same bits on every backend; `ordered=True` sums each
  segment in element order, as `reduce_by_key` does. Empty segments take
  `empty=` (0, NaN for a mean, or the type's extremes for min and max), or
  keep their output with `empty="keep"`; vectors reduce componentwise; debug
  mode checks the offsets.
- `advect(..., neighbors=True)` and `streamlines(..., neighbors=True)`: a stage
  whose particle has left the cell it was last found in tries that cell's face
  neighbours before the locator's bins, taking one, as the last cell is taken,
  only where it holds the point well inside, so the paths are the bins' bit
  for bit. On the CPU, streamlines on the aneurysm (8.7M tetrahedra) took 1.45
  to 2.04x less time (20,000 seeds: 1116 to 546 ms) and on the ONERA M6 (46.9M
  cells) 1.63 to 1.90x (16,384 seeds: 2067 to 1086 ms). About one location in
  seven missed the last cell, and 43-49% (aneurysm) and 78% (M6) of the misses
  were in a face neighbour. The neighbours are a table of six ids a cell
  (`CellLocator.cell_neighbors()`), built from the faces on first use and kept
  with the locator: 0.9 s and 210 MB on the aneurysm, 4.1 s and 1.1 GB on the
  M6, so the walk is off by default. Pyramids, polyhedra and surfaces search
  the bins as before.
- Tack's filters as VTK algorithms, `tack.interop.vtk.algorithms`:
  `VTKPythonAlgorithmBase` subclasses that sit in a VTK pipeline beside VTK's
  own, `(reader >> Contour(field="pressure", value=0.5))()`. `Contour`,
  `SlicePlane`, `Clip`, `Threshold`, `ExtractSurface`, `Tetrahedralize`,
  `SurfaceNormals`, `ConnectedComponents` and `Streamlines` make a dataset;
  `Gradients`, `Elevation` and `CellQuality` add arrays to a shallow copy of
  their input; `GhostCells`, `GenerateGlobalIds` and `MergePieces` take every
  piece of a `vtkPartitionedDataSet` together, and the others run each piece.
  Parameters are properties; an exception is VTK's error and is kept as the
  algorithm's `error`. CPU only for now.
- `vtk_to_dataset(..., copy=False)` and `dataset_to_vtk(..., copy=False)` share
  memory on the CPU instead of copying: points, point and cell data, cell
  types, offsets and connectivity (ids in VTK's width), ghost marks and global
  ids, wherever the values are one contiguous block of the type Tack keeps
  (anything that must change, such as a type, an origin, strips or polyhedra,
  is copied). Shared VTK arrays become read-only Tack arrays that keep VTK's
  alive, and the other way. `dtype=None` keeps each floating-point array in
  its own type. The algorithms convert this way, so a pipeline copies nothing.
- Examples 47-49: a VTK pipeline with Tack's filters in it, from a VTK reader
  to VTK rendering; pieces of a `vtkPartitionedDataSet` through ghost cells,
  contours and `MergePieces`; streamlines.
- `integrator="rk45"` on `advect` and `streamlines`: steps that adapt to the
  flow, as VTK's `vtkStreamTracer` with its RK45 (Cash-Karp, `vtkRungeKutta45`)
  and its rules. `step_size` is the first step; a step whose error estimate
  passes `tolerance` (a distance, 1e-6 by default) is tried again smaller, its
  first stage kept; each step taken proposes the next, between `min_step` and
  `max_step` (a fiftieth of `step_size` and twice it by default, VTK's
  ratios), in either step unit. A particle's step goes with it between a GPU's
  launches (bit for bit with one launch) and from piece to piece. On a swirl
  at VTK's settings, Tack's RK45 takes about half of fixed RK4's points (42-44
  a path, VTK 42) and lies within 2-3e-5 of the path, VTK's within 1-2e-5.
- `max_length` on `advect` and `streamlines`, with any integrator: a path that
  has gone that far stops (`TERMINATE`); in the length unit its last step
  lands on it.
- The VTK comparison harness (`benchmarks/vtk_compare`) times point gradients
  against `vtkGradientFilter`, and the performance page says what its dashes
  are: comparisons not made, not failures (VTK's Viskores filters have no cell
  gradient, volume or centers; the Linux run timed VTK against Tack's CPU
  alone).
- Bases of any order on segments, quads, pixels, hexahedra and voxels
  (`tack.dataset.bases`): `H1(data, order=p, basis=...)` from order 3 and
  `L2(data, order=p, basis=...)` from order 2 (or on Gauss-Legendre nodes from
  order 1), on Gauss-Lobatto nodes (the default, MFEM's for `H1`),
  equispaced ones (VTK's Lagrange cells) or, for `L2`, Gauss-Legendre ones
  (MFEM's default for `L2`). `H1` holds `p - 1` values per edge, `(p - 1)^2`
  per quad face and `(p - 1)^d` per cell after the points, each cell reading
  a shared edge in order from its lower point id and a face in the frame of
  its own row, so cells turned every way share them; `L2` keeps each cell's
  `(p + 1)^d` values. `interpolate`, `project`, `probe`, `gradients` and
  curved geometry of any order work on them; polynomials of degree `p` come
  back exactly.
- `subdivide(data, level)`: curved or high-order cells as linear sub-cells on
  each cell's lattice of `level` steps, fields at the lattice points (VTK's
  `vtkCellGridToUnstructuredGrid`). A lattice point shared by cells is one
  point, evaluated once, by the first cell holding it.
- The MFEM interop takes `H1` from order 3 and `L2` from order 2 on quads and
  hexahedra, and curved meshes of any order on them: on Gauss-Lobatto,
  Gauss-Legendre and closed uniform nodes the values are copied in Tack's
  numbering, on any other basis (Bernstein) evaluated at Tack's nodes,
  exactly either way. `mfem_grid_function(data, field, mesh)` gives a field
  back as an MFEM `GridFunction`, the same DOFs in MFEM's numbering.
- VTK's Lagrange cells: `vtk_to_dataset` reads a grid of
  `VTK_LAGRANGE_CURVE`, `_QUADRILATERAL` or `_HEXAHEDRON` cells of one order
  `p` as linear cells on their corners with the geometry and point data in
  `H1(order=p, basis="equispaced")`, VTK's nodes; `dataset_to_vtk(...,
  higher_order=True)` writes a high-order or curved dataset of those shapes as
  Lagrange cells of its largest order, each shared node one point, which VTK
  evaluates as Tack does.
- `contour`, `slice` and `slice_plane` take `subdivision=`: on the tensor
  shapes, a field above order 1 or a curved geometry is cut on linear
  sub-cells, by default as many lattice steps as the largest order of the
  field and geometry, and only the cells whose field's Bernstein
  coefficients can hold the value are refined. The surface has no cracks;
  its error falls as the square of the step. `subdivision=1` cuts the cells
  linearized at their corners; `tolerance=` (in the field's unit, a distance
  for slices) chooses the fewest steps whose estimated error is within it,
  from the Bernstein coefficients' distance from the corners' interpolation.
- `subdivide`, and `contour` and `slice` on sub-cells, keep ghost marks: a
  sub-cell takes its parent's, and a lattice point is marked as `carry` marks
  the points it makes, so each piece's cut of a high-order field is its share
  of the whole's. A shared lattice point has the same bits in every piece
  holding it: an edge or face point is computed from that entity's own
  values in a frame its corners' positions fix, and anything else in the cell
  every piece chooses alike (the lowest global id, or the first centroid by
  position). Pieces' surfaces merge with `merge_pieces` into the whole's.
- `advect` and `streamlines` through curved cells (an `H1` geometry above
  order 1) and with a velocity of any order, or in `L2`, on hexahedra,
  voxels, quads, pixels and the order-2 tetrahedra, wedges and triangles.
  The search from the points reads a curved cell and a high-order field
  through its shape group's own view, so it inverts a curved cell by its own
  map and evaluates the field as `probe` does: the paths are an RK4 over
  probed velocities to 1e-12. `probe` on a curved geometry searches from the
  points too, with the same answers as from the cells. Advection refused
  both before. A mesh of one shape compiles its kernels in seconds; a curved
  mesh of several shapes takes minutes on its first call.
- `L2(..., layout=)`: how a tensor basis' values are stored, `"blocks"` (each
  cell's together: MFEM's and VTK cell grids' layout) or `"cells"`
  (cell-fastest, so neighbouring GPU threads read neighbouring values).
  `"auto"`, the default, is `"cells"` for a tensor basis of order 3 or more on
  a GPU and `"blocks"` elsewhere: on an RTX 4060 Ti cell-fastest reads 2.3x and
  writes 3.6x faster at order 6, on the CPU blocks reads 1.5-1.8x and writes
  about 2x faster. `to_device` transposes when the layout changes; the MFEM
  interop reads and writes either; `space.blocks(values)` and
  `space.indices()` read a field per cell whatever its layout.
  `TACK_L2_LAYOUT=cells` (or `blocks`) overrides `"auto"` for a whole run.
- `H1` and `L2` of any order on triangles and tetrahedra, with equispaced nodes
  (`basis="equispaced"`, VTK's and gmsh's Lagrange simplices): values shared by
  entity as on the tensor shapes (`p - 1` per edge, `(p - 1)(p - 2) / 2` per
  triangle face, `(p - 1)(p - 2)(p - 3) / 6` per tetrahedron), a triangle
  face's placed through its orientation in each cell. `interpolate`, `probe`,
  `gradients` and `carry` take them; polynomials of the order are reproduced
  exactly.
- `contour`, `slice` and `subdivide` of fields above order 1 on triangles and
  tetrahedra, on Freudenthal's sub-simplices of the cells' lattice: a lattice
  point shared by cells is computed once, and in every piece holding it to the
  same bits, so surfaces close and pieces agree.
- Curved triangles and tetrahedra of any order: a geometry in `H1` of order 3
  and up (equispaced) on simplices, located as it is (its Bernstein control
  points bound it, Newton inverts its map) by `probe`, the cell locator and
  advection, and subdivided by `subdivide`, `contour` and `slice` (order 2's
  curved simplices too), each shared lattice point from its edge's or face's
  own nodes.
- VTK's Lagrange triangles and tetrahedra, both ways
  (`dataset_to_vtk(..., higher_order=True)`, `vtk_to_dataset`), and MFEM's
  triangles and tetrahedra of any order: closed-uniform values copied, MFEM's
  default bases evaluated at Tack's equispaced nodes, exactly; curved MFEM
  simplex meshes come across as curved geometry.
- Wedges of any order (equispaced): `H1` and `L2`, curved wedge geometry,
  subdivision for `contour`, `slice` and `subdivide` (Freudenthal's triangles
  in layers), VTK's Lagrange wedges both ways, and MFEM's wedges.
- `clip` and `threshold` of a curved geometry or a field above order 1, on
  every shape `contour` subdivides: the cells whose field's Bernstein bound
  lies wholly on the kept side stay as they are (curved, their fields of any
  order), and only the others are cut, on linear sub-cells of their lattice
  (`subdivision=`, `tolerance=`, as `contour` takes them). The whole part owns
  the corners on the seam and the cut part's copies are `DUPLICATEPOINT`, so
  reductions over the two count each point once, with or without ghost layers.
- Exact crossings: `contour`, `slice`, `slice_plane` and `clip` of a field above
  order 1 or a curved geometry put each crossing of a sub-cell's edge where the
  field itself takes the value along it (a fixed number of Illinois steps from
  the lattice values), and carry the geometry and every field there, so the
  vertices lie on the true surface whatever the subdivision. A crossing on an
  edge or face comes from that entity's own values in a frame its corners fix,
  so neighbouring cells and pieces put it at the same bits. `exact=False` keeps
  the crossing between the lattice values.
- Bernstein spaces: `H1(data, order=p, basis="bernstein")` and `L2(...,
  basis="bernstein")` on segments, quads, pixels, hexahedra, voxels, triangles,
  tetrahedra and wedges, and a curved geometry in Bernstein form. The values are
  the Bernstein polynomials' coefficients (control points, for a geometry),
  which bound the cell's field or geometry. `interpolate` and `project` fill
  them from values at the equispaced nodes. Each edge's and face's coefficients
  are formed in a frame its corners' positions fix, so pieces sharing it agree
  to the bit. Every filter sees the same polynomials as the equispaced Lagrange
  space of the order.
- VTK's Bezier cells (curves, quadrilaterals, hexahedra, triangles, tetrahedra,
  wedges), both ways, as Bernstein spaces: `vtk_to_dataset` reads them,
  refusing rational weights other than 1, and `dataset_to_vtk(...,
  higher_order="bezier")` writes them. `higher_order=True` chooses Bezier cells
  for a dataset with Bernstein spaces.
- `H1` of order 2 on segments.
- Element-to-DOF tables: `H1(data, order=p, dofs=table)` numbers a space's values
  by an explicit table, a row per cell giving each node's value index, as MFEM
  and VTK's cell grids store them, instead of by entity. A cell's corners must be
  its points; the other nodes may be numbered freely (VTK's layout, every node a
  point, included). Every filter reads it, a curved geometry may be numbered so,
  and filters' outputs number by entity again.
- Serendipity: `H1(data, order=2, basis="serendipity")` on quads, pixels,
  hexahedra, voxels and wedges (the full order-2 space on triangles and
  tetrahedra): the corners' and edges' values alone, the quad faces' centres and
  the cells' insides determined from them. Every filter reads it as the full
  order-2 space, with no kernels of its own; a geometry may be serendipity too.
- VTK's classic quadratic cells, both ways: `vtk_to_dataset` reads
  `VTK_QUADRATIC_QUAD`, `_HEXAHEDRON` and `_WEDGE` (quad8, hex20, wedge15) into
  serendipity, `VTK_QUADRATIC_TRIANGLE` and `_TETRA` into the full order-2 space;
  `dataset_to_vtk(..., higher_order="quadratic")` writes them (`True` chooses them
  for a dataset with serendipity fields).
- `interpolate` (and `node_views`) on a curved geometry of another order, on
  hexahedra, quads and the other tensor cells: an `H1` field of order 3 on an
  order-2 geometry, say. Each edge's and quad face's nodes are on the
  geometry's trace there, read from that entity's own geometry values in a frame
  its corners fix, so every piece holding it gets the same bits. It was
  refused; curved simplices and wedges of another order still are.
- `mfem_to_dataset(..., dofs="table")` and `mfem_field(..., dofs="table")` keep
  a curved geometry and `H1` fields of order 2 and up numbered as MFEM numbers
  them: the values as they are, in a space numbered by MFEM's element-to-DOF
  table (`H1(..., dofs=table)`), on every basis whose values are copied.
- A gallery in the Visualization Guide: contour, slice, clip, threshold,
  surfaces with feature edges, cell quality, gradients, probe, subdivide,
  pieces with ghost cells, streamlines, glyphs and pathlines on polyhedra,
  tetrahedra, an order-4 field on straight hexahedra, an order-3 field on
  curved ones and a mixed mesh, each picture a script in `docs/gallery/` (Tack makes what is
  drawn, VTK draws linear polygons and lines), rebuilt by
  `docs/gallery/build.py`.
- `extract_edges(..., subdivision=n)`: each edge as `n` line cells through points
  on a curved geometry's trace, so a mesh's outline shows its cells as they are.
- `tubes(lines, radius, sides=12, radius_by=None)`: polylines or line cells as
  tubes of quads with outward normals, the frame carried along each line so it
  does not twist (VTK's vtkTubeFilter); `glyphs(data, vectors, scale=1.0,
  scale_by=None, resolution=8)`: an arrow at each point along a vector field, as
  closed triangle surfaces wound outward (vtkGlyph3D with its arrow). Both carry
  the input's fields.
- `gradients(data, field, at=L2(...))`: the gradient at each cell's nodes of an
  `L2` space, exact there, so a high-order field's gradient keeps its order's
  detail, which averaging to the points loses.
- `surface_normals(..., weights="area")`: point normals with each cell's normal
  weighted by its area, so a cut surface's slivers do not swing them.
- `streamlines` and `advect` take `terminal_speed` (in the velocity's unit, or a
  quantity), `vtkStreamTracer`'s TerminalSpeed: a path ends at its first point
  where the speed is at or below it, the seed included, and the particle is
  `TERMINATE` and `SLOW_SPEED` (a new `ParticleStatus` bit, 256). It holds over
  pieces and launches as `max_length` does. Without it a path in a field that
  is near zero but not zero (the carotid's outside its vessel) wandered on to
  its length or step limit. VTK also drops a step whose two ends' average
  speed is at or below the limit, so it may end a path one point sooner.
- `integrate(data, fields=None)`: a dataset's measure and its fields' integrals
  (`Integrals`), as VTK's vtkIntegrateAttributes, by Gauss quadrature in each
  cell's reference element through its own map (collapsed onto simplices and
  wedges; `integrate.quadrature`), so curved cells and fields of any order
  integrate exactly to rounding; owned cells only, and over a
  `PartitionedDataSet` every piece on every rank; the cells of the mesh's
  dimension only, as VTK's (a volume leaves out its surfaces, lines and
  vertices). Polyhedra take cell data.
- `warp` by a displacement of higher order than the geometry (a finite-element
  solution, as MFEM's examples displace their meshes) lifts the geometry into
  its space, so the output is curved; a 2-vector displacement (a 2D problem's)
  moves x and y.
- The MFEM interop reads meshes whose nodes are in MFEM's older collections
  ("Linear", "Quadratic", "QuadraticPos", "Cubic", as `escher-p3.mesh`), and
  periodic meshes, whose nodes MFEM keeps per element, with an `L2` geometry.
- An MFEM gallery in the Visualization Guide: seven of MFEM's examples (Poisson
  on the curved Escher knot and Fichera corner, elasticity warped and in DG,
  adaptive refinement, the curved sphere, DG advection on a periodic mesh),
  solved with PyMFEM, imported with `tack.interop.mfem` and drawn from Tack's
  filters (`docs/gallery/mfem_examples.py`).
- `vtk_to_dataset` reads a `vtkCellGrid` (VTK's discontinuous-Galerkin cells, as
  `vtkCellGridReader` reads `.dg` files): its cells on the shape attribute's
  corners, `C1` attributes copied (shared as `H1`, per cell as `L2`), `constant`
  ones as `Constant`, and every other `HGRAD` or Bezier basis resampled by VTK's
  evaluator onto Tack's equispaced space of its order, exact where the spaces
  agree. `HCURL`, `HDIV` and pyramids' rational bases are left out with a
  warning, curved pyramids refused. It needs a VTK newer than 9.7.1, with
  `vtkCellAttribute`'s cell-type accessors and the evaluator's interpolate-only
  mode. `test_vtk_cell_grid.py` holds every `.dg` file of VTK's test data to
  VTK's evaluator, cell centres, probe, ranges, linear cells and transform (it
  skips without them).
- `dataset_to_vtk(data, cell_grid=True)` writes a `vtkCellGrid`: each shape's
  cells a DG cell type (`vtkDGCell.SetCellSpec`), the geometry its shape
  attribute, order 1 in VTK's complete basis `C` (shared for `H1`, per cell for
  `L2`), higher orders in its arbitrary-order basis `A` (VTK's `A` nodes are
  Tack's equispaced nodes in Tack's order, which the tests show on hexahedra,
  quads, tetrahedra and wedges), `Constant` fields as `constant`. Reading takes
  each type's corners from its cell spec and orders types by the specs'
  offsets, so a grid round-trips.
- `vtk_to_dataset` reads every VTK higher-order cell Tack has a shape for, of any
  shapes, dimensions and orders in one grid (Lagrange, Bezier, quadratic,
  biquadratic, triquadratic, quadratic-linear, the 7-node triangle and cubic
  lines, with linear cells beside them): each type's nodes matched to Tack's by
  VTK's parametric coordinates and copied, and where Tack's cell has nodes a
  VTK cell lacks, VTK's own interpolation functions give them, exactly.
  `test_vtk_higher_order.py` holds VTK's higher-order test files and one cell of
  each type to VTK's interpolation, derivatives, contours, slices, clips,
  boundaries and edges (it skips without VTK's test data).
- A field's nodes on a curved simplex or wedge geometry of another order (an
  order-4 field on quadratic tetrahedra, VTK's quadratic cells among them) are
  placed where the geometry puts them: on edges and quad faces its trace there,
  as on hexahedra since #217, and on triangle faces its trace in the face's
  canonical frame (its corners by position) evaluated in the geometry's
  Lagrange or Bernstein basis (`views._CurvedTriangleNodePosition`), so every
  piece holding a face gets the same bits. They were refused.
- `dataset_to_vtk(copy=False)` and `vtk_to_dataset(copy=False)` share Metal arrays
  with VTK, with any VTK: on Apple silicon a Metal buffer is host memory, so VTK
  holds views of the buffers themselves (after one wait), and with Metal the
  default device they come back as the same buffers. VTK's own memory is wrapped
  in place where it lies on whole pages and copied to Metal otherwise, so the
  dataset is on Metal throughout. Metal's `wrap_ptr` (and
  `tack.array_from_ptr(..., device="metal")`) takes a NumPy array of host memory
  for this.
- `convert` takes a `Field` and gives it in another unit, a new field in the
  same space, scaled and offset on the device, as a dataset's named field
  converts; before, a field converted only inside a dataset.
- `tack.set_default_float(tack.f64)` and `tack.get_default_float()`: the
  float type of arrays nothing else types (constructors without a `dtype`,
  Python floats, `vec`/`mat` types without a component type, implicit
  arrays) and of `tack.dataset`'s constructors, sources and readers. f32
  unless set; kernels' precision still follows their arrays.
- Every `H1`, `L2` and `Constant` field view on cells with a reference element
  numbers its own nodes: `NODES` per cell, node `k` at `node_parametric(k)`,
  its value `dof(c, k)` stored at `dof_index(c, k)`. One kernel computes a
  field at another's nodes on every shape, space, order and basis
  ([Work at a field's nodes](docs/visualization/write-a-mesh-algorithm.md#work-at-a-fields-nodes)).
  Order 1 had no `dof_index` and no node count of its own; a loop over the
  shape's `NUM_QUADRATIC`, the quadratic element's nodes, wrote nothing on
  segments, whose order-2 view numbers its nodes in a tensor basis.
- A dataset's fields may share a name in different spaces, as VTK's point and
  cell arrays do: `data.fields["p", td.Constant]` (a kind of space, or the
  space itself) picks one; algorithms take `("p", td.H1)` wherever they take a
  field's name, and `fields="p"` on a filter keeps every field of that name.
  `data.fields.named(name)` and `data.fields.entries()` list them.
- `vtk_to_dataset(grid, polyhedral="split")`: a VTK grid mixing polyhedra with
  shaped cells as a `PartitionedDataSet` of two pieces over the same points --
  the shaped cells an `UnstructuredTopology`, the polyhedra a
  `PolyhedralTopology` -- sharing positions and point fields, each point owned
  by one piece (the other marks it `DUPLICATEPOINT`), global ids the grid's
  point and cell ids. A CFD mesh of 20.9M hexahedra, 67K wedges and 508K
  polyhedra reads in 4.6 s and 14.7 GB (`copy=False`), where reading every cell
  as a polyhedron did not finish in 64 GB.
- `vtk_to_dataset` finds tetrahedra, hexahedra, wedges and pyramids that are
  inside out (corners in the reverse of VTK's order, as some converters write
  prisms: negative volumes, inward faces) on every read -- a kernel screens
  every cell, the volume decides -- and warns, naming `orient=True`, which now
  turns them outward too. A tangled cell, negative at some corners but not
  inside out, is left. Polyhedra are checked by their volumes (`cell_geometry`)
  once their faces are matched: a region of them wound inward together passes
  the matching, and, in a split read, nothing compares them with the shaped
  piece; they are named in a warning, and `orient=True` turns them outward.
  VTK's own `concavePolyhedron.vtu` is such a polyhedron (exact signed volume
  -11). A CFD mesh's 66,606 inside-out wedges took 0.3 s to find
  among 21M cells. Wedges are the common case: VTK's documentation gave their
  corner order the reverse of its code until March 2026, and writers that
  followed it wrote them inside out.
- Implicit arrays read one value from the host, as a stored `Array` does:
  `values[k]` (a Python number, or a NumPy array of a vector's components;
  negative `k` from the end) and `len(values)`, so `data.geometry.values[0]` works
  on images and rectilinear grids. Each read is one launch; iterating raises, as
  on an `Array`. Underneath, a `@tack.func` may now have a host implementation
  (`@name.host`), which Python calls while kernels inline the device body.
- A finite-volume guide covering cell/face associations, orientation, integrated
  flux balances and Perot velocity reconstruction, with a checked example on
  shaped and polyhedral meshes in the documentation validation suite.
- `project(..., average="nodes")`: into `Constant` (or order-0 `L2`), the mean
  of the source's own values in each cell (its `NODES`), as
  vtkPointDataToCellData and Viskores' CellAverage take it, for every VTK
  cell type and order.
- Write a Filter (Visualization Guide) rewrites a sixth built-in, `contour` of
  a triangle mesh: points made on edges (`Interpolate`), lines inside cells
  (`Pieces`), held to `td.contour` every part. Its section takes `carry` apart:
  each map, each kind of entity's keyword, and what goes with each (point and
  cell fields, the geometry, sets, ghost marks, global ids, the frame), which
  the guide covered only in a table.
- `merge_points` takes polyhedral, polygonal and polyline topologies. A
  polyhedral mesh's faces are matched again on the merged points, so the copies
  of a face that pieces each stored once, with one cell, become one face with
  both: OpenFOAM's processor pieces put together without merging (an AhmedML
  volume: 1,561,917 copied points of 24,358,265, 1,494,132 faces stored twice)
  merge in 13 s into the mesh their solver ran on, whose boundary is the walls
  and the far field (40,700 faces not at rest, not 3,028,964) and whose body is
  one piece, not 116. Copies wound the same way, or a face with two cells on a
  side, are refused.
- `CellLocator` locates in polyhedra that are not star-shaped from the mean of
  their points, as snappyHexMesh's concave cells at walls are: each one's cell
  point moves into its kernel, where it sees all of its faces, given as
  weights on its points so linear fields stay exact
  (`CellLocator.moved_cell_points`). `probe`, `advect` and `streamlines` use
  it. On an AhmedML volume (21.5M cells read as polyhedra), 119 of the 131
  cells the locator refused have a kernel.
- `vtk_to_dataset(grid, merge_points=True)` (or a tolerance) merges an
  unstructured grid's coincident points before reading it, as a mesh written
  per processor needs: the polyhedra's faces are matched once, and with
  `polyhedral="split"` every point is owned by one piece. Merging the pieces
  afterwards could leave a point owned twice or by no piece.
- `generate_global_ids` of a filter's outputs from pieces without ghost
  cells (which lost their marks, so reductions refuse them) matches every
  point and cell and marks the owners, so `statistics` and `entropy` then give
  the whole's answer; the refusal names it. Such outputs keep their cells'
  marks from their source cells.
- `world_gradient(cells, u, c, pc)`, the device function `gradients` uses:
  a field's gradient in the world at a parametric point, for kernels that
  need it where `gradients` does not put it.
- `world_hessian(cells, u, c, pc)`: a field's second derivatives in the world
  at a parametric point of a solid cell, for kernels. By the chain rule
  through the geometry: the field view's new `parametric_hessian` less the
  geometry's new `geometry_curvature` along the world gradient (zero where the
  map is affine), taken to world axes by the inverse Jacobian. Analytic from
  the shapes' new `shape_hessian` and `quadratic_hessian` at orders 1 and 2,
  and from the bases at any order on tensor shapes, simplices and wedges
  (Lagrange and Bernstein), a wedge's from its triangle factor's second
  derivatives and its segment factor's.
- `world_jet(cells, u, c, pc)`: a scalar field's value, world gradient and
  world Hessian together (on surfaces, `world_gradient`'s in-plane gradient
  and a zero Hessian), from the field views' new `parametric_jet`, which
  reads each of the cell's values once. Each read of an `H1` value of order 3
  or more resolves where its node is stored, about two thousand lines of
  generated CUDA, so a kernel that needs several of the three compiles that
  once.
- `HDiv` (Raviart-Thomas) and `HCurl` (Nedelec, first kind): at order 1 on
  hexahedra, voxels and tetrahedra, and of any order on hexahedra and voxels,
  where the values on shared faces and edges are kept in the face's or edge's
  own frame, so cells that number their corners differently agree.
  `HDiv` holds one value per face, its integrated flux along the face's
  stored normal (the convention of oriented face values, `upwind_flux` and
  `net_flux`); `HCurl` one value per edge, its tangential integral from the
  low point id to the high one. A field view's `parametric_value(c, pc)` is
  the field in the reference cell, and `hdiv_value` and `hcurl_value` map it
  into the world through the contravariant and covariant Piola maps (the
  contravariant by |det J|, so inside-out cells agree with their neighbors);
  `hcurl_curl` gives an `HCurl` field's curl and `hdiv_div` an `HDiv` field's
  divergence.
- `H1.quadratic_count(shape)`: the nodes a view of an `H1` space of order 1
  or 2 reads on a shape's cells as the shape's own functions, for kernels
  that loop over them.
- `td.edge_crossing(level, a, b, va, vb, xa, xb)`, the rule every built-in cut
  places a crossing by, for filters of one's own: the ends in the order to
  interpolate from (the end first by position) and the weight, or the end
  itself when the crossing is that point.
- `advect(..., step_unit="length")`, as `streamlines` takes it: `step_size` an
  arc length along the path rather than a time, over pieces too.
- `UnstructuredTopology.cell_points()`, each cell's points sorted and unique, as
  polyhedral and polyline topologies give them.
- `ghost_cells` takes polyhedral pieces (OpenFOAM's processor pieces read as
  polyhedra): each ghost is sent with its faces wound out of it and the
  piece's faces are matched again, so a face a ghost shares with the piece's
  own cell is one face; `update_ghosts` and `generate_global_ids` run on
  them. The split reading's two pieces are ghosted together once the shaped
  piece is made polyhedral (`as_polyhedra`), and then reduce exactly.
- `extract_surface` of a `PartitionedDataSet` gives the whole's surface, a
  piece each: pieces without ghost cells take the faces between them for
  boundary, so the faces of every piece's surface are matched over the pieces
  by their points and those two pieces hold are left out; the surface's points
  are owned once. On pieces with ghost cells it is each piece's own surface.
- `tack.interop.vtk.algorithms.Probe`, `td.probe` as a VTK algorithm in the
  manner of `vtkProbeFilter`: the source's fields (input port 1,
  `SetSourceConnection`/`SetSourceData`) at the input's points, on the input's
  structure, with `valid`.
- A `device` parameter on every Tack VTK algorithm: the filter runs there, its
  input moved there once (and kept, so the filters after it find it there).
  By default a filter runs where its input's memory is, which for a reader's
  output is the host.
- `vtk_to_dataset(..., copy=False)` and `dataset_to_vtk(..., copy=False)`
  share GPU memory too. A VTK grid whose points, cells or data arrays are
  Viskores arrays on a GPU (as `array_to_vtk` makes, in a VTK with DLPack and
  Viskores' arrays) becomes a dataset on that device sharing them, whatever
  the default device, its other arrays copied there; a dataset on a GPU
  becomes a VTK grid of Viskores arrays over its points, field values,
  offsets and connectivity. They were copied to the host before, so a
  pipeline of VTK and Tack filters on a GPU now hands its data across
  without leaving the device.
- Tack's VTK algorithms (`tack.interop.vtk.algorithms`) take trees of datasets,
  a `vtkMultiBlockDataSet` or a `vtkPartitionedDataSetCollection`, as Exodus,
  IOSS, CGNS, EnSight and OpenFOAM readers give, and give a tree of the same
  shape with its blocks' names and data assembly. Each partitioned dataset in
  the tree, a `vtkMultiPieceDataSet` block too, is filtered whole, so
  `GhostCells` and `GenerateGlobalIds` see all its pieces.
- Every argument of a wrapped Tack filter is a parameter of its VTK algorithm,
  with the filter's default (`Contour(merge_points=False)`, `Streamlines(integrator="rk45",
  max_length=...)`); a required one left unset is named. A class wraps a
  `tack.dataset` function by naming it (`FUNCTION`).
- Fields are chosen as VTK's filters choose them: by name, by name and where VTK
  keeps it (`("p", "cells")`, for a point and a cell array of one name), or with
  `SetInputArrayToProcess`. VTK's implicit functions (`vtkPlane`, `vtkSphere`,
  `vtkBox`, `vtkCylinder`, `vtkPlanes`, `vtkImplicitBoolean`) work where Tack's
  do, such as `Clip`'s `by`.
- Tack's VTK algorithms work over MPI ranks: the filters whose answer needs every
  piece (`GhostCells`, `GenerateGlobalIds`, `MergePieces`, and the reductions)
  take the other ranks' pieces, the ranks taken from VTK's global controller as
  VTK's parallel filters take them (its communicator made mpi4py's by
  `vtkMPI4PyCommunicator`; `pvbatch` sets one), or given as `world=` (an mpi4py
  communicator or a `World`), as with VTK's wheels, which have no MPI.
  `tack.interop.vtk.world()` gives VTK's processes as a `tack.communication.World`.
- A VTK algorithm (`tack.interop.vtk.algorithms`) for every `tack.dataset` filter
  but the summaries and the finite-volume operators that take values on faces,
  named as the filter in CamelCase: `ExtractCells`, `ExtractGeometry`,
  `ExtractExtent`, `Mask`, `Slice`, `BoundaryFaces`, `ExtractEdges`,
  `FeatureEdges`, `Tubes`, `Glyphs`, `CheckWinding`, `MergePoints`, `Triangulate`,
  `AsPolyhedra`, `AsPolygons`, `Shrink`, `Subdivide`, `Transform` (also of a
  `vtkTransform` or `vtkMatrix4x4`), `Warp`, `Cylindrical`, `Spherical`,
  `CellGeometry`, `FaceGeometry`, `CellCenters`, `FaceCenters`, `EdgeLengths`,
  `ImplicitValues`, `CellIds`, `PointIds`, `FlowQuantities`, `Project`,
  `ValuesAtCenters`, `Interpolate`, `Magnitude`, `Dot`, `Cross`, `Composite`,
  `LogValues`, `Convert`, `Jump`, `UpwindFlux`, `Voxelize`, `Advect`,
  `ExtractPoints`, `ThresholdPoints`, `MaskPoints`, `PointNormals`, `Outliers`,
  `VoxelDownsample`, `Deposit`, `SphDensity`, `SphInterpolate`, `HaloCatalog`,
  `Split`, `GhostPoints` and `RemoveGhosts`. Values on faces or edges come out as
  the faces' polygons or the edges' lines with the values as cell data; a grid a
  filter samples onto (`Voxelize`, `Deposit`) may be a `vtkImageData`.
- `ExtractSurface`, `ConnectedComponents`, `Streamlines` and `Advect` take the
  pieces of a `vtkPartitionedDataSet` together, as their Tack filters do: the
  surface leaves out faces the pieces share, regions join across pieces, and
  particles go from piece to piece (and rank to rank). They ran piece by piece.
- `Streamlines` and `Advect` take their seeds from the points of the data on
  input port 1 (`SetSourceConnection`), as `vtkStreamTracer` does, when `seeds`
  is not given; `SphInterpolate` takes its particles there, as
  `vtkSPHInterpolator` does.
- `Statistics`, `Entropy` and `Integrate`, VTK algorithms of `td.statistics`,
  `td.entropy` and `td.integrate` that reduce all their input (every dataset of a
  partitioned dataset or a tree, on every MPI rank) to one answer, as VTK's
  `vtkDescriptiveStatistics` and `vtkIntegrateAttributes` do. `Statistics` and
  `Entropy` give a `vtkTable`, a row per field and a vector field's components one
  by one; `Integrate` gives `vtkIntegrateAttributes`' one vertex at the centroid,
  each field's integral on it and the measure as `Length`, `Area` or `Volume`.
- The VTK algorithms take an AMR hierarchy (`vtkOverlappingAMR`) whole, as one
  `AMRDataSet`, where the Tack filter takes one: `Probe` (as its source),
  `Statistics`, `Entropy`, `Integrate`, `Voxelize` and `GhostCells`, and the new
  `AverageDown` (`td.average_down`, its input left as it was). A region that a
  finer box covers, and a point that a sibling box holds, counts once.
  `GhostCells` and `AverageDown` give a `vtkOverlappingAMR` of the input's boxes,
  and the next AMR filter takes the hierarchy as it was made, ghost layers too.
  The others run box by box, as Tack's filters do on AMR, each level's boxes as
  pieces and the cells finer boxes cover left out: a field filter gives the
  hierarchy with its fields, one that makes a dataset a
  `vtkPartitionedDataSetCollection` with a partitioned dataset per level.
  `GenerateGlobalIds`, `Streamlines` and `Advect` refuse a hierarchy. Over MPI
  ranks each rank holds its own blocks, as VTK spreads a hierarchy.
- `vtk_to_dataset(..., world=)`: the ranks a `vtkOverlappingAMR`'s blocks are
  spread over, a `World` or an mpi4py communicator, by default VTK's (`world()`).
- `RunningStatistics`, `TimeDerivative`, `Advection`, `Pathlines` and
  `Streaklines`, VTK algorithms of Tack's temporal filters, in two modes. In
  situ, each execution takes the step the input holds and gives the output at
  it, stamped with its time; the same step again is not taken twice, and a step
  back in time, a parameter changed or VTK's `NO_PRIOR_TEMPORAL_ACCESS` reset
  starts over. Driving, the filter asks its input for the steps it needs, one
  per pass and never one it has taken: the statistics, particles and paths over
  every step (or those in `time_range`) in one output with no time (time in the
  data: `step` and `time` on the particles, `time` on the paths' points), and
  streaklines and derivatives at the time requested, going on from the steps
  taken. A filter drives where its input has time steps and the pipeline can go
  back in time; `mode=` chooses.
- `Contour` and `Threshold` take a vector field's `component` (the first by
  default, as VTK's filters; `Threshold` also `"magnitude"`), as a view of the
  vector's values: they refused a vector field. Found running VTK's Python tests
  on Tack (`multipleComponentContour.py`).
- `transform(..., vectors=, normals=)`: fields that turn with the map, its linear
  part applied to a vector (a velocity, a displacement) and its inverse transpose
  to a normal, made unit length again so it stays normal to the moved surface.
- `Field(space, values, unit, gradient=)`: a field's world gradient where
  something other than its basis gives it, such as a solver's own
  reconstruction, as a field on the same topology (3 values each for a scalar,
  3k row by row for a vector of k). `world_gradient`, `world_jet` and
  `gradients` read it, so `flow_quantities` and every kernel built on them use
  the solver's derivatives; the Hessian it does not determine is NaN.
- Examples 50-53 in `packages/tack-vis/examples/`: VTK pipelines on real files
  from VTK's test data, each from a reader to a rendered picture (`--png`) and
  checked against VTK's filters. 50 is an Exodus file's collection
  (`disk_out_ref.ex2`, IOSS): an isosurface, streamlines as tubes, the surface.
  51 is an OpenFOAM case's multiblock (`squareBend`): gradients, vorticity, a
  slice, integrals over the inlet and outlet. 52 is an OpenFOAM time series (the
  cavity) through `Pathlines`, driving and in situ. 53 is an Enzo AMR file:
  statistics and the mass over the hierarchy, a slice of each level. The files
  are fetched once by their SHA-512 (`_vtk_data.py`, `vtk_data.sha512`) or read
  from `TACK_VTK_DATA`; each takes `--arch` for the device. The VTK examples
  (47-53) draw their pictures with VTK's views and representations
  (`vtkViewsScivis`) where the VTK has them, VTK master, and with actors and
  mappers on VTK 9.7.1, chosen at run time (`_scene.py`).
- The VTK guide lists every algorithm with VTK's filter that does the same work,
  and has a section each on pieces and trees, MPI ranks, GPUs, summaries, AMR
  hierarchies and time.
- A field argument may be an object whose `on(data)` gives the `Field` on `data`,
  as a field expression is. Over a `PartitionedDataSet`, `statistics`, `entropy`
  and `integrate` call it once a piece, so an expression reduces over pieces as a
  name does.
- Fields evaluated where they are read: a space may declare itself `evaluated`
  (its view computes the field by `value` and `corner_value`; it stores no values),
  `continuous` (its crossings are shared between cells, as `H1`'s are), its
  `default_subdivision` and its `integration_order`, and give `rebind` and
  `stored`. `contour`, `subdivide`, `clip` and `threshold` read such a field
  through its view (`threshold` by its values at the lattice points, not as cell
  data), filters make it again on their output, `integrate` integrates
  it by quadrature to its order, and `statistics`, `entropy`, `owned_values` and
  `dataset_to_vtk` read its stored values. `Space` declares each, with its
  default.
- A publish workflow for tack-core (`.github/workflows/publish.yml`). On a
  release tag it checks the tag is the version, builds the wheel and the sdist,
  `twine check`s them, installs tack-core alone from each, and uploads to PyPI
  with trusted publishing after the `pypi` environment's approval. Run by hand,
  it uploads to TestPyPI, the dry run. `RELEASING.md` has the one-time setup and
  a release's steps. tack-vis is not published; it is installed from the
  repository at the release tag.

### Changed

- **Breaking:** `clip` and `threshold` of a curved geometry or a field above
  order 1 return `PartitionedDataSet([whole, part])`, the cells kept whole and
  the cut part, where both went by the cells' corner values alone (and `clip`
  made curved cells straight). Straight cells with order-1 fields, and
  `threshold` by a cell field, still give one `DataSet`.
- **Breaking:** the cuts above (with `exact=True`, the default) move their
  vertices onto the field's roots: positions and carried values differ from the
  lattice values' interpolation (by about the square of the steps); the cells are
  the same.
- **Breaking:** an array is made only of a type its device supports:
  `tack.empty` and every constructor, copy and `to_device` on it,
  `array_from_ptr` and DLPack imports raise `TypeError` for an `f64` array on
  Metal (or on a Level Zero device without `f64`), where before the array was
  made and the first kernel given it raised.
- **Breaking:** `data.fields` is a `Fields` mapping, not a `dict`. A name two
  fields share is refused rather than read as one of them (`KeyError`, from
  `get` and `pop` too); its keys are the names, and `(name, space)` for a
  shared name, so `dict(data.fields)` keeps every field. A field of another
  topology is refused as it is put in, not when an algorithm reads it.
- **Breaking:** `vtk_to_dataset` reads a point array and a cell array of one
  name as two fields of that name, no longer renaming the cell one to
  `"<name> (cells)"` with a warning; `dataset_to_vtk` writes both under the
  name. Writing two point (or two cell) fields of one name is refused.
- **Breaking:** `project` into `Constant` (or order-0 `L2`) gives each cell
  the source's average over it, its integral divided by the cell's measure,
  by quadrature through the cell's own map, where it took the mean of the
  cell's corner values. The two agree for a linear field on a tetrahedron, a
  triangle or an image's (or rectilinear grid's) boxes, which still take the
  corners' mean; they differ on pyramids (the apex weighs a quarter of a
  linear field's average, not a fifth), on distorted cells, and for fields of
  higher order, whose nodes other than the corners the corner mean never
  read. Polyhedra, polygons and polylines average a point field over the
  pieces they are cut into. `average="nodes"` gives VTK's mean.
- **Breaking:** `extract_surface` puts a surface on the points its faces use,
  renumbered in order, as VTK's geometry filter does, not on all the input's
  points. A surface's point statistics are now the surface's, and the surface
  of pieces matches 1.24M points on the AhmedML mesh, not 45.6M. A 2D mesh
  passed through keeps its points if its cells use them all. The fresh
  boundary's renumbering is kept with it, so a repeated call still costs only
  the carry.
- **Breaking:** the VTK algorithms of points, lines and surfaces give `vtkPolyData`,
  as VTK's filters do, where they gave a `vtkUnstructuredGrid`: `Contour`,
  `Slice`, `SlicePlane`, `ExtractSurface`, `BoundaryFaces`, `ExtractEdges`,
  `FeatureEdges`, `SurfaceNormals`, `Tubes`, `Glyphs`, `Triangulate`,
  `AsPolygons`, the face filters, `Streamlines`, `Advect`, the temporal particle
  filters and the point-cloud filters. They now feed `vtkPolyDataMapper` and VTK's
  polygonal filters (`vtkCleanPolyData`, `vtkStripper`, `vtkDecimatePro`), which
  refused them. `Clip` and `MergePoints` give `vtkPolyData` for a `vtkPolyData`
  input, as `vtkClipPolyData` and `vtkCleanPolyData`, and the filters that keep
  their input's kind (`Warp`, `Transform`, `Probe`, ...) keep a polygonal one. The
  cells go into the polydata's vertices, lines and polygons, shared where they are
  all of one kind. Found running VTK's Python tests on Tack.
- **Breaking:** a kernel over shape-based cells that reads their faces or
  edges (`face_id`, `face_side`, `face_orientation`, `face_position`,
  `edge_id`, `edge_sign`) asks for them:
  `for_each(kernel, data, "cells", ..., incidence="faces")`, or `"edges"`, or
  both, and `domain_view(domain, group, incidence=...)` the same. They are
  derived if they are not yet. A cell view had them whenever the faces or
  edges had been derived, by this filter or any before it, so the same kernel
  over the same cells compiled again once another filter had derived them,
  and the disk cache kept gaining entries from one run of a program to the
  next as the order of its filters changed (about 25 a pass of the quick
  tests, from `contour`, `project` and `subdivide`). A view now has only what
  it asks for; a curved geometry still reads the incidence it needs.
- Averages over each point's cells -- `gradients(at="points")`, the
  cell-to-point `project` and `surface_normals` -- are segmented means over
  the point links (`segment_reduce(..., op="mean", empty="keep")`), the values
  read through the links, not gathered. A point of up to 256 cells sums them
  in the links' order as before, so ordinary meshes give the same bits; a
  point of more is summed by chunks, where one thread walked its links. At
  the apex of 403,200 tetrahedra on an M1 Max's GPU: point gradients 294 to
  5.7 ms, cell to point 271 to 3.4. On the CPU, where one core walks such a
  point quickly, about the same (5M tetrahedra 14.8 to 14.1 ms; the apex 1.7
  to 2.4).
- `tack.interop.vtk` is a package (its names unchanged), with `algorithms`
  beside it.
- A device without f64 (Metal, a Level Zero device without fp64) refuses a
  kernel that computes anything in f64 -- a `tack.f64` cast, an f64 constant,
  local or parameter, from the kernel or a function it inlines -- with a
  `TypeError` naming the cause, once its types are known and before code is
  generated (`refuse_f64`). Metal's code generator refused only f64 casts,
  with a `NotImplementedError`. A CPU posing as such a device, as the dataset
  device tests make one, refuses them too, so those tests find on the CPU what
  only Metal's compiler found before (subdivision's `tack.f64` casts, on the
  higher-order branch).
- Contours and slices of order-2 fields on hexahedra and quads, which were
  refused, are cut on sub-cells; of a curved geometry on them, which were
  linearized at the corners, likewise (`subdivision=1` for the corners).
- Subdividing a scalar field in a tensor basis (contour and slice above order
  2, `subdivide`) reads each cell's values once, not once a lattice point: an
  order-6 `H1` field's `dof_index` for every node at every point was most of
  the time. 32^3 hexahedra, an order-6 contour: Metal 457 to 122 ms, the CPU
  278 to 166 ms; order 3, Metal 31 to 27 ms. The values are the same, to the
  bit.
- Locating a point in a curved cell (the cell locator, `probe`, advection on a
  curved geometry) reads the cell's nodes once, not twice at each Newton
  step through `dof_index`: an order-3 curved probe of 100k points on 16^3
  hexahedra, Metal 177 to 73 ms, the CPU 52 to 28.5 ms. The same cells and
  coordinates, to the bit.
- The MFEM interop copies a positive basis' coefficients (`H1Pos`, and `L2`
  with `BasisType.Positive`) into Tack's Bernstein space of that order, on
  quads, hexahedra, triangles, tetrahedra and wedges, permuted as nodal values
  are; they were evaluated at Gauss-Lobatto (or equispaced) nodes.
  `mfem_grid_function` gives a Bernstein field back in MFEM's positive basis.
- The CPU backend keeps far less memory per compiled kernel: compiled code shares
  JIT engines (32 modules to one) instead of an engine each, the LLVM module is
  dropped once its code is made, and a compiled variant keeps only the launch
  bounds of its IR, not the body. A small kernel's variant went from about
  965 KB to 75 KB, a high-order contour and clip from 51 MB to about 21 MB, and
  the quick test tier's workers peak at 1.5 GB instead of 4.9.
- `transform` keeps an image an image: the affine map is folded into its origin
  and direction (`UniformCoordinates`, any invertible direction, a shear too),
  in double precision, and no position is stored; VTK receives a `vtkImageData`
  with that direction matrix. A singular map still gives stored positions.
- `vtk_to_dataset` converting to `f32` without an `origin` chooses one where
  the data are more than 100 times farther from zero than they are wide: the
  lower corner of VTK's bounds, rounded down, the same for a composite's
  pieces. Far points kept 0.2 m steps on a survey's coordinates; they keep
  their precision. `point_cloud` chooses its origin for `f64` positions by the
  same rule (`automatic_origin`): a small cloud about zero got (-1, -1, -1),
  coarsening its values.
- `contour` gives no surface, lines or vertices in a cell with a NaN among its
  values: the surface stops at the cells holding numbers. A NaN was below
  every level, and a crossing on an edge to one lay at the edge's finite end,
  a point not in the data; VTK's lies at NaN.
- `clip` scans its five kinds of counts one at a time through one buffer and
  lets the cells' counts and offsets go before merging points; `contour` lets
  its cells' counts and offsets, and the per-corner arrays it copied when
  dropping repeated triangles, go before its merge. Clip's peak on 5M
  tetrahedra fell from 609 to 304 MiB of arrays, contour's on Damavand from
  3.47 to 3.19 GiB; the outputs are the same.
- `extract_extent` of a flat image or rectilinear grid (a 2D grid in Tack)
  takes VTK's extent and rates in three axes, as VTK gives a flat image's
  (`(i0, i1, 0, 0, k0, k1)`), the flat axis's ignored; it took one pair per
  axis the grid has only.
- `PointLocator.nearest`, and with it `outliers`, `point_normals` and
  `ghost_points` by `k`, take any number of neighbours: up to 32 are kept in
  private arrays as before, more in the output's rows. `k` was at most 32
  (PyVista's `point_cloud_neighbors.py` asks for 40).
- `H1` and `L2` without a `basis` take the mesh's own family above order 2:
  equispaced where the mesh has triangles, tetrahedra or wedges (the one family
  they have), Gauss-Lobatto otherwise. The default was refused on simplices.
- `extract_edges` of an `L2` geometry draws each cell's own edges on points of
  their own along the cell's map (`subdivision` segments each): its cells need not
  meet. It was refused.
- `integrate` takes point data on polyhedra, polygons and polylines, exactly:
  the values are linear on their sub-tetrahedra, triangles and segments. It
  took cell data alone.
- A curved `L2` geometry on triangles, tetrahedra and wedges (a mesh displaced
  by a DG field, a periodic mesh of order 2 or more) maps, measures and inverts
  its cells as its `H1` twin (`_L2SimplexGeometry`, `_L2WedgeGeometry`, over
  the `_SimplexGeometry` and `_WedgeGeometry` the `H1` ones now share). It was
  refused.
- `subdivide`, and the cuts that subdivide (`contour`, `slice`, `clip`,
  `threshold`), take meshes of several families of one dimension (hexahedra,
  wedges and tetrahedra, as MFEM's mixed Fichera corner): each family is refined
  alone and the parts joined at the lattice points they share. Their cuts'
  crossings are placed linearly on the sub-cells (exact crossings stay a
  one-family feature). They were refused.
- `vtk_to_dataset(dtype=None)` with a default device without `f64` (Metal)
  reads floating-point arrays as `f32`, which such a device's arrays take,
  where it kept VTK's doubles there before.
- Reorganize the Visualization Guide around a gradual data-model explanation
  and complete workflows, with representation chapters for point clouds,
  pieces, AMR and octrees, and optional advanced theory, layouts and references.
  Preserve runnable examples and existing page addresses.
  Open the model with an overview relating mesh and particle representations
  to FE/DG, FV, SPH and planned native FD support.
- The CUDA, HIP, OpenCL and Metal code generators find the types of the
  variables an `if` declares in one walk of its branches. Kernels with many
  nested branches, which inlined device functions produce, generated their
  source in time that grew with the number of variables times the branches'
  size at every level: a spread of tack-vis algorithms' 105 kernels now
  generate in a third of the time, to the same source.
- A polyhedron with no kernel (tangled or inside out, a face whose
  fan folds, no volume) no longer makes `CellLocator`, and with it `probe` and
  advection, refuse the whole mesh: it holds no points, with a warning. A point
  inside it is found in a neighbour it overlaps, or nowhere; a particle reaching
  it stops. The AhmedML volume has 12, wall cells at the nose's corners.
- `contour` and `slice` make a crossing that lies within half an ulp of a
  point (relative to its edge's largest coordinate) that point, as they did
  when the point's value is the level, so every edge's crossing there is one
  point. A plane a hair from mesh points, such as a symmetry plane's points
  at y = 1e-45, had put several points at one position, and on pieces with
  ghost cells `generate_global_ids` of such slices failed. Slivers whose
  points all lie that close to one point have no area and are dropped:
  Viskores' wedge gyroid gives 49 triangles, where Viskores gives 52.
- `threshold` and `threshold_points` keep a value exactly when it lies in
  `[lower, upper]` as given: on an f32 field the bounds are rounded inward to
  f32, since the nearest f32 of a bound may lie just outside it (f32(-0.1) is
  -0.10000000149), which kept values VTK, comparing in double, leaves out (one
  cell of the AhmedML mesh's 18,027,253). f64 and integer fields are unchanged.
- A `PolygonalTopology` matches its edges when something first needs them
  (`faces()`, the facet arrays, `num_faces`), not when it is made, and refuses
  an edge of three or more polygons, or an inconsistent winding, there. Its
  polygons work without the matching: areas, centres, integrals, probes,
  quality and writing take any loops.
- Advection tries the polyhedron a particle was last found in before the
  bins, as it tries solid cells with a reference element: taken where one of
  its sub-tetrahedra holds the point well inside, so the paths are the same
  bit for bit. On the AhmedML mesh's 21.5M polyhedra, 2,000 streamlines take
  0.66 s on the CPU (0.76 before) and 3.0 s on Metal (6.0).
- The documentation site is rewritten and reorganized by Tack's four layers,
  built bottom-up: Core (GPU computing in Python), Communication (distributed
  parallelism), Data (the data model) and Visualization (analysis and
  algorithms), after a front page (What Tack is, use cases, install). Each
  layer opens with a start page and builds without depending on the layers
  above. The reference is gathered by layer with a new glossary that gives VTK,
  ParaView and Viskores counterparts, and the design notes form an addendum.
  Every example on the new pages runs in the docs check. The writing kit
  (style guide, term list, page checker) is in `docs/_writing/`.
- The documentation site's navigation has five tabs, as NumPy's has a few: Get
  started (what Tack is, use cases, install), Guide (Core, Communication, Data
  and Visualization as groups of its sidebar), Reference, Developer's guide and
  Design notes. Pages have breadcrumbs and previous and next links; the header is
  plain, the headings dark, the fonts the system's.
- The documentation's first pages, after an editorial review: the home page
  starts with four paths (write GPU code, analyze a dataset, connect a
  simulation's data, scale across devices or ranks) and is a third shorter;
  the Data, Communication and Visualization introductions are short, their
  longer examples left to the chapters that teach them; Visualization starts
  with a Tack-only example; pages open in their own words, not a set formula
  (the style guide's first rule, which `check_page.py` now checks); and the
  Visualization pages show their results, with a new picture of contour, clip
  and threshold of one ball (`docs/gallery/extract.py`) and the gallery's
  images beside probing, streamlines, pathlines, pieces and higher-order cuts.
- A topology's cell locator serves a geometry of the same positions: where it
  does not serve a dataset, `probe` and advection compare the positions on the
  device and, if they are equal, keep its bins (the search made again from the
  new positions). `Pathlines`, `Streaklines` and `Advection` keep a copy of the
  previous step, whose positions are the step's, and built every mesh's
  locator twice: half of a step's time on the dam break's adaptive meshes
  (1.36 s to about 0.6 for 100 particles over 30 meshes). A simulation that
  hands over new arrays of unchanged positions each step no longer rebuilds
  them either.
- The repository moved to Kitware's GitHub organization: it is
  `https://github.com/Kitware/tack`, and the documentation is at
  `https://kitware.github.io/tack/`. The packages' metadata, the READMEs and
  the documentation link there; GitHub redirects the repository's old
  address, but not the documentation's.
- Tack's VTK algorithms (`tack.interop.vtk.algorithms`) keep one Tack dataset
  per VTK dataset, by its address, modification time and time step, dropped
  when the VTK dataset is deleted. Filters that read one input, or one filter
  run again after a parameter changed, share it and what it derives from its
  topology (locators, faces, point links), which every run rebuilt before: a
  second `Streamlines` on 2.6M tetrahedra took 13-86 ms against 380-540. A
  field filter's (`Gradients`, `Elevation`, `CellQuality`) output keeps its
  input's topology, so the filter after it does too.
- The VTK interop shares GPU memory with any VTK that holds device arrays, not
  only one built with Viskores: VTK's `vtkDeviceDataArray` (CUDA and Level Zero,
  needing only the driver) serves as well. Nothing in the interop changed; its
  device tests now run wherever such a VTK is found.
- `tack.interop.vtk.init_level_zero()` works with a VTK that has its own Level
  Zero context, without Viskores; its error message and docs no longer say
  Viskores on Kokkos' SYCL backend is required.
- Handing an unstructured grid between VTK and Tack costs less:
  `vtk_to_dataset` finds the cell types a grid holds without sorting them
  (`np.unique` was 8 ms for 1.3M cells), and `dataset_to_vtk` sets the cells
  without VTK's scan of every type for a polyhedron (4 ms). Together most of
  what a GPU pipeline spent between its filters.
- Every source file opens with an SPDX copyright and license header, as in
  ParaView and VTK (`tools/spdx_headers.py`, checked in CI's lint job).
  `tack.dataset`'s clip case tables now credit their authors: they are VisIt's
  (Lawrence Livermore National Security, BSD-3-Clause), which VTK keeps in
  `vtkTableBasedClipCases.h` and Viskores copied, not Viskores' own.
- CUDA writes the multiply-add contractions the language contract permits as
  explicit fused multiply-adds and compiles with `--fmad=false`. NVRTC's own
  fusion depended on the code around an expression, so two kernels inlining
  the same function could differ in the last bit (streamlines with and without
  the locator's previous-cell try, on curved wedges).
- Template methods take only the synthetic parameters (a template's arrays and
  runtime scalars) they read, themselves or through the methods they call. Every
  method took its whole tree's, and each inlined call copied them all: a view
  holding other views carried theirs into every call.
- A template's methods are resolved when the kernel reaches them, not all of
  them for every kernel. A method the kernel never calls costs nothing and is
  not required to resolve.
- `world_gradient` and `world_jet` ask the field's view, whose default
  (on every field view whose basis gives the derivatives) differentiates its basis as
  before. A space that computes its values can give its own.
- The temporal VTK algorithms (`RunningStatistics`, `TimeDerivative`,
  `Advection`, `Pathlines`, `Streaklines`) take a `vtkMultiBlockDataSet` or a
  `vtkPartitionedDataSetCollection`, which they refused, in both modes: each
  partitioned dataset and each block that is one dataset has a Tack filter of its
  own, and the output is a tree of the same shape, at the step's time (the
  tree's, or its datasets'). The OpenFOAM, IOSS and CGNS readers give trees.
- `integrate` takes a mapping of names to fields (names or `Field`s), each
  integral under its name, as `statistics` and `entropy` take a `Field`.
- Filters carry a field's given gradient with it, so `gradients` of a filter's
  output reads the gradient the field was given, not one from its basis.
  A field whose gradient a filter cannot carry is left out with it.
- `cell_geometry`, `face_geometry` and `surface_normals` keep what they compute
  with the mesh: computed once a mesh, shared by every dataset on the same
  geometry, and made again when the geometry changes (another geometry, or
  positions Tack has written). `extract_surface` of the same mesh gives the same
  surface geometry, so the surface's normals are computed once over many steps
  that change only fields.
- CI's wheel job also builds tack-core's sdist, checks both with `twine check`,
  and installs tack-core alone, from the wheel and from the sdist
  (`tools/check_core_install.py`). Asking for `tack.dataset` without tack-vis
  names the command that installs it from the repository.
- tack-core is on PyPI: the install docs, the READMEs (tack-core's is its PyPI
  page) and the messages for a missing backend give `pip install
  "tack-core[...]"` instead of an install from a clone, and tack-vis's install
  from the repository at the release tag (`docs/install.md`). A clone's `uv
  sync` stays, for working on Tack.

### Fixed

- `contour`, `slice` and `clip` interpolate each crossing from its edge's end
  first by position (x, then y, then z; the lower id only between coincident
  points), not from its lower point id. Ids are a piece's own, so two pieces
  holding an edge could interpolate its crossing from opposite ends: with an
  f32 field the copies differed in their last bits (up to 4e-8 on a wavelet),
  and `merge_pieces` of ghosted unstructured pieces' isosurfaces failed
  ("marked duplicates but no piece holds them unmarked") for want of a
  tolerance. Every piece now computes a shared crossing, and the values
  carried there, to the same bits, from the same end ghost marks already
  give it its owner by; within one mesh, as before, every cell sharing an
  edge agrees. Output points and their order are unchanged; their last bits
  may differ from before.
- Gradients in f32 on thin cells. A cell's Jacobian summed its corners'
  absolute positions, and its field's parametric derivative its values: on a
  cell 250 times longer than thick, near coordinates of 1 and a pressure of
  1e5, those sums lost the short edge and the small differences to rounding.
  The ONERA M6's boundary-layer wedges' f32 pressure gradients were off by
  more than 0.1% in 6,569,170 cells (14%), by more than 100% in 380, the worst
  93 times. Both are now formed from differences from the first corner and
  value (the shapes' gradients sum to zero, so the result is the same),
  exact in f32: 31 cells off by more than 0.1%, the worst 0.32%, as in f64
  (1 cell, 0.33%), at the same cost; on Metal, which has no f64, 26 cells,
  0.37%. Cell quality's Jacobian measures and order-2 geometry follow the
  same rule; locating points already did.
- Points in curved cells are located in the cells as they are. The cell
  locator bounded and inverted every cell by its corners, whatever the
  geometry's order, so a point where a curved cell bulges past its corners
  (at order 2 as well) was missed or found in the wrong cell. A cell is now
  bounded by the box of its Bernstein control points, which hold it, and
  inverted by Newton's method on its own map.
- Filters that keep whole cells (`extract_cells`, `threshold`, `split`,
  `remove_ghosts`, and any filter written with `carry` and a `Same` or
  `Take` cell map) keep an `H1` field above order 1, and a curved
  geometry, at its order and nodes. They carried the corner values only, so
  a filter's piece of a curved or high-order mesh came out straight and
  linear. Each output cell's nodes are its source cell's, to the bit.
- `CellLocator.cell_bins()`, `leaves()` and `cell_neighbors()` build their
  tables on the dataset's device. Called directly on a dataset on a GPU (not
  through `find`, `probe` or advection, which set the device), they allocated
  on the default device and their first kernel refused arrays on two devices.
- An RK45 particle at a wall the flow turns back from ends there
  (`SPATIAL_BOUNDS`), as `vtkStreamTracer`'s RK45 ends it out of its domain.
  Its stage points swung past the wall at every step size, or its stages'
  directions cancelled, so each step's bisection pushed it out by about an
  ulp, still inside, and it crawled until its steps ran out: 86 of 20,000
  aneurysm paths, on every device, and on a GPU those few threads set every
  launch's length (20,000 seeds took 6.4 s on CUDA, 14 s on HIP and 44 s on
  Level Zero, against 1.4-2.9 s on the CPU). A push out that moves the
  particle less than `min_step` now ends it; on the aneurysm 2 paths still
  run to the step limit, and the CPU run takes 1.4 s instead of 2.3 s. Euler
  and RK4 are unchanged.
- `interpolate` places a shared node on a quad face, and an order-3 or higher
  node on an edge, in a frame the entity's corners' positions fix (an edge from
  its first point by position, a face from its first corner toward the first
  of that corner's neighbours), not in its stored point order, which follows a
  piece's point ids. Pieces holding a face computed its nodes from different
  corners, so a curved geometry or field interpolated on each piece differed
  from the whole's in the last bits there (up to 2e-7 in f32). Values may
  differ from before in their last bits.
- A filter carrying an `L2` field of a tensor basis kept its order but not its
  nodes, so a Gauss-Legendre field came out labelled Gauss-Lobatto, another
  basis, and read wrongly.
- `interpolate` on a curved geometry numbered otherwise than the target space
  (by a table) placed nodes at the wrong positions.
- Order-2 Bezier cells read from VTK took the order-2 Lagrange view's node
  numbering for a Bernstein space's.
- An order-2 `H1` field on a geometry curved to order 3 or more had its edge and
  face nodes at the mean of their corners, off the curved cells; they are now
  on the geometry's traces. Node views of a curved geometry and an `L2` field of
  another order no longer fail to build (both defined `ORDER`).
- `contour` with `subdivision=` on polyhedra, polygons or polylines sent them to
  the sub-cell path, which failed; they are cut as they are, as `clip` and
  `threshold` cut them.
- `as_polygons` of a polygonal dataset failed; it comes back as it is.
- `ghost_cells` and `merge_pieces` made a curved geometry straight with no word
  (they move positions at the points); they refuse it.
- `cell_quality` scores a degenerate cell (an edge of no length, or no area or
  volume) 0 in its scaled Jacobian and Jacobian ratio, as Verdict does for
  triangles, quads and tetrahedra; it gave the largest float, of either sign.
- `cell_quality` measures a polygonal topology's triangles and quads as those
  shapes, not by fans from their centers (an equilateral triangle scored 0.577
  beside a pentagon), and a polygon's fan triangles' condition number is
  Verdict's triangle's; it was twice that.
- `contour` and `slice` of a 2D mesh match its cells' sides by their points
  instead of through the topology's faces, so a surface with an edge of three
  or more cells (PyVista's action figure, room and sextant) gets its lines,
  meeting there, where they refused the whole mesh. The topology keeps the
  matched sides for the next call.
- `contour` of a 2D mesh finds each side's crossings from its two points, not
  from the side's first cell, so a crossing every line needs is always made.
- `face_geometry`, `upwind_flux`, `net_flux`, `divergence`, `perot` and
  `surface_normals` take a surface with lines among its polygons (EnSight's
  and VTK's surfaces carry them), the lines having no edges of the
  surface's: zero flux and a zero normal. `net_flux`, `divergence` and
  `perot` of a mesh of vertices are zero. Both failed inside the kernels
  (`no @tack.func method 'side_position'`, `'num_faces'`).
- `outliers`' docstring no longer says its statistical test is VTK's: it marks
  points far above the mean distance only, as PCL; `vtkStatisticalOutlierRemoval`
  also removes those far below it.
- `probe` rounds an integer field evaluated in a cell to the nearest integer,
  halves away from zero, as VTK's probe does; it truncated (a `u8` field of 0
  and 1 probed three quarters of the way came out 0).
- `shrink` keeps integer point fields, each cell's corners copied as they are;
  it failed on them. `project` from order-1 `H1` into order-1 `L2`, a copy,
  takes integers.
- `dataset_to_vtk` makes normals VTK's active normals, which its renderers and
  filters read: a 3-vector point field named `Normals` or `normals`, and a
  3-vector cell field named `Normals`, `Normals (cells)` or `cell_normals`. A
  surface's normals carried through a Tack filter (a clip of a VTK surface
  with normals) came back as a plain array, and VTK drew the surface flat.
- `vtk_to_dataset` reads a `vtkBitArray` as one u8 value (0 or 1) per point or
  cell; it came as its packed bytes, eight values to one, and conversion
  failed (`kitchen.vtk`'s `hpor`).
- `vtk_to_dataset` reads hexahedra with corners repeated as finite-element
  files write other shapes (Tecplot's bricks, degenerate Exodus and Patran
  hexahedra) as those shapes: wedges, pyramids and tetrahedra. As hexahedra,
  each one's collapsed face, an edge, was claimed by every cell around it, and
  every face-based algorithm refused the mesh.
- `vtk_to_dataset` reads a polydata's poly vertices (a vert cell of several
  points, as `vtkTableToPolyData` and `vtkParticleReader` make) as one vertex
  per point, each taking the poly vertex's cell data, as strips become
  triangles; they were refused. A VTK cell type Tack has no shape for is
  refused as such, naming the higher-order cells that convert only when the
  type is one.
- `vtk_to_dataset` refuses VTK cells it reads neither as shapes nor as
  higher-order spaces (biquadratic and triquadratic cells, quadratic
  pyramids), naming them by VTK's class names; they came across as cells no
  algorithm took, every one failing with "are not linear shapes".
- `warp` takes a direction or `scale_by` given as values on points when the
  geometry is order-1 `H1`, as `surface_normals` gives its normals; it
  refused them as "not in the geometry's space".
- `cell_geometry` of a curved geometry (`H1` above order 1, a curved `L2` one)
  measured each cell by its corners; it measures it by quadrature through its
  map (a sphere's area was 3-6% short).
- `jump` of a field of order 2 or more took each side's value from the face's
  corner values (`traces`) and their linear mean; it evaluates each side's own
  basis at the face's center (DG jumps against MFEM's to 1e-16).
- `mfem_to_dataset` of a 2D curved mesh refused its two-component nodes; they
  get z = 0.
- An `L2` geometry above order 1 (a mesh displaced by a DG field, a periodic
  mesh of order 2) was read as order-1 corners, each cell's first values, so
  probes, centres and everything else were wrong. On tensor shapes it is now a
  curved geometry (`views._L2TensorGeometry`, either layout); on simplices and
  wedges it is refused.
- `subdivide` (and the cuts that subdivide) of an `L2` geometry shared lattice
  points through the topology, so on a periodic mesh, whose seam's cells share
  points but sit apart, sub-cells stretched across the mesh; each cell's lattice
  points are now its own.
- `contour` of a high-order field on a mesh subdivision does not take (cells of
  two families, as MFEM's mixed Fichera corner; pyramids) is refused with that
  reason; the message spoke of corner values.
- `vtk_to_dataset` of a grid of VTK cell types Tack has no shape for (the
  biquadratic quad, among others) built a topology it could not read, with no
  word; they are read (above) or refused, naming the types. Pyramids above
  order 1 and quadratic polygons are refused.
- A serendipity field of integers truncated its face centres (computed in its
  own type); they are computed in floating point, as its basis is evaluated.
- A curved cell is inverted to rounding: two Newton steps past VTK's stopping
  rule (`CURVED_NEWTON_POLISH`). Probes of MFEM's curved meshes agreed with MFEM
  to 3e-9; now to 1e-15.
- `extract_edges(..., subdivision=)` placed a curved edge's points at f32
  fractions of it (`(k + 0.0) / level`), about 1e-8 off the curve in f64.
- Filters no longer store an image's or a rectilinear grid's positions, or
  an implicit field's values, to read them once: `point_elevation`,
  `implicit_values` (so `slice`, `clip`, `extract_geometry` and
  `extract_points` by an implicit function), `carry` of taken and
  interpolated points (`threshold`, `clip`, `extract_cells`, `mask`, ...),
  `warp`, `transform`, `cylindrical`/`spherical`, `glyphs`, `tubes`,
  `feature_edges`, `composite`, the 1D and 2D contours, clipping polyhedra,
  advection and `voxelize` pass them to their kernels as they are. A 256³
  image's positions are 200 MB; `warp` without `scale_by` also no longer
  stores an array of ones. On that image `point_elevation`, `implicit_values`
  and `warp` run 2-5 times faster.
- Reading polyhedra from VTK, and any cells with
  `vtk_to_dataset(..., polyhedral=True)`, is about ten times faster:
  `PolyhedralTopology.from_cell_faces` matches the faces cells share in
  whole-array steps instead of a Python loop over them, and the reader takes a
  cell type's faces from its class once rather than calling `GetCell` per cell
  (512,000 polyhedra: 7.2 s to 0.7 s). The topology is the same, array for array.
- Triangle strips read about four times faster: their cell data is copied to
  the triangles by a NumPy gather per array, not a `vtkIdList` filled one id
  at a time (2M triangles: 319 ms to 74 ms).
- `generate_global_ids` over a `PartitionedDataSet` with a polyhedral piece:
  it read faces' `rows`, which a polyhedral topology's faces (of any size) do
  not have. It now takes their boundary points from the face lists.
- Reading hexahedra no longer sorts every hexahedron's corners to look for
  collapsed ones (Tecplot's bricks, degenerate Exodus hexahedra): only those
  with a collapsed edge are sorted, about 1.2 s and 2.6 GB less on 21M
  hexahedra.
- `L2.indices()` and `L2.blocks(values)` refuse cells holding different numbers
  of values (a mixed mesh, an order per cell), naming `space.offsets`. They cut
  the values into rows of the average size, so a tetrahedron and a hexahedron
  at order 1 read as two cells of 6 values each, raising only when the total did
  not divide evenly.
- Reading as polyhedra (`polyhedral=True`) is about four times faster again:
  triangles and quads are matched by their sorted points packed into two
  64-bit keys and Tack's parallel radix sort, where `np.lexsort` took 68 s on
  128M quads, and their face lists are built by columns, a few million cells at
  a time, with 32-bit point ids where they fit. 21M hexahedra, 67K wedges and
  508K polyhedra: 27 s and 19 GB, with `orient=True` for its wedges, which also
  no longer falls back to the cell-by-cell walk when the shaped cells were what
  disagreed.
- A `vtkCharArray` comes across as `u8` where the platform's `char` is unsigned (Linux on Arm) and as `i8` elsewhere; it was always read as `i8`, which turned values above 127 negative on Arm.
- `generate_global_ids` matches every point, not only boundary points, when
  pieces have ghost cells but no point marks.
- Lines cut from surfaces interpolate each crossing from its side's end first
  by position, not from its lower point id, so pieces sharing a side compute
  it to the same bits.
- Streamlines, advection and probes over pieces bounded each piece by its
  positions' box taken on the host on every call: a second of each call over
  the AhmedML mesh's 21M-cell piece, half the split reading's streamline time.
  The box is now the piece's locator's, found once when the locator is made;
  the split reading's 2,000 streamlines take 0.75 s, as the whole reading's
  do, where they took 1.71.
- Point gradients (`gradients(..., at="points")`) were NaN at a corner where a
  cell's Jacobian is singular, as where two of a hexahedron's faces meet flat
  (17 points of the AhmedML mesh). Such a cell has no gradient there -- it
  grows without bound toward the corner -- and is now left out of that point's
  average, the others' mean taken; VTK leaves its inverse Jacobian unset there,
  and Viskores counts the cell but adds nothing.
- A CPU device without f64 (the tests' stand-in for Metal) loaded kernels a
  CPU with f64 had stored in the disk cache, and so ran an f64 kernel Metal
  refuses; its cache target now says it has no f64. Point gradients at
  singular corners are also run on it in the tests, which is where #268's f64
  cast would have been caught.
- Filters over pieces whose points are marked copies stalled now and then: the
  check whether any mark has a bit (`ghosts._has`, on every `carry`) raised one
  atomic flag for every marked element, so the CPU kept it serial (0.14 s over
  the AhmedML mesh's 22.8M points) and its rechecks fanned it out at 1-1.2 s.
  It is now a flag per chunk of the marks, without atomics: a slice of the
  polyhedra piece takes 0.012 s every call, where it took 0.15 s with spikes
  of 1.2.
- `contour` of a polyhedral mesh raised where the iso-surface met an edge
  three or more times: a point within half an ulp of the level is a vertex
  on some of its edges and not others, so several faces trace one iso-edge.
  The AhmedML mesh's Q = 1, 2 and 5 contours (2.0M, 1.5M and 0.8M polygons)
  are made now; only their faces are refused.
- Advection stopped a particle at zero velocity wherever its speed was below
  3.5e-4 in the data's unit (a squared speed at the float's machine epsilon),
  so every streamline of the SciVis 2021 mantle (1e-9 m/s) ended at its seed.
  Zero velocity is now a squared speed at or below 1e-37; slower flows stop by
  `terminal_speed`, as vtkStreamTracer's do. The mantle's 500 streamlines are
  VTK's (300,500 points, lengths within 1.3e-5).
- A step leaving the mesh is bisected to the boundary, and the bisection's
  bracket was absolute (ten machine epsilons): on long steps in f32 (an ulp of
  50 is 3.8e-6) it never got that small, and the particle bisected forever.
  The bisection is now bounded at 64 halvings.
- AMR hierarchies of thousands of boxes took minutes or more: making an
  `AMRDataSet` compared every box with every other in Python, and
  `ghost_cells` and `average_down` built their sources box by box and filled
  through a plan with a pair for every two boxes that touch (AMR-Wind's 6,436
  boxes: 326,480 launches a fill). The marks are computed a level at a time,
  boxes that meet are found by a sort and sweep, the sources by kernels over a
  level's boxes at once, and a fill runs once per device's boxes. On AMR-Wind's
  levels 0 and 1 (6,436 boxes, CPU, VTK master), making the dataset from VTK's
  went from 129 s to 3.2, `ghost_cells` from more than 40 minutes to 7.6 s,
  and `average_down` from not finishing to 2.9 s, with every value the same to
  the bit; all five levels (15,598 boxes, 183M cells) take 8.2, 30 and 11 s.
- `vtk_to_dataset` of a `vtkOverlappingAMR` gives every box the hierarchy's
  origin, not one chosen from the box's own bounds, and places each box as it
  converts it.
- `average_down` of an image box weighs its cells by the product of its spacing,
  every cell alike, not by each cell's measure from its corners, which could
  differ in the last bits.
- `ghost_cells` of an `AMRDataSet` looks for sources only in each grown box's
  shell (its ghost cells, and its own points on its boundary), not in every
  cell and point it holds, places each box's values on the device, and looks
  each box's device up once: on AMR-Wind's levels 0 and 1 (6,436 boxes) it
  went from 7.6 s to 3.6, with every value the same to the bit, and on all
  five levels (15,598 boxes, 183M cells) it takes 20 s, `average_down` 9.
- A filter's output from pieces without ghost cells (`split` without ghost
  layers, the split reading of shaped cells and polyhedra) refused every
  reduction, though only the points it makes on shared edges and faces have no
  owner: each cell it made from one input cell keeps that cell's. The loss is now
  recorded per kind, so `integrate` (a contour's area) and statistics of cell
  fields work on such outputs, and point reductions still refuse.
  `extract_surface`'s cells, faces the pieces share, lose their marks too.
  Setting a dataset's `ghosts` to `None` clears the record, as other marks did.
- `integrate` and `cell_geometry` measure a non-planar polygon as its fan of
  triangles from its points' mean, Tack's model of a polygon and the area VTK
  reports, and a quad as its bilinear patch (by 4 x 4 Gauss points, within
  rounding unless it is twisted far out of plane), not either as its
  projection onto its Newell normal, which is smaller. Tack's contours of
  hexahedra are polygons, and a wrinkled one measured 1% small (the dam
  break's free surface; the Ford DrivAer's wake 7.5e-4). Both are signed by
  the normal, so a planar polygon whose mean lies outside it, or a planar quad
  that is not convex, still measures exactly. VTK measures a quad as its
  projection.
- A particle whose step leaves the mesh is pushed just outside it (an Euler
  step from the last point inside by the bisection's bracket, grown until no
  cell holds it), not by the distance to the boundary again, which Viskores'
  `SmallStep` does and Tack did, counting the distance once in the particle's
  time and path length. On one mesh it lengthened only a path's last segment;
  between pieces without ghost cells the path went on from there: on the Ford
  DrivAer's split pieces 59 of 200 streamlines ran past `max_length` (by up to
  0.31 m over 23 hand-offs) and one was pushed out of the mesh across a thin
  layer, 0.48 m into its 13.84.
- RK45's end at a wall, a push out that moves the particle less than
  `min_step`, measured the push after it was taken (always 0), so every RK45
  push out that stayed in the mesh ended the particle; it measures the move.
- Over pieces without ghost cells, a particle pushed out of one piece into a
  sliver no piece holds -- pieces whose shared faces are not one surface, a
  hexahedron's bilinear face against a polyhedron's fanned one in a
  `polyhedral="split"` reading -- goes on from where the push would have ended
  going the way to the boundary again, if a piece holds that, with the move in
  its time, length and stretch; it stopped there, outside.
- `dataset_to_vtk(..., copy=False)` of a dataset made by
  `vtk_to_dataset(..., copy=False)` from GPU arrays hands VTK back the arrays
  it shared, which DLPack cannot (they are read-only to Tack): a filter that
  keeps its input's points, as `Probe` does, failed.
- `vtk_to_dataset(..., copy=False)` makes a dataset from a host grid on the CPU
  whatever the default device: with a GPU the default (as
  `tack.interop.vtk.init_level_zero()` makes Level Zero), what it copied beside
  the shared arrays -- implicit cell types and offsets, converted values -- was
  made on the GPU, so filters gave empty outputs or refused arrays on two devices.
- A VTK algorithm whose filter raised kept the exception with its traceback,
  whose frames held the algorithm and VTK's pipeline information in a cycle;
  Python's collector crashed freeing it. The exception is kept without its
  traceback, printed as VTK printed it.
- A filter over pieces (`GenerateGlobalIds`, `GhostCells`, `MergePieces`) on a
  multiblock's `vtkMultiPieceDataSet` block ran on each piece alone, and gave
  empty pieces.
- `MergePieces` over MPI ranks gave the ranks other than the root nothing to
  convert, and failed there; they get an empty dataset of the output's type.
- Python crashed in its garbage collector when it freed, in a reference cycle (a
  traceback's frames, say), a VTK dataset one of Tack's VTK algorithms had read: the
  `DeleteEvent` observer that dropped the dataset's cache entry, referenced only by
  the dataset, was cleared as garbage before the deletion called it (a VTK bug, in
  9.7.1 and master). The cache entry is now an attribute of the dataset's Python
  wrapper, which VTK keeps while the dataset lives and frees with it: no observer.
  An entry is converted again when the dataset's modification time or time step
  changes; after changing a dataset in place, call `Modified()`, as VTK's own
  filters need.
- A `vtkOverlappingAMR` given to a VTK algorithm gave an empty hierarchy, with no
  error: VTK makes a hierarchy a partitioned collection, which they filtered as a
  tree into an output of the hierarchy's type that could not hold it.
- `vtk_to_dataset` of a `vtkOverlappingAMR` spread over MPI ranks marked each
  rank's boxes as if its own were the whole hierarchy; it now converts in VTK's
  world unless given one.
- `Advection` (and `Pathlines`, `Streaklines`) over pieces on MPI ranks waited
  forever where a rank had no particles, released particles at other steps, or
  saw its particles stop at another substep: the probes are collective, and a
  rank skipped them. Every rank now takes part in each.
- The VTK algorithms that add fields (`Elevation`, `Gradients`, `Project`, ... and
  `RunningStatistics`, `TimeDerivative`) on VTK's higher-order cells wrote Tack's
  values straight into VTK's point data: an order-2 field's in Tack's node order,
  not VTK's (`Elevation` came out scrambled, and its `Gradients` wrong), and values
  on Tack's points, the corners, for every VTK point, edge middles included (a
  1193-point grid got an array of 1193 tuples of 1227 components). Each VTK point
  now takes its node's value: the field put into the space the import made
  (`project`, exact for an `H1` field of that order or below and for values on the
  corners), its nodes matched to VTK's points as the import matched them. An
  integer field on the points is refused there, having no value at an edge's
  middle. Found running VTK's `quadraticQuadDeriv.py` on Tack.
- The VTK algorithms' outputs had no active attributes: Tack keeps no roles, so the
  arrays it carried came back plain, and mappers colored by nothing, glyphs and
  lighting found no vectors or normals (VTK's tests rendered white). An output now
  keeps its input's active scalars, vectors, normals, texture coordinates and
  tensors where it carries arrays of those names (`Probe` its source's), as VTK's
  filters pass them; `Elevation` and `ImplicitValues` make their array the active
  scalars, `SurfaceNormals`, `PointNormals` and `Tubes` theirs the active normals
  (a tube took the lines' carried `Normals` before, and was lit wrongly). Found
  running VTK's Python tests on Tack.
- `triangulate` cut a polygon into a fan from its first corner, which covers a
  concave polygon twice in part and leaves part uncovered (a U-shaped polygon of
  area 6 gave triangles of area 9). It now cuts ears in the polygon's plane, as
  VTK's `vtkTriangleFilter`: `n - 2` triangles that cover the polygon once, each
  wound as it is. Found running VTK's Python tests on Tack (the concave polygons of
  `vtkDiscreteFlyingEdges2D` and `vtkImageToPolyDataFilter`).
- The VTK algorithm `Transform` carried the input's vectors and normals as they
  were, so after a rotation they pointed the old way (and normals lit a moved
  surface wrongly). It now transforms the input's active vectors and normals, on
  points and cells, as VTK's `vtkTransformFilter` does, unless `vectors` or
  `normals` say otherwise. Found running VTK's Python tests on Tack.
- Slicing or contouring serendipity cells (quad8, hex20, wedge15) that carry a
  64-bit integer point field failed: the field's full values asked a device for
  what a backend has. Found running VTK's `cutter.py` on Tack (`cuttertest.vtu`'s
  node numbers).
- `extract_extent` of a flat curvilinear grid refused VTK's three-axis extent and
  rates (VTK always writes three; a grid's flat axis is the one whose pair is
  `(0, 0)`). Found running VTK's `NetCDFCF2DBounds.py` on Tack.
- A template method may pass one template it holds to a method of another
  (`self.values.scaled(self.mesh, i)`): the callee is resolved when that call is
  reached. It raised a `KeyError` for the callee's resolved name.
- `vtk_to_dataset` marks a cell `HIDDENCELL` where one of its points is
  `HIDDENPOINT`: VTK sees a cell only where it and all its points are visible (a
  structured grid blanked by points), and Tack's filters, which leave out hidden
  cells, contoured and cut through blanked points. The point marks are kept.
- The VTK algorithm `ConnectedComponents` refused its own output on `vtkPolyData`
  (it gave an unstructured grid where it promised its input's type): its arrays go
  onto a copy of the input, as VTK's `vtkConnectivityFilter` keeps it.
- `project` of a polygon (polyhedron, polyline) with no points gave `inf`, having
  read past the cell: it is `NaN`, the cell having no value. These three found
  running VTK's Python tests on Tack.
- `vtk_to_dataset` of a grid of VTK's higher-order cells keeps a point array and a
  cell array of one name as two fields, as on linear cells; the cell array
  replaced the point array (`CylinderQuadratic.vtk`'s `velocity` and `pressure`).
  Found by `test_vtk_higher_order.py` with `TACK_VTK_DATA`, which CI does not
  set; it failed since fields by name and space (0.7). That test also compared
  Tack's measure of a bent quad, a fan from its mean since 0.7, with VTK's two
  triangles; it now measures both surfaces with `vtkCellSizeFilter`.
- A VTK algorithm given a tree with a partitioned dataset of no partitions on
  any rank (the node and side sets an IOSS reader leaves unread) gives it an
  empty one without running the filter. `Streamlines` and `Advect` failed on
  them ("a rank with no pieces has no piece to start its seeds from").
- Box by box over an AMR hierarchy, the VTK algorithms that give `vtkPolyData`
  (`SlicePlane`, `Contour`, ...) give it for each box too, where they gave
  `vtkUnstructuredGrid`.
- `dataset_to_vtk` gives an image, rectilinear or structured grid that is part of
  a larger one (`StructuredTopology.offset`, as `split` makes it) its extent
  there, its points where they were. Every piece's extent started at 0, so
  pieces handed to VTK did not tile their whole, and `GhostCells` refused them.
- `MergePieces` of polygonal pieces (a contour's, a surface's) gives `vtkPolyData`;
  since #353 it declared a `vtkPolyData` output, made an unstructured grid and
  failed, which broke example 48. Examples 47 and 49 read and wrote the
  polydata outputs as unstructured grids, and failed too.
- Over MPI, `tack.communication.sort_by_key` and the matching behind
  `generate_global_ids`, `ghost_cells` and `merge_pieces` hung when one rank held
  every block and the others none: that rank took a shortcut without messages
  and the others waited in an exchange. Every rank now takes the same path.
- Over MPI, the algorithms over pieces take ranks that hold no pieces, as a reader
  that gives some ranks nothing makes them. Each rank must make the same calls
  that communicate, so a rank must not decide from its own pieces alone what the
  others decide from theirs:
  - `probe` of a `PartitionedDataSet` or an AMR hierarchy, `streamlines` and
    `advect` over pieces, `voxelize` of pieces or a hierarchy, and `Advection`
    (and the path filters) over pieces refused or failed on a rank without
    pieces ("needs pieces on this rank to start from", "a rank with no pieces has
    no piece to start its seeds from"), leaving the others waiting. Such a rank
    now takes part through a piece of nothing (`_stand_in`): its points and seeds
    go to the pieces that hold them, and the answers come back.
  - `update_ghosts`, `extract_surface` of pieces, AMR `ghost_cells` and
    `average_down`, `integrate` over pieces, and the VTK `Statistics`, `Entropy`
    and `Integrate` algorithms chose their fields (or a shortcut) from this rank's
    pieces; a rank without any now gets the others' choice.
  - `merge_pieces` onto a root rank without pieces refused; the merge is made on
    the first rank that has pieces and moved to the root.
  - `test_empty_ranks.py` runs every algorithm over pieces, AMR hierarchies,
    octrees, advection and the VTK algorithms over pieces on 3 ranks, with the
    pieces on one, two or none of them, against the same pieces in one process.
- Debug mode on HIP: the bounds check helper `__tack_in_bounds__` is
  `__noinline__`. hipRTC (ROCm 7.1.1) at `-O2` and above miscompiled it
  inlined, and five `test_high_order.py` cases reported in-bounds accesses out
  of bounds, with 0.5f's bits in an index's high half. CUDA's stays inline.
- Level Zero: every kernel requires sub-groups of 16
  (`intel_reqd_sub_group_size(16)`), so IGC never compiles one SIMD32. On a
  Max 1100 (IGC 2.7.11, compute runtime 25.05) IGC's SIMD32 code for five
  tack-vis kernels was wrong: crossings of high-order contours and slices
  (in f32, and with 64-bit ids), a simplex subdivision's lattice points, and
  AMR `ghost_cells`' marks. Their SIMD16 code, fully optimized, is right.
  Compute runtime 26.40 does not fix it.
- Examples 50-53 on Level Zero make their device in VTK's Level Zero context
  (`init_level_zero()`) where VTK has one, else Tack's own: under a VTK that
  holds Level Zero memory, their outputs went back to VTK from Tack's own
  context and were refused. The examples test skips 42 and 43, which need
  that context, under a VTK without one, as it skips a missing optional module.
- A VTK with DLPack but without the device's memory (VTK master's nightly
  wheels, whose Viskores runs on the CPU alone yet lists CUDA and ROCm among
  `dlpack_support.supported_device_types()`) no longer fails every VTK
  algorithm on a GPU as it hands its output back: the interop shares one value
  once per device (`_vtk_holds`, by memory domain, VTK's error for a refusal not
  shown), and copies to the host where VTK cannot hold the memory.

## 0.6.1 — 2026-10-28

A fix for Tack's CPU on many threads. 0.6.0 capped every fan-out's chunks
at 20 µs of estimated work, meant for a few costly elements such as
streamlines; on long ranges it cut the work into thousands of interleaved
chunks, and on Linux the threads then faulted the same huge pages of new
outputs at once. On 28 threads (an EPYC 7453) every CPU filter was 2-5x
slower than the performance page reported, behind VTK on six filters of
each mesh. 0.6.1 caps only short ranges, where the cap was meant to apply.
The performance page's Linux columns are measured again with the fix, and
its CUDA column against VTK is filled for every filter.

### Fixed

- A CPU fan-out caps its chunks at about 20 µs of estimated work only on a
  short range, where the pool's own chunks are at most 256 elements. On any
  range the cap cut long dispatches into thousands of interleaved chunks, and
  on 28 threads the workers faulted the same huge pages of new outputs at
  once: threshold of 20M hexahedra took 650 ms against 200, point to cell
  120 against 30, and the ONERA M6's cell locator build 5.7 s against 2.9
  (4.4 s against 2.8 on 8 threads; jura, EPYC 7453). Short ranges of costly
  elements, such as a few streamlines, still go one element a claim.

## 0.6.0 — 2026-10-28

The headline: the dataset layer takes data in the shapes simulations write
it. Meshes in pieces, over devices and MPI ranks, through
`tack.communication`, a subset of DIY with Tack arrays as messages: ghost
cells and global ids, merging, probes and particles that cross pieces,
statistics over ranks, GPU-aware MPI on CUDA and HIP. Point clouds, with a
point locator, SPH, deposits, friends-of-friends halos and periodic boxes.
Block-structured AMR and octrees. Physical units on fields and parameters,
and time on datasets, with filters that stream steps. The filters are
written with public names only, so users can write their own (the
Visualization Guide's "Write a Filter" chapter). Around them: polyhedra and
polygons through probe, gradients and advection; voxelization, cell quality
and feature edges; a two-level cell locator that took the streamlines of the
ONERA M6 wing (46.9M cells) from minutes to tens of milliseconds on every
GPU, 20-33x faster than Viskores' on CUDA, each building its locator; a
prototype NVIDIA Warp backend; and a performance page against VTK and
Viskores.

Validated on Linux (CPU; CUDA on an RTX 4060 Ti and an RTX 6000 Ada; HIP on
two MI210s; Level Zero on an Intel Max 1100), macOS (CPU and Metal on an M1
Max) and Windows Server 2022 (CPU, and CUDA on a T4 in TCC mode), with debug
mode, both id widths of the dataset tests and MPI over 2 and 3 ranks,
together with tack-examples' ports, among them four production datasets (up
to 46.9M cells and 512 pieces). The dataset filters agree with VTK's at 10k
to 1M cells. Against 0.5, two known costs remain on Windows' CPU: filters
over about 10k cells are 5-22% slower on two threads, where the first
fan-out costs more than it saves, and converting a mesh from VTK is 1.2-1.6x
slower.

### Added

- A performance page in the documentation: Tack's filters against VTK and
  Viskores at 20M hexahedra and tetrahedra on the CPU and the GPU (an EPYC
  7453 with an RTX 6000 Ada, an M1 Max with its GPU), streamlines on CUDA
  against Viskores' on the ONERA M6 wing and an aneurysm, and four
  production datasets against VTK. Every Tack output is checked against
  VTK's before its time counts.
- `CellLocator(data, levels=1)`: the cells binned on one uniform grid of
  about `density` bins a cell, every bin a leaf, as Viskores'
  `CellLocatorUniformBins` and VTK's `vtkStaticCellLocator` bin them; the
  default, `levels=2`, is the two-level grid (Changed). VTK and Viskores let
  the caller choose the locator too. On a small, even mesh one level searches
  fewer candidates (tack-examples' fire port: 6.6 a location, against 12 for
  two levels); `probe`, `advect` and `streamlines` take it as `locator=`. On
  a mesh graded toward a body in a far field (the ONERA M6) a few bins hold
  most of the cells, and two levels are the choice. Both find the same cells
  and coordinates, bit for bit.
- `td.merge_points(data, tolerance=0)`: coincident points made one, as VTK's
  `vtkStaticCleanUnstructuredGrid` and Viskores' `CleanGrid` merge them.
  Points at most `tolerance` apart join, and so do chains of them; each set
  becomes its smallest point, with that point's position, point fields,
  ghost marks and global id, and the cells stay the same cells on the
  merged points. It is for meshes written without merging their points. A
  simulation's 512 pieces store each point about 2.6 times, so matching
  points across pieces numbered 16.9M of them; merged piece by piece first,
  `generate_global_ids` numbers 6,310,285, the merged mesh's count. Point
  counts match VTK's static clean, exactly and with a tolerance.
- A "Write a Filter" chapter in the Visualization Guide: five built-in
  filters (`point_elevation`, `threshold`, `shrink`, `jump`, `triangulate`)
  and `entropy` over pieces rewritten with public names only, each section
  on what that kind of filter must keep (relative positions, the device,
  implicit arrays, quantities as parameters, units of results, ghost marks
  through `carry`, `keep_marks` or `drop_marks`, hidden cells, owned values
  over pieces). Its program, `docs/examples/data_filters.py`, holds every
  rewrite to the built-in in every part, and runs in `validate.py`.
- `tolerance=` on `generate_global_ids`, `ghost_cells` and `merge_pieces`
  (VTK's `vtkGenerateGlobalIds` has one): points of different pieces at most
  that far apart are copies, and so are chains of them, for pieces whose
  copies of a shared point differ in their last bits. Points are binned into
  cells a little over two tolerances wide, each sent to its own cell and the
  ones its box reaches, through the same sort over the pieces as exact
  matching; owners then agree along chains by exchanges between partners.
  The default, 0, matches exactly as before. On a simulation's 512 pieces in
  f64, merged first with `merge_points`, a tolerance of 1e-12 numbers
  6,310,285 points (the merged mesh's), where exact matching numbers
  6,311,919, and gives VTK's ghost cell count.
- What the built-in filters are written with is public, so a filter of
  your own is written the same way: `td.carry` and its maps (`td.Same`,
  `td.Take`, `td.Pieces`, `td.Interpolate`), `td.keep_marks` and
  `td.drop_marks`, `td.visible`, `td.owned_values` (which takes a field's
  name too), `td.Set.from_flags` (a selection a kernel flags, for
  `extract_cells`) and `td.units` (quantities as parameters; the units of
  differences, products and SI names). On the Data Model page. An audit
  that rewrote built-ins with public names only found three silent errors a
  user's filter made without them: a dataset built by hand dropped the
  record of lost ghost marks (reductions over pieces then counted shared
  points twice), a difference of degrees Celsius kept the unit, and a
  hidden cell was processed. `test_public_filters.py` keeps six such
  rewrites equal to the built-ins, every part of the result. `td.carry` is
  now the function; the module is still `tack.dataset.carry` for
  `from ... import`.
- `td.streamlines(..., step_unit="length")`: steps of a fixed arc length
  along the velocity's direction, as VTK's `vtkStreamTracer` steps by
  default, with `steps * step_size` the longest path and `time` still the
  time the particle takes (1 / |v| integrated beside the path by the same
  weights). The default, `"time"`, is unchanged. A time step sized for the
  fastest speed made tiny steps where the flow is slow: the carotid port's
  median step was 0.0005 long against VTK's 0.1, and GPU streamlines from
  a few dozen seeds were 4-100x VTK's time. With length steps the four
  streamline ports take VTK's steps, match its paths to 2e-7 (carotid
  2e-4), and run in 0.16-0.57x its time on 8 CPU threads.
- A Visualization Guide chapter, **Communicate Between Blocks**, on writing
  an algorithm over pieces with `tack.communication`: collectives,
  exchanges, a ghost `Plan` that makes a diffusion over blocks give the
  whole line's bits, `Routing` points to the block that holds them, and
  `sort_by_key`. Its examples run in `validate.py` and, unchanged but for
  the world, under `mpiexec`. The Runtime API contract gains a
  Communication section: what is collective, what does not depend on how
  blocks are assigned, and the errors.
- Two reference pages in the Visualization Guide, generated from the
  docstrings: **Algorithms**, every `tack.dataset` algorithm by what it does,
  each group with a table of what it gives, what it takes (pieces, AMR,
  octrees) and its VTK and Viskores counterparts; and **Data Model**, the
  classes, constructors and sources, and the VTK, MFEM and Warp interop.
  A test fails when an exported name has no entry. The site's API pages now
  see tack-vis (a Griffe extension, `docs/_ext/tack_namespace.py`): before,
  nothing under `tack.dataset` or `tack.interop` could be rendered.
- A prototype NVIDIA Warp backend (`tack.device("warp")`, the `warp`
  extra): kernels lower to generated `@wp.kernel` source from Tack's typed
  IR and run on Warp's CPU or CUDA device, on its current stream, with
  Tack's integer and floating-point semantics, `wrap_ptr`, DLPack and debug
  bounds checks; workgroups on CUDA only, no `tack.inspect`
  (`Backend.supports_inspect`). Its arrays are `wp.array`s. CI's `warp`
  job runs it and the interop on Warp's CPU device.
- `tack.interop.warp`: `from_warp`/`to_warp` share arrays both ways (Warp's
  vector and matrix types as Tack's), and `from_simdata`/`to_simdata`
  exchange datasets with warp-simdata. Point clouds, curves, surface meshes,
  OpenFOAM meshes and patches, CGNS sections (one shape, MIXED, NGON_n,
  NFACE_n), EnSight parts, corner-point grids and FLASH axisymmetric data
  (an `AMRDataSet` of revolved boxes, coordinates implicit) come across
  without copies, CGNS's 1-based and MIXED connectivities read lazily;
  other models through warp-simdata's VTK conversion.
- An unstructured topology of one shape whose offsets count in steps of the
  shape's points shares its connectivity as the shape's rows rather than
  gathering them, so an imported mesh stays one copy through the filters.
  Polyhedral, polygonal and polyline topologies keep implicit arrays as
  given.
- Implicit booleans: `td.Union(f, g, ...)`, `td.Intersection(...)` and
  `td.Difference(...)` combine implicit functions as VTK's
  `vtkImplicitBoolean` does (the smallest value, the largest, the first's or
  the rest's negated), on the device, wherever a function is taken (clip,
  slice, extract_geometry, extract_points, implicit_values); held to VTK in
  every implicit-function comparison.
- `td.surface_normals(data, consistent=True)`: a surface's polygons wound
  alike -- each connected region as its first cell, by union-find with
  parities over the edges on the device -- and its unit normals on cells and,
  summed and made unit, on points, as VTK's `vtkPolyDataNormals` without
  splitting (matched to it on spheres, scrambled windings, curved quads and
  polygons). A surface no winding makes consistent is refused.
- `td.extract_extent(data, extent, rate=1)`: a box of a structured grid's
  points (VTK's VOI, in the whole grid's indices), every `rate`-th, as a
  structured grid of the same kind -- an image stays uniform, a rectilinear
  grid's axes are cut, a curvilinear grid's points taken; a k-plane of a 3D
  grid is a 2D grid. Matched to `vtkExtractVOI`, `vtkExtractRectilinearGrid`
  and `vtkExtractGrid` point for point and cell for cell.
- `vtk_to_dataset` reads `vtkPolyData` -- what VTK's surface readers (STL,
  PLY, OBJ, `.vtp`) and its contours give -- as the unstructured grid of its
  cells in VTK's order: triangles and quads an `UnstructuredTopology`, larger
  polygons a `PolygonalTopology`, lines a `PolylineTopology`, triangle strips
  as their triangles (wound alike, each taking its strip's cell data). It
  was refused, and needed `vtkAppendFilter` first.
- `contour(..., dimension=)`: 3, 2 or 1, the cells to contour -- by default
  the mesh's highest -- each dimension's alone, never mixed as VTK mixes
  them: the boundary triangles beside a mesh's tetrahedra give lines with
  `dimension=2`. Contours of lines and polylines (`dimension=1`, or a 1D
  mesh) are vertex cells at the crossings, a crossing at a point whose value
  is the level that point once; they were refused. Matched to VTK per
  dimension on Viskores' `mixed-cell-shapes.vtk`.
- Voxelization: `td.voxelize(data, grid, fields=None, samples=4)`, each voxel
  of an image the fraction of its volume the data covers and each field's
  mean over it, by sampling through `probe`, so for datasets, pieces, AMR
  hierarchies and octrees alike.
- Cell quality: `td.cell_quality(data, measures)`, the scaled Jacobian,
  Jacobian ratio, condition number, edge ratio and shortest and longest edge
  of every cell, each 1 on its shape's ideal cell. Verdict's definitions
  (matched to VTK's `vtkMeshQuality` where it defines them), extended to every
  shape: order-2 cells along their curved edges, wedges and pyramids, and
  polyhedra and polygons by their fan tetrahedra and triangles.
- Feature edges: `td.feature_edges(data, angle=30.0, boundary=True,
  feature=True, non_manifold=True, manifold=False)`, a surface's edges by the
  cells meeting there and their angle, as VTK's `vtkFeatureEdges` (matched
  edge for edge), as line cells on the same points with an `EdgeKind` cell
  field.
- `clip` of polyhedral topologies: each cut cell becomes the polyhedron of its
  kept part, its faces clipped once (so the output is conforming) and its
  iso-polygons (López's, as `contour` traces them) as caps; volumes equal the
  shape-based clip's for planes.
- Time on datasets, for filters that stream steps (in situ): `DataSet(...,
  time=, time_unit=)`, kept by every filter as the origin is; pieces and AMR
  boxes at two times are refused; VTK's `DATA_TIME_STEP` both ways.
  `tack.dataset.temporal` holds what the temporal filters share: a step cache
  that copies what it keeps (`copy=False` keeps references) and the time
  between steps, converted between units.
- Running statistics and time derivatives over streamed steps:
  `td.RunningStatistics(fields)` (per point or cell mean, variance, minimum and
  maximum over the steps so far, by Welford's method on the device) and
  `td.TimeDerivative(fields)` (the backward difference since the previous
  step, in the field's unit over the time unit), each fed `update(data)` a
  step at a time, piece by piece for a `PartitionedDataSet`; one mesh over the
  steps (a new topology object over the same mesh is the same mesh).
- Advection through streamed steps: `td.Advection(field, seeds)` carries
  particles from step to step, the velocity linear in time between the kept
  previous step and the current one (each probed in its own mesh, so meshes
  may change; over ranks for pieces), with `inject(points, time=)` releasing
  particles at any time; `td.extend_paths` joins each step's particles into
  paths; `td.Pathlines` and `td.Streaklines` return the current lines every
  step.
- Physical units, a first pass: `Field(..., unit=)` holds the values' unit, a
  string in unyt's canonical spelling (`None` is unknown), and the spatial
  unit is the geometry's (`data.unit`; `uniform_grid`, `rectilinear_grid`,
  `point_cloud` and `DataSet` take `unit=`). Filters that keep a quantity keep
  its unit; the rest give `None`. Two known spatial units do not meet (probe,
  pieces, AMR boxes). `convert(data, unit, field=None)` converts the geometry,
  the origin in double precision, or a field, offsets included. The VTK
  interop maps `UNITS_LABEL`. Tack knows the US survey foot (`ftUS`).
  tack-vis now depends on unyt (pure Python), imported on first use.
- Derived units: gradients (per spatial unit), jumps, `dot` and `cross` (by SI
  name where one fits: N m is J), `composite`, cell and face measures, edge
  lengths, fluxes and their divergence, `perot`, statistics
  (`Statistics.unit`, `weight_unit` and `unit_of(name)`), deposits (counts,
  `per_volume`), SPH density and sums, halo masses and radii, outlier
  distances, normals, particle times. A difference of degrees Celsius is in
  kelvin; such values are not multiplied. `log_values` refuses a dimensioned
  field. `interpolate(..., unit=)` states a function's unit.
- Quantities as parameters: lengths (`voxel_downsample(cloud, "10 cm")`,
  radii, periodic boxes, smoothing lengths, softening, `slice_plane`'s
  origin), thresholds and isovalues (`threshold(data, "T", "20 degC", ...)`)
  and step sizes take a string, a `(value, unit)` pair or a unyt or pint
  quantity, converted on the host; a plain number is as before. A mass,
  density or velocity given as one quantity brings its unit to the result.
- Octrees, a first pass: `td.OctreeDataSet`, a grid of octrees (VTK's
  HyperTreeGrid with branching factor 2) stored as a linear octree for GPUs,
  each node its tree, level and Morton key, sorted in pre-order; leaves,
  centres and measures from the keys in kernels. Cell data on every node, as
  RAMSES and HyperTreeGrids store it; non-leaves `REFINEDCELL`, so statistics
  and entropy count each region once. `OctreeDataSet.from_cells` takes cells'
  levels and positions (RAMSES, yt); `vtkHyperTreeGrid` converts both ways
  through each tree's breadth-first descriptor.
- An octree's leaves as cells and its probe: `octree.leaves()` is an
  unstructured dataset of voxels (pixels in 2D) with the fields as cell data,
  coinciding corners one point (sorted on the finest level's lattice), hanging
  ones kept; `probe(octree, where)` takes each point's leaf by one binary search
  of the keys, as VTK's `vtkHyperTreeGridProbeFilter`, and over MPI ranks sends
  each point to the rank whose trees hold it. The boolean `octree.leaves()` of
  the first pass is now `octree.is_leaf`.
- Weighted statistics: `statistics(data, name, weights="volume" or a field)`
  and `entropy(..., weights=)`, for datasets, pieces, AMR hierarchies and
  octrees: a volume-weighted mean over cells of different sizes, a mass from
  a density. `Statistics.weight` is the weights' sum.
- Block-structured AMR, a first pass: `td.AMRDataSet(levels, ratios)`, levels of
  structured boxes placed by their topologies' `offset`, the hierarchy in index
  space as AMReX's, so boxes may be images, rectilinear or curvilinear grids
  (VTK's AMR holds the first two). Made with its marks: `REFINEDCELL` on cells
  a finer box covers (as VTK's `BlankCells`, which marks Tack's export alike),
  `REFINEDPOINT` (a new bit, 8; VTK has none) on points a finer level also
  holds, and siblings' shared points `DUPLICATEPOINT`, so each region and
  location counts once in `statistics` and `entropy`. Filters that make cells
  leave hidden and refined cells out (`Ghosts.MASKED_CELLS`). Overlapping
  boxes, improper nesting and images off their level's lattice are refused.
  `vtkOverlappingAMR` both ways, `amr_gaussian_pulse` (VTK's source), and the
  boxes' metadata gathered over MPI ranks.
- AMR ghost cells: `ghost_cells(amr, layers)` grows each box, a ghost from the
  sibling holding it, else from the coarser level (injection for cells, linear
  interpolation for points and for a grid's positions, so rectilinear and
  curvilinear boxes grow too), hidden where neither holds it;
  `update_ghosts(amr, ...)` refreshes them, and `average_down(amr, name)` puts
  fine data into the coarse cells and points it covers. Each is a kept
  `tack.communication.Plan` and a weighted sum, so they run over devices and
  MPI ranks.
- `probe(amr, where)`: each point in the finest level's cell holding it, over
  every rank's boxes; onto an image, the hierarchy resampled, equal to VTK's
  `vtkAMRResampleFilter` (which leaves points on the domain's upper faces
  unset).
- A dataset's origin: `DataSet.origin`, three doubles on the host, where its
  geometry's coordinates start. Kernels see only the geometry's values
  (`tack.f32`, or `tack.f64` where the device has it), so points far from
  zero, such as a LiDAR survey at UTM coordinates, keep millimetres in single
  precision. Filters keep it. Implicit functions, probe points, seeds,
  elevation points and functions of position take world coordinates,
  converted in double precision; `transform` moves the origin;
  `world_positions()` and `rebased(origin)`; `vtk_to_dataset(..., origin=)`,
  and `dataset_to_vtk` writes world positions. Pieces whose positions meet
  must share one origin.
- `td.PointLocator`: points in uniform bins sorted by bin, for radius
  neighbours (CSR) and the k nearest, deterministic (no atomics), and a device
  class for one's own kernels. On it, `voxel_downsample` (centroid, first or
  nearest point per voxel), `outliers` (radius or statistical, marked; VTK's
  `vtkRadiusOutlierRemoval` and `vtkStatisticalOutlierRemoval` keep the same
  points) and `point_normals` (PCA over the k nearest or a radius, signed
  toward a viewpoint or up; within 0.1 degrees of `vtkPCANormalEstimation`).
- On the point locator: `connected_components(data, radius=, min_size=)`
  (Euclidean clusters, friends-of-friends; VTK's
  `vtkEuclideanClusterExtraction` one to one), `deposit` (points onto an image
  by nearest grid point or cloud in cell: counts, sums, means, minima, maxima,
  per volume; LiDAR surface models), and `sph_interpolate`/`sph_density`
  (VTK's four SPH kernels in 1 to 3 dimensions, Shepard normalization; within
  float rounding of `vtkSPHInterpolator`). All deterministic.
- Periodic boxes in the point locator (`PointLocator(..., periodic=box)`):
  bins tile the box and wrap, distances to the nearest image; the point
  filters take `periodic=`.
- `halo_catalog`: cosmology halos from friends-of-friends groups, ported from
  Viskores' cosmotools and ParaView's LANL halo finder: count, mass (per
  particle), centre of mass, most bound particle and its potential (with
  softening), mean velocity and dispersion, radius, in periodic boxes. The most
  bound particle is exact, with Viskores' pruned search on every large halo,
  tightened to bound each particle against each far bin. Viskores' two test
  cases give the same halos and centres.
- Point clouds in pieces. `ghost_points(pds, radius= | k=)` gives each piece
  copies of the other pieces' points within a radius of its box, or exactly
  those among its points' k nearest (images across a periodic box's faces),
  with fields, sets and global ids; `update_ghosts` refreshes them. Normals,
  the radius outlier test and the SPH filters then run per piece with the
  whole's answers. `connected_components(pds, radius=, min_size=,
  periodic=)`, `outliers`, `voxel_downsample`, `deposit` and `halo_catalog`
  take a partitioned point cloud, in one process or across MPI ranks: pieces
  cut in index order give the whole's clusters, centroids and catalogues bit
  for bit. Regions over pieces are now joined from the regions that cross
  pieces alone and numbered by a sort over the pieces, so no rank holds every
  region; `min_size` works on meshes in pieces too, counting each point once.
- `tack.communication.Plan` lets a block send to itself, as a piece in a
  periodic box is its own neighbour.
- `td.point_cloud(positions, fields)`: a dataset of one implicit vertex cell
  per point (stored nowhere), float64 positions on an origin of their own,
  integer fields (a LAS classification, intensities) kept in their type. The
  first step of point clouds and SPH (the vault's proposal).
- `merge_pieces(pds)`: the pieces of a partitioned dataset as one dataset,
  each owned cell and each point once, as `vtkMergeBlocks` after
  `vtkRemoveGhosts`. Points matched and numbered as `generate_global_ids`
  does; hidden cells and global ids kept. Structured pieces that tile a box
  come back as that box's grid, `split`'s input exactly; others as an
  unstructured dataset. Across MPI ranks it is gathered on a root rank.
- `connected_components(data)`: cells connected through shared points, as
  VTK's `vtkConnectivityFilter` (all regions, numbered alike) and Viskores'
  `CellSetConnectivity`: `region` on the cells and `point_region` on the
  points, by union-find on the device. Of a `PartitionedDataSet` too: each
  piece labels its own, the copies of shared points join regions across
  pieces, and regions are numbered across every piece and MPI rank, as on
  the whole dataset where the pieces carry its global ids.
- `ghost_cells(pds, layers=n)` makes any number of layers, each grown from
  the points of the layer before (cells of any piece, so pieces thinner than
  `n` cells are fine), equal to `split`'s and `vtkGhostCellsGenerator`'s for
  two and three layers. Structured pieces stay structured: pieces tiling a
  box of cells become their blocks grown by the layers, with their offsets,
  values from their owners and grown coordinates (uniform, rectilinear or
  explicit), `split`'s ghost layers exactly; `update_ghosts` works on them.
- `probe` of a `PartitionedDataSet`: each point goes to the lowest piece one
  of whose own cells holds it (holding ahead of the locator's tolerance),
  is evaluated there, and its values come back, equal to probing the whole
  dataset, with or without ghost cells, on any devices or MPI ranks.
  `where` may be a `PartitionedDataSet`, giving one back.
- `tack.communication.Routing`: points to the block that holds them (by the
  blocks' boxes and the caller's ranked test), values sent with them
  (`send`) and answers returned in the points' order (`reply`). Particles
  across pieces now route through it.
- Particles across pieces: `advect` and `streamlines` of a
  `PartitionedDataSet` route each particle to the piece owning the cell
  that holds it, advance it there, and hand it on when a whole step ends in
  a ghost cell, in rounds until none is in flight, on any devices or MPI
  ranks (each rank its own seeds). With a ghost layer wider than a step the
  paths are the whole mesh's up to rounding (checked: positions within
  1.2e-6, the same steps and status); without ghost cells particles cross
  by the short step to the boundary. `streamlines` gives each piece the
  stretches it traced, with `seed` and `segment`.
- `advect` takes its own output as seeds and goes on from there: times,
  steps and status carried, stopped particles left as they are.
- `statistics` and `entropy` of a `PartitionedDataSet` work across MPI
  ranks: each rank passes its pieces (`PartitionedDataSet(..., world=)`),
  and the pieces' moments and histograms are gathered and combined in the
  pieces' global order, so the result has the same bits however the pieces
  are shared out, a rank with none included, and as in one process.
- Global ids: `data.global_ids` (`tack.dataset.GlobalIds`), an `i64` per
  point and per cell, the same on every piece holding it. VTK's `GlobalIds`
  attributes come in as them (no longer as fields) and go back out;
  filters carry them where an output entity is an input entity.
  `generate_global_ids(pds)` makes them as `vtkGenerateGlobalIds` does
  (equal ids and duplicate marks on pieces without ghost cells; on pieces
  with ghost cells it keeps the owners the marks say, where VTK reassigns
  them), in one process or across MPI ranks, and `ghost_cells` carries them
  into the ghost layer, matching points by them.
- `ghost_cells(pds)` gives each unstructured piece of a partitioned dataset
  a layer of its neighbours' cells, as VTK's `vtkGhostCellsGenerator` does:
  the same cells, points, marks (a shared point belongs to the lowest piece
  holding it) and values, checked against it and against `split`'s ghost
  layers. Pieces may be on any devices, or on MPI ranks (each rank its own
  pieces; `PartitionedDataSet(..., world=)`), the same code through
  `tack.communication`: boundary points matched by a distributed sort of
  their positions, cells sent to neighbours by `exchange`.
  `update_ghosts(pds, *fields)` refreshes ghost values from their owners
  through the two `Plan`s `ghost_cells` keeps, so a second filter that needs
  neighbours (point gradients of projected values) is right on every owned
  point.
- `tack.communication.sort_by_key(blocks, keys, values)`: every block's keys
  sorted together, the global order cut into one range per block, every
  copy of a key on one block (a sample sort, as DIY's), in one process and
  across MPI ranks.
- `tack.communication`: communication between blocks (units of work with
  global ids, each on a device, such as a partitioned dataset's pieces), the
  patterns that algorithms over pieces are written on. `Blocks.exchange`
  sends messages, each a dict of named Tack arrays, from any block to any
  block, arriving on the destination block's device; `all_reduce`,
  `all_gather` and `exclusive_scan` combine small host values over every
  block in global-id order, so a sum has the same bits however blocks are
  assigned; `link_by_bounds` finds neighbours by overlapping boxes; a `Plan`
  keeps an exchange (elements gathered on one block, scattered on another)
  for reuse, as ghost values are refreshed from their owners. DIY's model,
  with Tack arrays as the messages. `World()` is one process, blocks on any
  of its devices; `World(comm)` spans an mpi4py communicator's ranks (the
  new `mpi` extra), staging arrays through the host or, with
  `gpu_aware=True`, handing them to MPI through DLPack. The same cases run
  on both, and a CI job runs them under `mpiexec`.
- `contour` takes a sequence of values, and `slice` and `slice_plane` take
  one as `value` (parallel planes for `slice_plane`): every value's contour
  in one dataset, made in one pass over the cells, each output cell's value
  in a cell field `contour_value`. On every path: shapes, polyhedra, 2D
  lines and per-cell (`L2`) lines. 10 values on 1M hexahedra: 38 ms against
  80 for ten contours (CPU). As warp-simdata's `compute_many`, but one
  dataset, as VTK's and Viskores' contour filters give.
- `topology.validate()` checks the arrays a topology is built from, on their
  device, reading back a few integers: offsets that start at 0, never run
  backwards and end at their members' length, ids within range (points,
  faces, sides), and an unstructured topology's types and point counts. It
  raises `ValueError` saying what is wrong and how often. Debug mode
  (`tack.set_debug`, `TACK_DEBUG`) checks every topology's ids when it is
  made, before anything is derived from them: a bad id from a reader or a
  caller was read or written out of bounds, silently. As warp-simdata's
  `validate_datasets`.
- `for_each(kernel, data, space, ...)` runs a kernel over a space's nodes, each
  once (`DataSet.node_views`): views over points, edges, quad faces or cells
  whose entities have `node_count(i)` nodes with `node_dof(i, j)` and
  `node_position(i, j)`. `interpolate` is now one kernel over them, with no
  table of writers and no sort, and gives the same values; an `L2` geometry,
  which gives a shared node no position of its own, keeps the first cell's.
- A `@tack.device_class` object, or one it holds, can be passed to a
  `@tack.func` or to another template's method -- `helper(obj, i)`,
  `b.combine(a, i)`, `helper(self)`, `helper(self.base)` -- not only to a
  kernel: the callee is specialized for it, as a method is for `self`.
- A device function may `return f(x)` where `f` returns several values,
  vectors among them, and a name may hold such a result until it is
  unpacked (`hit = closest_hit(o, d)`, then `depth, normal, color = hit`).
- Partitioned datasets, the first phase of the partitioned-data proposal.
  `tack.dataset.PartitionedDataSet(partitions)` is a dataset in pieces, an
  ordered list of `DataSet`s as VTK's `vtkPartitionedDataSet`, each piece
  with its own topology, fields, sets and device. Work on one piece takes
  the piece: the caller iterates. `statistics` and `entropy` also take a
  partitioned dataset and a field's name, and combine the pieces (moments
  pairwise; histograms over the whole's range), each piece reduced on its
  own device. `split(data, pieces)` cuts a structured grid by index ranges
  into pieces that keep the geometry's kind and carry their block of the
  point, cell and `L2` fields and the sets. `vtk_to_dataset` and
  `dataset_to_vtk` convert `vtkPartitionedDataSet` and
  `vtkPartitionedDataSetCollection` (a `dict` of names to partitioned
  datasets).
- Filters carry ghost marks, the second phase of the partitioned-data
  proposal. They process a piece's ghost cells, as VTK's do, and what they
  make takes the owner of what it came from: an output cell its source
  cell's, a point on an input edge the edge's, a point inside a cell the
  cell's, a surface face its cell's, and a face two cells share or an edge
  the owner of its smallest point, by position. Over pieces with a ghost
  layer, the owned part of every filter's output is the whole's output, and
  `statistics` and `entropy` of the outputs are the whole's (checked for
  every filter that makes cells or points, chained, on polyhedra, in 2D,
  over `split`'s pieces and VTK's). `split(data, pieces, ghost_layers=n)`
  adds ghost layers; `remove_ghosts(data)` takes the duplicate and hidden
  cells out, keeping the points a piece owns, before rendering or writing
  one file. Filters never process hidden cells. Outputs of pieces without
  ghost cells, which cannot know what their neighbours make on the faces
  and edges they share, record that they lost the marks, so reductions
  refuse them, saying why.
- Ghost marks: every cell and point that several pieces hold has one owner,
  and the other copies are ghosts, marked in `data.ghosts` (a
  `tack.dataset.Ghosts` of `u8` marks per cell and per point, in
  VTK's `vtkGhostType` bits). `vtk_to_dataset` takes a `vtkGhostType` array
  as the marks rather than as a field, and `dataset_to_vtk` writes it back;
  `split` marks the points its pieces share as duplicates in all but one;
  `statistics` and `entropy` leave out duplicate and hidden cells and
  points, so over pieces with one owner per point they give the whole's
  answer. Filters that keep the cells and points keep the marks; the others
  do not carry them yet, and their outputs record that they lost them, so
  `statistics` and `entropy` refuse those outputs rather than count shared
  cells and points once per piece.
- Examples: `45_flow.py` (gradients, `flow_quantities`, `advect`,
  `streamlines` and `perot` on a swirl whose answers are known exactly) and
  `46_cut_and_sample.py` (`clip`, `extract_geometry`, `extract_points`,
  `slice` and `probe` with implicit functions and a reused `CellLocator`),
  each checking its results. The dataset tour now runs and checks the
  algorithms no example showed: `implicit_values`, `point_elevation`,
  `log_values`, `point_ids`, `cylindrical` and `spherical` (and back),
  `mask_points`, `extract_edges`, `tetrahedralize`, `as_polygons`, `perot`
  and `shrink`.

### Fixed

- HIP arrays take `hipMalloc` memory through a cache of dropped arrays'
  buffers, reused by size class in stream order, instead of the device's
  stream-ordered pool. On ROCm 7.1.1 the pool slowed with every allocation
  it had made (63 to 600 µs a `hipMallocAsync` over the 512 eta pieces'
  global ids, 2.7 ms when trimmed), and that port stalled for two hours;
  `hipMalloc` stays at 17 µs, and the cache spares the `hipFree` that waits
  for the device. The cache holds at most a quarter of the device, never
  memory handed outside Tack nor MPI arrays, and an allocation that runs out
  frees what it holds first (`Backend.release_memory`, which Metal's pool
  answers too). `TACK_HIP_ALLOCATOR=pool` still selects the pool.
- A dropped dataset frees its device memory at once. A topology interned
  its spaces in a dict and each space holds its topology, so every dataset
  with a field was a reference cycle, freed only when Python's cycle
  collector ran, which counts objects, not device memory: on a 16 GB GPU
  the 20M-cell checks ran out of memory with dropped datasets still on the
  card. The topology holds its spaces weakly. A topology's cached cell and
  point locators still hold a dataset of it, a cycle left for now.
- An allocation that runs out of device memory collects Python's garbage
  and tries once more. A dropped array held in a reference cycle keeps its
  memory until the cycle collector runs, which counts objects, not device
  memory: a topology's cached locator holds a dataset of that topology, so
  a mesh dropped after a probe or streamlines stayed on the GPU, and a
  16 GB card ran out with dropped meshes on it. Every backend raises
  `DeviceMemoryError` (a `MemoryError`) when an allocation runs out (CUDA,
  HIP, Level Zero, Metal; NumPy's `MemoryError` on the CPU), and
  `tack.empty` collects, waits for the device and retries once.
- The CPU fans out fewer elements than it has threads when each is dear
  enough to repay it. The threshold was floored at the thread count, so on
  jura's 28 threads the ONERA M6's 17 streamlines ran serially on every
  call (30 ms, against 7-12 on 8 threads), and a short range of dear
  elements never fanned out from 10 threads up. The floor is two elements,
  the fewest a fan-out can split; above it the costs decide.
- Advection on a GPU runs in launches of a bounded number of steps, each
  going on where the last paused, sized to about 0.2 s at the last launch's
  pace (the first takes 16 steps). One launch carried every particle's whole
  path, and a GPU driver resets a device whose launch runs past its limit:
  the ONERA M6's streamlines lost headroom's Level Zero device every time
  (7.5 s there; 2 s by default on Windows), and a lost device takes every
  array of the process with it. The office port's one launch took 4.9 s.
  A pause keeps each particle's position, time, steps and status, whether it
  stepped in this call (a hand-off between pieces needs it) and the cell it
  was last found in, so the paths are one launch's, bit for bit, on the CPU
  and on Metal. The CPU still runs one launch.
- A particle pushed across a mesh boundary that landed inside and went on
  took its next whole steps from a stale state: its RK4 stages placed at the
  bisection's last trial size rather than the step's, and, when a trial's
  stage had left the mesh, starting mid-step on the trial's stage
  velocities. Some such particles then stopped as if seeded outside
  (`SUCCESS` cleared). Particles that run along a curved wall, an
  aneurysm's, changed path: 82 of 20,000 seeds there.
- `carry`, `visible`, `owned_values` and `orient` run on their dataset's
  device. Made public for filters of one's own (#163), the first three had
  only been called from inside algorithms that had already made that device
  the default; called directly they allocated on the default device, and
  failed with "arrays on two devices" (six of `test_public_filters`'
  rewrites in a CUDA run, after an earlier test left CUDA the default).
  `orient` failed the same way on a topology on another device, and
  `without_hidden` and `refuse_hidden`, which the built-ins call, allocate
  on their dataset's device too. The "Write
  a Filter" chapter's `triangulate` makes its `ConstantArray` on the data's
  device.
- A compiled CPU kernel bound to another device's arrays raises a
  `TypeError` naming the kernel and the argument, where it wrote device
  pointers from the host and segfaulted (CUDA arrays, met through the Warp
  backend's run of `test_parallel_dims.py`). Arrays bind through
  `DeviceBuffer.host_address`, which only host memory has: the CPU's, and
  Warp's on its CPU device. A kernel call never got that far, since
  dispatch picks a device that can address every array.
- A repeated `extract_surface` of a mesh whose faces were never derived
  costs only the carry again. The fresh boundary (#157), which finds the
  surface without deriving every face, kept nothing, so every call paid
  for it: on jura, 20M hexahedra's warm surface went from 5.7 ms to 447 on
  the CPU (1.5 to 28 on CUDA). The topology now keeps the surface it found;
  5M hexahedra's repeated call on an M1 Max takes 0.3 ms, against 55-150.
- `np.from_dlpack` of a GPU array (CUDA, HIP, Level Zero) raised
  `SystemError` in place of NumPy's own error: the capsule's destructor, a
  ctypes callback, met and cleared the pending exception. C now gets native
  destructors.
- `point_normals` gave a line of points (no plane) an arbitrary normal, and
  on CUDA `[0, 0, 1]`: the least eigenvalue counts as repeated within the
  closed form's rounding, not only when exactly equal.
- A mesh with cells of more than one dimension (a surface's triangles among
  tetrahedra, as Gmsh and Exodus meshes carry): `cell_geometry` measures each
  cell in its own dimension, and `net_flux`, `perot` and `divergence` give its
  lower-dimensional cells zero; all three failed inside kernel resolution
  ("no @tack.func method 'side_position'"), and `perot` left those cells
  unwritten. Found with Viskores' test datasets, now in the tests
  (`_viskores_datasets.py`, measures held to Viskores' expected values).
- `as_polyhedra` refuses an inside-out cell beside an upright one, which no
  polyhedral face can record, saying so; `contour` and `clip` of the result
  failed later, with faces that "do not close" and a pointer to
  `check_winding`, which passes such cells.
- `tetrahedralize` and `triangulate` of a collapsed cell (repeated points, a
  pyramid written as a hexahedron) leave out its pieces with a repeated
  point, which measure nothing; VTK keeps them, but their repeated faces made
  every filter that derives faces refuse the output.
- `vtk_to_dataset` of a grid with a point array and a cell array of one name
  (VTK keeps them apart) kept only the cell array, so a contour of the name
  found nothing: the cell array is now the field `"<name> (cells)"`, with a
  warning. Viskores' `mixed-cell-shapes.vtk` has such a pair.
- `contour` and `clip` of polyhedra with a NaN in the field: the tracing took
  a NaN as neither above nor below the level, and its faces did not close
  ("check_winding"); a NaN is now below every level, as the shape path's
  cases have it, and an inside clip keeps it, so the clipped volumes are the
  shape path's on both sides.
- `contour` of a 2D mesh with a NaN in the field: the first crossing was
  found with `< iso` but crossings paired with `>= iso`, so fewer lines were
  written than counted and the rest held whatever `empty` gave them -- read
  as indices, a bus error now and then. A NaN is below the level there too.
- Point filters on GPUs (the validation round on mustafar-linux, headroom
  and illyad, 2026-10-25):
  - `PointLocator.neighbors` and `nearest` ran on the default device when no
    Tack array was among their arguments (the locator's own points, or host
    query points), and failed with arrays on two devices. The locator now
    has its dataset's device, as `CellLocator` does.
  - `voxel_downsample(keep="nearest")` broke a tie the other way on CUDA, HIP
    and Level Zero: a voxel of two points has them equidistant, and a GPU
    fused the squared distance into multiply-adds. Distances that decide a
    neighbour, the k nearest, a friends-of-friends link or a voxel's point
    are now named products (`squared_length`), rounded alike on every
    backend, as implicit functions' values already were.
  - Level Zero compiles with `-cl-fp32-correctly-rounded-divide-sqrt`: its
    f32 division (2.5 ulp) and square root (3 ulp) put centroids and means a
    bit off CUDA's, HIP's and the CPU's.
  - The docs said the point filters' sums had the same bits on every backend.
    They have them from run to run; counts, labels, neighbours and kept
    points are the same on every backend, and sums agree to rounding.
- GPU-aware MPI with HIP arrays: Tack's HIP arrays come from the
  stream-ordered pool (`hipMallocAsync`), which MVAPICH-Plus 4.1's UCX took
  for host memory (an assertion, or a segfault, at the first send; illyad).
  `World(comm, gpu_aware=True)` now hands such an MPI device copies in
  `hipMalloc` memory and receives into it (`Backend.mpi_direct`,
  `Backend.allocate_mpi_array`); the exchange runs at 36.8 GB/s a rank on
  the MI210s, against 44.6 for `hipMalloc` arrays sent as they are.
- GPU-aware MPI with CUDA arrays, the same way: Cray MPICH 9.1 could not
  export Tack's CUDA pool memory (`cuMemAllocAsync`) to another rank on the
  node ("Invalid count") and libfabric refused it across nodes (Perlmutter's
  A100s). Sends go as copies in `cuMemAlloc` memory and receives land in it:
  22.2 GB/s a rank over CUDA IPC on one node, 5.9 across two. `World`'s
  docstring says what such an MPI needs of the launch: each rank's device
  made before MPI starts, and every GPU of a node visible to its ranks.
- `slice` and `slice_plane` of a curved dataset (an order-2 geometry) raised
  `NotImplementedError` since #93 made `contour` refuse order-2 fields: the
  implicit function's values are in the geometry's space. They are now
  projected into order-1 H1 first, so the cells are cut linearized at their
  corners, as before #93. Example 43, which contoured an order-2 field, now
  contours its order-1 interpolant. Found on mustafar's CUDA round.
- Face derivation on AMD GPUs: `_sort_buckets` sorts a bucket of up to 16
  entries in a local array and writes it back once, instead of by insertion
  in global memory, where each shift is a store the next comparison reads.
  1M hexahedra on an MI210: the sort 2.48 to 0.76 ms, `faces()` 9.2 to 7.5,
  a fresh `extract_surface` 11.6 to 9.8; unchanged on an H100 and the CPU.
  Found on illyad's round.
- `tetrahedralize` over the pieces of a partitioned dataset splits each face
  pieces share along the same diagonal on both sides. A structured piece
  alternated its hexahedra by the parity of its own (i, j, k), so a piece
  starting at an odd index split the shared quads the other way; it now adds
  the topology's `offset`, the grid index of its first point, which `split`
  sets and `vtk_to_dataset` takes from an extent (`StructuredTopology(...,
  offset=)`). Other pieces split from each cell's corner of smallest local
  id, which differs between pieces; they now rank corners by global id where
  the dataset has global ids. A single dataset's tetrahedra are unchanged.
- The CPU threading policy kept fanning out kernels whose threads contend
  (many atomics on a few counters: a cell-type histogram over one type, a
  hot bucket), at 8-9x their serial time on 28 cores. A fan-out measured
  slower per element than serial was folded into the serial estimate, and
  the threshold still credited threads with a 10% gain. Now, in a kernel
  with atomics, such a fan-out is settled by one whole-range serial run: if serial wins, the kernel is
  contended and runs serially, with the back-off rechecks still trying
  threads now and then. jura: histogram 41.2 to 4.8 ms (one thread 4.6);
  yavin, one atomic counter over 1M elements: 39.2 to 2.3 ms. Found and
  fixed on jura.
- Implicit functions (`Plane`, `Sphere`, `Cylinder`, `Box`, `Planes`) give
  the same bits on every backend: each product in `value` is named, so the
  float contract rounds it on its own and no backend fuses it into a sum.
  A slice through grid points made 1015 triangles on Metal and 883 on the
  CPU (Metal's fused multiply-adds left noise about zero where the CPU had
  exact zeros, which `contour` merges); both now make 883.
- `as_polyhedra` and `extract_surface` scanned their faces' point counts (4
  a face) into the mesh's own id type, which a mesh is given for 12 per
  cell: a structured grid of 170M cells, or 120M hexahedra that share no
  points, still on 32-bit ids, wrapped the offsets. They now widen to 64 bits
  when the faces need it. Found by an audit of every scan in Tack; the other
  46 were covered by their bounds.
- A point just outside a pyramid, beside its apex, was located in no cell
  though within the locator's tolerance: Newton runs off there. Within 0.2%
  of the pyramid's size of the apex, it is now placed just past the apex,
  outside the hold margin, so it is near the pyramid (a cell holding it
  still ranks first) and takes the apex's value.
- A point at a pyramid's apex was located in no cell: every `(r, s)` at
  `t = 1` maps to the apex, so Newton's Jacobian is singular there and it
  did not converge. `Pyramid.world_to_parametric` now takes a point within
  `shapes.APEX_SNAP` (1e-6 of the pyramid's size) of the apex to be at
  `(0.5, 0.5, 1)`. In `vtkCellTypeSource`'s pyramid grid, all 18 apexes were
  found by no cell; both searches find them now. A point just outside a
  pyramid beside its apex, on the mesh's boundary, is still not found.
- `CellLocator.find`, `probe` and advection: which cell held a point on a
  face, edge or vertex that cells share was the sign of rounding noise, so
  the searches from the points and from the cells could put a mesh point in
  different cells, on the CPU (hexahedra, tetrahedra, wedges, pyramids) as on
  CUDA. A cell now holds a point within 1e-5 of its parametric domain
  (`shapes.HOLD_TOLERANCE`), so every cell that has a shared point holds it
  and the smallest id wins, in both searches and on every backend.
- CUDA: a product bound to a name, or returned from a device function, was
  fused into a later statement's sum (NVRTC's `--fmad=true` fuses across
  statements: all of 100k values on an RTX 4060 Ti), against the float
  contract's one rounding per named value. The CUDA generator now emits
  such products as `__fmul_rn`/`__dmul_rn`; a product inside a sum may
  still fuse, as the contract permits.
- DLPack: Tack set argument types on `ctypes.pythonapi`'s capsule
  functions, which are one object for the whole process, so its types and
  another library's replaced each other. Imported after Warp, Tack made
  Warp's capsule destructor raise `ArgumentError` at exit; imported before
  it, Warp's made Tack's destructor miss its capsule, and every array
  exported through DLPack and never consumed stayed pinned, its device
  memory never freed. Tack now binds the functions with prototypes of its
  own and touches nothing shared.
- `contour` read only an order-2 `H1` field's corner values, so a quadratic
  that rises inside a cell from zero at its corners gave no surface,
  silently. It now refuses an order-2 field (`NotImplementedError`) on
  every path, until cells are subdivided for contouring.
- CUDA: Tack works in the device's primary context (retained, and released
  when its last backend goes) instead of creating its own. PyTorch, CuPy and
  Warp use the primary context, so a launch of Tack's after one of them made
  it current no longer fails with `CUDA_ERROR_INVALID_HANDLE`. A context an
  embedding application made current is still adopted as before.
- `CellLocator.find`, and so `probe`, located a point in the lowest-numbered
  cell within the tolerance (0.1% of a cell's box diagonal), whether or not
  it held the point, and extrapolated there. On a Delaunay mesh of 16k
  tetrahedra, 2006 of 75k probes were wrong, by up to 1.7. Now a cell that
  holds the point ranks ahead of one it only comes near, and advection ranks
  its cells the same way. On GPUs without 64-bit atomics (Metal, Level Zero)
  the locator's limit halves, to 2^30 − 1 cells.
- `probe` grouped its points with two radix sorts whenever some lay outside
  the mesh (they share one bucket): 57 launches. `buckets.bucket_groups`
  counts, scans and scatters instead, leaving the unread bucket unfilled:
  19 launches, and on an RTX 4060 Ti 10.5 → 4.0 ms for 100k points.

### Changed

- **Breaking:** the VTK interop needs VTK 9.7.1 or later (the `interop`
  extra requires `vtk>=9.7.1`), and uses VTK's pythonic API throughout:
  keyword constructors, properties, dict-like point and cell data, implicit
  arrays. A one-component `vtkConstantArray` or `vtkAffineArray` in point or
  cell data becomes a `ConstantArray` or `CountingArray` field, and back.
- `key_order`, which merges contour and slice crossings, keeps the bucket
  sort on CUDA, HIP and Level Zero until buckets outnumber keys 64 to 1
  (8 to 1 on the CPU and Metal, as before). On CUDA the buckets were
  1.3-1.7x faster for a contour or slice of hexahedra at 13-20 buckets a
  key, where the radix sort had made them slower since it was introduced
  for memory (5M hexahedra's contour 5.4 to 7.8 ms); on the CPU radix is
  faster there (0.7-0.8x), and Metal goes either way.
- The Visualization Guide and `advect`'s docstring say when to advect on
  the CPU: each particle is one thread, so below a few thousand seeds a CPU
  copy of the mesh is usually faster than a GPU (the aneurysm's 25 seeds
  8.4 ms on 28 cores against 32 on an RTX 6000 Ada; 20,000 seeds 871
  against 331).
- `CellLocator` takes its cells' bounds on the device, a GPU's threads
  each over every k-th box and the CPU's over a block, and reads back only
  the partial results. It read every box back and reduced them with NumPy:
  on the ONERA M6 (46.9M cells) that was 1.0 s of the locator's 1.4 s
  build on an M1 Max's GPU, and over PCIe on a discrete GPU (jura's CUDA
  build took 4.9 s, against Viskores' 3.0). The M6's build is now 0.45 s on
  Metal and 1.7 s on the CPU (2.7 s); the bounds, so the grid and every
  result, are the same bit for bit.
- The cell locator bins cells on two levels, as Viskores'
  `CellLocatorTwoLevel` does: a coarse uniform grid of about 32 cells a bin,
  each bin a uniform grid of leaves sized by its count, about 8 cells a leaf.
  One level of about a cell a bin held up to 2.1M cells in a bin near the
  ONERA M6 wing (46.9M cells graded toward the wing in a far field a hundred
  chords wide), so a location there scanned 164k candidates on average, and
  a GPU's threads waited for their group's worst: Tack's streamlines on the
  M6 took 27.9 s for one seed on CUDA against Viskores' 3.5 s, and 230 s for
  17 on an M1 Max's GPU. Now the largest leaf holds 13,918 cells, and the 17
  streamlines take 0.36 s on Metal and about 4 ms warm on the CPU (1.5-2.3 s
  before). The build is faster (M6 5.6 s to 2.8 s on the CPU) with fewer
  entries (8.8 to 5.7 a cell); the aneurysm's 8.7M tetrahedra build in 0.68
  s (0.83), 12.9 entries a cell (7.8), and probe and streamlines there are
  as fast as before. Traces and probes are the same, bit for bit: the leaves
  only propose cells, and the search ranks them as before. Viskores sizes
  leaves at 2 cells; a bin's count is of the boxes overlapping it, a
  tetrahedron's box about six times its volume, and at 2 the aneurysm's
  tetrahedra were each entered 34 times (296M entries). A bin's leaves a
  side are rounded, where Viskores truncates: 32 cells a bin over 8 a leaf is
  1.59 a side, which truncated left every bin of a small, even mesh one leaf.
  tack-examples' fire port (10,462 cells, about 41 a bin) scanned 43
  candidates a location, against one level's 6.6, and its streamlines took
  twice as long on CUDA, HIP and Level Zero (jura's CUDA: 55 ms to 105).
  Rounded, 12 candidates (jura measured 83 ms with leaves about that size); the
  aneurysm 99 (110) at 15.6 entries a cell, the M6 unchanged, and the
  streamlines on the CPU as fast. `CellLocator(data, levels=1)` (Added) is
  the one level again, for meshes like the fire's.
- The CPU threading policy fans out a short range of costly elements on its
  first dispatch, and balances it. A range too short for a timing slice ran
  whole on one thread, and the first recheck ran it whole again; fanned out,
  17 elements went to 8 threads in chunks of 3. Now one element is timed
  first: a cheap one changes nothing, a costly one (100 µs or more) starts
  slices until one lasts 20 ms, and the rest fans out; a recheck believes a
  sample that long; and a fan-out's chunks hold at most about 20 µs of
  estimated work, so costly elements go one a claim. 17 streamlines on the
  ONERA M6 wing: the first two calls 8.8 and 8.5 s to 2.4 and 2.1, steady
  2.7 to 1.6 (M1 Max, 8 threads); an aneurysm's 25 steady 1.5 to 1.1-1.4 ms.
- Streamlines and `advect` try the cell a particle was last found in before
  searching the locator's bins. The cell is taken only where it holds the
  point well inside (by 1e-3 in its parametric coordinates, a hundred times
  the tolerance for holding a point), where no other cell of a mesh whose
  cells do not overlap can hold it, so the traces are the search's bit for
  bit; near a face, and in pyramids, surfaces and polyhedra, the bins are
  searched as before. RK4 streamlines on an aneurysm's 8.7M tetrahedra went
  from 7.4 ms to 1.7 (VTK on 8 threads: 3.6), and on the ONERA M6 wing's
  46.9M cells, with its boundary layer of wedges, from 4.9 s to 1.0 (VTK:
  3.9).
- Matching points across many pieces in one process no longer sends a
  message from every piece to every other. `tack.communication.sort_by_key`
  joins the blocks' sorted keys and cuts them where the splitters do when
  every block is on this rank and one device, and the matching behind
  `generate_global_ids`, `ghost_cells` and `merge_pieces` hands each piece
  its copies on the host there. The copies of a value are grouped from the
  sorted keys, sorting by value only where two values hash alike, instead
  of `np.unique` over rows. On a simulation's 512 pieces (5.5M voxels),
  global ids went from 83 s to 9.0 (VTK on 8 threads: 10.4) and a layer of
  ghost cells from 184 s to 28.7 (VTK: 27.3). Across MPI ranks the messages
  are as before.
- `merge_pieces` of unstructured pieces gathers cells' point ids in one go
  instead of slicing them a cell at a time in Python: 8.0 s to 0.9 s to merge
  an aneurysm's ten pieces (8.7M tetrahedra).
- A few crowded points no longer send a mesh's face derivation to the slow
  sorted path. Faces go into buckets by lowest point, and one thread sorts
  each bucket. Any bucket over 256 faces used to fall back to the sort, and
  an aneurysm's 8.7M real tetrahedra had one point of 266 among 1.5M. The
  test is now the sorting work: the buckets' squared sizes at most 512 per
  face, and no bucket over 8192. A fresh mesh's `extract_surface` there went
  from 930 ms to 350 (VTK on 8 threads: 532).
- Cold compiles cost less. Walking the IR uses an explicit stack, not
  nested generators, which handed each node up once per level of depth.
  Lowering copies syntax trees directly rather than through `copy.deepcopy`.
  Weak literal locals are found in one rewrite of the body, and copy
  propagation leaves alone the statements it has nothing to replace in.
  A cold probe of a mesh of five shapes went from 2.5 s to 2.1, with the
  generated code identical (LLVM IR hashed for 470 variants). Point links
  sort each bucket by entry alone, without reading keys every entry of a
  bucket shares.
- Filters hold less memory at scale, measured beside VTK's by the new
  `benchmarks/vtk_compare/memory.py`, which samples the allocator's bytes in
  use through one call in a process of its own. At 20M hexahedra on the CPU:
  - `contour`'s peak is 183 MB, down from 671 (VTK 74); `slice_plane`'s is
    294, down from 725 (VTK 319). Merging a few million crossings no longer
    allocates bucket counts and offsets over every point: `key_order` radix
    sorts keys that are far fewer than their buckets. The per-cell counts are
    scanned in place.
  - `extract_surface` of a fresh mesh peaks at 2.1 GB, down from 4.0 (VTK
    1.5); `faces()` holds less while it works too. Past 20M hexahedra the
    fresh boundary takes the points in ranges, holding at most 2 GiB of face
    records at once, for the same surface. At 100M hexahedra it takes 1.46 s
    and peaks at 4.7 GB, against VTK's 1.47 s and 7.6 GB; in one pass it
    took 3.9 s. A face record no longer
    stores its lowest point, which its bucket already gives. Each bucket
    counts its faces and numbers them in place of per-record flags, run ids
    and slots, and the surface's rows come from each boundary face's cell
    rather than a slot for every (cell, face).
  - Cell to point of a cell field on cells of one shape reads the cells'
    values through the point links, rather than a contribution for every
    corner (640 MB at 20M). At 20M hexahedra its peak went from 1.7 GB to
    1.07 (VTK 0.99), and its warm time from 25 ms to 12 (VTK 96); at 100M
    tetrahedra it peaks at 1.9 GB against VTK's 3.4.

  Every filter runs at 50M and 100M hexahedra and tetrahedra.
- A fresh mesh's first filters cost less at scale. Faces are derived by a
  counting sort of the (cell, face) records into buckets of their lowest
  point, each record placed once and each bucket sorted in place, with
  rows and sides from the cells in their order (the same faces, id for id);
  `extract_surface` of a mesh whose faces are not derived keeps the faces
  of one cell from those records without deriving the whole incidence; and
  point links of a one-shape mesh bucket its connectivity as it stands. At
  20M hexahedra on 8 threads, a fresh `extract_surface` went from about
  430 ms to 193 (VTK 249), at 20M tetrahedra from about 300 to 166 (VTK
  216).
- Metal reuses the buffers of arrays that have died (1 MiB or more, by
  capacity): a new buffer's pages are mapped and cleared on first touch at
  about 13 GB/s, so a filter's large temporaries cost more than its kernels
  (640 MB took 50 ms to first fill). At 20M hexahedra on an M1 Max,
  threshold went from 67.7 to 25.4 ms, contour 41.6 to 28.7, slice 50.1 to
  32.3, cell centers 14.7 to 6.8 (VTK on 8 threads: 152, 73, 59, 301). A
  reused buffer is not cleared, so `tack.zeros` fills it; a new array's
  contents were always unspecified.
- Small meshes pay less around their kernels: filters keep their constant
  tables (clip's cases, corner orders) on each device instead of uploading
  them per call (`_common._table`); `exclusive_scan(..., close=True)` writes
  the total at `output[n]` in the scan's own launch, so CSR offsets need no
  launch of their own; and clip scans its five kinds of counts in one
  launch below 2048 cells. A clip of 360 triangles went from 1.0 ms to 0.49
  (VTK's `vtkClipPolyData` 0.14), from 28 launches to 17.
- `extract_surface` of a 2D mesh, by default, is the mesh itself -- its cells
  passed through, hidden ones left out -- as VTK's geometry filter passes
  polygons; it was the boundary edges, which `extract_surface(data,
  boundary_faces(data))` still gives.
- `gradients` of 2D cells -- triangles, quads, pixels and polygons, in a 2D
  mesh or among 3D cells -- lie in the cell's plane, as VTK's and Viskores'
  do (matched to `vtkGradientFilter` and `vtkCellDerivatives` on a curved
  surface, and to Viskores' `UnitTestGradientExplicit`); they were zero. A
  polygon's is Green-Gauss over its edges, exact for a linear field. Lines
  and vertices still give zero.
- `cell_geometry` and `cell_quality` of shape cells no longer derive the
  mesh's faces: a shape's faces walk from its tables (`_FaceWalk` is in every
  shape cell's domain view), so on a fresh mesh of 1M tetrahedra volumes take
  6.5 ms instead of 24 (VTK's `vtkCellSizeFilter` 39 ms); polyhedra and
  polygons still derive theirs. Deriving faces computes each side's
  orientation in the pass that matches the sides (1.5 ms less at 1M
  tetrahedra).
- `uniform_grid` takes an origin and spacing of one value per size (a 2D
  image no longer needs a third spacing) and a 2 x 2 direction for a 2D
  image. `DataSet.rebased` keeps an image an image, its corner moved in double
  precision, and a rectilinear grid its axes: a raster at survey coordinates
  rebased near them holds its points exactly, and stays one to deposit onto.
- The documentation's datasets and visualization chapters are now the
  **Visualization Guide**, a tab of its own (`docs/vis-guide/`) with
  `tack.dataset`'s reference and design records; the User's Guide is about
  kernels. Pages moved without redirects. New chapters: Point Clouds and
  Particles (LiDAR cleaning and gridding, SPH resampling, halos in a periodic
  box, each a checked example) and Algorithms Across Pieces (split from Work
  with Data in Pieces, with running over MPI ranks and point clouds in
  pieces).
- **Breaking:** `Planes(origins, normals)` follows the data's precision, as
  the other implicit functions do, and takes no `dtype`: filters evaluate a
  copy of its planes in the geometry's floating type on its device, made
  once. A plane at x = 0.1 was off by about 1e-9 on f64 data unless
  `dtype=tack.f64` was asked for.
- `tetrahedralize` makes tetrahedra that meet face to face, as VTK's
  `vtkDataSetTriangleFilter` does. Viskores' fixed tables split each
  hexahedron the same way, so neighbours cut their shared face along
  different diagonals: on a 2 x 2 x 2 cube of hexahedra, `extract_surface`
  of the tetrahedra returned every inner face too (96 triangles for 48).
  Now a structured grid's hexahedra take 5 tetrahedra, the two mirror splits
  alternating with the parity of (i, j, k), and any other cell is the cone
  from its corner of smallest point id over the faces without it, each
  quadrilateral face split from its own smallest corner, whatever order the
  cells and points come in: hexahedra and voxels give 6 tetrahedra (were 5),
  wedges 3, pyramids 2, as VTK's counts.
- `probe`, `advect` and `streamlines` given no locator reuse the one the
  mesh's topology keeps (`cached_locator`), instead of building one per
  call: probing 100k points in 1M hexahedra again takes 13 ms instead of
  48 on an M1 Max's CPU. A locator records its geometry's state, and is
  rebuilt (the kept one) or refused (one passed in) once Tack has written
  the positions, through a write count on every array's storage
  (`DeviceBuffer.version`, which kernel launches and host writes keep, at
  no measurable cost per launch). A locator passed in now serves any
  dataset of the same topology and geometry, not only the dataset it was
  made from. Writes through memory shared with another library are not
  seen.
- `contour` and `slice` where the isovalue equals a point's value: the
  crossings of every edge at that point are now that point, once, and a
  triangle, polygon or line left with two corners at one point is dropped,
  as warp-simdata does. Before, each edge's crossing there was its own
  point, and the cells between them had no area or length: 702 of 45k
  triangles on a 1M-hexahedron grid whose plane of points lay on the level,
  23% of the triangles on 10k tetrahedra. The area is unchanged; the cell
  and point counts now differ from VTK's and Viskores', which keep them.
  On every path: shapes, polyhedra, 2D lines and per-cell (`L2`) lines.
- A topology made from a stored cell-types array groups its cells 16× faster
  on the CPU at 1M cells (36 → 2.2 ms), 7× at 100k: the types are counted by
  chunks into private tables, with no atomics. With one counter per type, a
  mesh of one type, as most readers give, put every worker on one atomic
  counter. A fresh unstructured mesh paid this before its first filter
  (found comparing with warp-simdata on the CPU).
- `gradients` and `flow_quantities` work on polyhedra, which have no
  reference element: each cell's gradient is Green–Gauss over its faces,
  each fanned into triangles from the mean of its points, which is exact for
  a linear field and, on a parallelepiped, the trilinear gradient at its
  center. At the points it is the average of the cells' gradients, as on
  shapes. Polygons and polylines get zero, as lower-dimensional cells do.
- `cell_centers` and `values_at_centers` work on polyhedra, polygons and
  polylines: a cell's center is its cell point, the mean of its distinct
  points, and point data takes the mean of their values there (the value
  of an interpolant linear on tetrahedra fanned from that point, so exact
  for a linear field); cell data is its own value.
- `CellLocator` and `probe` work on polyhedra, locating points in
  sub-tetrahedra: each face fanned from its points' mean, the fans from
  the mean of the cell's points. Point data is linear on each (exact for
  a linear field, continuous across faces). `find` returns `(cells, tets,
  pcs)` there; field views evaluate with `tet_value(c, t, pc)`, and the
  cell view gives `locate`, `cell_point`, `face_point` and `tet_jacobian`.
  A cell not star-shaped from its cell point is refused.
- `advect` and `streamlines` run through polyhedra, located in the same
  sub-tetrahedra (the kernel's `_PolyhedralMesh` reuses the views'
  location code), with point velocities linear on each and cell
  velocities constant: RK4 through a linear field is exact, and leaving
  the mesh bisects and pushes out as on shapes.
- Implicit topology arrays. An `UnstructuredTopology`'s `types`, `offsets`
  and `connectivity` may be implicit arrays, kept as they are rather than
  stored: a `ConstantArray` of types for cells all of one shape, a
  `CountingArray` of offsets for cells all of one size, and a
  `CountingArray` connectivity for cells that each have their own points
  (`tack.dataset.topology.uniform_cells` makes the first two). Filters
  whose cells are all one shape now give them: `contour` and `slice`,
  `tetrahedralize`, `triangulate`, `extract_edges`, the point extractions
  and `probe` (vertex cells: all three implicit), and `threshold`,
  `extract_cells`, `extract_geometry` and `mask` of a topology of one shape.
  A million triangles store their 12 MB of connectivity and nothing else,
  against 5 MB more before. `dataset_to_vtk` and `vtk_to_dataset` map them
  to and from VTK's `vtkConstantArray` and `vtkAffineArray`, through VTK's
  pythonic API (`ug.cells = (type, vtkCellArray(offsets=...,
  connectivity=...))`, `cells.offsets_array`, `grid.cell_types`). Code that
  reads a topology's arrays as `tack.Array`s should use `numpy()`,
  `np.asarray` or `tack.arrays.materialize`, which accept both.
- **Breaking:** `CellLocator.find` returns `Locations(cells, pcs, tets)`, a
  named tuple of three on every dataset, where it returned `(cells, pcs)`,
  or `(cells, tets, pcs)` on polyhedra. `tets` is `None` except on
  polyhedra. `cells, pcs = locator.find(p)` becomes
  `cells, pcs, _ = locator.find(p)`, or reads `.cells` and `.pcs`.
- `CellLocator.find` and `probe` search from the points where cells can be read
  by id (`tack.dataset.by_id`: an order-1 geometry over the linear shapes,
  structured grids, polyhedra): one launch over the points instead of two
  passes over the cells and two groupings, and `probe` reads point and cell
  data by cell id, one launch per field. Advection shares the same search
  and evaluation. Probing 100k points warm: 13.5 → 5.8 ms (10k cells) and
  30 → 16 ms (1M) on an M1 Max's CPU, 15.3 → 8.3 ms and 23.5 → 6–8 ms on its
  GPU. The cell-side search remains for what `by_id` cannot serve, and for a
  fresh locator's first query of few points in many cells, which it answers
  without building the cell bins; both give the same answer.
- Structured grids derive their faces and edges by arithmetic, in one pass
  over the cells with no sort: ids, sides, orientations and signs identical to
  the general derivation's. On a grid of 1M hexahedra, faces 24 → 7.9 ms and
  edges 22 → 9.5 ms on an M1 Max's CPU, 32 → 13.6 ms and 35 → 7.8 ms on its
  GPU; up to 7× on small grids.
- `CellLocator`, `probe` and advection run on polygons, and `CellLocator` and
  `probe` on polylines. A polygon is fanned from the mean of its points into
  triangles, and a point within the tolerance of one is located there (held
  when its projection falls in it), point data linear on each (exact for a
  linear field); a polyline locates on its segments, point data linear along
  them. Polygons not star-shaped from their mean point are refused, as such
  polyhedra are.

## 0.5.0 — 2026-10-22

The headline: the API freeze. Arrays are NumPy-style (`tack.Array` is
storage; "field" means a dataset's field only), devices are values
(`tack.device("cuda:1")`), kernels use NumPy's and GLSL's names in place
of Taichi's, and the dataset package is `tack.dataset`, with one name per
operation: see the **Breaking** entries under *Changed*. Around it:
several devices of one type in one process, datasets that compute on their
own device, launches queued on every GPU backend with `asyncio` waits,
compiled kernels kept on disk, a debug mode that checks every array index,
a CPU thread pool compiled from LLVM IR, indexable device classes with
`tack.arrays`' implicit arrays in the core, and structure-of-arrays
storage. Windows works for the first time, on the CPU and on CUDA.

Validated on Linux (CPU; CUDA on an RTX 4060 Ti, an RTX 6000 Ada, an H100
and four A100s in one process; HIP on two MI210s; Level Zero on an Intel
Max 1100), macOS (CPU and Metal on an M1 Max) and Windows Server 2022 (CPU,
and CUDA on a T4), with debug mode and both id widths of the dataset tests,
together with tack-examples' 57 examples. The dataset filters agree with
VTK's at 10k to 1M cells and with Viskores' on CUDA, and run faster than
0.4.0's on the CPU and on CUDA, the backends compared. One thing is untested: memory export
(`Array.export_memory`) on Windows. A GPU in TCC mode, as Data Center GPUs
run on Windows Server, cannot export at all.

### Added

- Windows. The whole suite passes on Windows Server 2022 on the CPU and
  with CUDA (a T4), after the fixes below: the disk cache stopped writing
  when Windows refused to replace an open file, and CUDA failed on a GPU
  without memory pools. The CPU's fan-out takes the `ThreadPoolExecutor` there, as
  before: the JIT-compiled pool is POSIX only, so a launch needs more work
  before it is worth threading (a fan-out costs 70–130 µs on Windows
  against a few on Linux).
- Indexable objects. A `@tack.device_class` that defines `__getitem__`,
  `__setitem__` and `__len__` as `@tack.func` methods is indexed in kernels
  as an array is: `obj[i]`, `obj[i] = v`, `obj[i] += v` (the index evaluated
  once) and `len(obj)`, which may bound the parallel loop. Several indices,
  `obj[i, j]`, arrive as one vector. One kernel then takes a stored array or
  any indexable object, compiled once for each. An instance tuple of
  numbers, `self.shape = (nx, ny)`, is one runtime scalar per entry, read
  as `obj.shape[k]` with a literal `k`; a new shape does not recompile. A
  class tuple, `shape = (4, 4)`, is read the same way and compiled in. A
  store without `__setitem__`, and an atomic on an indexable object, are
  refused when the kernel compiles.
- `tack.arrays`: the implicit arrays (`CountingArray`, `ConstantArray`,
  `CartesianProduct`, `UniformCoordinates`, `Permutation`, `Concatenate`,
  `View`, `Strided`, `ExtractComponent`, `Components`, `Function`,
  `Transform`, `Cast`, `RandomUniform`, `RandomNormal`) move from
  `tack.dataset.arrays` into tack-core and are indexable objects: any
  kernel takes them as it takes a stored array, `a[k]` and `len(a)`, not
  only through a dataset field. **Breaking:** import them from
  `tack.arrays`; `tack.dataset` no longer re-exports them.
- `tack.algorithms` (scans, sorts, `gather`, `unique`, `reduce_by_key`, the
  statistics, `copy`) take implicit arrays as inputs, read in their kernels
  without storing them, and implicit arrays have `sum`, `min`, `max` and
  `mean` with a stored array's semantics (computed into a temporary, then
  reduced). An implicit array is on the device of the arrays it holds
  (`a.device`), so these run and allocate there.
- Writable implicit arrays: a kernel's store into a `View`, `Strided` or
  `Permutation` lands in the array it wraps (a permutation's is a scatter),
  `Components(x, y, z)` writes each component to its own array, and
  `Concatenate` and `ExtractComponent` write through too. An array is
  writable when what it writes through is; a store into a computed array
  is refused when the kernel compiles, and a read-only stored array stays
  read-only behind a wrapper.
- Structure-of-arrays storage. `tack.soa(x, y, z)` makes a vector array
  (a matrix array with `dtype=tack.mat2()`...) whose components are
  existing arrays of scalars, without copying, so data that arrives one
  array per component (another library's tensors through `from_dlpack`,
  a device pointer through `array_from_ptr`, on the CPU or a GPU) is a
  `tack.Array` as it is. `layout="soa"` on `empty`, `zeros`, `ones`,
  `full`, `array`, `asarray` and the `*_like` constructors (which keep a
  prototype's layout) makes new ones; `a.layout` is `"aos"` or `"soa"`
  and `a.components` gives the component arrays. Kernels index an SOA
  array exactly as an interleaved one, loads, stores, components,
  augmented stores and vector atomics, each component its own kernel
  parameter; one kernel takes either layout, compiled once for each. On
  the host it reads and writes as any vector array, and `copyto` and
  `tack.array(a, layout=...)` convert between layouts. Not available for
  an SOA array: a scalar atomic at a flat component index, and export as
  one buffer (DLPack, `export_memory`, VTK), which its components do.
- `tack.__version__`, the installed tack-core's version, and a docstring
  for `tack` (`help(tack)` said nothing: the docstring followed code).
- NumPy-style arrays. `tack.Array` is backend storage; `tack.dataset.Field`
  is a function space plus coefficients, and "field" means only that now.
  Constructors take the shape first, as NumPy's do: `tack.empty(shape,
  dtype=f32)`, `zeros`, `ones`, `full(shape, fill_value, dtype=None)`,
  `arange([start,] stop[, step], dtype=None)`, `empty_like`, `zeros_like`,
  `ones_like`, `full_like`, `array(obj, dtype=None)`, `asarray`, `concat`
  and `array_from_ptr(ptr, shape, dtype)`. Any NumPy dtype is accepted
  where a dtype is (`np.float32`, `"float32"`). Python floats default to
  f32 and ints to i32 (i64 if a value needs it), since f64 is not on every
  backend; a NumPy array keeps its dtype. Vectors and matrices are element
  types: `tack.empty((n,), tack.vec3())`, `vec(n, dtype)`, `mat2`...`mat4`,
  `mat(rows, columns, dtype)`; `shape` counts elements and `a.numpy()`
  gives `(*shape, 3)`. Data moves with `a.numpy()` or `np.asarray(a)`,
  `await a.numpy_async()`, `tack.copyto(a, host)` (strict, as
  `np.copyto`: the host values have `a.numpy()`'s shape or broadcast to
  it) and `a.fill(value)`. Arrays also have `ndim`, `nbytes` and
  `reshape(*shape)` with one `-1`.
- `asyncio` waits: `await tack.sync_async()` and `await
  a.numpy_async()` wait for the device in a worker thread, so an
  application's event loop (trame, Jupyter, a server) keeps running
  while kernels finish; kernel calls themselves are unchanged. On CUDA
  the wait is an event on the context's stream, on Metal the last
  committed command buffer, on Level Zero a host-visible event signalled
  by a barrier on the backend's command list, on HIP an event on the
  device's stream; on the CPU, whose launches complete before returning,
  the wait is inline. During a 490 ms CUDA kernel another task ran 436
  times while one awaited `sync_async`, and not once under `tack.sync()`;
  during a 685 ms Level Zero kernel (Intel Max 1100), 311 to 384 times;
  during a 1.45 s HIP kernel (MI210), 1353 times.
  Level Zero's `to_numpy`, `read_range` and reductions now wait on such
  an event outside the backend's lock, so another thread may launch
  while one waits. Every HIP wait (`tack.sync()`, reads, reductions) is
  on an event too, through ctypes: hip-python's wrappers hold the GIL
  while the runtime waits, which stopped every other Python thread for
  the length of the kernel, and ROCm's `hipStreamSynchronize` holds the
  stream, so a launch from another thread took the whole wait (350 ms)
  and now takes 60 µs. CUDA reads wait for the stream before they copy,
  for the same reason: a copy to pageable host memory waited with the
  context held, and a launch from another thread took the whole wait
  (910 ms on an H100), now 43 µs.
- Compiled kernels are kept on disk, so a later process starts warm: the
  first contour of a 21³ grid in a new process went from 445 ms (CPU) and
  1.1 s (Metal) to 31 ms on an M1 Max. The lowered kernel and each
  compiled variant are stored, keyed by content; an edited kernel, device
  function, constant or template class, another Tack or another machine
  compiles again. `TACK_CACHE_DIR` chooses the directory (by default the
  platform's per-user cache directory) and `TACK_CACHE=off` turns it off;
  `tack.cache.configure()` does either from Python. For MPI jobs on a
  shared file system, `python -m tack.cache pack` gathers a warm-up run's
  entries into one bundle, which each rank reads once (or rank 0 reads and
  broadcasts, `tack.cache.load_bundle(comm=...)`); under MPI nothing is
  looked up or written per kernel. The entries take at most
  `TACK_CACHE_SIZE` (1 GiB by default); the least recently used go first.
  Every backend stores compiled code: CUDA its PTX, HIP its code objects,
  Level Zero its native binary, with the SPIR-V to fall back on. Debug
  mode's kernels are stored apart from the others.
  See *The Kernel Cache* in the User's Guide.
- Debug mode: `tack.set_debug(True)` or `TACK_DEBUG=1` checks every
  array index in every kernel, one dimension at a time. An
  out-of-bounds access is skipped (a load gives 0) and the call raises
  `IndexError` naming the access, its file and line, the index and the
  extent, and how many more were skipped; an access inside a device
  function names it. It runs on every backend, compiles separately from
  normal kernels, and does not compile per array length. Without it,
  generated code is unchanged.
- `pytest -m quick`, a module per area of the code, 80 s on four
  workers, and `pytest -n auto` for the whole suite across processes
  (pytest-xdist is in the `dev` extra): 4:30 on eight workers where the
  serial run took 28 minutes, with the same counts. See CLAUDE.md,
  "Tests, in three tiers".
- An `interop` extra for VTK and MFEM (PyMFEM), the references the dataset
  tests compare against: `uv sync --extra interop` installs them from the
  lock, where a later `uv sync` used to remove a hand-installed copy. MFEM
  is left out where PyMFEM has no wheels (anywhere but macOS on Apple
  silicon and Linux x86_64).

- Datasets compute on their own device. A topology, field, set or dataset
  is on the device its arrays are on (`.device`), and every algorithm,
  derived entity, `for_each`, `Set` and `CellLocator` runs and allocates
  there, whatever the default device; before, any dataset off the default
  device failed at its first launch ("arrays on two devices"). Parts on two
  devices are refused when a dataset is made. `DataSet.to_device(device)`
  copies one; `uniform_grid`, `rectilinear_grid`, `wavelet` and `tangle`
  take `device=`. Implicit arrays are on the device of the arrays they
  hold: `ConstantArray`, `UniformCoordinates` and `CartesianProduct` take
  `device=`, `to_device` moves one, and one made from arrays on two devices
  is refused.
- Edge sets and `extract_edges`. `Set(data, "edges", ids)` selects edges by
  their id in `topology.edges()`; an edge set is an iteration domain for
  `for_each`, and `as_polyhedra` carries it. `extract_edges(data,
  edges=None)` gives the edges (all of them, or an edge set, its name or
  ids) as line cells on the same points, each from its lower point id to its
  higher, as VTK's `vtkExtractEdges` finds them: values on edges become
  cell values and edge sets cell sets; cell fields are left behind.
- `interpolate(data, function, space)`: a field whose values are a
  `@tack.func` of position at the space's nodes (`H1` of either order, `L2`,
  `Constant`, values on points or cells), evaluated through the geometry
  (curved included) without storing node positions. A node shared by
  several cells is written once, by the first cell that has it; before, a
  quadratic field took projecting the geometry into its space, a stored
  array of node positions, and a kernel over them.
- Order-2 `H1` on triangles, quads and pixels: the six-node triangle and the
  nine-node biquadratic quad, the faces of the tetrahedron's, wedge's and
  hexahedron's order-2 elements. A mesh without quad faces of solids
  (tetrahedra, triangles, quads) no longer derives faces for its order-2
  layout.

### Changed

- The documentation site keeps every release's docs: `/latest/` (the newest
  release, where the site's root goes), `/0.4/` and on, and `/dev/` for
  `main`, with a version selector and a banner on all but the latest.
- `advect` and `streamlines` keep their particles on the dataset's device:
  seeds given as an array of 3-vectors are copied there, the particles'
  positions are the output's geometry as they are, and `streamlines`
  chooses and numbers its paths with scans. Only counts come back to the
  host; the particles and seeds used to go there and back.
- `extract_surface` keeps a solid's order-2 `H1` fields and geometry at
  order 2, the trace of the solid's: a face's corners, edge middles and (a
  quad's) center are the surface cell's nodes, so their values are gathered
  by entity id, not evaluated. It kept only the points' values before; a
  2D mesh's boundary lines still do.
- Offsets and ids that are a linear ramp are computed where they are read
  (`CountingArray`) rather than stored: an order-0 `L2` space's offsets, a
  structured grid's `L2` offsets, and the edge groups' ids, which were also
  rebuilt on every `edges().groups()` call. Order-1 `L2` on an unstructured
  mesh already shared the connectivity's offsets.
- **Breaking: tack.dataset names, one per operation.** `external_faces(data)`
  is `extract_surface(data)`, whose `faces` now default to the boundary.
  `to_points`, `to_cells`, `discontinuous` and the public `traces` are gone:
  `project(data, field, H1(data) | Constant(data) | L2(data) |
  SideTraces(data))`. `point_cloud(data)` is `mask_points(data, 1)`. The old
  `divergence`, an outward sum with no volume, is `net_flux`, unchanged;
  `divergence` is now the finite-volume divergence, `net_flux` over each
  cell's measure. `statistics` returns a `Statistics` named tuple
  (`s.mean`, not `s["mean"]`), and `check_winding` a cell `Set`.
  `clip(..., invert=True)` is `clip(..., inside=True)`, and `contour`'s
  `isovalue` is `value`. The reference states the rules: what each kind of
  algorithm returns, and that the point filters are the cell filters'
  point twins (point fields carried, cell fields left behind).
- **Breaking:** CPU threading policy v1 is removed; the policy that has
  been the default since 2026-08-10 is the only one. `TACK_CPU_POLICY=v2`
  (or unset) is still accepted, and any other value, `v1` included, raises
  `ValueError`. `CPUBackend.policy` and `CPUBackend.margin` are gone (the
  margin in use is `_margin()`).
- The install instructions say how to install from source: Tack is not on
  PyPI yet, and `pip install tack-core` found nothing. The README, the
  guide, the backends reference and the errors for a missing backend now
  give `uv sync --extra ...` or `pip install -e 'packages/tack-core[...]'`
  in a clone.

- **Breaking:** `tack.deprecated` is gone: the first vis worklets
  (`flying_edges`, `compute_normals`, `cell_to_point`, `amr_blanking`) and
  the finite-element helpers in `tack.fe`, with the examples written on
  them (contour, marching cubes, flying edges, point-to-cell, `mini_vtk`,
  the `tack.fe` isolines and isosurfaces). `tack.dataset` supersedes them:
  `contour` for `flying_edges`, `to_points` for `cell_to_point`,
  `gradients` and `project` for the finite-element helpers.
- **Breaking:** `tack-rendering` (path tracer, rasterizer, volume renderer)
  is archived in `archive/tack-rendering` and no longer part of the
  workspace, the tests or the documentation, until the dataset API and its
  implementation settle. Its user-guide chapter, the isosurface tutorial,
  the two cross-package examples and the rendering benchmarks moved with it.
- **Breaking:** the dataset package is now `tack.dataset`, replacing
  `tack.data`. Use `import tack.dataset as td`; submodules move with it
  (for example, `tack.dataset.algorithms`; the implicit arrays have since
  moved on to `tack.arrays`). The dataset model and algorithm signatures
  are unchanged.

- **Breaking:** devices are values, spelled as the array API spells them,
  and `tack.init` is gone with the `tack.cpu`/`metal`/`cuda`/`hip`/
  `level_zero` constants. `tack.device("cuda")` (or `"cuda:0"`, `"cpu"`,
  `"metal"`, `"hip"`, `"level_zero"`) is a `tack.Device`, the same one
  every time; options (`num_threads`, `external_context`) make a new one.
  `tack.set_default_device(...)` chooses the default, `get_default_device()`
  reads it, and `with tack.device(...):` sets it in a block, per thread.
  `tack.set_debug()` replaces `init(debug=...)`; `TACK_DEBUG` is read at
  import. Arrays know their device (`a.device`, `a.to_device(...)`, and
  `device=` on every constructor), and a kernel runs where its arrays are,
  so changing the default no longer strands arrays made before it; arrays
  on two devices are refused, by `tack.algorithms`, `copyto` and `concat`
  under their own names. `tack.algorithms` run on their inputs' device,
  and `tack.sync()` and `tack.sync_async()` wait for every device.
  `"cuda:N"`, `"hip:N"` and `"level_zero:N"` reach every GPU, and
  `tack.device_count(type)` counts them; a bare `"cuda"` or `"hip"` is the
  device the thread already uses (a framework's current CUDA context, HIP's
  current device), else 0. With a second device in use, every CUDA or HIP
  operation makes its own context or device current and restores the
  thread's. DLPack carries the device number both ways.
  `tack.from_dlpack(x)` keeps memory on its own device when the default
  cannot wrap it, as the array API's does: CUDA memory with the CPU as
  default is a CUDA array, host memory with Metal as default a CPU array;
  `device=` still refuses what it cannot wrap. `Backend.init_options`
  is `Backend.device_options`. A warm dispatch costs about 0.4 µs more
  (6.7 to 7.1 µs on an M1 Max) for reading its arrays' devices.
- **Breaking:** kernel values and loops are spelled as NumPy and GLSL
  spell them, and Taichi's names are gone. Vectors are `tack.vec2`,
  `vec3`, `vec4` (N scalars, one scalar for every component, or one
  N-vector); a list of scalars is still a vector. Matrices are `tack.mat2`
  to `mat4` (rows, or N*N row-major scalars), `tack.mat(row, ...)` for any
  shape up to 4x4, and `tack.identity(n)`; on the host the same names are
  element dtypes. A zero-dimensional array's element is `a[()]`, in kernels
  and on the host; `a[None]` is refused. `tack.ndrange` is `tack.ndindex`.
  Removed: `tack.Vector`, `tack.Matrix`, `tack.template()` (an annotation
  nothing read) and `data_oriented`.
- **Breaking** for code that reaches inside Tack: storage is "array"
  throughout the core too. The module is `tack.lang.array`; the backend
  contract's hooks are `allocate_array`, `fill_array` and `reduce_array`;
  the IR's nodes are `IRArrayLoad`, `IRArrayStore` and `IRArrayExtent`;
  messages, docstrings, the language contract and the design pages say
  "array" where they said "field". The User's Guide chapter is
  `02-arrays-and-types.md`.
- **Breaking:** the old storage API is gone, without deprecation:
  `tack.field` (use `tack.empty(shape, dtype)`), `field_from_numpy` and
  `field_like` (`tack.array`), `field_from_ptr` (`array_from_ptr(ptr, shape,
  dtype)`), `Vector.field` and `Matrix.field` (`tack.empty(shape,
  tack.vec(n, dtype))`, `tack.mat(...)`), `a.to_numpy()` (`a.numpy()`),
  `a.from_numpy(x)` (`tack.copyto(a, x)`) and `to_numpy_async`
  (`numpy_async`). `zeros`, `ones`, `full` and `arange` take NumPy's
  argument order. The flat host layout of `Vector.field` and `Matrix.field`
  went with them: a vector array's `shape` counts vectors and its values
  download and upload as rows, and `copyto` refuses a flat array.
  `tack.interop.vtk`'s `vtk_to_field` and `field_to_vtk` are
  `vtk_to_array` and `array_to_vtk(array, ...)`.
  `local_array_like` and `shared_like` remain allocation-only helpers.
- A scan's small levels are one launch: a level of at most 4096 elements
  on the CPU, or one tile on a GPU backend, is scanned in order by one
  thread, and the total is read as one element instead of copied by a
  kernel. A million elements take three launches on the CPU instead of
  eight; a contour at 1M cells makes 26 launches instead of 40 and a
  threshold 18 instead of 33. Floating sums now match `np.cumsum` bit
  for bit through 4096 elements on the CPU and 2048 on GPUs (512 and 8
  before).
- A warm dispatch costs less host time: the fast path keeps each
  array's signature and each buffer's address and byte range once
  computed, holds the variants it resolved instead of looking them up,
  learns each template class's attribute layout once, checks array
  overlap in one walk of the ranges, packs the pool's arguments with one
  `struct.pack_into`, and skips the template scope and the texture
  walks when a call has none. A serial dispatch of a kernel with eight
  array arguments went from 66 to 34 µs on a 2 GHz Xeon, and inside a
  dataset filter the host time per launch from 149 to 130 µs.
- A CPU launch wakes only the pool workers it uses: each worker waits on
  its own mailbox, a launch of `k` threads posts to `k - 1` of them, and
  the rest sleep on, so the `k` of every launch are the same `k`.
  A hot fan-out of two threads on a pool of sixteen cost 11 µs waking
  every worker and costs 4.4.
- `tack.empty` returns uninitialized storage on every backend; `tack.zeros`
  is the call that pays for zeros. The CPU backend used to fill every new
  array on the calling thread, which at 5M cells on eight threads of a
  2 GHz Xeon was half of threshold's and cell-to-point's time and grew
  with the thread count. An array is now first touched by the kernel that
  writes it, and a CPU fill of 256 KiB or more (so `zeros`, `ones`,
  `full`) runs as a kernel through the dispatch, so the threads share it
  and the pages land where they will be used; the executor's threads are
  made under the NUMA interleave policy as the pool's are. The dataset
  filters' fully written flag and offset arrays take plain arrays.
  `Backend.fill_array` is the hook. On Linux, `TACK_CPU_MALLOC=1` also
  tells glibc to keep freed pages (`mallopt`: the mmap threshold at its
  32 MiB cap, no trim under 4 GiB of free heap, the heap grown 256 MiB
  at a time), since a filter reallocates the same temporaries on every
  call and takes their page faults every time: threshold at 5M on 8
  threads of one NUMA node 126 → 104 ms, slice 76 → 65. Off by default:
  it changes `malloc` for the whole process, and unbound on a 28-core
  EPYC it did not pay.
- The CPU backend fans a range out through a thread pool JIT-compiled from
  LLVM IR, with one ctypes call per launch and no Python on the workers'
  path, instead of one `ThreadPoolExecutor` task per worker. A fan-out that
  cost 60 µs per worker on a 2 GHz Xeon (1.2 ms for eight after an idle
  gap) costs a few microseconds, so short launches thread too: the dataset
  filters at a million cells went from 1.05× to 1.9× on eight threads
  there. Workers claim chunks from a counter rather than taking one equal
  share each, so one slowed by a sibling hyperthread or an uneven range
  takes fewer. Dispatches from several
  Python threads take turns at the pool, and a pool whose workers cannot
  all be started is dismantled before the executor takes over.
  `TACK_CPU_POOL=python` keeps the executor, which remains the fallback
  on Windows.
- A dispatch whose argument signature was seen before resolves its
  variant from that signature instead of rebuilding the key, and the
  CPU backend passes array addresses rather than typed pointer objects:
  a warm dispatch costs 40 µs instead of 70 on a 2 GHz Xeon, on every
  backend, which for a filter of forty launches is a few milliseconds.
- NUMA interleave no longer replaces a bound thread's memory policy: a
  process started under `numactl --membind` keeps its binding, and the
  probe at the CPU backend's start puts back the policy it found instead of the
  default.
- CUDA and HIP launches are queued on a stream and return at once; the
  host waits where it reads an array (`numpy()`, indexing, reductions,
  DLPack export) or calls `tack.sync()`. Fills and host writes queue in order
  with the launches, and an array dropped while a queued launch still uses
  it is freed after that launch (stream-ordered memory). A contour of a
  million cells on an RTX 4060 Ti went from 9.6 to 7.1 ms, now the cost
  of its 31 launches' host side alone; on an MI210, from 6.3 to 4.8 ms.
  Errors of a launch surface at the next wait rather than at its call, as
  on Metal.
- Level Zero launches are queued the same way, on one asynchronous
  immediate command list with a barrier after each command; fills and
  host writes queue in order with them (from a private copy of the host
  array, so it may change at once), and a dropped array is freed after the
  work queued before it (the driver's deferred free). On an Intel Max
  1100, 100 small launches went from 8.7 to 2.6 ms, and a contour of a
  million hexahedra from about 24 to 18 ms. Ordering by barriers rather
  than an in-order list: Intel's in-order lists cost about 100 µs of device
  time per kernel on driver 25.05. Copies to the device up to 16 MiB and
  from it up to 64 KiB go through pooled USM host memory: from pageable
  memory the driver does not return from appending such a copy until the
  queue has drained, so a launch whose scalars were uploaded behind a
  680 ms kernel waited 682 ms, now under 1 ms, and 100 small launches with
  a changing scalar take 5.4 ms rather than 8.7.

- A CPU array of 1 MiB or more takes the NUMA interleave policy for its
  range when it is allocated (`mbind`), so its pages spread over the
  memory nodes whichever thread touches them first, a serial launch,
  `from_numpy` or a NumPy temporary included, and keep spreading when
  glibc hands the block out again. Pages already placed on a reused block
  are moved once (`move_pages`, in 2 MiB steps, so no huge page is split).
  A thread bound with `numactl` keeps its binding. On a two-node EPYC at
  28 threads, tet contour's and slice's reused blocks had sat 77–89% on
  one node, and those filters ran 10–20% slower.
- Allocating a vector or matrix array costs a third of what it did:
  shape products use `math.prod`, where `np.prod` made a NumPy array of
  each small shape tuple, six times per vector allocation (10 µs each on
  a 2 GHz Xeon). The small point filters on CUDA (cylindrical and
  spherical coordinates, warp, point transform, point elevation) lost
  80 µs a call at 10k–100k points against 0.4.0, and are now faster than
  it.

### Fixed

- CUDA on a GPU without memory pools, such as a Data Center GPU in TCC mode
  on Windows: every allocation failed, since the backend always used
  `cuMemAllocAsync`. Such a device allocates with `cuMemAlloc`, and a
  dropped array is freed once the stream is idle, at the next allocation
  or sync, because `cuMemFree` waits for the whole device (1.26 s behind
  an unrelated kernel on a T4). Exporting memory from such a device, which
  has no virtual memory management either, now says so.
- The disk cache stopped storing for the rest of the process on Windows
  when another process had an entry open: Windows refuses to replace an
  open file, and the cache took that for an unwritable directory. It now
  keeps the entry already there, since entries are named by their content.
- On Intel GPUs with IGC 2.7.11 (compute runtime 25.05), a vector or matrix
  component selected at a runtime index defined by a conditional
  expression in a sequential loop could read the wrong component: IGC
  miscompiles a chain of 64-bit compares. The selector is compared as an
  i32 (recorded in the vendor workarounds).

- The nearest point of a cell, outside a quad, hexahedron, wedge or pyramid,
  was its position at clamped parametric coordinates, exact only for an
  axis-aligned box or a rectangle (TA-39). It is now the nearest point of a
  solid's faces, or of the quad itself, a quad taken as two triangles (exact
  when planar), as VTK finds it for a hexahedron since 2026-07. `CellLocator`,
  `probe` and advection accept a point within a tolerance of it, so a point
  just outside a skewed cell is found where it can be.
- A parallel loop bounded by a local, `n = x.shape[0]; for i in range(n)`,
  failed at dispatch ("Cannot resolve loop range expression"), and so did
  `len(obj)` for an indexable object whose `__len__` returns an array's
  `shape[0]`. Such a bound is now read from the arguments, and a new
  length reuses the compiled kernel.
- A device-class instance attribute that shadows a class constant with
  something other than a number (`obj.SCALE = [1, 2]`) made every call
  fail with "unhashable type: 'list'". Such an attribute now drops the
  constant, as a subclass attribute does; a method that reads it gets the
  error that names the attribute.
- HIP works with hip-python 10, the newest on PyPI and what
  `tack-core[hip]` installs. Tack imported `hip.LONG_VERSION`, which 10 does
  not have, so HIP read as unavailable and its tests skipped; it also lacks
  `hip.chip`, and returns the output structs of `hipPointerGetAttributes`
  and `hipGetDeviceProperties` instead of filling them, and gives the device
  name as `str`. 7.x keeps working.
- Grids with a size of 1 before another axis -- `uniform_grid((1, 3))`, a
  VTK image of dimensions `(1, m, n)` -- were refused; so were grids of one
  point or none (`(1, 1, 1)`, `(0,)`, `wavelet(extent=0)`). A size of 1 now
  adds no cells in any position, and a grid with no axis of two points has
  none.
- Cells of no volume and faces of no area (coincident points, a grid of
  spacing 0) have finite geometry: measure 0, the centroid at their points'
  mean and zero normals, so the flux through them is 0. Their gradients,
  flow quantities and Perot reconstruction are NaN, as before, and now
  documented.
- A contour or clip crossing beside an infinite or NaN value lies at the
  finite end, where the crossing and the fields carried to it were NaN.
- `algorithms.histogram` and `entropy` refuse a range that is not finite
  (as `numpy.histogram` does), a reversed range and fewer than one bin;
  `entropy` of no values says so, and of one value is `0.0`, not `-0.0`.
- A mesh of line cells (a 1D grid, VTK lines) derived no faces, so its
  `external_faces` were empty and `face_geometry`, `upwind_flux`,
  `divergence` and `perot` failed with an internal error. Faces of lines
  are not derived yet, and asking now raises `NotImplementedError`.
- `extract_cells` takes a cell `Set`, or its name in `data.sets`.
- `dataset_to_vtk` writes a grid of one point or none as a grid.
- On HIP, a variable could hold two values: hipRTC fused a product into one
  read of it while another read it rounded, so `x - x` was the product's
  rounding error rather than zero. A contour of a computed field (such as
  `Function(ramp, n)`) then put some crossings at an edge's end. HIP now
  fuses multiply and add only inside one expression, as the language
  contract says.
- `extract_surface` checked neither face ids nor a face `Set`'s topology:
  an id past the face count, or negative, was read out of bounds and gave
  wrong cells silently, and another topology's set was used as this one's.
  Both are refused now, as `extract_cells` refuses them; out-of-range ids
  raise `IndexError`, counted on the ids' device.
- `tack.algorithms.norm`, `var`, `std`, `absmax`, `count_nonzero`, `dot`
  and `histogram` read a given `n` as scalar components of a vector array
  (`norm(v, n=2)` of 3-vectors took two components); `n` now counts
  vectors.
- Vector implicit arrays (`UniformCoordinates`, `CartesianProduct`,
  `Components`, a vector `ConstantArray`) failed to compile in `gather`,
  `unique`, `reduce_by_key` and the statistics; they give what the same
  vectors stored give. `unique` takes vector keys, stored or implicit.
- A kernel with a `return` shared one result array across calls, so two
  threads calling it at once could read each other's result. It is kept
  per thread.
- `vtk_to_dataset` refused a grid of `VTK_POLYGON` cells, which is how
  `dataset_to_vtk` writes a polygonal topology (a polyhedral contour or
  slice, `as_polygons`); it reads it back as a `PolygonalTopology`. A
  warped or transformed structured grid, which keeps its topology over
  explicit coordinates, could not be exported; it is a `vtkStructuredGrid`,
  and `vtk_to_dataset` reads one.
- 3D `contour`, `gradients` and `values_at_centers` refused a field of
  values on points (such as `point_ids` or a gradient at the points), which
  `project`, `threshold` and 2D contour read as order-1 `H1`; all of them
  do now.
- `Planes` stored its planes in f32 whatever the data; `Planes(origins,
  normals, dtype=tack.f64)` keeps f64 data at its precision.
- `tack.arrays.Strided` given NumPy data kept a NumPy dtype where a Tack
  type belongs; it stores the data as the other implicit arrays do.
  `Cast` converts to all ten scalar types.

## 0.4.0 — 2026-10-13

The headline: `tack.data`, a dataset API in `tack-vis`. Meshes, the
fields on them and over fifty visualization algorithms run on every
backend, and their outputs agree with VTK's on hexahedral and tetrahedral
meshes from 10k to 1M cells, and with Viskores' on CUDA. The core gained
what that work needed: queued Metal launches, workgroup scans and sorts on
GPUs, fills that stay on the device, 2D and 3D grids for `ndrange`, and
device classes that hold and iterate over one another. Some kernels now
compute different results: f64 kernels using float-literal locals, the
statistics in `tack.algorithms`, floating-point scans on GPUs (in the last
bits), and i8/i16 negation on CUDA drivers before 13.3; see *Kernels that
now compute different results*.

Validated on Linux (CPU; CUDA on an RTX 4060 Ti and an RTX 6000 Ada; HIP
on an MI210; Level Zero on an Intel Max 1100) and macOS (CPU and Metal on
an M1 Max), both id widths of the dataset tests, together with the 57
example checks in tack-examples.

### Added

#### The dataset API

- **`tack.data`** (in `tack-vis`): meshes, the fields on them, and the
  algorithms that work on both. It is described in the User's Guide
  chapter *Datasets and visualization* and the *Dataset API* reference.
  - **Topologies:** structured grids; unstructured meshes of the linear
    cells, vertex to pyramid; and polyhedra, polygons and polylines.
  - **Fields:** a field is a space (`H1` of order 1 or 2, `L2`, `Constant`,
    `Values`) and its values. The values may be an implicit array that
    stores nothing, such as a grid's coordinates.
  - **Sets:** named sets of points, cells or faces, carried through
    filters.
  - **64-bit ids** wherever a mesh needs them.
  - **Algorithms:** over fifty, among them contour (and López's on
    polyhedra), slice, clip, threshold, external faces, gradients,
    `project` between spaces, the cell locator and probe, advection and
    streamlines. All run on every backend.
  - **Your own kernels** see a mesh as the built-in ones do, through
    `for_each` and per-shape views.
  - **Interop:** `tack.interop.vtk` converts whole datasets with VTK, and
    `tack.interop.mfem` reads MFEM meshes and grid functions.
- **What the algorithms promise.** They check field ownership before
  dispatch, including empty inputs, and reject locators built for another
  dataset. `dot` and `cross` require matching dtypes, as `composite` does;
  use `Cast` for conversion. Fractional computations convert integer
  storage before arithmetic, so clipping differences do not overflow;
  integer magnitude and logarithms return floating point fields.
  Computation uses f64 for f64 input, otherwise f32, with the
  corresponding precision limits. `statistics` sums integer values exactly
  in f64 (to 2^53) instead of wrapping; its moments use the floating
  precision. Face positions refresh after editing L2 geometry. Shrink
  accepts quadratic geometry through its corner values, and probe samples
  a quadratic target's points while keeping its geometry. Advection and
  host-point probing preserve the source's coordinate precision.

#### Device classes

- A `@tack.device_class` object may hold others as attributes, to any
  depth: `self.base.get(k)` in a method, `obj.base.step` in a kernel. The
  tree is one template argument. Composed objects inline to the code one
  would write by hand, and a class holding itself is refused.
- A kernel can loop over a `@tack.device_class` object: `for c in cells:`.
  The class declares the attributes the loop runs through as
  `__tack_iterate__`, one to three names, fastest first. One makes `c` an
  integer over `range`; two or three make `c` the vector of indices over
  an `ndrange`, which as the parallel loop launches in its own shape. The
  object's methods take `c` as it comes, so one kernel runs over objects
  that iterate differently. See *Iterating an Object* in the User's Guide.

#### Runtime and algorithms

- `tack.sync()` waits for every launch queued on the current backend. It
  is a no-op where launches complete before returning.
- `exclusive_scan` and `inclusive_scan` take `total=False` to skip the
  total: nothing is read back to the host, so on Metal the scan stays
  queued with whatever follows. The radix sort's passes and the dataset
  algorithms that only need offsets use it; a 1M-key sort went from 10.7
  to 9.4 ms on CPU and from 7.7 to 6.3 ms on Metal.
- `argsort` and `sort_by_key` take more than 2^31 - 1 keys, with i64
  indices beyond that count; `argsort(..., index_dtype=tack.i64)` asks
  for them at any size.

### Changed

- `@tack.data_oriented` is now `@tack.device_class`, a name for what it
  does: its objects can be kernel arguments, and kernels specialize on
  their class. `@tack.data_oriented` remains as an alias, so existing
  code (and code written for Taichi) runs unchanged.
- The first visualization worklets moved to `tack.deprecated`, superseded
  by `tack.data` (see *Added*):
  - `flying_edges`, `compute_normals`, `cell_to_point` and `amr_blanking`
    are now under `tack.deprecated.algorithms`;
  - the finite-element helpers in `tack.fe` are now `tack.deprecated.fe`.

  They still import from their new places. `tack.algorithms` no longer
  re-exports them and now holds the compute primitives alone (scans,
  sorts, copies). Change `from tack.algorithms.flying_edges import ...` to
  `from tack.deprecated.algorithms.flying_edges import ...`, or move to
  `tack.data.contour`.
- The examples that used the deprecated worklets now use `tack.data`:
  - the isosurface tutorial, `examples/32_pathtrace.py` and
    `examples/37_insitu_pipeline.py` pass the contour's own device fields
    to the renderer;
  - `tack-vis/31_multiblock_flying_edges.py` is now
    `31_multiblock_contour.py`, one contour per block;
  - the `tack.fe` examples moved to `tack-vis/examples/deprecated/` and
    still run in the examples sweep.

  Examples that save an image write it under `results/`, as the others
  already did, instead of into the working directory.
- Metal launches are queued instead of waited for one by one. The host
  waits when it touches field memory, reduces a field, or calls the new
  `tack.sync()`; an error in a launch surfaces at that wait rather than
  at the call. Results are unchanged. To time a Metal kernel, call
  `tack.sync()` before reading the clock.
- The CUDA backend warns, at its first compile, when NVRTC is older than
  13. NVRTC 12.0 miscompiled one of the ported examples (lattice
  Boltzmann on an H100: density off by up to 1.6e-2, against 2.3e-6 with
  NVRTC 13.2). The warning names the remedy: the `nvidia-cuda-nvrtc`
  wheel for a CUDA version no newer than the driver's, which cuda-python
  finds before a system toolkit.

### Kernels that now compute different results

- `var`, `std`, `norm`, `absmax`, `count_nonzero` and `dot` in
  `tack.algorithms` no longer combine into a one-element f32 (or i32)
  atomic accumulator. Each forms its terms in the inputs' precision --
  f64 if any input is f64, otherwise f32, an integer input converted
  first -- and reduces them as `Field.sum()` and `Field.max()` do, so the
  field-reduction contract applies. f64 data is now summed in f64:
  `var` of 1e8 + 0..999 is exact where f32 gave nonsense. `count_nonzero`
  counts in i64 and no longer wraps past 2^31. Integer products no longer
  wrap before converting, and neither does the mean `var` takes of
  integer data (four equal i64 values of 2^62 had a variance of 2e37).
  `var` returns a Python float, not NumPy's float32, and `absmax`
  propagates a NaN.

- On GPUs, a floating-point `exclusive_scan` or `inclusive_scan` combines
  lanes in tree order, so it can differ from `np.cumsum` in the last bits
  from the ninth element on. CPU results are unchanged.

- A local assigned once, to float literals, takes the precision of what
  it meets where it is read, as the literal written there would: with an
  f64 `x`, `a = 0.1; y = x * a` uses the f64 nearest 0.1. It was an f32
  local, so f64 kernels computed with the f32 rounding of the literal.
  This includes literals a device function returns, such as a cell's
  parametric center returned as a vector of literals, which made shape
  weights f32 on f64 data. A local assigned only literals more than once,
  such as the result of a device function returning literals from
  several branches, takes the kernel's float precision, as a float scalar
  argument does: f64 when a field is f64. f32 kernels are unchanged.

- On CUDA, negating an i8 or i16 value (`-x`, `abs(x)`) and then widening
  it keeps the wrapped result: `-(-32768)` in i16 widens to −32768. On
  drivers before CUDA 13.3 it widened to 32768. NVIDIA's PTX assembler,
  which those drivers run on Tack's PTX, drops the sign extension after a
  16-bit `neg` or `abs`, on every architecture; ptxas 13.3 fixed it. The
  CUDA generator now negates i8 and i16 values with a 32-bit inline-PTX
  subtraction, so no 16-bit negation reaches the driver.

### Performance changes users may notice

- A kernel taking a `@tack.device_class` object no longer compiles anew
  for every length of a field the object holds. The object's fields were
  keyed by their full shape; they are now keyed by rank, and the
  dimensions the code actually bakes in (a row stride, a length used in
  arithmetic) still specialize, as they do for plain field arguments. A
  contour of a 64^3 grid on Metal at an output size not seen before went
  from 36 to 9 ms. The bucket sort's key template recompiled for every
  size of contour, slice and clip; the dataset views likewise hold
  fields of every mesh's size.

- Metal no longer waits about 0.3 ms after every launch: a contour of 100k
  cells, some 76 launches, spent 26 ms waiting. It also lets Metal clear
  new buffers instead of clearing them on the CPU, which was 252 of
  399 ms when deriving the faces of 5M hexahedra.
- `tack.zeros` on Metal takes the new buffer as Metal cleared it. It used
  to fill it on the CPU, and to wait for every queued launch first, a
  round trip of about 0.26 ms, though no launch can use a buffer that
  new. Contour and threshold of hexahedra on an M1 Max: 10k cells
  4.5 -> 4.1 ms and 3.6 -> 3.0 ms, 1M cells 7.7 -> 6.1 ms and 6.9 -> 5.4 ms.
- Scans reduce, then scan, by chunks instead of by Blelloch's tree: a few
  launches per factor of 256 rather than two per factor of two. On GPUs a
  chunk is a 2048-element tile scanned by a workgroup. Exclusive scan of
  1M i32: CPU on 8 threads 3.95 -> 0.86 ms, Metal 12.5 -> 1.1 ms.
- The radix sort sorts 4096-key tiles in shared memory on GPUs, and finds
  its key range without contended atomics. 10M u32 keys on Metal:
  153 -> 39 ms. 6M u64 keys on 8 CPU threads: 838 -> 89 ms; eight
  threads had been four times slower than one.
- `Field.fill`, and so `tack.zeros`, `ones` and `full`, stays on the
  device on CUDA, HIP and Level Zero instead of uploading a host array.
  In a 5M-cell contour on CUDA, filling had taken 24 of 40 ms.
- A `@tack.device_class` argument's class constants are found once per
  class instead of on every launch.

- A kernel's parallel loop over a two- or three-dimensional
  `tack.ndrange` no longer divides to recover its indices. GPUs launch a
  2D or 3D grid of the loop's shape, and CPU workers walk their chunk row
  by row. On an M1 Max a 200³ stencil went from 4.7 to 0.9 ms on Metal and
  from 6.5 to 1.7 ms on CPU, and a 4000×2000 elementwise kernel from 3.3
  to 0.4 ms on Metal. Results are unchanged. Kernels using workgroup
  primitives, and `ndrange` over four or more dimensions, keep the old
  lowering; so does a GPU launch with an extent past the device's grid
  limits, decided per dispatch with no recompile.

### Fixes with no source change needed

- Metal buffers, textures, libraries and pipelines are freed.
  pyobjc-framework-Metal 12.1 describes Metal's `new...` methods without
  their ownership, so nothing Tack created was ever released.
  Twenty dropped 64 MB fields had left 1.25 GB resident; they now leave
  32 MB.
- A zero-element field on HIP can be passed to a kernel. hip-python gave
  it no device pointer, and the launch failed.

- A vector or matrix `tack.constant` with a type, or of integers, read at
  a runtime index (`FACES[4 * f + k]`) is one load from a constant array
  instead of a chain of conditional expressions, a comparison per entry
  at every lookup. On Metal a loop that stores to a field and does many
  such lookups crashed the compiler service at pipeline creation (M1
  Max, macOS 26): "Compilation failed due to an interrupted connection".
  The result is unchanged, including an index outside the table giving
  the last value. Untyped float constants keep the chain, since their
  components take the precision of what they meet.
- An `ndrange` whose sizes are both negative (`ndrange(-3, -4)`) runs no
  iterations. Their product is positive, and the loop ran 12 iterations
  with negative indices.
- On CUDA with NVRTC 12.0, compiling a kernel no longer changes the
  calling thread's locale. NVRTC 12.0 left the thread in the C locale, so
  from the first compile on Python's default text encoding was ASCII, and
  `open`, `read_text` or `write_text` without an encoding failed on any
  non-ASCII character. The compile now restores the thread's locale.

### Known limitations

- **Dataset algorithms scale weakly with CPU threads on x86 Linux.** One
  thread is faster than VTK on one, but the multi-pass algorithms
  (contour, slice, threshold), the point and cell data conversions and
  external faces gain little from more threads. From 1 to 8 threads at 1M
  cells the median speedup was 1.05× on a Xeon E5-2650 and 1.5× on an
  EPYC 7453, where VTK got 2.4× and 3.3×; on the EPYC, 28 threads were
  slower than 8. On an M1 Max contour, slice and threshold scale 1.6–1.8×.
  On CUDA they were faster than VTK on all 28 of the EPYC's cores in every
  case at 1M cells.
- **ROCm 7.0 and 7.1 miscompile some integer code on HIP.** Their device
  compiler (AMD clang 20, inside hipRTC) can evaluate a 64-bit signed
  comparison wrongly when it sits inside a long integer expression; the
  kernel returns a wrong value with no error. Tack's generated source is
  correct, and right on CUDA, as host C++ and under ROCm's clang 23. Use
  a newer ROCm where possible; on 7.0 and 7.1, check integer-heavy kernels
  against the CPU backend.
- **CUDA with NVRTC older than 13 can compute wrong results** (see
  *Changed*); Tack warns at the first compile.
- **HIP on gfx90a (MI200) samples 3D textures in software.** The device
  reports image support but refuses linear 3D filtering, which is all
  `Texture3D` offers; Tack detects this at init and falls back. MI300
  parts have no texture hardware and always sample in software.
- **Metal compiles a kernel whose sequential loop stores to a field in a
  function of its own**, to avoid an Apple GPU compiler fault (0.3.0's
  *Fixes*). The fault's mechanism is not known, so the rule is wider than
  the trigger; it costs under 3% on the kernels that take it.
- **Not in this release:** dataset fields of order above 2, struct types
  (use one field per member), a 3×3 SVD (2×2 only, in the examples),
  swizzles such as `v.xy` or `v.yzw` (write `tack.Vector([v.y, v.z,
  v.w])`), and automatic differentiation.
- **Windows has not been revalidated.**
- **HIP leaks one hipRTC program object per compiled variant.**
  `hiprtcDestroyProgram` segfaults in hip-python (still in 7.2.2), so Tack
  does not call it; the variant cache keeps compilations rare.
- **Level Zero relies on two workarounds for Intel driver defects:** f64
  `floor`/`ceil` restore the sign of zero with `copysign`, and narrow signed
  negation and `abs` are emitted as non-inlined helpers.
- **Raster depth bias:** in mixed scenes, path-traced surfaces are pushed
  back by a fixed 0.5% relative depth bias so a wireframe lying on its own
  surface is drawn; it can drop wire pixels at grazing angles.

## 0.3.0 — 2026-10-07

The headline: the kernel language grew the vocabulary that simulation and
graphics code reaches for, found by porting 50 Taichi, Warp and
awesome-taichi programs and checking each against a NumPy reference on
every backend. Vectors work wherever scalars do, small matrices and
masks are values, kernels can be methods and return a value, atomics
return the old value, and constants, `tack.math` and `tack.random` cover
what the ports carried themselves. The same work found and fixed wrong
results that 0.2.0 shipped with, most importantly a Metal compiler fault
that dropped field updates inside loops, and a vector assignment that
read its own partly overwritten target on every backend; see *Kernels
that now compute different results* and *Fixes*.

Validated on Linux (CPU, CUDA on an RTX 4060 Ti, HIP on an MI210 and an
MI300X, Level Zero on an Intel Max 1100) and macOS (CPU and Metal on an
M1 Max), together with the 57 example checks in tack-examples.

### Added

#### Vectors and matrices

- Vectors in the places a scalar works. The math builtins (`min`, `max`,
  `abs`, `floor`, `sqrt`, `pow`, ...) and the casts (`int`, `float`,
  `tack.f32`, ...) apply to each component, with a scalar argument
  repeated: `min(max(v, -1.0), 1.0)`, `int(floor(p))`. A conditional
  expression selects whole vectors on one condition. `x`, `y`, `z` and
  `w` name the first four components, to read (`v.x`, `vf[i].y`) and to
  assign (`v.x = a`, `v.y += a`). A component of a vector field element
  can be stored directly: `vf[i][c] = a`, `vf[i][c] += a`, `vf[i].y = a`.
  `vf[i] += vec` and `vf[i] *= scalar` update an element in place. A
  vector indexes a field one dimension per component: `grid[cell]` is
  `grid[cell[0], cell[1]]`. All of these used to fail IR verification
  with "expected expr node", or with an `AttributeError` for the
  augmented store. Vectors of different widths in one operation, a
  component name past the width, and a vector combined into a scalar
  target are rejected at lowering with the source position.
- `tack.Matrix`: small fixed-size matrices, up to 4×4, scalarized like
  vectors. `tack.Matrix.field(n, m, dtype, shape)` allocates a field of
  them. In kernels, `tack.Matrix([[a, b], [c, d]])`, rows given as
  vectors, and `tack.Matrix.identity(n)` build one; `@` multiplies
  matrices and vectors, with `+`, `-`, `*`, `/` entry by entry;
  `transpose()`, `trace()`, and for 2×2 and 3×3 `determinant()` and
  `inverse()`; `A[i, j]` reads and writes entries; `u.outer_product(v)`
  makes one from two vectors. Matrices pass through device functions,
  tuple assignment, conditional expressions, field stores and atomics as
  vectors do. See *Matrices* in the User's Guide.
- A list of scalars in a kernel or device function is a vector:
  `pos[i] = [x, y]` is `pos[i] = tack.Vector([x, y])`, wherever a vector
  is accepted. It was rejected as "unsupported List". An empty list, a
  list of lists (write `tack.Matrix`), a list as an assignment target and
  a loop over a list are still rejected.
- Vector components by runtime index: `vec[k]` reads and `vec[k] = x` /
  `vec[k] += x` write the component a loop variable or field value
  selects, through a chain of selects; past the last component a read
  gives the last component and a write does nothing. `vf[i][c]` and
  `f(x)[c]` index a vector-valued expression without naming it first.
  These used to fail IR verification with "expected expr node". A literal
  index out of range, and a subscript of a scalar value, are rejected at
  lowering with the source position.
- Elementwise comparison: `v > 0.0`, `lo <= v <= hi`, `a == b` on vectors
  and matrices give a mask, a vector of `0`/`1` per component; `and`,
  `or` and `not` act per component on masks; `any(mask)` and `all(mask)`
  reduce one; `tack.select(mask, a, b)` picks per component, with scalar
  masks and scalar arms broadcast. A mask as an `if` or `while` condition
  is rejected with the hint to reduce it.
- `min` and `max` take two or more values, as in Python
  (`min(a, b, c)`), and vectors have the reductions `v.sum()`, `v.min()`
  and `v.max()` over their components. `v.normalized(eps)` divides by
  `norm() + eps`.
- `v.norm(eps)` is `sqrt(v.norm_sqr() + eps)`, for a length that must not
  be zero. It was "norm() takes no arguments".
- A device function can return vectors among several values:
  `return distance, normal, color`, unpacked with
  `d, n, c = closest_hit(...)`. Only scalars could be returned together;
  a vector slot was never bound and lowering failed on its name.
- Tuple assignment to field elements and vector components:
  `x[i], v[i] = p, q` (whole vectors included), a swap such as
  `a[i], b[i] = b[i], a[i]`, and `lo[i], hi[i] = f(...)` for a device
  function that returns two values. The whole right side is evaluated
  first and the targets are then assigned from left to right, so
  `a[i], i = x, j` stores at the old `i`. Only plain names were accepted
  as targets.
- Vector fields exchange data with NumPy one row per vector:
  `from_numpy` accepts `(*shape, n)` as well as the flat storage shape,
  and `to_numpy(vectors=True)` returns `(*shape, n)`. Plain `to_numpy()`
  still returns the flat array.
- `fill` takes one element's value for a vector or matrix field:
  `colors.fill([1.0, 1.0, 1.0])`. A scalar still sets every component.

#### Constants, math and random numbers

- `tack.constant(value, dtype=None)`: a named constant that kernels and
  device functions may read from the scope that defines them.
  `DT = tack.constant(0.01)` at module level lets a kernel write `DT`; it
  reads as the literal, and stays an ordinary Python number for host
  code. Kernels still capture nothing else: a plain module-level value
  raises `NameError` as before, and the message now names
  `tack.constant`. With a dtype the constant is typed, so
  `tack.constant(747796405, tack.u32)` multiplies in wrapping u32
  arithmetic (a plain literal there promotes to i64) and
  `tack.constant(0.1, tack.f64)` is the exact double. `math.pi`, `math.e`
  and `math.tau` can be written in kernels.
- Vector and matrix constants: `tack.constant((0.5, 0.5, 0.0))` is the
  vector with those components in a kernel, `tack.constant(((1, 0), (0, 1)))`
  the matrix with those rows, typed per component as scalar constants
  are. On the host they index, iterate and convert to NumPy arrays.
- `sinh`, `cosh` and `tanh` as math builtins, on every backend.
- `tack.math`: `fract`, `mix`, `clamp`, `saturate`, `smoothstep`, `step`,
  `sign`, `length`, `distance` and `normalize` as device functions with
  GLSL's definitions, on scalars and vectors alike.
- `tack.random`: random numbers in kernels from a counter-based generator
  with explicit state. `seed(index, stream)`, then `u, state =
  uniform(state)`, `normal`, `direction2`, `direction3`; NumPy mirrors
  (`np_uniform`, ...) draw exactly the same values, and `uniform` and the
  states are bit-identical on every backend. The example ports' `rng`
  module, adopted.

#### Kernels, loops and atomics

- A kernel may end in `return expr`, with a return annotation naming the
  type (`-> tack.f32`, `-> float`, `-> int`); the call returns that value
  as a Python number. It is computed after the launch by a one-thread
  epilogue kernel that stores it into a hidden field, so it may read
  fields, arguments, constants and locals bound outside the loop, not a
  local the loop assigns. A return anywhere else is still rejected.
- An atomic is an expression as well as a statement: `slot =
  tack.atomic_add(counter, 0, 1)` is the element's value just before the
  update, on every backend and for every supported type, which is how
  threads claim unique slots and append to a shared list. On a vector
  field with a vector value it is the vector of the components' old
  values. Barriers remain statement-only.
- Atomics take an index per dimension: `tack.atomic_add(grid, (i, j), v)`,
  where a vector supplies one index per component
  (`tack.atomic_add(grid, cell, v)`). On a vector field a vector value
  updates every component of the element. Multi-dimensional and vector
  targets previously needed hand-linearized indices, and a tuple index
  failed IR verification.
- `tack.ndrange` takes `(start, end)` pairs as well as sizes:
  `for i, j in tack.ndrange((1, n - 1), (1, m - 1))` visits the interior
  of a grid. An empty or reversed pair runs no iterations.
- One element of a field can be read from host code: `f[i]`, `f[i, j]`,
  `f[None]`, giving a Python number or, for a vector or matrix field, a
  NumPy array. Writing an element, slicing and iterating are refused with
  a message pointing at `from_numpy`, `fill` and `to_numpy`. On CPU and
  Metal the read is a slice of unified memory; on CUDA, HIP and Level
  Zero it is a copy of just the element.

#### Data-oriented classes

- A kernel can be a method of a `@tack.data_oriented` class:
  `@tack.kernel def step(self, dt)` is called as `grid.step(0.1)`, and the
  object is a template like any other argument. It failed with "expects 1
  arguments, got 0". `tack.inspect` takes the bound form too.
- A `@tack.func` under `@staticmethod` in a data-oriented class is called
  through `self` like the other methods. It was not found.
- A `@tack.data_oriented` object can hold a `@tack.func` as an instance
  attribute and call it from its methods or from a kernel
  (`self.smoothing = cubic`, then `self.smoothing(r, h)`). Which function
  the attribute holds is part of the kernel's specialization.

#### Algorithms

- `tack.algorithms.argsort`, `sort_by_key`, `gather`, `unique` and
  `reduce_by_key`: a stable radix sort for `i32`/`u32`/`i64`/`u64` keys
  and segmented reductions over runs of equal keys, built from ordinary
  kernels and the scan so they run on every backend. See *Sorting and
  segmented reductions* in the User's Guide.
- The `tack.algorithms` statistics (`var`, `std`, `norm`, `absmax`,
  `count_nonzero`, `dot`, `histogram`) accept vector fields and reduce
  over all components in storage order; they used to fail IR
  verification.

### Kernels that now compute different results

- A vector assignment whose right side reads its own target now reads
  the old components. Vectors are assigned one component at a time, and
  the right side was evaluated in between, so later components saw
  earlier ones already overwritten: `v = v.normalized()` (the result
  was not a unit vector), `v = v.cross(w)`,
  `v = tack.Vector([v[1], v[2], v[0]])`, `v += v.cross(w)` and
  `a[i] = a[i].cross(b[i])` all computed wrong vectors, on every backend
  and without an error. Components that could observe an earlier
  component's assignment are now evaluated first, as Python does. For a
  store to a field element that means any component that loads from a
  field, since fields may share storage. Assignments whose components
  only read their own component (`v = v * 2.0`, `a[i] = a[i] + b[i]`)
  computed the right result before and still do.

- A scalar stored to a vector field element sets every component:
  `vf[i] = 0.0` names element `i`, as a load of `vf[i]` does, and as
  `vf[i] *= 2.0` does. It wrote the single component at flat index `i`.
- A vector field's element index is computed in 64 bits. It was narrowed
  to i32 before being scaled by the vector width, so a field of more than
  2^31 components was indexed wrongly.

### Code that is now rejected

- A multi-dimensional field indexed with the wrong number of indices.
  `grid[i, j]` on a three-dimensional field linearized with the sizes it
  had and silently addressed another element; so did a vector index of
  the wrong width and an atomic's index. The dispatch that binds such a
  field now raises `TypeError` with the source position. A single index
  is still a flat, row-major index.
- A vector or tuple anywhere one value is required, such as a comparison
  (`vf[i] < 1.0`), a condition, a loop bound or `print`. Operations that
  do not map over a vector's components used to fail IR verification
  with "expected expr node" and a path into the lowered tree; every such
  statement now raises `UnsupportedSyntaxError` naming the kernel or
  device function and the source position.
- A vector stored where it does not fit: `s[i] = vec` into a field of
  scalars or a local array, and `vf[i] = vec` into a field of vectors of
  another width. Both wrote components at offsets computed from the
  value's width, over whatever was there.
- Reading a `for` loop's variable after its loop, before the name is
  assigned again, raises `NameError` at lowering with the read's position,
  on every backend. CPU raised a `NameError` from codegen and the GPU
  backends failed to compile when the name had no other binding; when it
  did (`d = 100` before `for d in range(4)`), every backend silently read
  the outer value where Python gives the last value iterated. Copy the
  value to another name inside the loop. Sibling loops may still share a
  variable, and a loop variable may still be assigned as an ordinary local
  afterwards.

### Fixes with no source change needed

- The size of a local or shared array may be arithmetic on constants and
  dimensions: `tack.local_array(tack.f32, MAX_HITS * 4)` is folded to one
  constant when dimensions are resolved. Only a literal was, and Metal
  refused the kernel with "array size is not a constant expression".
- Reading a zero-dimensional field to the host (`f.to_numpy()` for
  `shape=()`) crashed the process on CUDA: cuda-python does not take a
  zero-dimensional NumPy array as a host buffer. The copy now goes through
  a flat view.
- A parallel loop may start at a negated argument: `range(-n, n + 1)` and
  `tack.ndrange((-n, n + 1), ...)` failed with "Cannot resolve loop range
  expression: IRUnaryOp", because the host evaluates the launch size and
  had no case for a unary minus.
- Unary plus on an integer (`+n`) compiles on Metal, CUDA, HIP and Level
  Zero. The generators emitted a one-argument call to the two-argument
  add helper, which the device compilers rejected.
- **Metal computed wrong results, silently, for a field element updated
  in a loop.** `for k in range(n): total[0] += x[k]; counter[0] += 1` left
  `total` at `start + x[n - 1]`: Apple's compiler read `total[0]` once,
  before the loop. It happened when the element's address did not depend
  on the thread, the loop also stored to another field of the same type,
  and the trip count was a runtime value; `while` loops and f32 fields
  were affected alike. Present since field pointers moved into one
  argument buffer, so in 0.2.0. A loop that stores to a field is now
  compiled in a function of its own, which costs under 3% for the kernels
  that have one and nothing for the others.
- A zero-dimensional scalar field, `tack.field(dtype, shape=())`, can be
  allocated on Metal. Its buffer zeroed the new storage with `[:]`, which
  a zero-dimensional array rejects with "too many indices". CPU was not
  affected, nor zero-dimensional vector fields.
- A subclass of a `@tack.data_oriented` class inherits its bases'
  `@tack.func` methods and class constants and may override them. Only
  the class's own were found, so a method calling an inherited one failed
  with "self.weight ... is neither a class constant ... nor a @tack.func
  method". A subclass without the decorator is handled the same way.
- CPU threading on two-thread machines: one worker the scheduler took
  off its core could make a cheap kernel look expensive. The fan-out's
  per-worker median picked the slower of two workers, so a single stalled
  worker set a floor under the serial cost estimate and raised the
  kernel's threading threshold with it, until a later recheck corrected
  it. The median over an even number of workers is now the lower middle
  value. Machines with three or more threads were not affected.
- A field of zero elements can be allocated on Metal and CUDA, as it
  already could on CPU and Level Zero. A filter that selects nothing now
  returns an empty field instead of failing to allocate it.
- A kernel that used a name as a sequential loop's variable and later
  assigned it as a plain local (`for d in range(4): ...` then `d = ...`)
  failed to compile on Metal, CUDA, HIP and Level Zero with an undeclared
  identifier; CPU accepted it. The C-family generators now treat the loop
  header's declaration as ending with its block, so the later assignment
  declares a new local, as on CPU.
- A field can be passed down through any number of nested device
  functions. Three or more levels failed to compile on every backend
  ("Cannot coerce float* to i32" on CPU, a pointer-to-integer error from
  the GPU compilers): copy propagation resolved one link of the chain of
  parameter copies per pass and left a local holding the field.
- A `@tack.data_oriented` template's vector field attributes are now
  detected as vector fields: `self.vel[i, j]` in a template method, or
  `obj.vel[i, j]` in the kernel, lowered as a scalar field access and
  failed IR verification.
- A `@tack.func` given a vector field now loads whole vectors from it:
  `return vf[i]` inside the function lowered to a single scalar load, so
  a kernel doing `out[i] = f(vf, i)` wrote one component and left the
  rest. The inliner propagated vector-variable and texture metadata to a
  function's parameters but not vector-field metadata.
- A device function's locals bound by tuple unpacking (`t, u = f()`, or
  `for i, j in ...`) are now renamed when the function is inlined. They
  escaped renaming before, so the inlined body overwrote the caller's
  variables of the same names.

### Tooling

- `test_a_stale_parallel_rate_gets_re_measured` failed about one run in
  thirteen on two-thread machines and once on a CI runner: it asserted
  that two threads beat one on a bandwidth-bound kernel, which they need
  not. The scenario now uses a compute-bound kernel, so the assertion
  tests the recovery path it was written for.
- The CPU threading tests no longer fail on two-thread machines: the
  per-worker median above was the cause, and a test that compared against
  the estimate before its own fan-out now compares against the one after.

### Known limitations

- **ROCm 7.0 and 7.1 miscompile some integer code on HIP.** Their device
  compiler (AMD clang 20, inside hipRTC) can evaluate a 64-bit signed
  comparison wrongly when it sits inside a long integer expression; the
  kernel returns a wrong value with no error. Tack's generated source is
  correct, and right on CUDA, as host C++ and under ROCm's clang 23. Use
  a newer ROCm where possible; on 7.0 and 7.1, check integer-heavy kernels
  against the CPU backend.
- **HIP on gfx90a (MI200) samples 3D textures in software.** The device
  reports image support but refuses linear 3D filtering, which is all
  `Texture3D` offers; Tack detects this at init and falls back. MI300
  parts have no texture hardware and always sample in software.
- **Metal compiles a kernel whose sequential loop stores to a field in a
  function of its own**, to avoid an Apple GPU compiler fault (see
  *Fixes*). The fault's mechanism is not known, so the rule is wider than
  the trigger; it costs under 3% on the kernels that take it.
- **Not in this release:** struct types (use one field per member), a
  3×3 SVD (2×2 only, in the examples), swizzles such as `v.xy` or `v.yzw`
  (write `tack.Vector([v.y, v.z, v.w])`), and automatic differentiation.
- **Windows has not been revalidated.**
- **HIP leaks one hipRTC program object per compiled variant.**
  `hiprtcDestroyProgram` segfaults in hip-python, so Tack does not call it;
  the variant cache keeps compilations rare.
- **Level Zero relies on two workarounds for Intel driver defects:** f64
  `floor`/`ceil` restore the sign of zero with `copysign`, and narrow signed
  negation and `abs` are emitted as non-inlined helpers.
- **Raster depth bias:** in mixed scenes, path-traced surfaces are pushed
  back by a fixed 0.5% relative depth bias so a wireframe lying on its own
  surface is drawn; it can drop wire pixels at grazing angles.

## 0.2.0 — 2026-10-05

The headline: Tack now has a written language contract, and the compiler
enforces it on every backend. Most of the changes below are cases where a
kernel used to compute a **different answer on different backends**, or
silently did something other than what its source said. Code that relied
on one backend's old behavior can change results or start raising.

### Kernels that now compute different results

Each was a correctness fix: the old result disagreed with Python, with the
contract, or with another backend.

| Change | Before | Now | Contract section |
|---|---|---|---|
| Integer `/` | Truncated on CUDA/HIP/Metal/OpenCL; on CPU narrowed back to the integer type | True division, f32 result: `7 / 2 == 3.5`. Use `//` for floor division, or `int(a / b)` within range for truncation | *Required: true division* |
| Integer `//` and `%` with negative operands | Truncated toward zero on GPUs | Python floor semantics: `-7 // 3 == -3`, `-7 % 3 == 2`, `7 % -3 == -2` | *Required: integer floor division and remainder* |
| Integer `**` and `pow` | Went through floating `pow`; large results lost precision; `pow` and `**` could disagree | Exact power modulo 2^N at the **base's** type: i8 `3 ** 5 == -13`. Cast the base to float for floating power | *Required: integer power* |
| Floating `//` and `%` | CPU `%` took the dividend's sign; GPU `//` narrowed through an integer and overflowed | Python semantics in the promoted float type, correct near rounded boundaries; `//` returns an integer-valued float | *Required: floating floor division and remainder* |
| Fixed-width integer overflow | Varied by backend; GPU code relied on C promotion and signed-overflow undefined behavior | Every `+`, `-`, `*`, unary `-`, `~`, `<<`, `&`, `\|` and `^` wraps at its annotated width before the next operation uses it: i8 `127 + 1 == -128` | *Required: fixed-width arithmetic and integer conversion* |
| Mixed-signedness promotion | Inconsistent; unsigned high bits could compare as negative | Narrowest type holding both ranges: i8 with u16 → i32, i32 with u32 → i64 | same |
| Integer casts and stores | Widening followed the destination's signedness on CPU | Reduce mod 2^N, widen by the **source** signedness: i8 `-1` → u64 is 2^64 − 1 | same |
| Right shift of unsigned values, unsigned comparisons, `min`/`max` | Signed on CPU in places; integer `min`/`max` could go through floating point | Logical right shift for unsigned; exact integer comparison | same |
| CUDA and Metal floating math | `--use_fast_math` on CUDA and fast math on Metal for every kernel | Safe math everywhere: NaN, infinity and signed zero preserved; `(a+b)+c` keeps its grouping; fused multiply-add still allowed. CUDA/Metal images move closer to the CPU reference | *Floating-point execution policy* |
| `sqrt`, trig, `exp`, `log` on integer or mixed arguments | Argument precision varied; CPU libm calls could fail to compile | Arguments convert to the annotated result precision first: f32 unless an argument is f64 | same |
| Comparisons and `and`/`or` | CPU could yield −1 for true | Normalized i32 `0`/`1`; `and`/`or` return Booleans, not an operand | *Types and numerical behavior* |
| Field `min()`/`max()` | Device paths mishandled values beyond ±1e38, same-sign infinities and NaNs | Full normal range, infinities, NaN propagation, order-independent zero ties; empty `min`/`max` raise `ValueError`, empty `sum` is +0, empty `mean` is NaN | *Field and parallel reductions* |
| Top-level `range(start, end)` | Ignored `start` on some paths; empty ranges could run | Runs exactly `[start, end)`; nothing when empty or reversed | *Execution and ordering* |
| Evaluation order | Not defined | Left to right; `and`/`or` short-circuit; conditional expressions evaluate one arm; augmented assignment evaluates its index once | same |
| Overlapping field arguments | Could read stale values on Metal and through `restrict` on other backends | Program order preserved when fields alias, including the same field twice and overlapping views | *Memory and aliasing* |
| Raster points and wireframes | Coincident primitives could produce mixed colour channels | Depth winner and its colour selected together, deterministically: lowest primitive index at equal depth | Rendering |
| Mixed solid and raster scenes | Wireframe and point actors were path traced as surfaces; volume plus wireframe dropped the volume | Raster actors composite over the path-traced or ray-cast image with depth | Rendering |
| Float literals in f64 code | Always f32: `x_f64 * 0.1` multiplied by 0.10000000149…, and `tack.f64(0.1)` widened that rounded value | A literal takes the precision of the operand it meets (NumPy NEP 50 "weak" scalars), so f64 expressions use the exact double and `tack.f64(0.1)` is exact. Comparisons with a literal change for values between its f32 and f64 roundings. f32 kernels are unchanged. Edge cases: a local assigned only literals (`a = 0.1`) is still f32, so write `tack.f64(0.1)`; `i * 0.1` is f32; write `1.0 / 3.0`, not `1 / 3` | *Required: float literals are weakly typed* |
| Textures after their field changes | CPU sampled the field live; GPU hardware paths kept the data from first use (and could serve a stale texture at a reused address) | Every backend samples a copy taken by `tack.texture3d()`; call `tex.update()` after changing the field. `render_volume()` refreshes its volume each call | *Memory and aliasing* → Textures |
| Locals set before the parallel loop and reassigned inside it | On CPU the value carried from one iteration to the next within a worker's chunk; GPU threads each started fresh | Every iteration starts from the value set before the loop, on every backend | *Execution and ordering* |
| CUDA/HIP/Level Zero launches of 2^32 or more iterations | The thread index wrapped silently (on Level Zero because Intel's `get_global_id` wraps at 2^32); reductions over 2^32 elements on Level Zero summed wrongly | Every iteration runs; launches beyond a backend's grid limit raise `ValueError` | *Execution and ordering* |
| Level Zero: wrapped negation and `abs` of the signed minimum, widened | Intel's IGC 2.7.11 produced `-(-32768)` as 32768 in an i32 result, and `abs(INT_MIN)` as 2^31 in i64 | The contract's wrapped value, through a workaround in the generated code | *Required: fixed-width arithmetic and integer conversion* |

### Code that is now rejected

These raise a diagnostic naming the kernel or device function and its
source line, instead of being silently dropped or miscompiled.

- `assert`, `try`, `with`, generators, imports, nested definitions,
  comprehensions, annotated assignments, keyword or starred arguments.
- `break` out of the top-level parallel loop, and kernel `return`.
- Reading a name the kernel never binds (`NameError`); capturing a
  numeric value from the enclosing Python scope.
- Binding a second name to a local or shared array (`view = tmp`).
- A negative integer literal exponent; a literal zero or negative `range`
  step.
- Mixing any signed integer with `u64` without an explicit cast,
  including in comparisons, conditional arms and joined assignments.
- Calling an ordinary Python function, or a runtime function value, from a
  kernel; recursive device-function calls. Device calls now resolve through
  the defining module, so importing another module with a same-named
  function can no longer change a kernel.
- **On CPU:** kernels using `shared`, `shared_like`, `barrier`,
  `thread_id`, `block_sum`, `block_min` or `block_max`. CPU does not
  emulate workgroups; use `local_array` / `local_array_like` for private
  scratch. `examples/09_shared_memory.py` now requires a GPU `--arch`.
- **On GPUs:** collectives in a launch whose iteration count is not a
  multiple of 256, and barriers or block reductions inside branches the
  compiler cannot prove uniform.
- Atomics outside the declared domain (for example 64-bit atomics on Metal
  or Level Zero, 8/16-bit atomics on GPUs), atomics on private or shared
  arrays, and unaligned imported atomic targets.
- Block reductions on non-f32 arguments without an explicit `tack.f32(...)`.
- Field stores, atomics, barriers, block reductions and `print` outside
  the parallel loop, before or after it, including through inlined device
  functions. They used to run a backend-dependent number of times (once
  per CPU chunk or probe, once per GPU thread). Plain local assignments
  stay allowed. A kernel with no parallel loop, two of them, or one inside
  a branch now gets a source diagnostic too.
- `tack.texture3d()` on an f64 field, with `interp` other than `'linear'`
  (`'nearest'` was accepted but silently linear), or with a shape whose
  W·H·D differs from the field's size. A `Volume` built from an f64 field
  now fails at construction.
- Kernels that may store to a read-only field: `field_from_ptr` without
  `writable=True`, or a DLPack import flagged read-only.
- DLPack import of a Metal (`kDLMetal`) tensor, which never worked, now
  fails up front with a clear message.
- `tack.inspect(..., mode="optimized")` on a non-CPU backend, which used to
  return the source text. Inspection also applies dispatch's dtype check.
- An unrecognized `TACK_CPU_POLICY` value (it silently selected v1).

### Fixes with no source change needed

- CUDA: a shared context can outlive the backend that created it, and a
  field whose context is gone reports it instead of faulting.
- CPU: floating `atomic_min`/`atomic_max` are now real atomics (they were a
  load-compare-store race).
- CPU: field loads and stores no longer claim four-byte alignment, which
  was wrong for byte fields and unaligned imported buffers.
- Level Zero: integer `min`/`max`, float ternaries and nested local arrays
  compile on the real device compiler; signed zero survives f64
  `floor`/`ceil` despite an Intel driver defect.
- Python-legal names that are keywords in CUDA, OpenCL or MSL (`default`,
  `half`, `kernel`, …) now work as parameter and local names.
- NumPy 1.x works again with the CPU backend.
- `tack.algorithms` statistics and scans: `var` and `std` with an explicit
  `n` smaller than the field used the whole field's mean (`var([1, -2, 3,
  -4], n=2)` was 2.5, not 2.25), and `histogram` without a range used the
  whole field's range; both now cover the first `n` elements. Every
  statistics and scan function now raises `ValueError` for an `n` outside
  a field instead of reading, or for the scans writing, past it. A scan of
  zero elements returns 0 instead of reading index −1, and `var`/`std` of
  zero elements return NaN.
- `exclusive_scan` scanned in `i32` whatever the field dtypes, truncating
  floats and wrapping 64-bit integers, and both scans returned their total
  through `i32`. Both now scan in the output field's dtype and return the
  total in it, as a Python `int` or `float`.
- A process that exits while another library (VTK's DLPack support, for
  example) still holds an unconsumed Tack DLPack capsule no longer crashes
  at interpreter shutdown.
- Compiled-variant caching: vector width and alias relationships are part
  of the key; template classes release their cached code when collected.
- GPU backends: dispatching one kernel from several threads at once is
  serialized per compiled variant (per backend on Level Zero). It used to
  share the scalar argument buffer, and on CUDA 603 of 1200 concurrent
  dispatches got another thread's scalars. CUDA dispatch from a thread
  other than the one that called `tack.init` still needs Tack's context
  made current.
- `field.sum()`/`min()`/`max()` over 2^32 or more f32 elements work on
  CUDA, HIP and Level Zero, and use NumPy on Metal, instead of failing with
  `struct.error`.
- `from_numpy` on a reshaped view works on CPU and Metal; `field_from_ptr`
  checks the memory space of NumPy-integer and `CUdeviceptr` pointers, and
  on HIP a field wrapped from a NumPy-integer address now works (its copies
  failed with `hipErrorInvalidValue`).
- `tack.init(arch=tack.cpu, num_threads=N)` is accepted; `TACK_NO_REINIT=0`
  (and `false`, `no`, `off`) now means off; kernel errors name the kernel
  once; unreadable device-function source raises `RuntimeError` like a
  kernel's; textures no longer leak a GPU texture object per compiled
  kernel.

### Performance changes users may notice

Measured on the project's test machines.

| Change | Effect | Why |
|---|---|---|
| CPU threading decisions | Large CPU dispatches no longer stall on whole-frame serial rechecks; the CPU path tracer and cheap-kernel dispatches improved on the measured hosts | Threading-policy repairs |
| CPU disjoint-field specialization | Up to −70% on store-accumulator and −22% on stencil kernels on an older Xeon; ~3.5 µs extra per CPU dispatch | Proven non-overlapping fields compile with `noalias` |
| Cold compile | First call of a large kernel is slower (CUDA path tracer roughly +50% on the oldest test host) | IR verification at every pass boundary; partly offset by faster IR cloning |
| CUDA path tracer, warm | ~6–7% slower | Safe floating-point math |
| CPU path tracer, warm | ~4% slower on the oldest test host | Wrapped i32 index arithmetic; a renderer-side fix is planned |
| Textures | One extra full copy of the data per texture, on CPU as well | Textures copy their field |
| `render_volume()` | One device copy of the volume per call | Keeps the ray caster and the path tracer showing the same data |

### Tooling

- `docs/reference/language-contract.md`: the language contract.
- `validate_all.py --arch <backend>` checks every call and fails when the
  requested backend is unavailable.
- Host-side compiler checks honor `TACK_CLANG` and fail under
  `TACK_REQUIRE_CLANG=1` instead of skipping.
- `TACK_EXAMPLES_ARCH` selects the backend for the example sweep.
- New diagnostic probes in `benchmarks/`: threading decisions, LLVM
  path-tracer comparison, volume cold start, IR cloning, raster differential.

### Known limitations

- **ROCm 7.0.2 miscompiles some integer code on HIP.** Its device compiler
  (AMD clang 20, inside hipRTC) can evaluate a 64-bit signed comparison
  wrongly when it sits inside a long integer expression. The kernel then
  returns a wrong value with no error. Tack's generated source is correct;
  the same kernel is right on CUDA, as host C++ and under ROCm's clang 23.
  It depends on the surrounding expression, so Tack can't avoid it. Use a
  ROCm release newer than 7.0 where possible; on 7.0.2, check
  integer-heavy kernels against the CPU backend.
- **Windows has not been revalidated** for this release; the supported
  backends were validated on Linux (CPU, CUDA, HIP, Level Zero) and macOS
  (CPU, Metal on an M1 Max and an M3).
- **HIP leaks one hipRTC program object per compiled variant.**
  `hiprtcDestroyProgram` segfaults in hip-python, so Tack does not call it;
  the variant cache keeps compilations rare.
- **Level Zero relies on two workarounds for Intel driver defects:** f64
  `floor`/`ceil` restore the sign of zero with `copysign`, and narrow signed
  negation and `abs` are emitted as non-inlined helpers. Results follow the
  contract; both defects will be reported upstream.
- **Raster depth bias:** in mixed scenes, path-traced surfaces are pushed
  back by a fixed 0.5% relative depth bias (not slope-scaled) so a
  wireframe lying on its own surface is drawn. It can drop wire pixels at
  grazing angles or let very close geometry show through.
