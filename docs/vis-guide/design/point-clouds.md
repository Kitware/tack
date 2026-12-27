# Point clouds and SPH particles

LiDAR returns, SPH particles, N-body particles and flow tracers are points
with values and no mesh between them. Tack has no point-cloud type for them.
A point cloud is a dataset whose cells are its points, whose positions are
relative to a double-precision origin, and whose neighbourhood questions go
to a point locator. This page records that design, the decisions in it, the
measurements and comparisons behind them, and what was considered and not
done.

The user's view of the same thing is in
[Particles and point clouds](../../data/particles.md) and
[Points and particles](../../visualization/points-and-particles.md).

## What the design has to serve

- **LiDAR point clouds:** tens of millions to billions of points, in
  projected coordinates of 10⁵ to 10⁶ m that need millimetres, with small
  integer attributes per point (intensity, return number, classification).
- **SPH particles:** each with a smoothing length, a mass and a density,
  viewed and analysed through kernel interpolation onto points, grids and
  slices.
- **Tracers and N-body particles:** Lagrangian particles of Eulerian codes,
  with persistent ids, and dark matter particles grouped into halos by
  friends-of-friends.

## The parts

- **`td.point_cloud(positions, fields=None, origin=None, ...)`** (`dataset.py`)
  makes an `UnstructuredTopology` of one vertex cell per point
  (`_extract._vertex_cells`). Its types are a `ConstantArray` and its offsets
  and connectivity `CountingArray`s, so the topology is stored nowhere. Fields
  are point data, `H1` fields of order 1. Floating-point fields take the
  cloud's type, and integer fields keep theirs.
- **The origin.** `DataSet.origin` is three doubles on the host, and a
  position is the origin plus the geometry's value. `world_positions()` adds
  the origin in double precision, and `rebased(origin)` moves a dataset to
  another origin. `point_cloud` and `vtk_to_dataset` choose an origin with
  `automatic_origin`.
- **`PointLocator(data, bin_size=None, points_per_bin=4, periodic=None)`**
  (`point_locator.py`) bins the points uniformly over their box and sorts
  them by bin with `buckets.bucket_order`: a count, a scan and a scatter, each
  bin in index order. `neighbors(radius)` gives every point within a radius
  as compressed sparse rows. `nearest(k)` gives the k nearest, searching rings
  of bins outwards (`_nearest_into`) until the k-th distance is inside the
  rings searched. `grid()` gives the sorted points as a device class,
  `_PointGrid`, for kernels. The topology keeps one locator
  (`cached_point_locator`), and `serves` refuses it once Tack has written the
  positions.
- **The algorithms**, one module each in `tack.dataset.algorithms`:

  | Algorithm | What it gives | Built on | Counterpart |
  |---|---|---|---|
  | `voxel_downsample(data, size, keep=)` | one point per occupied voxel: the centroid, the first point, or the point nearest the centroid | voxel keys, a stable sort, a reduction per voxel; no locator | `vtkVoxelGrid`, PDAL's `filters.voxeldownsize` |
  | `outliers(data, radius=, min_neighbors=)` or `(k=, deviations=)` | a mark per point, by the radius test or the statistical one | the locator | `vtkRadiusOutlierRemoval`, `vtkStatisticalOutlierRemoval`, PDAL's `filters.outlier` |
  | `point_normals(data, k= or radius=)` | each point's normal, the direction its neighbourhood spreads least | the locator; a closed-form 3 × 3 eigen solve in a kernel | `vtkPCANormalEstimation`, PDAL's `filters.normal` |
  | `connected_components(data, radius=, min_size=)` | Euclidean clusters; friends-of-friends with the linking length | the locator's bins, then union-find | `vtkEuclideanClusterExtraction`, yt's FoF |
  | `deposit(data, grid, field=, reduce=, method=)` | counts, sums, means or extrema per cell (`"nearest"`), or trilinear weights on the corners (`"cic"`) | each point's targets, a sort, a reduction per target | Viskores' `ParticleDensityNearestGridPoint` and `ParticleDensityCloudInCell`, yt's deposition |
  | `sph_interpolate(particles, target, ...)` | SPH kernel sums at a target's points, and the Shepard sum | the locator, binned by the largest support | `vtkSPHInterpolator`, SPLASH |
  | `sph_density(particles, ...)` | each particle's density by the SPH sum | the locator | SPLASH |
  | `halo_catalog(particles, region=, ...)` | one point per halo: count, mass, centre of mass, most bound particle, velocity, dispersion, radius | a sort by label; all pairs or a pruned search | Viskores' cosmotools, ParaView's LANL halo finder |
  | `ghost_points(pieces, radius= or k=)` | copies of other pieces' points each piece needs | boxes or k nearest, then an exchange | |

  `extract_points`, `mask_points`, `threshold_points` and `advect` also return
  point clouds, and every other filter takes one.

## The decisions

**A point cloud is a dataset of implicit vertex cells, not a new topology.**
With one vertex cell per point, every point is a cell as well. Every filter,
`split`, `PartitionedDataSet`, `merge_pieces`, ghost marks and global ids
work on a cloud unchanged, and `for_each` over `"cells"` visits every point.
A set of points stays refused as an iteration domain, since the cells make
one unnecessary. Smoothing lengths, masses, densities and LiDAR attributes
are point fields.

**Positions are relative to a double-precision origin.** Single precision
resolves 0.25 m at 4 × 10⁶ m, a survey's northings, and 0.5 m at
4.58 × 10⁶ m. Millimetres within kilometres of an origin are fine. LiDAR's
LAS format does the same with scaled integers and an offset. So
`DataSet.origin` is three doubles on the host, and the positions are stored
in the dataset's type, f32 or f64 where the device has it. Metal has no f64,
so on Metal the origin is the only way to keep a survey's precision.

**Kernels see only local coordinates.** Lengths, areas, gradients, normals and
distances do not depend on the origin, so most filters needed no change.
What takes or gives absolute positions converts on the host in double
precision: implicit functions, probe points and seeds, `point_elevation`,
`transform`, bounds, and the VTK interop, whose points are doubles. Filters
keep the origin through `carry`, `keep_marks` and `drop_marks`.
`test_origin.py` runs every algorithm on a dataset at zero and on the same
values at a far origin, and the results are the same values bit for bit.

**The origin is chosen only where it matters.** `automatic_origin` takes the
lower corner of the box, rounded down to whole units, when the box is more
than 100 times farther from zero than it is wide (`_FAR`). Otherwise the
origin is zero. `point_cloud` applies it to f64 positions, and
`vtk_to_dataset` to VTK's bounds when it converts to f32.

**`positions()` stays local, and `world_positions()` adds the origin.**
Keeping `positions()` relative to the origin left every existing caller as it
was.

**An image keeps its own origin.** `UniformCoordinates` has an origin of its
own, computed in the geometry's type. It is kept apart from
`DataSet.origin`. `rebased(origin)` moves an image's corner in double
precision and keeps it an image, so a raster at survey coordinates, rebased
near a cloud's origin, holds its points exactly. A rectilinear grid moves its
axes.

**Pieces share one origin, and a second dataset is moved.** Positions of
pieces that meet must be relative to one origin: `partitioned.common_origin`
refuses two, over every rank, and says to rebase first. A target given to a
filter at another origin, as `probe`, `deposit` and `sph_interpolate` take
one, is moved by the difference of the origins, taken in double precision.

**Uniform bins sorted by a counting sort, with no atomics.** The locator is
VTK's `vtkStaticPointLocator` and the pattern of `CellLocator`'s bins. Each
bin lists its points in index order, so every query visits the same points in
the same order every time, and ties go to the lower index. Bins hold about
`points_per_bin` (4) points by default, are cubes along the axes the points
span, and are made coarser when there would be more than four bins a point.

**Distances that decide something round alike on every backend.** A GPU may
fuse a product into a sum within one expression, rounding once where the CPU
rounds twice. Before this was handled, `voxel_downsample(keep="nearest")`
kept another point than the CPU in 2 of 12,556 voxels on CUDA, HIP and Level
Zero alike: a voxel of two points has them equidistant from its centroid.
Every distance compared to decide something goes through `squared_length`
(`_PointGrid.distance2`), whose products are named values no backend fuses: a
neighbour within a radius, the k nearest, a friends-of-friends link, a
voxel's nearest point. So neighbours, labels and kept points are the CPU's on
every backend, and sums agree to rounding. Level Zero compiles with
correctly rounded f32 division and square root for the same reason, as CUDA
does.

**Queries are a device class.** Filters search in their own loops through
`locator.grid()`, and so can users' kernels. `nearest` keeps up to
`_PRIVATE_K` (32) neighbours in private arrays, and more in the output's
rows.

**Periodic boxes are in the locator.** A cosmology box is periodic. With
`periodic=`, the bins tile the box exactly and wrap, and every distance is to
a point's nearest image. Periodicity is a class constant of `_PointGrid`, one
per axis (`PX`, `PY`, `PZ`), so it is compiled in, and without a box every
kernel is as before. An axis may be left open (`None` for its side): a flow
periodic in its span alone wraps one axis, and along the others the bins cover
the points. A box far larger than the points along an axis (more than eight
times their extent) is refused: its bins would hold every point in a few, and
the points never meet across those faces anyway. Every filter that searches
neighbours takes the same `periodic=`. A search radius must stay under half
the smallest periodic side.

**One filter, one job: `outliers` marks.** PDAL marks outliers (class 7), and
VTK removes them. `outliers` adds `outlier`, a u8 point field, with
`neighbors` or `mean_distance`. `threshold_points` removes the marked points.

**Voxels are the size asked.** `vtkVoxelGrid` fits a whole number of bins to
the box, so its voxels are not the size given. `voxel_downsample`'s voxels
are, as PDAL's are, on a grid anchored at the points' lower corner. A
centroid averages the floating-point fields and takes the voxel's first
point's integer fields, since an averaged classification means nothing.

**Reductions are sorts, not atomics.** `voxel_downsample` and `deposit` sort
their entries by target and reduce each target in point order. So the result
has the same bits from run to run. Counts, minima and maxima are the same on
every backend.

**Clusters and friends-of-friends are `connected_components(radius=)`.**
Points within the radius connect, beside cells through shared points, so on a
cloud it is Euclidean clustering, and with the linking length it is
friends-of-friends. The radius hook walks the locator's bins, each pair once,
storing nothing per pair. `min_size` drops small regions and numbers the rest
again. Halo finding composes this with `halo_catalog`, rather than one
`halos()` filter.

**`halo_catalog` gives the exact most bound particle on every halo.** It is
ported from Viskores' cosmotools, with what ParaView's LANL halo finder adds:
per-particle masses, softening, a gravitational constant (default 1, code
units), periodic boxes, velocity dispersion. The most bound particle is the
one of least potential over its halo. Halos of up to `_EXACT` (2048)
particles sum every pair. Larger halos use Viskores' pruned search,
tightened: bins of about 32 particles over the halo, each particle's
potential from its 27 neighbouring bins summed exactly, and every other bin
bounded from the particle's position, not from the particle's bin. Only the
particles whose lower bound beats the least upper bound are summed exactly.
Each halo is unwrapped about its first particle before anything is summed, so
a halo across a periodic face is whole.

**SPH interpolation is VTK's, gathered through bins.** The four kernels are
VTK's (cubic, quartic, quintic and Wendland), normalized in one, two or three
dimensions. They are one device class, `sph._Kernel`, with the kernel and the
dimension compiled in. A point's value is
`sum_j (m_j / rho_j) A_j W(|x - x_j|, h_j)`, each particle reaching as far as
its own support, the scatter form VTK uses. Each target gathers the particles
near it through the locator's bins, searching out to the support of the
largest smoothing length, in bin and then index order. The Shepard sum comes
out as a field, `shepard`, near 1 where the particles cover a point.
`normalize=True` divides by it, as VTK's Shepard normalization does, and is
off by default, as in VTK. `sph_density` uses each particle's own smoothing length,
the gather form SPLASH uses.

**No readers in Tack.** Tests and examples read data with laspy, PDAL or VTK,
and the data come in through the VTK interop or NumPy.

**Pieces: ghost points for neighbour filters, a sort over blocks for the
whole.** A cloud's pieces share no points, so neighbour questions need copies.
`ghost_points` has two modes. With `radius=`, each piece gets every point
within the radius of its box, and `around=` widens the box to the targets
`sph_interpolate` will resample onto. With `k=`, each piece gets exactly the
points among its owned points' k nearest: each point's local k nearest bound
the distance, the pieces within it are asked, and the best are fetched. So
`point_normals(k=)` and the statistical test need no guessed radius. Each copy
is marked `DUPLICATEPOINT` and `DUPLICATECELL`, owned by the piece it came
from. In a periodic box the copies across a face are images, moved by the
box's side, so per-piece filters run without `periodic`. A piece can then be
its own neighbour, so `tack.communication.Plan` lets a block send to itself.
`update_ghosts` refreshes the copies after a per-piece filter, such as
`sph_density` before `sph_interpolate`. Normals and SPH then run per piece.

The algorithms whose answer needs every piece take the pieces themselves.
`connected_components` gathers only the regions that cross pieces and numbers
the rest by a sort over the blocks. `voxel_downsample` and `halo_catalog`
send each voxel's or halo's owned points to one block
(`tack.communication.sort_by_key`) and reduce them there in order of piece and
then index. So pieces cut in index order give the whole's centroids and
catalogues bit for bit. `deposit` combines the pieces' grids over every rank,
and `outliers`' statistical mean and deviation are over every piece.

## What it was checked against

| Algorithm | Reference | Result |
|---|---|---|
| `PointLocator` | brute force | the same neighbours and k nearest, ties by index |
| `outliers` | `vtkRadiusOutlierRemoval`, `vtkStatisticalOutlierRemoval` | the same points kept |
| `point_normals` | `vtkPCANormalEstimation` | within 0.1° |
| `connected_components(radius=)` | `vtkEuclideanClusterExtraction` | the same partition, one to one |
| `sph_interpolate` | `vtkSPHInterpolator`, four kernels, one to three dimensions | within float rounding |
| `halo_catalog` | Viskores' two cosmotools test cases | the same halos and centres |
| a far origin | the same cloud at zero | bit for bit; points a millimetre apart at 4 × 10⁶ m stay apart, where f32 alone collapses them onto 0.25 m steps |

**The pruned search.** On a concentrated halo of 40,000 particles, bounding
each particle against each far bin leaves 3% of the particles to sum exactly.
Viskores' bounds, bin against bin, leave 69%. The most bound particle is the
same as summing every pair.

**ParaView's LANL halo finder.** On ParaView's HACC test data, 2,096,139
particles in a periodic box of side 128, with its test's parameters (linking
length 0.168, at least 100 particles, one particle mass, most bound particle
centres), Tack's friends-of-friends and `halo_catalog` put the same particles
in halos, give every halo the same count, and find the same most bound
particle in all 487 of ParaView's halos. Centres of mass, mean velocities and
dispersions agree within a few 1e-5 relative, the order of f32 summation.
ParaView finds 20 halos twice: a halo crossing a face of the periodic box is
found once from each side of its overlap zone. Tack's 467 halos are ParaView's
487 less those 20. The same data cut into 8 octant pieces give the whole's
467 halos and every most bound particle.

**Normals on a line.** `point_normals` solves the eigenproblem in closed form.
For points exactly on a line, the rounding of `acos` near 1 leaves a gap of
up to 1.22 √ε of the spread between the two least eigenvalues (100,000 random
lines, f32 and f64, on the CPU and CUDA). Compared with zero, a line got an
arbitrary normal. So two least spreads within 4 √ε of the greatest count as
repeated, and the point gets a zero normal. In f32 that is a strip about 4% as
wide as it is long.

## Considered and not done

- **A point-set topology, or points as an iteration domain.** Implicit vertex
  cells cost nothing to store and make every existing filter and the
  machinery of pieces work on clouds at once.
- **World positions in f64 from `positions()`.** It would have changed every
  caller. `world_positions()` gives them instead.
- **Folding an image's origin into `DataSet.origin`.** It would make an image
  at survey coordinates exact without a rebase. The two stay apart:
  `rebased` gives the exact image where it is needed, and other images keep
  their geometry as it is.
- **Moving pieces at different origins onto one inside each filter,** by an
  offset computed in double precision and added in the geometry's type, in
  merging, ghost exchange and routing. Pieces on two origins are refused
  instead, and the error names the remedy, `rebased`. Only a second dataset
  given to a filter, such as a probe's target, is moved.
- **SPH as a space,** whose values interpolate as kernel sums, so `probe`,
  resampling and gradients would follow. A space's evaluation is cell-local:
  a view's `value(mesh, e, pc)` after locating a cell. An SPH value needs a
  neighbour search instead. `sph_interpolate` came first, its kernel sum
  written as such a space would call it. The space waits until the filter
  shows its shape.
- **Removing outliers in `outliers`.** Marks keep the decision inspectable and
  leave removal to `threshold_points`.
- **Bins fitted to the box, as `vtkVoxelGrid` fits them.** The voxels would not
  be the size asked.
- **Viskores' all-pairs potential for every halo.** It is N² per halo, 10¹²
  pairs for a 10⁶-particle cluster. Viskores' own pruned search runs on one
  halo only, and bounds bin against bin.
- **Joining particles into paths by id** belonged with time. It is the
  temporal filter `Trajectories`; see [Temporal filters](temporal-filters.md).
- **Not built yet:** ground classification (SMRF), surface reconstruction,
  SPLASH-style projections, spherical-overdensity masses (M200, R200) and
  subhalos in the halo catalogue, and level of detail for large clouds (COPC),
  which belongs with octrees. Large clouds are held in memory per piece; out
  of core waits for octrees too.
