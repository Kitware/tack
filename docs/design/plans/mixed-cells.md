# Mixed cells

**Status: done.** Issue [#307](https://github.com/Kitware/tack/issues/307),
release 0.8. Carried out in [#389](https://github.com/Kitware/tack/pull/389),
merged 2026-11-11. The reading and analysis speed-ups measured below followed
in [#438](https://github.com/Kitware/tack/pull/438) and
[#439](https://github.com/Kitware/tack/pull/439), merged 2026-11-12. See
[How it came out](#how-it-came-out).

## Summary

One `UnstructuredTopology` holds shaped cells and polyhedra together in 3D,
and shaped cells and polygons together in 2D. It has one point numbering and
one cell numbering. Each face is stored once, with its two sides, whatever
kinds of cells it lies between. Filters take such a mesh and return one
dataset.

The shaped cells keep their fast paths, and only the polyhedra pay for being
polyhedra. Every algorithm chooses its path per group of cells, by whether the
group's shape has a reference element. The user's view of the result is in
[Cells and meshes](../../data/cells-and-meshes.md) and
[Polyhedra, polygons and polylines](../../data/polyhedra.md). How a single
polyhedron is stored and evaluated is in the
[polyhedral meshes design record](../../vis-guide/design/polyhedra.md).

## Where things stood

OpenFOAM's meshes are mostly hexahedra and wedges, with polyhedra where the
mesher refines or snaps. AhmedML's `volume_1_appended.vtu` has 20,897,282
hexahedra, 66,606 wedges and 508,298 polyhedra. Tack read such a mesh one of
two ways:

- **Every cell as a polyhedron**, `vtk_to_dataset`'s default when a polyhedron
  was present. The read took 27 to 36 s and about 19.7 GB. Every algorithm
  then ran its polyhedral path on 21M cells, of which 97% are hexahedra.
- **Split by type** (`polyhedral="split"`), into a `PartitionedDataSet` of a
  shaped piece and a polyhedral piece. Points on the interface then existed
  twice. Where a hexahedron and a polyhedron share a face that is not planar,
  the two pieces' surfaces differ and leave a sliver no piece holds
  ([#337](https://github.com/Kitware/tack/issues/337)). Every filter, probe
  and advection had to work over pieces.

Mixed cells replace both readings.

## Decisions

### D1. One topology, one numbering

**Decided:** `UnstructuredTopology` takes polyhedra (VTK type 42) beside the
linear shapes, and polygons (type 7) beside triangles and quads. A topology
holds polyhedra or polygons beside its shapes, not both: grouping a topology
with both raises `NotImplementedError`.

```python
td.UnstructuredTopology(
    types, offsets, connectivity,
    num_points=None, id_dtype=None,
    polyhedra=None,   # (face_offsets, face_points, cell_face_offsets,
                      #  cell_faces, cell_face_sides), when there are polyhedra
)
```

`mixed` tells whether cells without a reference element stand beside the
shapes. `has_polyhedra` tells whether the face arrays were given, and
`has_polygons` is known once the cells are grouped.

### D2. Types, offsets and connectivity stay VTK's

**Decided:** a polyhedron's connectivity is its distinct points, as VTK's is,
and a polygon's is its loop. So the three arrays stay shareable with VTK
(`copy=False`) and with warp-simdata.

A polyhedron's points are kept in the order given, not sorted. Nothing relies
on their order. Per-cell loops take every point. Corner keys and point links
take each corner's own point. Faces are matched by their own points, sorted
where they are matched (`_face_keys` in `faces()`, `_match_rings` for ghosts,
`merge_points` and the VTK reader). The tests build polyhedra in hexahedron
corner order, which is not sorted, and hold them to the sorted all-polyhedra
reading. `_PolyhedralCells`' docstring says so.

### D3. The polyhedra's faces, each stored once

**Decided:** the faces are stored as a `PolyhedralTopology` stores them, with
one change:

- `face_offsets` and `face_points` give each face's points, in the order that
  winds the face out of its side 0.
- `cell_faces` and `cell_face_sides` give each polyhedron's faces, and which
  side of each it is on.
- `cell_face_offsets` has one entry per cell and one more. A shaped cell's
  range is empty, as VTK's face locations are.

So a polyhedral view needs no change: its `cell(c)` is the global cell id. On
AhmedML the per-cell offsets cost 86 MB in i32, against the 19.7 GB of the
all-polyhedra reading.

### D4. Polygons' edges are derived, into the same arrays

**Decided:** a polygon needs no arrays beyond its connectivity. When the cells
are grouped, `_polygon_edges` derives the polygons' edges from their loops into
the same five arrays polyhedra give, two points a face. Edges are matched
among polygons only. An edge of three polygons, or one both polygons walk the
same way, is refused. So everything written for polyhedra beside shapes takes
polygons beside triangles and quads unchanged.

### D5. Every cell is a shape or in the polyhedral group

**Decided:** `groups()` gives one group per shape present, as before, plus one
`Polyhedron` or `Polygon` group. That group's view is `views._MixedPolyhedra`:
it reads the topology's arrays by global cell id (`cell(c)` is `ids[c]`), and
`index(c)` is the cell's position in the group, as in a shaped group. Its
subgroups are `_SelectedMixedPolyhedra`.

### D6. Polyhedral or not, per group

**Decided:** about 40 places decided "polyhedral or not" for the whole
topology. Each now asks the group's shape: `Shape.REFERENCE` is false on
`Polyhedron`, `Polygon` and `PolyLine`. The topology's `reference_cells` stays,
meaning "every cell has a reference element", and is false for a mixed
topology. The spaces that need a reference element everywhere (`H1` above
order 1, `L2`) read it and refuse a mixed mesh by name, as they refuse
polyhedra.

### D7. Faces, edges and point links

**Decided:** `faces()` gives one record for every face of the cells of the
highest dimension (`Faces._derive_mixed`):

- **The polyhedral faces keep their stored ids**, so a polyhedral view's face
  id is a face of the record, and their sides come from `cell_faces`.
- **A shaped cell's face** with the points of a polyhedral face that has one
  side takes the free side: side 0 if it walks the face as stored, side 1 if
  it walks it the other way. A face between a hexahedron and a polyhedron is
  one face with two sides. The shaped cells' other faces are matched among
  themselves and numbered after the polyhedral faces.
- **Triangles and quadrilaterals stay in fixed rows** (`rows`, `kinds`,
  `sides`). A polyhedral face of five or more points has kind `POLYGON`, no
  row, and a group of its own (`_PolygonFaces`).
- **The per-(cell, local face) arrays** (`side_face`, `side_slot`,
  `side_orientation`) cover the shaped groups, at `group_starts`. A
  polyhedron's are its `cell_faces` and `cell_face_sides`.
- **A mesh without polyhedra** derives its faces exactly as before.

A face of more than two cells is refused, whatever the cells are
([#308](https://github.com/Kitware/tack/issues/308)). That includes a shaped
cell's face on a face two polyhedra already share. Two polyhedral faces of the
same points, a face wound the same way by a polyhedron and a shape, and a face
wound into its only cell are refused too, each with its own message.

`edges()` puts the polyhedral faces' edges after the shaped cells' entries.
`point_links()` and `corner_layout` join the shapes' fixed corners with the
polyhedral group's connectivity, at `start + corners[index(c)]`
(`polyhedral_corners`, derived once and kept).

Size buckets (`SizeBuckets`) work over a selected group unchanged.
`cell_keys` keys every cell by its global id; a shape's empty range puts it in
the smallest bucket, and `launch_groups` splits each group by its cells' keys.

### D8. Checks

**Decided:** `validate()` and debug mode check the face arrays: their CSR
ranges, and sides of 0 or 1. `validate()` also checks that only polyhedra
have faces, each at least four, that a polyhedron's connectivity is exactly
its faces' points, and that every stored face is listed by some cell
(`polyhedra.unlisted_faces`). Deriving the faces refuses a face on the same
side of two polyhedra.

### D9. Algorithms, group by group

**Decided:** each algorithm tests `mixed` first and then works group by group,
`group.shape.REFERENCE` choosing the shape path or the polyhedral one. What
needs a reference element in every cell refuses a mixed mesh by name, exactly
as it refuses the same mesh as all polyhedra: `H1` above order 1, `L2`,
`shrink` and `subdivide`. Nothing computes silently on part of the cells.

The filters that build a topology join their two parts into one output:

- **`contour` and `slice`** (`_mixed_contour`) give the shapes' triangles
  (`_triangle_parts`) beside López's polygons over the polyhedral group
  (`_lopez_polygons(only=)`), joined by the name both give a point. The output
  is a 2D mixed topology.
- **`clip`** (`_clip_polyhedra.clip_mixed`) keeps a shape whose points are all
  kept as it is, and makes every other kept cell the polyhedron of its kept
  part. A cut shape cannot keep the case tables' pieces: beside a polyhedron,
  they would split a clipped face the polyhedron holds whole. A cell is kept
  only if one of its points is strictly on the kept side.
- **`tetrahedralize`** cones each polyhedron from a point it adds
  (`_refine._polyhedral_tets`). Its quadrilaterals split as the shapes split
  them, so the two sides conform, and larger faces fan from points they add.
- **`extract_surface`** writes a polyhedron's faces of five or more points as
  polygons beside the triangles and quads. **`merge_points`** matches the
  polyhedra's faces again.

Work that reaches cells by id (`by_id`, the locator, `probe`, `voxelize`,
`advect`, `streamlines`) used to choose one mesh class for the whole topology.
A mixed mesh's class (`_MixedPolyhedralMesh`, `_MixedPolygonMesh`) has
`NO_REFERENCE = 2`: its `fanned(e)` reads the cell's type, and the kernel
locates a shape by its parametric coordinates and a polyhedron or polygon in
its fan. The per-cell test is compiled in only for such a mesh, so shaped and
all-polyhedra meshes pay nothing. `CellLocator` runs its fan kernels on the
groups without a reference element and its shape kernels on the rest
(`locator._for_cells`).

### D10. Pieces

**Decided:** a polyhedron travels between pieces as its faces wound out of it
(`polyhedra.outward_rings`), and is matched again where it lands
(`mixed_from_rings`). So a piece without polyhedra of its own takes them as
ghosts, and a merge gives the mixed mesh back. `ghost_cells`, `update_ghosts`,
`merge_pieces`, `generate_global_ids` and `connected_components` take mixed
meshes this way, in one process and across MPI ranks.

### D11. Reading and writing VTK

**Decided:**

- **`vtk_to_dataset`** reads a grid with polyhedra or polygons as a mixed
  `UnstructuredTopology` by default. The types, offsets and connectivity are
  shared with VTK where the ids allow. VTK 9.7 stores a copy of each face
  per cell. VTK 9.8 can store a shared face once and reverse its orientation
  for the other cell. Tack reads both forms and matches face rings among the
  polyhedra (`_match_rings`, in `_mixed_polyhedra`). `orient=True` and `merge_points=`
  work as before. AhmedML needs both: 198,919 of its faces are wound the same
  way by both their cells, and 1.56M of its points are duplicates.
- **`polyhedral="all"`** gives the old readings: a `PolyhedralTopology` of a
  grid with polyhedra, a `PolygonalTopology` of one with polygons. The VTK
  algorithm wrappers keep the all-polyhedra reading for polyhedra.
- **`polyhedral="split"`** is deprecated since 0.8, to be removed in 0.9
  (`tack.dataset._deprecations.SPLIT`). `polyhedral=True` and `False`, one
  option spelled two ways once `"split"` came, are deprecated for `"all"` and
  the default (`POLYHEDRAL_FLAG`).
- **`dataset_to_vtk`** writes `SetPolyhedralCells`, with each face copied per
  cell and reversed for side 1.

The default reading of a file with polyhedra changed from a
`PolyhedralTopology` to a mixed `UnstructuredTopology`, and that of a file
with polygons from a `PolygonalTopology`. The CHANGELOG records both as
breaking.

### D12. A way to deprecate

**Decided:** Tack had only ever removed things outright. `polyhedral="split"`
needed a deprecation, so this work added `tack._deprecation`:

- **Declared once.** `deprecated(what, *, since, removed_in, use, package=)`
  declares a deprecation in its package's declaration module, at import:
  tack-core's in `_deprecation.py`, others' named under the
  `tack.deprecations` entry point group (tack-dataset's
  `tack.dataset._deprecations`). So the registry is complete without importing
  what it deprecates, VTK's interop included.
- **Warned where used.** The deprecated code calls the declaration's `warn()`.
  It raises a `TackDeprecationWarning`, a `DeprecationWarning` as NumPy's are,
  at the first line outside Tack, so Python shows it once per calling line.
- **Due dates enforced.** `test_deprecations.py` fails once a package's
  version reaches a deprecation's `removed_in`, so a release cannot ship a
  deprecation past its date.
- **Documented.** The CHANGELOG has a `### Deprecated` section, and
  `docs/_ext/deprecations.py` writes the
  [Deprecations](../../reference/deprecations.md) page from the registry.
- **Policy.** Deprecate in one minor release and remove in the next or later.
  Before 1.0, a breaking change may go without a deprecation where keeping the
  old behaviour costs more than it saves; the CHANGELOG says so.

### D13. The single-kind topologies stay

**Decided:** `PolyhedralTopology`, `PolygonalTopology` and `PolylineTopology`
stay as they are. Whether to fold the first two into `UnstructuredTopology` as
the all-polyhedra and all-polygons cases is still open. It would remove a class
each, at the cost of a deprecation.

## Tests and oracles

`packages/tack-dataset/tests/test_mixed_cells.py` holds a mixed mesh to the
same mesh read other ways:

- **Every call of the device sweep.** `READY` lists the calls of
  `test_dataset_devices.CALLS` that take mixed meshes. Each is held to the
  shaped mesh's answer, with a mesh `_mixed` makes by turning chosen cells of a
  shaped topology into polyhedra of the same faces. A few are held otherwise:
  `clip`, `clip_boolean` and `isovolume` to the all-polyhedra mesh's answer,
  `contour` and `slice` to the shaped mesh's points and measure, and
  `cell_quality` per cell to whichever reading the cell is a shape or a
  polyhedron in. Every other call must refuse the mixed mesh and the
  all-polyhedra mesh alike.
- **Surfaces.** `READY_2D` does the same on a flat surface of quads with some
  made polygons, against the all-polygons surface.
- **Per cell.** `PER_CELL` holds per-cell answers on a distorted mesh with a
  field that is not linear: the shaped mesh's on the shapes, the all-polyhedra
  mesh's on the polyhedra.
- **Small meshes built for the purpose:** a hexahedron and a polyhedron sharing
  a quadrilateral, a wedge and a polyhedron sharing a triangle, two polyhedra
  sharing a pentagon, and the refused cases of D7.
- **Pieces.** `mixed_pieces_across` runs on threads and through
  `_mixed_pieces_mpi.py` on 2 and 3 MPI ranks.
- **Every device.** `test_dataset_devices.MAKERS` adds a mixed mesh and a
  surface with polygons, so every call runs on them on a second device and on
  a device without f64.
- **Shaped cost.** The optimized LLVM IR of the search and advection kernels on
  hexahedra and on polyhedra was compared before and after phase 4, and was
  unchanged but for names.

## How it came out

The plan called for six phases, one pull request each. They went into #389
together:

| Phase | What |
|---|---|
| 1 | The topology, `faces()`, `edges()`, groups, checks; VTK both ways; keeping a subset of cells (`_extract._mixed_keep_cells`, so `extract_cells`, `threshold` and `remove_ghosts`) |
| 2 | Per-cell work per group: gradients, `integrate`, `cell_centers`, `values_at_centers`, `project`, `cell_quality`, `traces`, `jump`, `upwind_flux`, `divergence`, `flow_quantities`; `point_links` |
| 3 | Filters that build a topology: `contour`, `slice`, `clip`, `extract_surface`, `merge_points`, `triangulate`, `tetrahedralize`, `as_polyhedra`, `as_polygons`, `check_winding`, `surface_normals`, `feature_edges`; polygons beside triangles and quads |
| 4 | Cells by id: `by_id`, the locator, `probe`, `voxelize`, `advect`, `streamlines` |
| 5 | Pieces: `ghost_cells`, `update_ghosts`, `merge_pieces`, `generate_global_ids`, `connected_components`; the deprecation mechanism; `polyhedral="split"` deprecated |
| 6 | The refusal of mixed meshes removed; every call of the device sweeps on mixed meshes |

`orient` was planned for phase 3 and was not needed: the VTK reader already
orients.

### Mixed against all polyhedra

All times are on AhmedML on the CPU of an M1 Max (10 cores, 64 GB), with the
kernels compiled beforehand unless a line says "first".

| Step | Mixed | All polyhedra |
|---|---:|---:|
| Read (`orient`, `merge_points`), at phase 6 | 8.7 s | 32 s |
| Pipeline, warm: gradients, quality, integration, surface, slice, contour, clip, probe, streamlines | 3.7 s | 4.2 s |
| Peak memory over the pipeline | 25 GB | 33 GB |
| Locator | 0.2 s | 1.3 s |
| First probe (240K points) | 0.5 s | 0.7 s |
| First streamlines (200) | 0.6 s | 2.8 s |
| `extract_surface` | 0.1 s | 0.0 s |
| `slice` | 0.1 s | 0.1 s |
| `contour` | 0.2 s | 0.3 s |
| `clip` | 0.6 s | 0.4 s |

The answers agree: surfaces, slices, contours and clips have the same points
and measures. Probes in polyhedra agree to rounding. Probes in hexahedra are
trilinear, where the all-polyhedra reading is linear on sub-tetrahedra, and
differ by up to 2% of the velocity. Warm probes and streamlines take under
0.05 s on both. So the mixed mesh costs about what its parts cost alone.

### Reading and analysis, after the phases

The work that followed, measured the same way:

- **Reading.** Points with equal coordinates are merged by radix-sorting their
  bits and labelling runs (`merge_points._equal_labels`), with no locator and
  no atomics. The merge's gathers (`_host_take`), the inside-out check of
  polyhedra (`_negative_volumes`) and the screen for collapsed hexahedra
  (`_collapsed_edges`) are Tack kernels over VTK's arrays. `_match_rings` keys
  each face by its least point, its greatest point and an order-free hash, and
  sorts the keys; it takes 0.12 s for AhmedML's 4.5M faces against 0.75 s in
  NumPy, which remains for hash collisions and ids past 32 bits
  (`_match_rings_host`). Each field is copied from VTK once.
  `vtk_to_dataset(orient=True, merge_points=True)` went from 9.1 s to
  2.4–2.6 s, at a peak of 13.4 GB.
- **Analysis.** Warm times before and after:

| Step | Before | After | How |
|---|---:|---:|---|
| `integrate`, 14 fields | 13.6 s | 0.32 s | point data against per-point weights (`integrate._Weights`), cell data against masked measures, made once for every field |
| Point gradient of a scalar | 1.0 s | 0.35 s | a straight hexahedron's corner Jacobians from its edges, the inverse transpose from cross products |
| `flow_quantities` | 2.9 s | 0.9 s | one Jacobian inverse a corner for a vector's three components |
| `cell_quality` (scaled Jacobian) | 1.0 s | 0.23 s | only the measures asked for |
| `connected_components` | 0.96 s | 0.17 s | the "changed" flag set once a pass, not by an atomic from every thread |
| `clip` | 0.30 s | 0.17 s | polyhedra with nothing to keep skipped |
| First `edges()` | 1.47 s | 0.81 s | the polyhedral faces' edges in arrays of their own from the start |
| First `faces()` | 1.19 s | 1.03 s | mixed faces by buckets of records (`_derive_mixed_bucketed`); memory 6.7 GB to 2.0 |

Two attempts were dropped. A hexahedron-specific integral kernel ran 2.7 times
slower than the general quadrature. Sorting buckets on local copies of the
keys gained 10%: the cost is the keys' random reads, which a scatter of the
keys themselves removes.

### Against VTK

`benchmarks/vtk_compare/ahmed_sweep.py` runs about 25 steps on Tack, on any
device, or on VTK. It times each step's first and warm calls and summarizes
each output. Warm times in seconds, VTK master on its STDThread backend with
10 threads, Tack on the M1 Max's CPU and GPU (first calls, with a warm disk
cache, in parentheses):

| Step | VTK | Tack CPU | Tack Metal |
|---|---:|---:|---:|
| Convert (VTK: `vtkStaticCleanUnstructuredGrid`) | 4.09 | 2.14 | 2.04 |
| Point gradient | 43.4 | 0.471 (0.84) | 0.184 (0.52) |
| Flow quantities | 104 | 0.869 (1.11) | 0.496 (0.60) |
| Integrate | 5.71 | 0.324 (0.40) | 0.402 (0.48) |
| Cell quality | 0.481 | 0.233 (0.60) | 0.058 (0.44) |
| Extract surface | 0.554 | 0.024 (1.24) | 0.015 (0.72) |
| Slice | 0.097 | 0.077 (0.30) | 0.052 (0.23) |
| Clip | 0.101 | 0.167 (0.32) | 0.164 (0.32) |
| Connected components | 7.41 | 0.162 (0.22) | 0.053 (0.08) |
| Tetrahedralize | 30.2 | 0.624 (1.09) | 0.536 (3.00) |
| Streamlines (200) | 1.6 | 0.025 (0.17) | 1.249 (1.36) |

- **First calls of surface and edge filters** pay for faces and edges once,
  about a second.
- **`clip` is the one step where VTK leads.** On Metal about 400 small kernels
  and scans, with host bookkeeping, dominate.
- **Metal is slower than the CPU** on `integrate`, whose last sum is on the
  host, and on 200 streamlines, which cannot fill a GPU.

Where the answers differ:

- **Clip through a plane of mesh points.** At x = 1.0, a plane through 31,570
  mesh points, VTK kept 28,477 more cells than Tack, each of no volume. VTK
  counts a point at the value as kept, so a cell touching the plane from below
  gives an empty piece. Tack keeps a cell only if one of its points is strictly
  on the kept side, as D9 says. A thousandth of the length further on, the two
  agree cell for cell and point for point: 1,267,496 cells and 1,320,238
  points.
- **Cell volumes and integrals.** `vtkCellSizeFilter` and
  `vtkIntegrateAttributes` measure a non-convex polyhedron as its convex hull.
  On AhmedML, 15,851 of the 508,298 polyhedra are off by more than 1%, by up to
  53%. Tack's divergence-theorem volumes are exact. The total volume is
  27.89481 by VTK and 27.89409 by Tack.
- **Point gradients.** VTK's reach 2e9 at AhmedML's tangled and nearly flat
  hexahedra. Tack's reach 1.7e3, after the fix below.
- **Slice.** The points are equal (29,499), the cells are not (57,842 by Tack,
  29,116 by VTK). Tack probably makes triangles where VTK makes polygons. This
  has not been checked.

### Found on the way: point gradients at bad corners

AhmedML's 5,493 tangled and nearly flat hexahedra gave point gradients up to
2e9, on the hexahedra alone too. Two rules in `algorithms/gradients.py` bound
them, for every mesh with such corners, not only mixed ones:

- **A folded cell** (a corner's scaled Jacobian below `-_FLAT`, -1e-3) gives
  every corner its Green-Gauss gradient over its faces, as a polyhedron's
  (`_shape_green_gauss`). Where its signed volume is under `_THIN`, a tenth, of
  its parts' absolute volumes, that gradient grows without bound too. Then its
  unfolded corners keep their own gradients and the folded ones are left out.
- **A corner flat but for rounding** (within `_FLAT` of 0) is left out of the
  point's average, as an exactly flat one was. f32 rounding of AhmedML's small
  cells reached 2e-4.

The largest point gradient is now 1.7e3, at a valid corner of scaled Jacobian
0.008, against 132 read as all polyhedra. The median difference is 1e-4.

## Not in this plan

- **`shrink` and `subdivide` of polyhedra, and `clip` of polygons.** They
  refuse, as they do on single-kind meshes. They are polyhedra and polygon
  work, not mixed meshes'.
- **Advection's walk to face neighbours** (`advect(..., neighbors=True)`)
  stays off with polyhedra: `cell_neighbors` is `None`.
- **T-junctions** ([#319](https://github.com/Kitware/tack/issues/319)), where
  one polyhedral face covers several shaped faces. The face record allows them:
  a shaped face with no partner keeps one side, and a later step can match it
  to the larger face.
- **Polygons beside polyhedra** in one topology.
- **Folding `PolyhedralTopology` and `PolygonalTopology` in** (D13).
- **warp-simdata's mixed meshes**, which come as its users ask.
