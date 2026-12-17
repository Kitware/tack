# Materials from volume fractions: interfaces, extraction, fragments, tracking, merge trees, remeshing

**Status: proposed.** Issue [#643](https://github.com/Kitware/tack/issues/643),
2026-12-14.

## Summary

Many simulation codes describe several materials per cell by **volume fractions**: in
each cell, the share of its volume each material fills. This covers multi-material
Eulerian and ALE hydrodynamics, multiphase flow, impact and penetration, and
combustion. Their analysts need a family of filters around that, not one:

- **Interfaces:** the surfaces between materials, reconstructed from the fractions,
  continuous across cells, boxes and levels.
- **Extracting a material:** its part of the domain as a mesh, mixed cells cut
  between their materials.
- **Fragments:** the connected pieces of a material, with their properties: volume,
  mass, centroid, moments of inertia, extent, surface area, and material-weighted
  means of other fields.
- **Tracking:** fragments followed from step to step, with their births, deaths,
  merges and splits.
- **Merge trees:** how fragments join as the fraction threshold falls, so a
  threshold can be chosen and a fragment's robustness read off.
- **Remeshing:** a fragment as a standalone mesh, its surface or volume, with its
  fields, for another code to take.

This plan settles how materials are given (D1), how the fractions become continuous
(D2), which reconstruction (D3, D4), what comes out (D5), how hierarchies and
octrees are handled (D6), and how fragments (D7), tracking (D8), merge trees (D9)
and remeshing (D10) build on them, and how it runs over MPI ranks (D11). It works on
every data model Tack has: unstructured and structured meshes, pieces over MPI
ranks, AMR hierarchies (including leaves-only block octrees,
[#640](https://github.com/Kitware/tack/issues/640)) and octrees
([#517](https://github.com/Kitware/tack/pull/517)).

## Where things stand

**Tack has most of the pieces:**
- **Clip** by a point field, with VisIt's case tables (by way of VTK and Viskores),
  on every cell shape, structured grids and box sets included
  ([#603](https://github.com/Kitware/tack/pull/603)); `isovolume`.
- **The dual mesh** of a hierarchy ([#612](https://github.com/Kitware/tack/pull/612),
  [#625](https://github.com/Kitware/tack/pull/625),
  [#634](https://github.com/Kitware/tack/pull/634)): cell-centred values become point
  values, continuous across boxes and levels, with no averaging.
- **`connected_components`** of meshes, pieces over ranks, and hierarchies with
  `within` a field's range ([#639](https://github.com/Kitware/tack/pull/639)).
- **Octrees** (#498, PRs [#685](https://github.com/Kitware/tack/pull/685) to
  [#703](https://github.com/Kitware/tack/pull/703)): an octree's dual grid and its
  crack-free contour ([#688](https://github.com/Kitware/tack/pull/688)), a rank's
  part with its one-leaf ghost ring ([#692](https://github.com/Kitware/tack/pull/692)),
  output by ownership over ranks, so the ranks' cells together are the whole's
  ([#694](https://github.com/Kitware/tack/pull/694)), and `connected_components`
  over ranks ([#703](https://github.com/Kitware/tack/pull/703)).
- **Leaves-only hierarchies** (#640) have a plan of their own,
  [#696](https://github.com/Kitware/tack/pull/696), which completes them into nested
  ones.
- **Sums by region without atomics:** a sort and `reduce_by_key`, as #639's
  `min_size` does; `segment_reduce`; `integrate`.
- **Time:** temporal series, and `Trajectories` joining particles by id over steps
  ([#606](https://github.com/Kitware/tack/pull/606)).
- **For remeshing:** `extract_surface`, `merge_points`, `tetrahedralize`,
  `voxelize`, `probe`.

**What others have:**
- **VisIt:** several reconstructions. Meredith and Childs (2010) average each
  material's fractions to the mesh's vertices. They add materials one at a time,
  splitting each cell's pieces where the new material's vertex-interpolated fraction
  equals the piece's material's: an *equi-surface*, not an isosurface, since the two
  fractions are equal at whatever value they meet. Cells are cut by tables of the
  2^n cases a cell type has, as marching cubes does, chosen so that neighbouring
  cells divide shared faces alike. So the result is continuous across cells and
  across materials.
  - **Variants:** "Equi-T" cuts tetrahedra; "Equi-Z" keeps the finite element zoo
    (hexahedra, wedges, pyramids, tetrahedra). Equi-Z is smoother and makes fewer
    cells.
  - **Iteration** ("Equi-Z/iN"): the input fractions are nudged by a share (the
    damping, 0.1 to 0.4) of the gap between the wanted and the reconstructed volume,
    then the reconstruction runs again. It is global, since vertex averages couple
    neighbouring cells, and not guaranteed to converge, so it runs a fixed number of
    times.
  - **Their numbers:**
    - On a single-slope interface, the median per-cell volume error is 1.3e-3
      (2.3e-2 at most), and 7.2e-4 (1.0e-2) after two iterations.
    - The whole problem's relative error falls from about 1e-3 to 1e-5 with
      iteration.
    - On a thin three-material shell, a single pass misses the shell but leaves no
      hole; 20 iterations recover it.
    - On a 3D grid of eight nested spheres, Equi-Z took 0.13 s (0.93 s with five
      iterations), against 7.31 s for PLIC, 9.95 s for Discrete and 2.08 s for an
      isovolume a material.

  VisIt's menu offers Tetrahedral, Zoo-based (the default) and Isovolume. VisIt also
  has the "Discrete" method of Anderson et al. (2008, 2010), which subdivides cells
  into sub-voxels, has bounded error, and is axis-aligned and heavy in memory and
  time.
- **VTK:** `vtkYoungsMaterialInterface`, a PLIC (piecewise linear interface)
  reconstruction: one plane a material a cell, accurate in volume per cell, but not
  continuous across cells.
- **Viskores:** a material interface filter (`MIRFilter`) that subdivides cells by
  their fractions; its header says the pieces need not match the fractions.
- **A 2022 comparison** (Höllt, Aigner and Agus) found EquiZ gives the best surfaces.
  On application metrics (curvature, distance to particles, to medial axes) none of
  the three was reliable for small, thin features.

**What Tack lacks:** any notion of materials, and any filter that reads fractions as
fractions.

## Decisions

### D1. How materials are given

**Recommendation: by name, one cell field of fractions a material, as readers give
them (`materials=["water", "rock"]` naming cell fields), the void, if any, the
remainder to 1. Per-material values (a material's density or temperature in a mixed
cell) are cell fields named alongside, `fields={"rock": {"density": "rho_rock"}}`.**

- Dense fields a material cost memory as materials times cells. They are what
  AMReX, openPMD and the octree codes write, and what every Tack filter already
  carries and moves between devices and ranks.
- **Sparse mixed-cell storage** (a list of mixed cells with their materials and
  fractions, VisIt's form) pays only for mixed cells, which matters with tens of
  materials. It is a later addition behind the same names; the filters read
  fractions through one accessor, so it changes no filter.

### D2. Fractions as continuous point values

**Recommendation: on hierarchies, octrees and structured grids, the dual mesh (each
cell's centre a point carrying its fractions exactly); on unstructured meshes, each
point the mean of its cells' fractions, as Meredith and Childs average them (volume
weighting is a choice to measure).**

- **Continuity:** a reconstruction from point values agrees across shared faces by
  construction. That is what stops cracks between cells, and on a hierarchy, between
  levels (the crack-free plan's argument, #557).
- **The dual mesh needs no averaging:** each material's fraction at a dual point is
  its cell's, unchanged. Averaging blurs a thin feature that the cell values hold.
- **A grid's dual** is the image of its cell centres, flying edges' input; a
  hierarchy's dual is #612's.
- **Unstructured meshes have no exact point value.** A point's fractions are the
  mean of its cells', so a layer one cell thick is blurred into its neighbours, and
  a material present in one cell alone can vanish from every point, leaving no
  piece of it. This is VisIt's behaviour, accepted here; the thin-layer and
  thin-sheet validation measures what it loses, against the same shapes on a grid.
  - **Considered:** a volume-weighted mean (measured, D2's choice); the mesh's own
    dual (each cell's centre a point, the dual cells polyhedra), which would carry
    the fractions exactly as on grids, at the cost of a polyhedral mesh as large as
    the original's points, recorded, not planned.
  - **Iteration (D3)** recovers volume where the mean lost it, per cell.

### D3. Which reconstruction

**Recommendation: a partition of each mixed cell among its materials by the
EquiZ rule, through Tack's clip tables. Each material in turn takes the part of each
piece where its point fraction exceeds the fraction of the piece's current owner,
found by clipping the piece by their difference.**

- **Only mixed cells are cut:** a cell whose points are all one material's passes
  through whole, which is most of a large mesh.
- **The pieces are clip's cells** (hexahedra, wedges, pyramids, tetrahedra; zoo
  cells, hence the "Z"): no tetrahedralization, so few cells.
- **Which cells:** what clip cuts, so whatever it takes.
  - **Shapes with a table:** triangles and quadrilaterals in 2D; tetrahedra,
    hexahedra, wedges and pyramids, and meshes mixing them.
  - **Polyhedra:** a mixed polyhedron is cut into polyhedra, as clip cuts them.
  - **Curved cells and higher-order fields:** through subdivision, as clip cuts
    them, so the pieces are linear where a cell is mixed.
  - **Refused:** polygonal and polyline meshes, which clip refuses.
- **Guarantees:** no gaps, no overlaps, continuous across cells.
- **No volume accuracy per cell.** Each piece's volume against its fraction is
  reported (`volume_error` a cell), so an analysis can see where the reconstruction
  departs from the data. Material totals (fragments, D7) come from the fractions,
  never from the pieces.
- **Material order** decides ties and thin layers. The given order is the default,
  as in VisIt; ordering by each cell's fractions is a later option.
- **Iteration, as Equi-Z/iN:** `iterations=0` by default, with a damping of 0.3
  (within the paper's 0.1 to 0.4). With iterations, each round compares each cell's
  pieces' volumes with its fractions, moves the input fractions by the damping times
  the gap, and reconstructs again: whole-problem volume error about 1e-3 to 1e-5 in
  the paper, and thin layers recovered.
- **New points** take every material's fraction interpolated along the cut edge, as
  clip interpolates point fields, so the next material is compared there.

### D4. A second reconstruction: PLIC, accurate in volume

**Recommendation: Youngs' PLIC as a second algorithm, as VTK's
`vtkYoungsMaterialInterface` defines it: in each mixed cell, a material's interface
is a plane, its normal the fraction's gradient, placed so the cut volume equals the
fraction, materials taken in order.**

- **For analyses that need per-cell volumes exact:** fractions of a material's
  surface area, mass-weighted interface statistics.
- **What it is not:** continuous across cells, so its surfaces are polygons a cell,
  for counts and areas, not for the picture. Its output is held to VTK's.

### D5. What comes out

**Recommendation: one reconstruction, `reconstruct_materials(data, materials)`,
giving the partition (each piece a cell with its `material`, its `volume_error`, and
the cell's fields); `extract_material(data, materials, name)` is its pieces of one
material; `material_interfaces(data, materials)` is the faces between pieces of
different materials, each with its two materials (`material_pair`).**

- **Interfaces come from the final partition, not from the cuts.** An interface is
  every face two pieces of different materials share, once. A cut face alone would
  miss two cases:
  - **an interface on an existing face:** where A wins one cell's interior and B
    its neighbour's, and the fractions tie on the face between them, neither
    interior is cut, yet that face is an interface;
  - **an earlier interface cut by a later material:** when C takes part of an
    A-B interface's pieces, the surviving patches of A-B are what the final
    pieces still share.

  So the partition's faces are matched (their points merged, as `merge_points`
  does, then each face found once by its sorted points), and a face between pieces
  of two materials is an interface with its pair (`material_pair`). Faces on the
  domain's boundary are not interfaces.
- **On a seam between ranks** a shared face is the interface of the rank that owns
  it (D11), so it is made once.
- **Fields:** point fields are interpolated onto the pieces as clip does. Cell
  fields are carried, a material's own value where per-material values are given
  (D1).

### D6. Hierarchies and octrees

**Recommendation: on a hierarchy (and an octree) the reconstruction runs on the
dual mesh's mixed dual cells (those whose corners are not all one material's), as
the dual contour makes only crossed cells. Pure dual cells are kept whole for
extraction.**

- **No cracks between levels:** the dual mesh is continuous across them (#557).
- **The domain's boundary:** the dual mesh stops half a cell inside it (#557, D4).
  For extraction, the half-cell rim is each boundary cell's material by its
  fractions, so a material's volume reaches the boundary.
- **Leaves-only hierarchies** come completed (#640, plan #696) and need nothing here.
- **Octrees have their dual grid** (#688): the crack-free contour's, every leaf's
  centre a point. Step 3 for octrees is the clip on its mixed dual cells and the
  boundary rim above.
  - **To check in step 3:** where levels meet, an octree's dual cells are
    hexahedra (squares in 2D) with repeated corners, as VTK's dual grid makes them.
    Clip's hexahedron table has to give collapsed pieces of no volume there, not
    wrong ones; a test with a level jump through a mixed region decides it.
- **Pieces belong to the input cells, not the dual cells.** A dual cell spans parts
  of several input cells: the corners are the cells' centres, so in a uniform
  region it holds an eighth (a quarter in 2D) of each of its eight (four), and
  where levels meet, parts of cells of two levels. Each piece is therefore cut by
  the input cells' faces inside its dual cell, which on a grid, a hierarchy or an
  octree are axis-aligned planes (clip by a plane), and each part is credited to
  the input cell it lies in.
  - **What that gives:** each input cell's volume of each material, so its
    `volume_error` (D3) and the iteration's correction are the cell's own, not a
    dual cell's; each part carries its input cell's cell fields and per-material
    values (D1).
  - **The boundary's half-cell rim** (above) is split the same way: a mixed
    boundary cell's rim is the part of its own cell the dual mesh does not reach,
    given to its materials by the reconstruction of the dual cell next to it,
    extended to the boundary.
  - **Iteration over ranks:** the corrected fractions are cell values, so each
    round refreshes the ghost layer (D11) before the next reconstruction.
- **Over ranks:** see D11.

### D7. Fragments

**Recommendation: a fragment is a connected component of the cells whose fraction
of a material is at least a threshold (0.5 by default), `connected_components`
`within` the fraction (#639 on hierarchies). `fragments(data, materials, name,
threshold=0.5, fields=...)` gives each cell its fragment and a table of the
fragments' properties.**

- **What each property is, and how exact:**
  - **Volume** `sum(f * V)` and **mass** `sum(f * rho * V)` (the material's
    density where given) are exact for the data, over the fragment's cells. A
    fragment is the cells at or above the threshold, so material in cells below it
    is not counted; the table also gives the material's total in the fragment's
    one-cell neighbourhood, so the difference can be seen.
  - **Centroid and inertia tensor** are *estimates*: the fractions do not say
    where in a cell its material is (the left and right halves of a cube both have
    a fraction of 0.5). By default they are moments of `f * V` with each cell's
    material spread evenly over the cell (its centroid and its own inertia,
    exact for a uniform cell). On request (`moments="pieces"`) they are the
    moments of the reconstructed pieces (D3), exact for the reconstruction, which
    has its own error.
  - **The inertia tensor** is geometric, of volume, unless a density is given;
    then it is of mass. The table says which.
  - **The extent** is the cells' bounding box (or the pieces', with
    `moments="pieces"`).
  - **Material-weighted means** of other fields are `sum(f * V * x) / sum(f * V)`,
    exact for cell values.
  - **Surface area** needs the reconstruction: the pieces' interfaces (D5) and
    boundary faces.
- **Sums by fragment without atomics:** sort by fragment, then `reduce_by_key`.
  Atomics a cell on a few large fragments were 28 s on CUDA for #639's sizes.
- **Over ranks:** fragments join across ranks as `connected_components` does over
  pieces (#580's step 2 for hierarchies), and the table is every rank's.

### D8. Tracking fragments

**Recommendation: fragments of consecutive steps correspond where they overlap,
weighted by the overlapping volume of the material.**

- **The overlap weight** of fragment `a` at one step and `b` at the next:
  - **on one mesh**, `sum(V * min(f_a, f_b))` over the cells both hold, `f` each
    step's fraction: an upper bound on the material they share, since the
    fractions do not say where in a cell it is (0.5 in a cell at both steps may be
    the same half or the other one);
  - **on meshes that change** (AMR regridding, octrees refined or coarsened),
    `sum(I * min(f_c, f_d))` over each pair of overlapping cells, `c` of `a` (old)
    and `d` of `b` (new), `I` their intersection's volume and `f_c`, `f_d` their
    fractions, each cell's material taken as spread evenly over it. On one mesh
    (`c` = `d`, `I` = `V`) it is the weight above. The intersections are exact for
    nested lattices (boxes and octree leaves meet in whole cells of the finer one),
    and through a locator for moving meshes.
- **Events** follow from the bipartite graph of overlaps:
  - one to one continues;
  - one to many is a split;
  - many to one is a merge;
  - none to one is a birth;
  - one to none is a death.
- **Track ids,** inherited along the strongest edge:
  - a fragment takes the id of its predecessor with the largest overlap weight,
    and that predecessor gives its id to that successor alone (its successor with
    the largest weight, for a split);
  - every other successor of a split, and a birth, gets a new id, recording its
    parent;
  - a merge keeps the id of the predecessor with the largest weight; the others
    end, recording what they merged into;
  - many to many is resolved edge by edge in decreasing weight, each id and each
    successor taken once;
  - **ties** break by a key every rank and numbering sees alike: the fragment's
    lowest cell in a global order (its lowest global cell id, or its lowest leaf
    in pre-order on a hierarchy or octree), never a local index;
  - new ids are given in that same order, so a run's ids do not depend on cell
    enumeration or on the number of ranks.
- **The result:** a track graph (nodes are a step's fragments, edges their
  overlaps and weights) and each fragment's track id, carried through the temporal
  series as `Trajectories` carries particle ids (#606).

### D9. Merge trees

**Recommendation: the join tree of a material's fraction over the cells (or the dual
mesh's points), by a sweep in decreasing fraction: sort, then union-find in that
order. A node is where components join; a branch's persistence is the fraction range
it lives over.**

- **What it gives:** the fragments at every threshold at once. Simplified by
  persistence, it gives the fragments that do not depend on the threshold's exact
  value.
- **On the device:** the sort is Tack's. The ordered union-find is the part to
  design: batches of equal value, or the parallel approach of Viskores' contour
  tree, which this is to be checked against. It is the last step in the order: the
  hardest, and what fragments do not need.

### D10. Remeshing fragments

**Recommendation: a fragment as a standalone mesh, in three forms, each with its
fields:**
- **its surface:** the closed boundary of its pieces (interfaces and domain faces),
  points merged, watertight;
- **its volume:** its pieces as an unstructured mesh, tetrahedralized on request;
- **its resampling onto a mesh another code gives,** in two kinds, named for what
  they are:
  - **approximate resampling** (`voxelize`'s means): each target cell sampled at
    points inside it. Fast, but not conservative: a fragment thinner than the
    samples' spacing can transfer nothing.
  - **conservative remapping,** its own algorithm: each source cell's material and
    conserved quantities divided among the target cells by their overlap volume,
    so every material's total is the same on both sides.
    - **Axis-aligned sources onto images** (grids, hierarchies, octree leaves):
      the overlaps are box intersections, exact, from the cells' extents.
    - **Unstructured sources** onto images: each source cell clipped by the
      target's planes (clip by a plane, axis by axis), the parts' volumes the
      overlaps.
    - **Other targets** (an unstructured mesh another code gives) are not in this
      plan: they need a general polyhedral intersection.
  - Other fields go by `probe` in both kinds.

Quality volume meshing (Delaunay, advancing front) is not Tack's. The watertight
surface is the input a mesher takes.

### D11. Over MPI ranks

**Recommendation: each rank reconstructs what it owns, from point values that agree
on every rank, so the ranks' pieces together are one process's partition, with no
cell made twice.**

- **Meshes and grids, as pieces:** a point's mean (D2) needs every cell around it,
  so each piece first grows one layer of ghost cells (`ghost_cells`). A rank then
  reconstructs its own cells alone, never a ghost.
  - **The means must be the same bits on both sides of a seam,** or the two ranks
    cut a shared face at slightly different places and leave a crack. So a point's
    mean adds its cells in an order every rank sees alike: by their global ids,
    not by a rank's local numbering.
  - A grid's dual (D2) needs its neighbours' cell centres for the dual cells across
    a seam: the same one layer of ghost cells gives them.
- **Hierarchies:** the dual mesh over ranks, as the crack-free contour does it
  (#558's D6): each rank holds the boxes within reach of its own, and makes the
  dual cells its own leaves own.
- **Octrees:** each rank's part with its ghost ring (#692); a mixed dual cell is
  the rank's whose own leaf owns it (#694's rule: the finest leaf around its
  corner, the lowest place on a tie).
- **What comes out:** pieces, extracted materials and interfaces are each made by
  the rank that owns their cell, so nothing is duplicated. An interface face on a
  seam is made once, by its cell's owner.
- **Fragments** join across ranks as D7 says.

## Not in this plan

- **Volume-accurate smooth reconstruction** (Anderson et al.'s active interfaces),
  higher-order interfaces (circles and cusps, B-splines): later, if the analyses need
  them.
- **Simulation-grade advection of interfaces:** these are analysis filters.
- **Sparse mixed-cell storage:** behind D1's names, when a dataset with many
  materials needs it.

## Validation

- **The paper's test set, rebuilt here,** each held to its numbers:
  - "Linear": 35 single-slope interfaces through a 2D cell; median and maximum
    volume errors.
  - "Circle": a unit circle at 10x10 to 50x50; the area (pi), the perimeter (2 pi)
    and the roughness (the sum of the boundary's absolute exterior angles, 2 pi for a
    smooth one), converging with resolution.
  - A thin three-material torus shell: no hole, and the shell recovered with
    iteration.
  - Eight nested spheres on a 3D grid: circles on the faces, and the time against
    PLIC.
- **Analytic fractions:** shapes (spheres, slabs, a three-material junction, thin
  sheets), each cell's fractions computed by subsampling it.
  - The reconstruction has no gaps or overlaps: each cell's pieces sum to it.
  - Interfaces are watertight: open edges only on the domain's boundary.
  - Volume errors are reported per cell. Material totals from the fractions are
    exact.
- **Pieces credited to input cells (D6):** on a hierarchy and an octree, each input
  cell's material volumes from its parts sum to its volume, and match a
  reconstruction on the cells directly where the two agree; checked at a mixed
  cell on the domain's boundary (the rim) and across a coarse-fine transition.
- **Interfaces on existing faces (D5):** two cells whose fractions tie on their
  shared face give that face, once, as an interface, also when the face is a seam
  between ranks; a third material cutting an earlier interface leaves exactly its
  surviving patches.
- **Fragment moments (D7):** one cell at fraction 0.5 gives the same volume and the
  same estimated centroid (its centre) whichever half holds the material, and the
  table marks the centroid an estimate. The same half-cube meshed by two cells
  (fractions 1 and 0) gives x-centroid 0.25 by both kinds of moments; on a finer
  mesh of a sphere, the pieces' moments converge to the sphere's.
- **Tracking (D8):** permuting the cells, or running on 1, 2 and 3 ranks, gives
  the same tracks and ids; scheduled splits, merges and a tie give the ids the
  rules say.
- **Conservative remapping (D10):** a fragment remapped onto a target image
  shifted by a fraction of a cell, covering the source, keeps every material's
  total to rounding; `voxelize` on the same thin fragment reports what it loses.
- **Over ranks:** on 2 and 3 ranks, for meshes in pieces, hierarchies and octrees,
  the pieces and interfaces are one process's, cell for cell. A seam through a
  mixed region shows no crack: the interfaces' open edges are only on the domain's
  boundary, as in one process.
- **Unstructured against grids:** the same thin layers and sheets on a grid and on
  its tetrahedralization, the volume lost by the mean (D2) reported.
- **PLIC:** each cell's cut volume equals its fraction to rounding, and its planes
  are VTK's `vtkYoungsMaterialInterface`'s.
- **Fragments:** a known set of spheres gives that many fragments, with their
  volumes, centroids and inertia to the subsampling's error. Over 2 and 3 ranks, the
  same table as one process.
- **Tracking:** spheres that move, merge and split on a schedule give the events of
  the schedule.
- **Merge trees:** nested blobs give their known tree.
- **Real data:**
  - xRAGE's Deep Water Impact (LANL, open): water and asteroid fractions on an
    octree;
  - a two-phase flow, as Basilisk or MFIX-Exa write it;
  - an AMR run through #640.

## Order

Each step a pull request:

1. **Materials and fragments** (D1, D7): fragments with their properties, on meshes,
   pieces and hierarchies, with D7's statement of what is exact and what is
   estimated. The quickest value, built on #639.
2. **Reconstruction on meshes and grids** (D2, D3, D5): `reconstruct_materials`,
   `extract_material`, `material_interfaces`, over pieces on ranks too (D11).
3. **On hierarchies and octrees** (D6, D11), through the dual mesh. For octrees
   the dual grid, ghost ring and ownership exist (#688, #692, #694); what is new is
   the clip on mixed dual cells, with the check of D6.
4. **PLIC** (D4).
5. **Tracking** (D8).
6. **Merge trees** (D9).
7. **Remeshing fragments** (D10).

## Sources

- J. S. Meredith and H. Childs, "Visualization and Analysis-Oriented Reconstruction
  of Material Interfaces", Computer Graphics Forum 29(3), 1241-1250, EuroVis 2010
  (LBNL's copy: https://dav.lbl.gov/archive/Publications/2010/EuroVis_2010_MIR.pdf).
- J. S. Meredith, "Material Interface Reconstruction in VisIt", 2004 (the
  algorithm the 2010 paper extends).
- J. C. Anderson, C. Garth, M. A. Duchaineau and K. I. Joy, "Discrete Multi-Material
  Interface Reconstruction for Volume Fraction Data", Computer Graphics Forum 27(3),
  EuroVis 2008.
- J. C. Anderson, C. Garth, M. A. Duchaineau and K. I. Joy, "Smooth, Volume-Accurate
  Material Interface Reconstruction", IEEE Transactions on Visualization and
  Computer Graphics 16, 2010.
- T. Höllt, W. Aigner and M. Agus, "Application-oriented analysis of material
  interface reconstruction algorithms in time-varying bijel simulations", EuroVis
  2022 (short paper).
- K. S. Bonnell, "Material Interface Reconstruction", M.S. thesis, UC Davis, 2000.
- D. L. Youngs, PLIC, as VTK's `vtkYoungsMaterialInterface` implements it.
- VisIt's manual, "Material Interface Reconstruction".
