# Sets and selections: labels, metadata, filters that keep them, queries that make them

**Status: proposed.** Issue [#689](https://github.com/Kitware/tack/issues/689), 2026-12-16.

## Summary

Simulation codes name parts of their meshes: a boundary condition's faces, a
material's cells, a probe's points, an inflow patch. Tack holds such a part as a
`Set` in `data.sets`. Today a set is a sorted list of ids. This plan makes sets
cover what codes actually write, and adds *selections*, queries that make sets:

- **Labels** (D1): one integer per cell or face, with names for its values, as MFEM
  attributes, Gmsh physical groups and material ids give them. It defines many
  disjoint sets with no lists.
- **Metadata** (D2): an id, properties (a boundary-condition type, a family) and
  groups of sets, so Exodus and CGNS sets round-trip.
- **Fields on sets** (D3): values on a set's members alone, as
  [#637](https://github.com/Kitware/tack/issues/637) proposes.
- **Set algebra and derived sets** (D4): union, intersection, the faces that
  bound a cell set, the points of any set.
- **Filters that keep sets** (D5): through the cell maps that clip, contour and
  threshold already give, not only through the ones that keep or take whole
  entities.
- **Algorithms over a set** (D6): an integral over a face set (the force on a
  wall), and reductions per set and per label.
- **Selections** (D7): what to pick (ids, global ids, a value range, a region, a
  location, an expression), evaluated on a dataset into a `Set`. A set is the data;
  a selection is the question that produces it.
- **Parallel** (D8), **VTK and ParaView** (D9) and **files** (D10).

Sets are the common currency: algorithms take sets, readers make them, and
selections are how a user makes the ones a file did not give.

## Where things stand

**In Tack** (`tack/dataset/sets.py`):
- **A `Set`** holds some of a topology's points, cells, faces or edges (`on`), as
  sorted, unique ids, with a 0/1 flag per entity made when needed. An id outside
  the topology is refused when the set is made.
- **Constructors:** from ids, from flags (`Set.from_flags`), and from (cell, local
  face) pairs (`Set.from_sides`), as Exodus side sets list them; a face set is also
  a side set, since a boundary face has one side. `boundary_faces(data)` gives the
  boundary as a face set.
- **As a domain:** a cell, face or edge set's name can stand where `"cells"`,
  `"faces"` or `"edges"` does (`for_each`, `DataSet.domain_groups`). A point set is
  not a domain; a loop goes over its ids.
- **Through filters** (`carry._carry_set`): a set is kept where the filter's map
  for its kind keeps entities (`Same`) or takes some of them (`Take`), and a face or
  edge set becomes a cell set where faces or edges become the output's cells. It is
  dropped where the map makes new entities (`Pieces`, `Interpolate`): a contour,
  a clip, a subdivision. Structured ghost exchange joins pieces' sets.
- **Taking a set:** `extract_cells` and `extract_edges` take a set or its name;
  `extract_surface` takes a face set.
- **What makes sets:** users, `boundary_faces`, and Fides' readers
  (`tack.interop.fides`, on its branch): points, cells and faces, members per cell
  block by index in the block, local faces in VTK's or CGNS's numbering. Tack's own
  readers (openPMD, AMReX, particles) make none, and the VTK interop converts none.

**What codes write:**

| Source | Sets as they come |
|---|---|
| Exodus II | Node sets, side sets (element and local side), element, edge and face sets; integer ids, names, distribution factors per entry on node and side sets; properties; assemblies grouping them |
| CGNS | Boundary conditions (`BC_t`) as point lists or ranges at vertices or face centres, with a BC type and a family (`Family_t`) grouping them; zone subregions |
| Gmsh | Physical groups: a dimension and a tag over entities, with names |
| MFEM | Element attributes and boundary attributes: a positive integer per element and per boundary element |
| OpenFOAM | Boundary patches (face sets), and cell, face and point zones |
| Conduit Blueprint | Boundary topologies, material sets (`matsets`, with fractions), adjacency sets (`adjsets`, for parallel exchange) |

**In VTK and ParaView:** no set object on a dataset. ParaView's IOSS reader makes
each Exodus or CGNS set a block of its own in a `vtkPartitionedDataSetCollection`,
named in the assembly. `vtkSelection` describes what to pick: its nodes' content
types are indices, global ids, pedigree ids, values, a frustum, locations,
thresholds, blocks and a query, combined by a boolean expression;
`vtkExtractSelection` evaluates one. ParaView makes selections interactively and
keeps them on the pipeline, not on the data.

**Already proposed:** fields on sets, [#637](https://github.com/Kitware/tack/issues/637)
(D3 here); materials from volume fractions, [#646](https://github.com/Kitware/tack/pull/646)
(fractional membership; see "Not in this plan").

## Sets and selections

| | Set | Selection |
|---|---|---|
| Holds | membership: these entities | what to pick: ids, a region, a value range, an expression |
| Comes from | the producer, mostly (a boundary condition, a material, a patch) | the user or the analysis (a pick, a query, a threshold) |
| Lives | on the data: named, carried by filters, written to files | with whoever asked; evaluated on a dataset |
| Over time | fixed for the step the producer wrote | re-evaluated: "where p > 2" picks other cells each step |

Evaluating a selection gives a set, and a set is a selection by ids. A filter that
keeps a set keeps a snapshot; to follow "where p > 2" through time, keep the
selection.

## Decisions

### D1. Labels: one integer per entity names many sets

**Recommendation: a `Labels` object, an integer field on points, cells, faces or
edges with a map from values to names, held in `data.sets` beside explicit sets.
`data.sets["wall"]` resolves a labelled name to a `Set` when asked (made from the
label field by a comparison and a scan, cached); `data.sets.labels(name)` gives the
`Labels` itself.**

- **Why:** many codes write a partition this way (MFEM attributes, Gmsh tags,
  OpenFOAM patch ids, material ids). One array holds every set of the partition;
  explicit lists would cost a list per set and lose that they are disjoint.
- **Labels are a field:** filters carry them as cell or face data (D5 is then free
  for them), and per-label reductions read them directly (D6).
- **Explicit sets stay** for sets that overlap or do not cover the mesh (a side set
  and a node set on the same wall).
- **Not chosen:** converting labels to explicit sets on read. It is simpler, but
  costs memory per set and loses disjointness, which per-label reductions use.

### D2. Ids, properties and groups

**Recommendation: a set (or a label value) has an optional integer `id` and a
`properties` dictionary of strings and numbers; groups are named lists of set
names (`data.sets.groups`), resolved to their union when used as a set.**

- **Ids** are what Exodus and CGNS key sets by, and what a solver's input deck
  names. Names alone lose them on a round trip.
- **Properties** hold a boundary-condition type, a family, a material number:
  readers fill them, and selections (D7) can pick sets by them ("every set whose
  `bc_type` is `wall`").
- **Groups** are CGNS families and Exodus assemblies. A group used where a set is
  expected is the union of its members (D4), made when asked.
- Properties are carried with the set; Tack does not interpret them.

### D3. Fields on sets

**Recommendation: as [#637](https://github.com/Kitware/tack/issues/637) proposes:
`Values(data, on="wall")` (a value per member) and `H1(data, on="wall")` (order 1, a
value per point of the set's members, numbered compactly), carried and dropped with
their set.**

- **Distribution factors** (Exodus) are `Values` on a node or side set; a boundary
  condition's prescribed values the same.
- This plan adds no design of its own here; #637's open questions (higher orders
  on a set's points, a field on a set a filter changes, `for_each` over the whole
  domain with a field on a set) are settled there.

### D4. Set algebra and derived sets

**Recommendation: `union`, `intersection`, `difference` and `complement` of sets
of one kind, and three derivations: `closure` (the points of a cell, face or edge
set; the faces of a cell set), `boundary` (the faces that bound a cell set: the
faces with exactly one side in it) and `adjacent` (the cells next to a face set's
faces). Each gives a new `Set`, unnamed until put in `data.sets`.**

- On flags, each is one kernel and a scan; the incidence the derivations need
  (cells' faces, faces' cells) is what `topology.faces()` already builds.
- `boundary` of a material's cells is its interface with the rest of the mesh:
  what a "surface of the solid" analysis asks for.

### D5. Keeping sets through filters that make new entities

**Recommendation: a cell set keeps the output cells whose source cell was a member,
through every cell map (`Pieces` too); a point set keeps the output points that are
input points (`Take`); a face set is kept through a cut only where the filter gives
a face map (none do yet), and dropped otherwise, as today.**

- **Cells:** `Pieces` already says which input cell each output cell comes from (a
  clip's pieces, a subdivision's sub-cells, a threshold's cells), so membership is a
  gather of the source's flag. Clip a solid's cells and the solid's set still names
  the clipped solid.
- **Points:** new points (a contour's, a clip's crossings) are not members of any
  point set; points that survive keep their membership.
- **Faces:** a cut face's pieces need a face-parent map, which no filter makes yet;
  adding one to clip is a later step, so face sets are dropped through cuts.
- **Labels** (D1) are fields and follow the cell map as cell data does.
- A table in the reference lists, per filter, which kinds of sets it keeps.

### D6. Algorithms over a set

**Recommendation: `integrate(data, fields, over=set)` (a cell set's volume
integral, a face set's surface integral: the pressure force on a wall),
`reduce(data, field, op, over=set)`, and `reduce_by_label(data, field, labels, op)`,
every label's result in one pass.**

- **Surface integrals** over a face set use the faces' own quadrature on the volume
  field's trace, with no surface extracted: what the Gauss-nodes demo did with
  `extract_surface` and a second dataset.
- **Per label** sorts entities by label (`tack.algorithms` `sort_by_key`) and
  reduces each run (`segmented`), as `connected_components` numbers its regions;
  materials' fragment statistics (#646) are the same pattern.
- Taking a set where a domain is taken (`for_each`, `probe` restricted to a set)
  already works or follows from it.

### D7. Selections

**Recommendation: `tack.dataset.selection` with selection objects (`Ids`, `GlobalIds`,
`ValueRange`, `Region`, `Locations`, `Expression`, `Property`, and `And`/`Or`/`Not`
of them), each for one kind of entity, and `select(data, selection)` giving a `Set`.
A selection holds no data: it is evaluated on the dataset it is given, each time.**

- **`Ids`**: the members as given; **`GlobalIds`**: through the dataset's global
  ids, so one selection means the same entities on every rank and every piece.
- **`ValueRange`**: a field's value in a range (cells by a cell field, or by a point
  field's values at their points, all or any); the kernels are threshold's.
- **`Region`**: an implicit function (Tack's `Plane`, `Planes`, `Box`, `Sphere`,
  `Cylinder`, `SelectionLoop` and their booleans), entities inside or crossing it;
  a view frustum is `Planes`.
- **`Locations`**: the cells containing given points, by the cell locator.
- **`Expression`**: a boolean expression of fields, through `tack.expr`.
- **`Property`**: the sets (D2) whose properties match, as their union.
- **Booleans** combine selections of one kind; evaluated by D4's algebra.
- **Not chosen:** sets that re-evaluate themselves when the data changes. A set
  stays a snapshot; the selection is what is kept when the question should be
  asked again.

### D8. Parallel

**Recommendation: sets stay per piece, by the piece's own (local) ids; a name means
the same set on every rank (a rank without members has an empty one); `GlobalIds`
selections (D7) are the rank-independent form; reductions over a set (D6) reduce
over the world.**

- Readers give each piece its members, as Fides does; a set's members across
  ranks are the union of the pieces'.
- Ghost entities: a ghost member counts once, where it is owned, in D6's
  reductions, as ghost marks already make integrals count.

### D9. VTK and ParaView

**Recommendation: `dataset_to_vtk` writes point and cell sets as flag arrays (an
unsigned char array a set, named by the set) and labels as integer arrays; face and
edge sets, which a VTK dataset cannot hold, as datasets of their own in the
collection, under a `sets` node of the assembly, as ParaView's IOSS reader lays
sets out. `vtk_to_dataset` reads both back, and the IOSS reader's set blocks as
sets. `vtkSelection` converts both ways with D7's selections.**

- **Flag arrays** work with ParaView's Threshold, Extract Selection and colouring
  without anything new. **IOSS-style blocks** are what Exodus users already see.
- **`vtkSelection`** is VTK's question, not a set on the data. Its indices and
  global ids become `Ids` and `GlobalIds`, thresholds `ValueRange`, a frustum
  `Region(Planes)`, a query `Expression`, and its boolean expression `And`/`Or`/`Not`.
  Blocks select datasets of a collection, not entities, and are left to the
  collection's own selection. So a ParaView pick reaches a Tack filter as a set,
  and a Tack set can be shown and extracted in ParaView.

### D10. Files

**Recommendation: Fides' tack layout gains edge sets, members by global id or as
one array over all cells (beside by index in a cell block), label sets
(`{labels: "attribute", names: {...}}`), a set's id and properties, and fields on
sets; Tack's Fides reader maps them to D1-D3; Fides' writer writes them. Readers of
Exodus and CGNS in Tack are not in this plan; through VTK (D9) their sets arrive
from ParaView's IOSS reader.**

- The tack layout already carries point, cell and face sets (Fides
  `docs/dev/tack-layout.md`, "Sets"); this extends them, in the same schema-and-data
  split: which sets exist may be in the data, pointed to by the schema.

## Not in this plan

- **Fractional membership:** materials from volume fractions and Blueprint's
  `matsets` (#646). A label (D1) is the pure-material case; the boundary between
  the two plans is that a label is an integer per entity and a material a fraction.
- **Adjacency sets** for parallel exchange (Blueprint `adjsets`): Tack's ghost and
  piece machinery does that job.
- **Readers of Exodus, CGNS, Gmsh and MFEM files** in Tack itself.
- **Sets on AMR hierarchies and octrees** beyond what a box set's cells give: later,
  when a code writes them.
- **ParaView user interface** for sets and selections beyond what flag arrays and
  `vtkSelection` already give.

## Validation

- **Round trips:** a mesh with point, cell, face and edge sets, labels, ids,
  properties, groups and fields on sets, through Fides' tack layout (write, read)
  and through VTK (D9), back to the same sets, bit for bit.
- **Algebra:** each operation against NumPy on the flags; `boundary` of a cube of
  cells is its six faces' worth; `closure` of a face set is its faces' points.
- **Filters:** a cell set through clip, contour (its cells' pieces), threshold and
  subdivision equals the source flags gathered by the cell map, and over 2 and 3
  ranks equals one process's.
- **Integrals over a face set:** a constant field over a sphere's boundary faces
  gives its area; a pressure field gives the force analytic for a simple case; the
  same as `extract_surface` then `integrate` on the surface, to rounding.
- **Selections:** each kind against the same answer computed by hand (by NumPy, by
  `probe`, by `threshold`); `vtkSelection` round trips of each content type.
- **Real data:** Exodus files with node and side sets through ParaView's IOSS
  reader; the Gauss-nodes demo's boundary tags.

## Order

Each step a pull request:

1. **Labels and metadata** (D1, D2), and the reference table of which filters keep
   which sets.
2. **Algebra and derived sets** (D4).
3. **Keeping sets through cuts** (D5).
4. **Integrals and reductions over sets and labels** (D6).
5. **Selections** (D7), with D8's global ids.
6. **VTK and ParaView** (D9).
7. **Fields on sets** (D3, #637).
8. **Fides' tack layout** (D10), reading and writing.

## Sources

- Exodus II API (Sandia, SEACAS): node sets, side sets, distribution factors,
  properties, assemblies.
- CGNS Standard Interface Data Structures: `BC_t`, `Family_t`, `ZoneSubRegion_t`,
  `GridLocation_t`.
- Gmsh reference manual: physical groups.
- MFEM: mesh attributes and boundary attributes.
- Conduit Blueprint: mesh boundary topologies, `matsets`, `adjsets`.
- VTK: `vtkSelection`, `vtkSelectionNode` content types, `vtkExtractSelection`;
  ParaView's IOSS reader.
