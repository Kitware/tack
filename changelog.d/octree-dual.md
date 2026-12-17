### Changed

- Reconstructions of an octree's cell data (#498, step 4 of the octree plan),
  each explicit about the function it puts between the leaves:
  - `td.dual_grid` takes an octree: a point at each visible leaf's centre and a
    hexahedron (a quad in 2D) about each corner inside the domain, as VTK's
    `vtkHyperTreeGridToDualGrid` makes it, built from each node's neighbourhood
    with no search.
  - `td.contour` of an octree's cell field is its dual grid's contour, made from
    the dual cells the surface crosses alone (VTK's `vtkHyperTreeGridContour`'s
    triangles), with the other scalar fields carried and several values in one
    dataset.
  - `td.gradients` of an octree's cell field is a local linear fit at each
    visible leaf, by least squares over the visible leaves across its faces,
    exact for a linear field; the octree with a field `gradient`, 2D or 3D,
    scalar or vector. `td.flow_quantities` of the octree gives `divergence`,
    `vorticity` and `q_criterion` from it.
- The VTK algorithms `Contour` and `DualGrid` take a `vtkHyperTreeGrid`.
