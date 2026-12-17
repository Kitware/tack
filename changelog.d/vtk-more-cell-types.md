### Added

- `vtk_to_dataset` reads more of VTK's cell types in a `vtkUnstructuredGrid`:
  poly vertices (`VTK_POLY_VERTEX`) as vertices and triangle strips
  (`VTK_TRIANGLE_STRIP`) as triangles, which take their cell's data; pentagonal
  and hexagonal prisms (`VTK_PENTAGONAL_PRISM`, `VTK_HEXAGONAL_PRISM`) as
  polyhedra; and convex point sets (`VTK_CONVEX_POINT_SET`) as the tetrahedra
  VTK interpolates them on. They were refused (#346).

### Fixed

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
