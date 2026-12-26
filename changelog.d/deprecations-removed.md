### Changed

- **Breaking:** what 0.8 deprecated for removal in 0.9 is removed:
  `vtk_to_dataset(..., polyhedral="split")` (the default reads the polyhedra beside
  the shaped cells in one `UnstructuredTopology`), `polyhedral=True` and `False`
  (`"all"` and the default), and `import tack_expr` (`import tack.expr`).
