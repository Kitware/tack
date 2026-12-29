### Changed

- `advect(..., neighbors=True)` and `streamlines(..., neighbors=True)` walk from a
  particle's last cell across the face it lies beyond, up to eight cells, where
  they tried the last cell's six face neighbours in turn; a point across an edge,
  a corner or a few cells on no longer goes to the locator's bins. The particles
  are the same, bit for bit. Each cell tried is a Newton solve in a curved cell:
  on a curved disk of order-2 hexahedra, `tack.rendering.MeshRenderer`'s samples
  took less than half the time.
