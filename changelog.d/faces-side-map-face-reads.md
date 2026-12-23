### Changed

- `face_geometry` and `face_centers` of an unstructured mesh read each face's
  points through the cell on its side 0, walking the cells in order, instead of
  walking the faces and reading each one's cell out of order, as a mesh's faces
  kept as a side map had them do (#780). The outputs are the same, bit for bit,
  and nothing more is kept. On the M6 wing (47M cells, 105M faces), warm on 32 CPU
  threads, `face_geometry` takes 0.41 s (0.71 s before, 0.48 s with the faces'
  points stored) and `face_centers` 0.54 s (0.87 s, 0.48 s); on CUDA 30 ms (46 ms)
  and 24 ms (42 ms). Neither makes the faces' groups by shape any more, so each
  peaks at its output's size (1.68 GB and 1.26 GB, from 2.11 GB and 1.69 GB).
