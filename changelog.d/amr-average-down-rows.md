### Changed

- `average_down` of cells finds the fine cells under each coarse cell a row of a
  box at a time, and only for the cells the hierarchy marks refined, trying the
  fine box of the last fine cell first. The result is the same, bit for bit.
  AMR-Wind's 15,598 boxes on the CPU: 7.3 s to 1.6 s.
