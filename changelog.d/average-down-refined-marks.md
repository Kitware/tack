### Changed

- `average_down` looks for fine cells only over the coarse cells the hierarchy
  marked refined, and tries the fine box the last fine cell was in before
  searching the level's bins: the same values, on AMR-Wind's 15,598 boxes 4.8-5.6 s
  to 2.2-2.4 s.
