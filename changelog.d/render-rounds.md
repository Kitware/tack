### Added

- `render` and `render_over` of every `tack.rendering` renderer take `budget`,
  `round_ms` and `stop`: the rays are marched in rounds of bounded launches, each
  ray going on from where the last launch left it, so the picture is the one
  launch's, bit for bit, while no launch holds a display's GPU long enough for the
  driver to give it up. `stop()` is asked before each round and gives the rest up,
  the rays keeping what they gathered (`interrupted`). `march` keeps each ray's
  state in arrays and marches a list of rays at most a budget of steps each.
