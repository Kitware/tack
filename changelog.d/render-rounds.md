### Added

- `render` and `render_over` of every `tack.rendering` renderer march in rounds
  of bounded launches, about `round_ms` (50) each, each ray going on from where
  the last launch left it, so the picture is one launch's, bit for bit, while no
  launch holds a display's GPU long enough for the driver to give it up;
  `round_ms=None` marches in one launch, and `budget` sets the steps a ray takes a
  launch. `stop()` is asked before each round and gives the rest up, the rays
  keeping what they gathered (`interrupted`). `march` keeps each ray's
  state in arrays and marches a list of rays at most a budget of steps each.
