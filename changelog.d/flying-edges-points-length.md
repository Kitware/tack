### Fixed

- `contour` of a structured grid by flying edges compiled one of its kernels
  (`_points`) anew for every grid size, since it read its rows' count inside the
  loop, which bakes the length into the code. It takes the count as an argument
  now, so a grid of a new size compiles nothing new.
