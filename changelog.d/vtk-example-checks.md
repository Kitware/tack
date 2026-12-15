### Fixed

- VTK examples fall back to actors on builds missing the views API used for rendering.
  The CPU guide validator runs Markdown examples that import VTK when passed `--vtk`
  and reports them as skipped otherwise.
