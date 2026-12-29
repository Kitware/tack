### Added

- A third package, tack-rendering (`tack.rendering`): volume rendering by a Tack
  kernel on every backend. `AMRRenderer` renders an `AMRDataSet`'s cell field by
  tent basis functions across levels, continuous where boxes and levels meet;
  `VolumeRenderer` and `march` render any device class with
  `sample(p, first, stop, hint)`, the hint what the sampler returned for the
  ray's last sample (a mesh's sampler keeps its cell there). Empty space is
  skipped by macrocells and divided macrocells; a frame's depth buffer ends the rays; `region` renders one box of
  the volume, a fragment to composite. Views are world-to-clip matrices
  (`perspective`, `vtk_view`); nothing imports VTK. `import tack` reaches
  `tack.rendering`, and names the package when it is not installed.
