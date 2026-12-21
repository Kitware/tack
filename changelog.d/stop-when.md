### Added

- `tack.dataset.stop_when(should_stop)` lets a caller stop a running algorithm
  from another thread, as an interface does when its user changes a parameter
  again: `advect` and `streamlines` call `should_stop()` between their GPU
  launches and between their rounds over pieces, and raise `tack.dataset.Stopped`
  once it says so. Over MPI ranks the decision is collective, so every rank
  stops at the same round. `check_stop()` and `stopping()` let a filter of one's
  own look too. Tack's VTK algorithms stop this way when VTK's abort flag is set
  on them or upstream (`SetAbortExecute`, `SetAbortExecuteAndUpdateTime`), and
  between the pieces of a partitioned dataset in one process, as they do under a
  `stop_when` around the pipeline's update, leaving an aborted output that VTK
  runs again on the next update. A temporal `Advection` (and
  `Pathlines`, `Streaklines`) update is not stopped part way.
