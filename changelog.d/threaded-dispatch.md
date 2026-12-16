### Fixed

- Several threads first calling one kernel at once could fail with
  "dictionary changed size during iteration": a thread memoizing onto the
  kernel's IR template (its shape dependencies, its written arrays) while
  another cloned it for a variant. `clone_ir` now copies a snapshot of each
  dictionary's items.
- Level Zero: threads copying through staging memory while others dropped
  arrays could crash Intel's driver (a segfault in its deferred frees): a
  staging block the pool does not keep, and a texture upload's staging
  memory, were freed outside the launch lock every other free holds.
