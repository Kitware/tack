### Fixed

- Several threads first calling one kernel at once could fail with
  "dictionary changed size during iteration": a thread memoizing onto the
  kernel's IR template (its shape dependencies, its written arrays) while
  another cloned it for a variant. `clone_ir` now copies a snapshot of each
  dictionary's items.
