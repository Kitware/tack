# Linear solvers

**Status: proposed.** Issue [#492](https://github.com/Kitware/tack/issues/492), 2026-12-01.
Related: [Simulating on octrees](https://github.com/Kitware/tack/issues/493).

## Summary

Tack has no linear solver. A simulation built on Tack solves its systems
elsewhere: tack-lbm's heat conduction factors its matrix with SciPy on the
host or runs MFEM's partial-assembly CG, and its arrays leave Tack for every
solve. This plan adds `tack.solvers`: matrix-free operators, Krylov methods,
and multigrid preconditioners (smoothed-aggregation AMG, and p-multigrid for
fields of higher order), all written as Tack kernels so they run on every
backend and across ranks.

Everything a Krylov iteration and an AMG setup need already exists in
Tack: products and updates are kernels, dot products are reductions, a
sparse matrix-matrix product is a sort and a reduction by key, and a halo
exchange is a ghost plan. The hard part is the cost of an iteration on a
GPU, which D3 is about.

## Why

- **Solves leave the device.** tack-lbm's conduction (`solid.py`,
  `fsi_struct.py`) assembles through MFEM and factors with
  `scipy.sparse.linalg.splu`, or runs MFEM's PCG. Either way the field goes
  out of Tack's arrays and back each step.
- **Simulation codes on Tack are multiplying.** tack-lbm, an adaptive
  octree LBM and the demos each meet elliptic problems: conduction, a
  pressure Poisson equation, implicit diffusion. One solver shared by all
  of them is the same move `OctreeDataSet` made for adaptive data.
- **Projections that are not solves.** A true `L2` projection onto `H1` is a
  mass-matrix solve; without one, a projection averages.
- **One implementation for every backend.** CuPy and SciPy cover CUDA and the
  host; nothing covers HIP, Level Zero and Metal alike.

## What sets this apart

Warp has JIT-compiled Krylov methods for CUDA and the host. libCEED
JIT-compiles matrix-free operators with p-multigrid and leaves AMG to
hypre or PETSc. Firedrake and FEniCSx JIT-compile assembly and solve with
PETSc. `tack.solvers` differs in three ways:

- **Operators are written as fields are.** An operator, a right-hand side
  and boundary values are field expressions, checked for units and kinds,
  and the JIT compiles the user's operator into the iteration with the
  vector updates and reductions.
- **Solves are analysis, in situ.** A solve runs on the simulation's arrays,
  on its device, while it runs: a projection, a potential, a smoothed
  source term. The solver's own state (residuals, aggregates, the error on
  each level) is a field the vis layer renders live.
- **One implementation, AMG included,** on CUDA, HIP, Level Zero, Metal and
  the host.

## What exists today

- **Reductions and scans:** `tack.algorithms` has `dot`, `norm`,
  `exclusive_scan`, and `segment_reduce` over offsets, which is a CSR row sum.
- **Sorting by key:** `sort_by_key`, `reduce_by_key` and `unique`, which
  together are a sparse matrix-matrix product by expand, sort and compress.
- **Distribution:** `Blocks.all_reduce` for dot products across ranks, and
  `Plan.run`, the exchange `update_ghosts` runs, for a halo before a product.
- **Spaces and operators:** `tack.dataset` has `H1` and `L2` spaces of any
  order, cell views, and sum factorization in `integrate`: what a
  matrix-free operator applies cell by cell.
- **Dispatch cost:** a warm launch costs tens of microseconds of host time,
  and reading a device value waits for the queue. A CG iteration is about
  six launches and two reductions.

## Decisions

### D1. A package of its own

`tack-solvers`, imported as `tack.solvers`, on tack-core. Operators from
`tack.dataset` spaces (D2) need tack-vis and load only when it is present.
tack-core stays a compute layer, as tack-expr and tack-vis sit beside it.

*Recommended.* Other: `tack.linalg` inside tack-core.

### D2. Matrix-free operators, and CSR for multigrid

A solver takes any object with `apply(x, y)` (`y = A x`), its size, dtype and
device, and optionally `diagonal()` for Jacobi and Chebyshev. Operators are
matrix-free:

- **From a space:** a bilinear form (mass, diffusion, their sum with
  coefficients) applied cell by cell through the space's views, with sum
  factorization on tensor cells. At high order this is faster than an
  assembled matrix on a GPU, since it never stores one.
- **From a stencil:** a kernel over a grid's neighbours, on structured grids
  and on octrees through the neighbour plans of
  [Simulating on octrees](https://github.com/Kitware/tack/issues/493).

A `CSR(offsets, columns, values)` in Tack arrays is what AMG works on: the
assembled low-order operator that preconditions a matrix-free one, and the
coarse levels it builds. Its product is one kernel per row block
(`segment_reduce`'s layout).

A preconditioner is an operator too, so methods and preconditioners
compose freely.

*Recommended.*

### D3. Krylov methods, and the cost of an iteration

CG first, then BiCGStab and GMRES(m). Each iteration is written for the
device:

- **Fused kernels:** the vector updates and the dot products of an iteration
  in as few launches as the method allows (CG's `x`, `r` updates and `r·r` in
  one).
- **Scalars on the device:** α and β are computed into one-element arrays the
  next kernels read, so an iteration never waits on the host.
- **Convergence every k iterations:** the residual norm is read back every
  `check` iterations (default 8), not every one; a solve may run up to
  `check - 1` iterations past convergence.

A solve returns the iterations taken and the final relative residual, and
optionally the residual history.

*Recommended.* Benchmarked against CuPy and SciPy on the same matrices, by
time per iteration, before the method list grows.

### D4. Smoothers: Jacobi and Chebyshev

- **Jacobi**, from `diagonal()`.
- **Chebyshev** of a chosen degree, from an estimate of the largest
  eigenvalue (a few iterations of power or Lanczos, cached on the operator).
  It is all products and updates, so it parallelizes where Gauss-Seidel does
  not, and it is the smoother AMG and p-multigrid use.

*Recommended.*

### D5. Smoothed-aggregation AMG, in Tack

AMG is a preconditioner for the Krylov methods, built from the same
kernels:

- **Strength of connection:** `|a_ij| ≥ θ √(a_ii a_jj)`, one pass over rows.
- **Aggregation:** parallel maximal independent sets of distance two (MIS-2),
  each root and its strong neighbours an aggregate.
- **Prolongator:** the tentative one from the near-null space (the constant
  by default; rigid-body modes for elasticity, given by the caller), then
  one damped-Jacobi smoothing step, `P = (I - ω D⁻¹ A) P₀`.
- **Coarse operator:** the Galerkin product `Pᵀ A P`, two sparse matrix-matrix
  products by expand, sort and compress (`sort_by_key`, `reduce_by_key`).
- **Hierarchy:** coarsened until a level is small (a few thousand rows), which
  a dense factorization on the host or CG solves.
- **Cycle:** a V-cycle with Chebyshev smoothing.
- **Setup reuse:** the hierarchy's structure kept when a matrix's values
  change and its pattern does not, with only the numeric setup rerun.

*Recommended.* Other: hypre's BoomerAMG through interop, kept as a reference
in tests (D8) rather than the solver.

### D6. Matrix-free meets AMG: p-multigrid and low-order preconditioning

Two ways a matrix-free operator gets AMG underneath it:

- **p-multigrid** for an `H1` field above order 1: the levels are the same
  mesh at lower orders (for example 4, 2, 1), with interpolation between
  spaces as the prolongation, matrix-free operators and Chebyshev smoothing
  on each level, and AMG on the assembled order-1 level.
- **A low-order operator** for a code that is already low order: Krylov
  applies the true operator matrix-free, and AMG preconditions with an
  assembled order-1 approximation of it on the same unknowns.

*Recommended.*

### D7. Across ranks

Vectors are distributed as `PartitionedDataSet` fields are: a dot product is
a local reduction then `Blocks.all_reduce`, and a product exchanges halo
values first through a ghost plan. AMG aggregates within each rank first
(decoupled aggregation); aggregates across ranks come later, if
convergence asks for them.

*Recommended.*

### D8. References, not dependencies

hypre, SciPy and CuPy check the solvers in tests and benchmarks (iteration
counts against BoomerAMG on the same problems, residuals, time per
iteration). None of them is a dependency of `tack.solvers`.

*Recommended.*

## Not in this plan

- Sparse direct solvers. Handing a `CSR` to the platform's libraries
  (SuiteSparse, cuDSS) can come later behind one `direct(A)` call.
- Batched dense solves, one small system per cell, as implicit chemistry
  needs.
- Complex arithmetic and indefinite systems (frequency-domain Helmholtz).
- Nonlinear solvers (Newton and its relatives) and time integrators.
- Block and saddle-point systems (Stokes, mixed forms).
- Classical Ruge-Stüben AMG, which is sequential at heart.

## Open questions

- **Precision.** Metal has no f64. Is f32 enough there, or does a solve want
  mixed precision (f32 iterations inside an f64 or compensated residual)?
- **Assembly.** Where CSR assembly from a space's element matrices belongs:
  in `tack.solvers` or in `tack.dataset`. It is the same expand, sort and
  compress as D5's product.
- **Vectors.** Whether a solve takes plain Tack arrays, `Field`s, or both, and
  how a distributed vector is named.

## Order

Each step is its own pull request, linking this plan:

1. D1 and D2's protocol, a stencil operator and `CSR`, and CG with Jacobi.
2. D3's fused iteration and device scalars, with the benchmarks.
3. Chebyshev.
4. D5's AMG on one rank.
5. D7: CG and AMG across ranks.
6. D2's operators from spaces, and D6's p-multigrid and low-order
   preconditioning.
7. BiCGStab and GMRES(m).
8. tack-lbm's conduction on `tack.solvers`, as the first user.
9. In-situ analysis solves (`L2` projection, a Poisson potential, an
   implicit filter) with the solver's state rendered live.
10. This plan's status: done, with what changed on the way.
