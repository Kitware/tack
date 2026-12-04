# Simulating on octrees

**Status: proposed.** Issue [#493](https://github.com/Kitware/tack/issues/493), 2026-12-01.
Related: [Linear solvers](https://github.com/Kitware/tack/issues/492).

## Summary

`OctreeDataSet` holds adaptive data for analysis: a linear octree, sorted
by Morton key, with its leaves as a mesh, their measures and centers. It
has no neighbours, no refinement and no exchange between ranks' trees, so a
simulation on an octree builds those itself. This plan adds them to Tack:
neighbour plans, refinement and coarsening on the device, exchange and
repartitioning across ranks, time stepping by level, and geometry on the
grid. On top of them, the lattice Boltzmann pieces (lattices, collisions,
streaming, boundaries, coupling between levels) become one package that
every LBM code on Tack shares.

## Why

- **Two lattice Boltzmann codes on Tack.** tack-lbm runs D3Q19 with TRT
  collision on uniform grids, with conjugate heat transfer, FSI and live
  steering. The octree LBM behind the finite-cylinder demo runs D3Q27 with
  regularized collision on a three-level octree, remeshed every 16 steps.
  They are complementary, and joining them needs a grid layer both can use.
- **The same neighbours serve more than LBM.** A finite-volume flux, a
  matrix-free operator for [Linear solvers](https://github.com/Kitware/tack/issues/492) on an
  octree, and a smoothing filter all read a leaf's neighbours across
  levels.
- **The simulation's octree is the vis octree.** When a code steps an
  `OctreeDataSet`, Tack's filters (contour, probe, ray marching) run on its
  data in situ, with no copy. The octree LBM does this today with its own
  structure.

Prior work: waLBerla generates LBM kernels with lbmpy and pystencils from
symbolic descriptions; p4est balances and partitions forests of octrees on
the host. Tack's versions run on the device, on every backend, and share
their data model with the vis layer.

## What exists today

- **`OctreeDataSet`:** roots on an image or rectilinear grid, 2D or 3D;
  nodes as tree, level and Morton key, sorted so each subtree is a
  contiguous run; one value per node in each field; `REFINEDCELL` and
  `HIDDENCELL` marks; `leaves()`, `measures()`, `centers()`, `from_cells()`;
  a `world` for reductions across ranks. Its marks are computed on the host
  when it is made.
- **Sorting and segments:** `sort_by_key`, `unique`, `segment_reduce` and the
  scans, which build and search a linear octree.
- **Exchange:** ghost plans and `Plan.run` on `PartitionedDataSet`.
- **Compile-time constants:** `tack.constant`'s `IntConstant`, which kernels
  read and the JIT folds.
- **Voxelizing:** `algorithms/voxelize.py`, a starting point for D6.

## Decisions

### D1. Neighbour plans, with 2:1 balance

For each leaf and each direction of a stencil (6 faces, 12 edges and 8
corners in 3D, which is D3Q27's set), the neighbouring leaf: at the same
level, one level coarser, or the 2 to 4 leaves one level finer. They are
found by Morton arithmetic and a sorted search within each tree, crossing
to neighbouring trees through the root grid. The plan stores, per leaf and
direction, the neighbour's index and whether it is the same, coarser or
finer, so a kernel streams or computes a flux without searching.

Refinement keeps the octree 2:1 balanced: neighbouring leaves differ by at
most one level. That bounds a plan's size and keeps coupling between levels
to one case.

*Recommended.* Other: arbitrary level jumps, which neither code needs.

### D2. Refinement and coarsening on the device

A criterion kernel marks leaves to refine or coarsen (vorticity, a
gradient, the distance to a wall). Marks are balanced, the new octree is
built on the device, and fields are transferred: copied or interpolated to
children, averaged over volume to a parent. A field can give its own
transfer, as LBM populations need (their non-equilibrium part is rescaled
between levels). Making an `OctreeDataSet` moves to the device, so a
remesh every few steps never visits the host.

*Recommended.*

### D3. Across ranks

Trees are divided among ranks along a space-filling curve over the roots.
The neighbour plan names the leaves other ranks own, and a ghost plan built
from it exchanges them before a step. After a remesh, ranks repartition to
balance their leaves.

*Recommended.*

### D4. Time stepping by level

A schedule for subcycling: level `l` takes `2^l` steps for each step of
level 0, and the schedule gives the order of (level, step) and where levels
synchronize. LBM's acoustic scaling and an explicit finite-volume code's
CFL condition both want it. The code gives the step and the coupling; the
schedule knows neither.

*Recommended.*

### D5. Cell data first

Simulation fields live on leaves, one value (or one vector of populations)
per leaf, as LBM and finite volume need. Point data on an octree, which
`H1` operators would need, comes later.

*Recommended.*

### D6. Geometry on the grid

A closed surface voxelized onto the octree, a signed distance per leaf, and
for each leaf next to a wall the fraction of each lattice link that lies in
the fluid (what interpolated bounce-back needs). Refinement by distance to
the surface uses the same distance.

*Recommended.*

### D7. The lattice Boltzmann pieces, in one package

`tack-lbm`, in Tack's repository beside `tack-solvers`, built from both
codes:

- **Lattices** (D2Q9, D3Q7, D3Q19, D3Q27) as compile-time descriptors:
  velocities, weights and opposite directions as constants the JIT unrolls.
- **Collision operators** (BGK, TRT, regularized; cumulant later), chosen
  at compile time and fused with streaming in one kernel.
- **Streaming** on uniform grids and on D1's plans, pull and in place (the
  AA pattern, which halves the populations' memory).
- **Boundaries:** bounce-back and interpolated bounce-back, velocity and
  pressure inlets and outlets, sponges, slip walls, periodic.
- **Coupling between levels:** rescaling the non-equilibrium populations and
  interpolating in time at a coarse-fine interface.
- **Units:** lattice units to physical ones through the fields' units.

tack-lbm's physics beyond flow (conjugate heat transfer, FSI, steering)
moves onto these pieces and the adaptive grid.

*Recommended.* Other: tack-lbm stays outside Tack, built on D1 to D6.

## Not in this plan

- Simulation on block-structured `AMRDataSet`s.
- Moving geometry and immersed boundaries, which build on D6.
- Multiphase and free-surface LBM.
- Point data and `H1` spaces on octrees.

## Open questions

- **Where it lives.** D1 to D6 extend `OctreeDataSet` in tack-vis, a package
  named for visualization. Do they stay there, or do the data model and
  these pieces move to a package named for both?
- **The plan's layout.** A fixed 26 slots per leaf, with finer neighbours
  in a side table, or offsets and indices like a CSR. Fixed slots are
  simpler in a streaming kernel.
- **Porting.** The first PRs should port what the two codes already do,
  not rewrite it. Which pieces from which code?

## Order

Each step is its own pull request, linking this plan:

1. D1's balance check and neighbour plans on one rank, tested against a
   brute-force search.
2. D2: making an `OctreeDataSet` on the device, then refinement and
   coarsening with balance and transfer.
3. D4's schedule.
4. D3: exchange and repartitioning across ranks.
5. D6: voxelizing, signed distance and link fractions.
6. D7's lattices, collisions, streaming and boundaries on uniform grids,
   from tack-lbm.
7. D7 on octrees, with coupling between levels, from the octree LBM.
8. A matrix-free Poisson operator on the octree, for `tack.solvers`.
9. tack-lbm's conjugate heat transfer on an adaptive grid.
10. This plan's status: done, with what changed on the way.
