# Temporal filters

A simulation produces its time steps one after another, in situ or as a
series of files. Tack holds no series of steps. Each step is a dataset at its
own time, and the filters that need earlier steps are small objects fed one
step at a time, keeping what they need. This page records that design, the
decisions in it, the measurements behind them, and what was considered and
not done.

The user's view of the same thing is in
[Steps over time](../../visualization/over-time.md). A dataset's time and its
unit are explained in
[Coordinates, units and time](../../data/units-coordinates-time.md).

## The parts

- **A dataset is one step.** `DataSet.time` is a double-precision number on
  the host, or `None`. `DataSet.time_unit` is a unit of time in canonical
  spelling, or `None` when unknown. `DataSet._frame()` gives the origin, the
  spatial unit, the time and the time unit together, and every filter that
  builds a dataset passes it on (`DataSet(..., **data._frame())`).
  `keep_marks` and `drop_marks` keep the time too, through
  `ghosts._keep_frame`. So every filter's output is at its input's time.
- **The temporal filters** are in `tack.dataset.temporal`. Each is an object
  whose `update(data)` takes one step:

  | Filter | What `update(data)` returns | What it keeps between steps |
  |---|---|---|
  | `RunningStatistics(fields)` | the step with each field's mean, variance, minimum and maximum so far | four sums per field, on the device |
  | `TimeDerivative(fields)` | the step with each field's backward difference in time; `None` on the first step | the previous step's fields |
  | `Advection(field, seeds)` | the particles at the step's time, a point cloud | the particles, and the previous step's velocity and positions |
  | `Pathlines(field, seeds)` | a polyline per particle through its positions so far | an `Advection` and the paths |
  | `Streaklines(field, seeds)` | a polyline per seed through the particles it released | an `Advection` |
  | `Trajectories(ids)` | nothing; `result()` joins the steps kept into a polyline per particle | every step's particles |

  `extend_paths(paths, particles)` is a function, not an object. It joins one
  step's particles onto the paths so far, by their `seed`.
- **What the filters share.** `_Streamed` is the base of the statistics and
  the derivative. It keeps one state per piece of a `PartitionedDataSet` and
  runs each piece's update on that piece's device. `_Step` is what a filter
  keeps of a step: its time and unit, its topology by reference, and copies
  of the fields it reads and, if asked, of the positions. `_elapsed` gives
  the time between two steps in a unit. `_same_mesh` and `_one_mesh` decide
  whether two steps are on one mesh.
- **The VTK interop** maps `vtkDataObject::DATA_TIME_STEP` to `DataSet.time`
  in both directions (`_stamp`, `_time_of`). VTK has no unit of time, so a
  step from VTK has `time_unit` `None`. `tack.interop.vtk.algorithms` wraps
  `RunningStatistics`, `TimeDerivative`, `Advection`, `Pathlines` and
  `Streaklines` as VTK algorithms, all derived from `_Temporal`.

## The decisions

**No series of steps in the data model.** Time is supported by streaming
steps through filters, not by a dataset that holds many steps. In situ, a
simulation hands over one step and moves on. A stateless filter, such as
`contour` or `threshold`, treats a step as any dataset and needs nothing new.
Only filters that need history hold state, and each holds only its own.

**Time is two attributes of the dataset, kept as the origin is.** The time
and its unit sit beside the origin and the spatial unit in `_frame()`, so the
same code that carries the origin carries the time. A `PartitionedDataSet`'s
pieces and an AMR dataset's boxes must be at one time, as they must share one
origin: `partitioned._one_time` refuses two times, compared in one unit where
both are known. An octree's time is its roots'. A time must be finite.

**`update(data)` returns that step's output.** In situ, a simulation writes or
renders something every step, so every update gives the answer so far: the
statistics, the particles, the paths. Each filter says what its first step
gives. A derivative has no previous step and returns `None`. A pathline is
its seed's single point, in no line yet. `Trajectories` is the exception: its
update keeps the step and returns nothing, and `result()` joins on demand,
because joining is a sort of everything kept.

**A filter keeps copies of what it reads, by default.** In situ, a
simulation's arrays often reach Tack without a copy, through DLPack, and the
simulation overwrites them at the next step. A kept reference would then see
the new values. So `_Step` copies the fields the filter reads, and the
positions where it needs them, never the whole dataset. Implicit arrays, such
as an image's coordinates or a constant field, are kept as they are, since
nothing writes them (`_kept`). `copy=False` keeps references, for a caller
who knows its buffers are not reused between steps.

**A copy of the positions keeps the locator's bins.** A copied step has new
arrays of the same positions, so a locator keyed by identity would build its
bins again. `locator.cached_locator` asks the topology's locator whether a
dataset holds the positions it was made from (`holds_positions_of`, compared
on the device) and, if so, shares its bins (`rebound`). Building the bins
again was half of a step of pathlines on a mesh that changes every step.

**Times between steps convert, and must increase.** `_elapsed` converts the
two steps' times between their units. It refuses a pair where one step has a
unit and the other none, and it refuses a missing time. A step at or before
the last one is refused. `Advection` also converts the steps' unit of time to
the velocity's, so steps in minutes with a velocity in metres per second
work.

**Statistics and derivatives need one mesh.** Values per point or per cell
can only be combined over steps on one mesh. A simulation in situ often
builds a new topology object every step over the same mesh, so identity is
too strict. `_same_mesh` accepts the same object, or a topology of the same
kind, sizes and arrays, compared on the device (`_equal`). Another mesh is
refused with the remedy: remesh onto the first step's mesh first.

**Running statistics keep sums, not steps.** `RunningStatistics` uses
Welford's update (`_start`, `_welford`) on the device, in f64 where the
device has it and f32 otherwise. Nothing of earlier steps is copied. Each
update returns copies of the four results, so an output the caller keeps does
not change under it at the next step. The variance is the population
variance. Its unit is the square of the field's difference unit, so a field
in degrees Celsius has a variance in kelvin squared. A vector field is taken
component by component.

**A derivative is a backward difference.** `TimeDerivative` gives
`(value - previous) / (time - previous time)` (`_rate`). Its unit is the
field's difference unit over the time unit, so degrees Celsius give kelvin
per second.

**Pieces stream piece by piece.** Each piece of a `PartitionedDataSet` keeps
its own state, so every step must bring the same pieces. Over MPI ranks each
rank feeds its own pieces, and the statistics and derivatives need nothing
from other ranks.

**Advection is the base of the paths.** `Advection.update(data)` returns the
particles' current positions, with `seed`, `source`, `release`, `time` and
`status` (`ParticleStatus` bits, as `advect` gives them). Joining those into
paths is a separate step, `extend_paths`, which stands alone: particles
written to files step by step can be joined afterwards. `Pathlines` is
`Advection` and `extend_paths` together. `Streaklines` is `Advection`
injecting particles at its seeds every step, `releases` of them spread evenly
over each interval for smoother streaks, and joining them by seed, newest
first.

**Particles are released at any time.** `inject(points, time=None)` queues
particles with a release time, by default the last step's. The next update
carries each from its release time to the step's. A release after the
coming step waits for a step that reaches it. A release before the last step
is refused, since that interval has been integrated. Seed numbers continue,
so paths can start in the middle of a run. Over pieces each rank's seed
numbers start at its rank shifted 40 bits up, so they are unique across ranks
without communication.

**The velocity between two steps is linear in time.** An integration stage at
time `t` blends the two steps' velocities in proportion to the elapsed time.
For a spatially uniform velocity with `vₓ(t) = t`, RK4 gives the exact
displacement `(t₁² − t₀²) / 2`. Forward Euler uses the velocity at the start
of each substep. For spatially varying velocities, the integration error
depends on the method and step size.

**Particles live on the host in double precision, and the integration runs
where the meshes allow.** The particles' positions, times and status are
NumPy arrays in world coordinates. Each interval is integrated one of three
ways (`Advection._advance`):

- **Both steps on one mesh** (`_one_mesh`: `_same_mesh`, the same positions,
  one origin, no hidden or refined cells): one run of the kernel `advect` and
  `streamlines` use, one thread a particle, on the steps' device
  (`_advance_on_device`). `_run(before=, until=)` gives the kernel the
  previous step's velocity, and `_InTime` blends the two by cell id. A
  particle pauses at the interval's end, and stops where it was when a step
  would leave the mesh.
- **Pieces of one mesh:** rounds until no particle moves on any rank
  (`_advance_pieces`). Each moving particle is routed to the piece one of
  whose own cells holds it (`tack.communication.Routing`). That piece's kernel
  carries it until it reaches the interval's end or a step would leave the
  piece, and the result goes back to the particle's rank. A ghost cell counts
  as outside the piece, since its copy of the velocity may not match its
  owner's. The step that would leave the piece is taken on the host
  (`_substep`), which probes every piece, and the piece it ends in carries
  the particle on in the next round.
- **Steps on different meshes, or with hidden or refined cells:** RK4 or
  Euler substeps on the host (`_advance_on_host`), each stage probing both
  steps' own meshes and blending in time (`_blended`, `_velocities`). Hidden
  cells go this way because the kernel would search them, and a probe passes
  over them.

All three give the same paths. `test_temporal.py` holds the kernel's paths
and the pieces' paths to the host's. Because a step is probed in its own
mesh, the mesh may change between steps: adaptive refinement, remeshing, or
pieces split afresh.

**Particles stay on the rank that released them.** Over pieces, the
positions are routed to the pieces each round and the answers come back.
Particle state never moves between ranks. So a rank's particles are its own
however the mesh is split from step to step, and a rank may hold no seeds.

**Trajectories join a simulation's own particles by id.** A particle code
moves its particles itself and writes them with ids. `Trajectories` keeps
each step's ids, positions and point fields, on the device, the selected ids
alone if `select=` is given. `result()` sorts everything kept by id and then
by step, with two stable `argsort`s. Over ranks, `tack.communication.sort_by_key`
first sends every point of a particle to one rank, so a particle that moved
between ranks keeps one trajectory. A particle appearing twice in a step, as
a ghost's copy, counts once. A jump longer than `max_jump` along an axis ends
a line and starts another: a particle crossing a periodic boundary. Each
line's points are consecutive, so `segment_reduce` over the topology's
`line_offsets` answers a question per particle on the device. Steps at
another origin are moved to the first step's (`_shifted`).

**The VTK algorithms run in situ or drive the pipeline.** In situ, each
execution takes the step its input holds and gives the output at that step,
stamped with its time. An execution at the time of the last step gives the
same output again without taking the step twice. A step back in time, a
changed parameter, or VTK's `NO_PRIOR_TEMPORAL_ACCESS` reset starts the
filter over. Driving, the filter asks its input for the steps it needs, one
per pass (`CONTINUE_EXECUTING`), and never asks again for a step it has taken.
A filter that accumulates (statistics, particles, paths) takes every step and
gives one output after the last, with no time on it. A filter whose answer is
at a time (streaklines, a derivative) gives it at the time requested. A filter
drives where its input has time steps, unless `NO_PRIOR_TEMPORAL_ACCESS` says
the pipeline cannot go back in time, as an in situ adaptor sets it. A tree of
datasets gets a Tack filter per unit of the tree. Driving to a step gives what
the same steps give in situ.

## The measurements

Integrating on the host costs about ten probes and 30 to 70 launches a
substep, whatever the number of particles. The kernel on one mesh replaced
that. On a 64 × 64 × 32 grid on the CPU, a step took, in milliseconds:

| particles | host | kernel |
|---:|---:|---:|
| 100 | 14–52 | 1.4–1.9 |
| 10,000 | 13–121 | 3.6–12 |

Each range runs from one substep a step to ten. The same grid in eight
pieces, on the CPU, in milliseconds a step:

| particles | host | each piece's kernel |
|---:|---:|---:|
| 100 | 122 | 75 |
| 100, ten substeps | 1088 | 94 |
| 10,000 | 178 | 164 |
| 10,000, ten substeps | 1654 | 204 |

With two layers of ghost cells, the pieces' kernel took 61–62 ms and 95–131 ms.
The host path stays for steps on different meshes, where each probe is its
own set of launches. It suits thousands of particles more than millions.

`Trajectories` on 200,000 particles over 100 steps, 20 million points, on an
M1 Max CPU: 1.2 ms a step to keep the particles, and 600 ms to join them all.

## Considered and not done

- **A series of steps in the data model.** A dataset holding many steps would
  suit reading files, but not a simulation handing over one step at a time.
  The VTK algorithms' driving mode covers pipelines that can request steps,
  without a series in Tack.
- **Particles migrating between ranks.** Moving particle state to the rank
  whose piece holds it needs the mesh's split to stay put, and a rank's
  particles to change. Routing positions each round and sending the answers
  back keeps every particle on its rank and lets the pieces change freely.
- **Integrating every interval on the host.** The simplest, and it handles any
  pair of meshes. Measured on one mesh, it costs three to ten times the
  kernel's time, and over pieces with ten substeps eight to twelve times. So it is
  kept only where the meshes differ.
- **Joining trajectories at every update.** The join is a sort of everything
  kept, so each update would cost more than the last. `result()` joins when
  asked, at any step.
- **Moving windows**, a ring buffer of the last k steps, and **checkpointing a
  filter's state** for restarts. Neither is built. Both fit the design: a
  window is a filter that keeps k `_Step`s, and a filter's state is its kept
  steps and sums.
