# The communication layer

Tack's algorithms over data in pieces need to move arrays between pieces and
combine values over them. Ghost cells, global ids, probes, particles and
parallel statistics each need it. `tack.communication` is the one layer they
are all written on. It is a small subset of DIY's model, with Tack arrays as
the messages, and the same code runs in one process and over MPI ranks. This
page records how the layer is built, the decisions behind it, the
measurements that shaped it, and what was considered and not done.

The user's view is the [Communication](../communication/index.md) section:
[blocks and worlds](../communication/blocks-and-worlds.md),
[exchanges and plans](../communication/exchange-and-plans.md),
[routing](../communication/routing.md),
[sorts and reductions](../communication/sort-and-reduce.md) and
[MPI](../communication/mpi.md). Every exception the calls raise is in the
[runtime contract](../contracts/runtime-api.md#communication-between-blocks).

## The parts

The layer is the package `tack/communication/` in tack-core. Its five public
names sit on two levels. A `World` moves bytes and values between processes.
A `Blocks` and the three algorithms on it move Tack arrays between blocks.

```mermaid
flowchart TB
    A["Algorithms over pieces<br/>(ghost_cells, generate_global_ids, probe, advect, statistics)"]
    A --> B["Blocks: exchange, all_gather, all_reduce,<br/>exclusive_scan, link_by_bounds"]
    A --> P[Plan]
    A --> R[Routing]
    A --> S[sort_by_key]
    P --> B
    R --> B
    S --> B
    B --> W["World: _allgather, _exchange"]
    W --> O["World(): one process"]
    W --> M["World(comm): MPI ranks"]
```

- **`World`** (`_world.py`) is the transport. `World()` is this process alone.
  `World(comm)` spans the ranks of an mpi4py communicator. It has two private
  operations: `_allgather(value)` gathers a small Python value from every
  rank, and `_exchange(messages, rank_of, device_of, keep)` delivers messages.
- **`Blocks`** (`_blocks.py`) holds this rank's blocks, one per device given.
  A block is a unit of work on one device with a global id. Global ids are
  contiguous by rank: `_starts` comes from the gathered block counts, and
  `rank_of(gid)` is a search in it. `local` is the range of this rank's ids,
  `count` the number over every rank, and `device(gid)` a local block's
  device.
- **`Blocks.exchange`** takes `{source: {destination: message}}` and returns
  `{destination: {source: message}}`. A message is a dict of names to Tack
  arrays. Any block may send to any block, so neighbour exchange and routing
  by destination are one call.
- **The collectives** take small host values per local block: `all_gather`
  returns every block's value indexed by global id, `all_reduce` combines them
  by `"sum"`, `"min"` or `"max"`, and `exclusive_scan` gives each block's
  offset and the total. `link_by_bounds(boxes, margin)` finds each block's
  neighbours by their boxes.
- **`Plan`** (`_plan.py`) is an exchange kept for reuse: per block, the
  element indices it sends to each destination and the indices it writes from
  each source. `Plan.run(values)` gathers, exchanges and scatters.
- **`Routing`** (`_route.py`) sends points to the blocks that hold them, by a
  test the caller supplies. `send` moves values with the points, and `reply`
  sends answers back to where the points came from.
- **`sort_by_key`** (`_sort.py`) sorts every block's integer keys together
  and cuts the global order into one range per block, carrying values along.
- **The kernels** (`_kernels.py`) are what these move elements with:
  `gather`, `scatter`, `take` and `search_right`. They work on each array's
  flat scalar view, so vector and matrix elements move whole.

## Why one layer

The algorithms that need more than one piece need a handful of communication
patterns, not one each:

| Pattern | Tack algorithms | VTK counterpart |
|---|---|---|
| reductions | `statistics`, `entropy` | `vtkPDescriptiveStatistics` |
| neighbour discovery and exchange | `ghost_cells`, `generate_global_ids`, `update_ghosts` | `vtkGhostCellsGenerator`, `vtkGenerateGlobalIds` |
| routing by destination | `probe` of pieces, particle handoff | `vtkPResampleWithDataSet` |
| rounds until nothing changes | `advect`, `streamlines`, `connected_components` | `vtkPStreamTracer`, `vtkPConnectivityFilter` |
| global order | matching points across pieces | DIY's sample sort |

Written per algorithm, each would carry its own exchange code. Written on one
layer, each is an algorithm over a few primitives. The primitives are tested
once, in one process and under MPI, and every algorithm on them inherits both.

## The decisions

**A module of tack-core.** The layer needs only arrays, devices and kernels,
so it lives in tack-core, not in `tack.dataset`. A simulation with plain
arrays can use it for its own halo exchange. Tack imports no MPI module at
all: the caller makes the communicator and passes it to `World`. mpi4py is the
optional `mpi` extra.

**DIY's model, in Python.** The layer keeps DIY's core: blocks with global
ids, an assignment of blocks to ranks, links between neighbours, an exchange
and collectives. Python is fast enough for it. Blocks are coarse, one or a few
per device, and the work inside a block is Tack kernels.

**Messages are Tack arrays, never bytes.** DIY's messages are binary blobs
that the caller serializes. Tack's are dicts of named arrays. Between ranks,
only a small header of names, element types and shapes is pickled. An array
stays on its device until it is sent, and arrives on its destination block's
device.

**A block has a device as well as a rank.** `Blocks(devices, world)` takes one
device per block. In one process, blocks may be on several GPUs and the CPU.
`exchange` checks that each array is on its source block's device, by memory
domain, and delivers it on the destination's.

**Global ids contiguous by rank.** Rank 0's blocks come first, then rank 1's,
as VTK numbers a partitioned dataset's pieces across ranks. Every rank then
knows each block's rank from the gathered counts, with no table to keep.

**A functional exchange.** `exchange` takes a dict and returns a dict, instead
of DIY's `foreach` with `enqueue` and `dequeue` proxies. It is easier to test,
and it composes with plain Python loops. Every local block appears in the
result, with an empty dict where nothing came, and sources come in order of
global id.

**One message per pair of blocks per call.** Python pays per message, so a
message holds every array a block sends another in one call. Between two
ranks, the staged path goes further: one host buffer holds every array one
rank sends another.

**The layer owns synchronisation with Tack's queues.** A send reads finished
data, because `numpy()` and DLPack export complete the queued launches. Every
receive has completed before `exchange` returns. Algorithms never think about
either.

**Sent arrays may arrive over the sender's memory.** In one process,
`World._exchange` delivers each array through `_delivered`: a copy on the
destination's device, or, where that device addresses the sent memory, a new
array over it with the sent array's writability. So a message's arrays belong
to the receiver afterwards, and `Blocks.exchange` makes each sent array
read-only to its sender (`tack.arrays._hand_over`, on the one object; the
mutation-rules plan's D5). This saves a copy on every exchange between blocks
of one device. `keep=True` leaves the sender's arrays writable and copies for
a same-rank receiver instead. Across ranks `exchange` waits for every request
before returning, so the receiver has its own memory and the sender may write
its buffer again either way; a transport must deliver same-rank messages
through `_delivered`, before any sender's `exchange` returns.

**Two transports behind one interface.** Algorithms are written and tested in
one process first. MPI swaps the transport and reruns the same tests. The
cases in `tests/_communication_cases.py` are `(ranks, body, check)` triples.
`test_communication.py` runs them on threads that share a hub
(`_ThreadWorld`), and under `mpiexec -n 3` through `_communication_mpi.py`,
staged and GPU-aware. A new transport must pass them. CI's `mpi` job runs the
MPI cases with Open MPI and fails rather than skips when MPI is missing
(`TACK_REQUIRE_MPI`).

**The MPI transport.** `World(comm)` communicates on `comm.Dup()`, so its
messages never meet the application's. An exchange first sends every rank, by
`alltoall`, a header listing each array it will receive: its name, element
type, shape and NumPy shape. The payloads follow as `Isend` and `Irecv` under
one tag (`_TAG`). The receiver posts its receives in the header's order, and
MPI keeps the order of messages between two ranks on one tag. Every request is
waited for before `_exchange` returns.

**Staged or GPU-aware.** By default each rank pair's arrays go as one host
buffer (`_staged`), which works with any MPI. With `gpu_aware=True`, each
array goes to MPI itself through DLPack (`_direct`) and is received into an
array made by `_empty_for_mpi` on the destination's device. Some device memory
cannot go to MPI as it is. CUDA's and HIP's arrays come from stream-ordered
pools, which Cray MPICH cannot export and MVAPICH-Plus's UCX takes for host
memory. A backend says so through `Backend.mpi_direct(buffer)`, and such an
array is first copied into memory from `Backend.allocate_mpi_array`. The
details are in [vendor workarounds](vendor-workarounds.md).

**Collectives take small host values and combine in global-id order.**
Algorithms reduce on the device first and pass the parts. `all_reduce` gathers
every block's value and combines them in order of global id, rather than
calling MPI's `Allreduce`. A floating-point sum then has the same bits however
the blocks are assigned to ranks. The values are small, so the gather costs
nothing that matters.

**Neighbours by touching boxes.** `link_by_bounds` links every block whose box
overlaps or touches a block's box grown by `margin`. Blocks that share a face
touch, so a margin of 0 finds the neighbours of abutting pieces. A margin of
`r` finds every block within `r`, which gives halos by distance.

**A plan is checked once and run many times.** `Plan(blocks, sends,
receives)` gathers every pair's counts and refuses a send whose receive
differs in length. The check is collective, so a plan is built once, outside
a time loop. The index arrays stay on each block's device, so `run` launches
only gather and scatter kernels around one exchange. A block may send to
itself, as a piece in a periodic box is its own neighbour. `run` takes one
array per block or a dict of named arrays per block, so several fields move in
one exchange. A plan does not know what its indices mean, so ghost cells,
ghost points and halos of any width are all plans.

**Routing asks only the blocks whose boxes hold a point.** `Routing(blocks,
positions, boxes, holds)` sends each point to every block whose box, widened
by a slack of 1e-6 of its largest side, holds it. That block's
`holds(gid, points)` returns 0 for a point it does not hold, or a rank. The
point goes to the block of the highest rank, and the lowest such block on a
tie. A rank lets a block that holds a point properly beat one that holds it
only within its tolerance. Coordinates travel as their f64 bits in u64 arrays,
which every device stores, so a block decides on exactly the points it was
given. `moved` updates the routing of points that moved, so particles route in
rounds without asking every block again.

**Routing bins the boxes.** Up to four boxes (`_DIRECT_BOXES`) are tested
against every point. More are binned on a grid over their union by
`_BoxIndex`, about 16 cells a box, and a point is tested only against the
boxes of its cell. The grid is coarsened when overlapping boxes would be
listed in too many cells. The index is built once per `Routing`, when the
first block asks, and a block that asks nothing builds none.

**A sample sort for global order.** `sort_by_key` is DIY's sample sort. Each
block sorts its keys with `argsort` and sends 16 samples, weighted by its
count. Every block finds the same `count - 1` splitters, sends each range of
its keys to its block (ranges found by `search_right`), and sorts what
arrives. Every copy of a key lands on one block, so equal keys, such as copies
of one point, can be grouped where they land. The sort is stable: equal keys
keep the order of their blocks, then their order within a block. Heavily
repeated keys can leave blocks uneven.

**A sort in one place sends no messages.** When every block is on one rank and
one device, `_sorted_in_one_place` joins the keys, sorts them once, and cuts
the result where the splitters would. The result is the same as the
exchange's. Every rank takes the same path, so a rank holding no blocks skips
the exchange too.

**Messages refuse structures of arrays.** A `SoaArray` has no buffer of its
own to send. `exchange` refuses one with `TypeError`, and the caller sends its
components.

**Every call is collective.** Every rank makes every call on `Blocks`, `Plan`
and `Routing`, in the same order, even with no blocks or no points. Some
mistakes are found on one rank before the call communicates. That rank raises,
and the others wait in the call. The layer leaves this to the caller. The
dataset layer adds an agreement step (`partitioned.agree`) so that its
algorithms' argument checks fail on every rank alike; see
[partitioned data](../vis-guide/design/partitioned-data.md).

## The measurements

- **A ghost refresh is exact.** `test_ghost_update.py` projects a cell field to
  points on each of `split`'s pieces, which is right only on owned points.
  Point gradients of the result were off by 1.4 to 6.4 near the cuts, against
  a largest gradient of 24, before a plan refreshed the ghost points, and by 0
  after. The plan is built from positions gathered over the blocks, so the
  test runs alike in one process and on two and three MPI ranks.
- **A sort in one place.** Matching the points of 512 pieces through
  `exchange`, with every block sending a range to every other, made 3.6
  million kernel launches. That is why `_in_one_place` exists.
- **Binned boxes.** Testing every point against every box was 2.6 s of a probe
  of 2 million points over 64 pieces. A Python loop over the boxes for each
  block that asked was about 0.5 s a block over AMR-Wind's 15,598 boxes.
  Finding the points' width by a pass over every block's points, for each
  block that received none, made one round of particles over those boxes 17 s.
  Sorting a million box numbers by 16-bit radix passes takes 4 ms, against
  115 ms as 64-bit keys (`_stable_order`).
- **GPU-aware MPI.** On Perlmutter's A100s with Cray MPICH, `allocate_mpi_array`
  memory moved at 22.2 GB/s a rank within a node and 5.9 GB/s across two
  nodes. This needs each rank's device current before MPI starts. A rank that
  moves to another device afterwards loses CUDA IPC between ranks on a node,
  7 GB/s a rank against 22, or fails across nodes. `World`'s docstring says
  so.

## Considered and not done

- **Each algorithm calling mpi4py through its own exchange helpers.** Ghost generation, global ids, probes,
  particles and connected regions would each carry their own exchange code,
  and none would run in one process with pieces on several devices.
- **DIY through PyDIY.** It is lightly maintained, and it would need hooks for
  device memory. Its messages are bytes, so every array would be serialized.
- **Nothing at all, the host doing every exchange.** Every user would then
  rewrite ghost exchange and parallel statistics.
- **`Allreduce` for reductions.** The result's bits would depend on how
  blocks are assigned to ranks. The values reduced are small, so gathering
  them all costs nothing that matters.
- **Callbacks, as DIY's `foreach`.** A functional exchange is easier to test
  and composes with loops.
- **Asynchronous exchange** with termination detection, for particles over
  MPI. Rounds of `Routing` serve particles now, and asynchronous exchange is
  not planned for now.
- **Redistribution and rebalancing of pieces.** Routing makes it cheap to
  build, and rebalancing pieces between devices in one process is something
  only Tack could do. It is not planned for now.
- **Merge and swap trees, out-of-core blocks.** DIY has them. Tack's
  reductions are small, and its blocks fit in memory.
- **Concurrency across devices in one process.** An exchange and the work
  between exchanges run block after block, on one thread.
- **Peer copies between devices.** In one process an array reaches another
  device through the host (`Array.to_device`). Peer copies (`cuMemcpyPeer`,
  HIP's equivalent) wait for a measurement that says they matter.
- **Splitting large messages.** Each rank pair's staged payload goes as one
  MPI message, whatever its size.
