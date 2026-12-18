# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""The ghost ring of a rank's local forest (plan ``octrees.md``, D9): every leaf of
another rank that touches one of the rank's own, fetched as a ``DUPLICATECELL``
leaf, so every dual cell around the rank's leaves is whole on it. Ranks are
simulated by threads (``_run``), as ``test_communication`` simulates them, and run
under ``mpiexec`` (``_octree_ghosts_mpi.py``)."""

import os
import queue
import threading
import time

import numpy as np
import pytest
from test_octree_local import local, parts
from test_octree_topology import CASES, IDS, _boxes

import tack
import tack.dataset as td
from tack.dataset.ghosts import Ghosts

pytestmark = pytest.mark.quick


# -- ranks simulated by threads ----------------------------------------------------


class _Hub:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=300)
        self.slots = [None] * size
        self.lock = threading.Lock()
        self.boxes = {}                 # (from, to) -> a queue of what was sent

    def box(self, sender, receiver):
        with self.lock:
            return self.boxes.setdefault((sender, receiver), queue.Queue())


class _ThreadWorld:
    """One rank of a run simulated by threads: the transport a ``World`` is."""

    def __init__(self, hub, rank):
        self.hub, self.rank, self.size = hub, rank, hub.size

    def _allgather(self, value):
        self.hub.slots[self.rank] = value
        self.hub.barrier.wait()
        every = list(self.hub.slots)
        self.hub.barrier.wait()
        return every

    def _arrivals(self, messages, rank_of, device_of, sources):
        # As test_communication's: each message put in its receiver's box, and what
        # the given sources sent taken as it comes.
        def moved(sent):
            return [(source, destination, {name: values.to_device(device_of(destination))
                                           for name, values in message.items()})
                    for source, destination, message in sent]
        remote = {}
        for triple in messages:
            remote.setdefault(rank_of(triple[1]), []).append(triple)
        for rank, sent in remote.items():
            if rank != self.rank:
                self.hub.box(self.rank, rank).put(sent)
        waiting, deadline = set(sources) - {self.rank}, time.monotonic() + 300
        try:
            yield from moved(remote.get(self.rank, []))
            while waiting:
                for rank in sorted(waiting):
                    try:
                        sent = self.hub.box(rank, self.rank).get_nowait()
                    except queue.Empty:
                        continue
                    waiting.discard(rank)
                    yield from moved(sent)
                if time.monotonic() > deadline:
                    raise TimeoutError(f"rank {self.rank} never heard from {sorted(waiting)}")
                time.sleep(0.0005)
        finally:
            for rank in waiting:
                self.hub.box(rank, self.rank).get(timeout=300)

    def _exchange(self, messages, rank_of, device_of, sources=None):
        if sources is not None:
            return list(self._arrivals(messages, rank_of, device_of, sources))
        every = self._allgather(messages)
        return [(source, destination, {name: values.to_device(device_of(destination))
                                       for name, values in message.items()})
                for sent in every for source, destination, message in sent
                if rank_of(destination) == self.rank]


def _run(size, body):
    """``body(world)`` on ``size`` simulated ranks at once; their results by rank."""
    from tack.runtime import dispatch

    hub = _Hub(size)
    results, errors = [None] * size, []
    default = dispatch._current_backend
    # A CUDA context is current only on the thread that made it: each rank's thread
    # makes the device's current (a buffer's thread binding; nothing on the CPU).
    probe = tack.empty((1,), tack.i32)

    def run(rank):
        try:
            dispatch._current_backend = default
            with probe._buffer.thread_binding():
                results[rank] = body(_ThreadWorld(hub, rank))
        except BaseException as error:
            errors.append(error)
            hub.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
    if real or errors:
        raise (real or errors)[0]
    return results


# -- a balanced octree -------------------------------------------------------------


def balanced(d, levels=4, roots=(3, 2, 2)):
    """An octree refined toward a point and made 2:1 balanced across faces, edges and
    corners (no leaf touches one more than a level finer), as xRAGE's and RAMSES's
    are: its leaves' levels and centres, for ``from_cells``."""
    shape = roots[:d]
    centre = np.array([1.1, 0.7, 0.9])[:d]
    leaves = {(0, *index) for index in np.ndindex(*shape)}          # (level, lattice index)

    def box(leaf):
        lv, *index = leaf
        lo = np.array(index, float) / (1 << lv)
        return lo, lo + 1.0 / (1 << lv)

    def split(leaf):
        lv, *index = leaf
        return {(lv + 1, *(2 * np.array(index) + np.array(c))) for c in np.ndindex(*(2,) * d)}

    for lv in range(levels):
        near = {leaf for leaf in leaves if leaf[0] == lv and
                np.linalg.norm(np.mean(box(leaf), axis=0) - centre) < 1.3 / (lv + 1)}
        for leaf in near:
            leaves |= split(leaf)
        leaves -= near
    while True:                                   # balance: refine a leaf two levels coarser
        listed = sorted(leaves)
        lo = np.array([box(leaf)[0] for leaf in listed])
        hi = np.array([box(leaf)[1] for leaf in listed])
        level = np.array([leaf[0] for leaf in listed])
        coarse = set()
        for a in range(len(listed)):
            touch = (lo <= hi[a]).all(axis=1) & (hi >= lo[a]).all(axis=1)
            if (level[touch] >= level[a] + 2).any():
                coarse.add(listed[a])
        if not coarse:
            break
        for leaf in coarse:
            leaves |= split(leaf)
        leaves -= coarse
    listed = sorted(leaves)
    level = np.array([leaf[0] for leaf in listed])
    centres = np.zeros((len(listed), 3))
    centres[:, :d] = [np.mean(box(leaf), axis=0) for leaf in listed]
    grid = td.uniform_grid(tuple(n + 1 for n in shape), spacing=(1.0,) * d)
    return grid, level, centres


def _balanced(d):
    grid, level, centres = balanced(d)
    c = centres
    s = np.sin(2 * c[:, 0]) + np.cos(3 * c[:, 1]) + 0.5 * c[:, 2]
    return td.OctreeDataSet.from_cells(grid, level, centres, fields={"s": s.astype(np.float32)})


def _with_field(octree):
    c = octree.centers()
    s = np.sin(2 * c[:, 0]) + np.cos(3 * c[:, 1]) + 0.5 * c[:, 2]
    s[~octree.is_leaf] = np.nan
    octree.fields = {"s": tack.array(s.astype(np.float32))}
    return octree


def _keys(octree, which):
    return {(int(t), int(lv), int(k)) for t, lv, k in
            zip(octree._tree[which], octree._level[which], octree._key[which])}


def _touching(whole, part):
    """The whole's leaves that touch a leaf of ``part`` by a face, an edge or a corner,
    less ``part``'s own."""
    lo, hi = _boxes(whole)
    leaf = np.flatnonzero(whole.is_leaf)
    out = set()
    for n in part:
        touch = (lo[leaf] <= hi[n]).all(axis=1) & (hi[leaf] >= lo[n]).all(axis=1)
        out |= _keys(whole, leaf[touch])
    return out - _keys(whole, part)


def _grown(whole, cut, size):
    def body(world):
        part = parts(whole, cut, size)[world.rank]
        octree = local(whole, part, world)
        grown = td.ghost_cells(octree)
        return part, grown, td.statistics(grown, "s").n
    return _run(size, body)


BALANCED = [("balanced 2D", lambda: _balanced(2)), ("balanced 3D", lambda: _balanced(3))]


@pytest.mark.parametrize("cut", ["along the curve", "every third leaf", "by trees"])
@pytest.mark.parametrize("name,make", CASES + BALANCED, ids=IDS + [c[0] for c in BALANCED])
def test_the_ring_is_every_leaf_touching_the_ranks_own(name, make, cut, backend):
    whole = make()
    if "balanced" not in name:
        whole = _with_field(whole)
    values = dict(zip(zip(whole._tree, whole._level, whole._key), whole.fields["s"].numpy()))
    visible = whole.is_leaf & ((whole.marks.numpy() & Ghosts.HIDDENCELL) == 0)
    for part, grown, n in _grown(whole, cut, 3):
        marks = grown.marks.numpy()
        ghost = (marks & Ghosts.DUPLICATECELL) != 0
        remote = (marks & Ghosts.REMOTECELL) != 0
        own = _keys(whole, part)
        ghosts = _keys(grown, ghost)
        here = _keys(grown, grown.is_leaf & ~remote)
        # Every visible leaf touching one of the rank's own is here; none is its own.
        needed = _touching(whole, part) & _keys(whole, visible)
        assert needed <= here
        assert not (ghosts & own)
        assert ghosts <= _keys(whole, whole.is_leaf)
        assert grown.is_leaf[ghost].all()
        # A ghost hidden on its owner is hidden here.
        hidden_there = _keys(whole, whole.is_leaf & ~visible)
        assert _keys(grown, ghost & ((marks & Ghosts.HIDDENCELL) != 0)) == ghosts & hidden_there
        if "balanced" in name:
            assert ghosts == _touching(whole, part)  # one leaf deep, no more
        # Ghosts carry their owners' values, the rank's own leaves keep theirs.
        got = dict(zip(zip(grown._tree, grown._level, grown._key), grown.fields["s"].numpy()))
        for k in ghosts | own:
            assert got[k] == values[k] or (np.isnan(got[k]) and np.isnan(values[k])), k
        # Reductions over the ranks count each leaf once: ghosts are the owners'.
        assert n == td.statistics(whole, "s").n


def test_the_ring_is_made_once_and_one_leaf_deep():
    whole = _balanced(2)

    def body(world):
        octree = local(whole, parts(whole, "along the curve", world.size)[world.rank], world)
        with pytest.raises(ValueError, match="one leaf deep"):
            td.ghost_cells(octree, layers=2)
        grown = td.ghost_cells(octree)
        with pytest.raises(ValueError, match="ghost cells already"):
            td.ghost_cells(grown)
        return True
    assert all(_run(2, body))


def test_one_rank_has_no_ring():
    whole = _balanced(3)
    grown = td.ghost_cells(whole)
    assert not (grown.marks.numpy() & Ghosts.DUPLICATECELL).any()
    assert grown.num_nodes == whole.num_nodes


def test_the_ring_across_mpi_ranks(mpiexec):
    script = os.path.join(os.path.dirname(__file__), "_octree_ghosts_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr
