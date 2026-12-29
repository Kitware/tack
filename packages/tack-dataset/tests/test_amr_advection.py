# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Streamlines and advect through an AMR hierarchy, every level at once
(``_amr_advection``): a hierarchy of one box gives the box's own paths bit for bit;
across three levels the paths are RK4's on the host whose velocity at each stage is
``probe``'s of the hierarchy (the finest box's); ``advect`` ends where the paths do,
and resumes. In f64, on every backend that has it."""

import os

import numpy as np
import pytest
from test_amr import amr_of, image

import tack
import tack.dataset as td
from tack.lang.types import get_default_float, set_default_float

CENTRE = np.array([3.0, 2.0, 2.0])
#: Three levels over [0, 8] x [0, 4] x [0, 4], ratio 2.
SPEC = [[((0, 0, 0), (4, 4, 4)), ((4, 0, 0), (4, 4, 4))],
        [((2, 2, 2), (4, 4, 2)), ((6, 2, 2), (4, 4, 2))],
        [((6, 6, 6), (4, 2, 2))]]
SPACING = [1.0, 0.5, 0.25]
#: Circles about CENTRE inside the domain; the last two through the level-2 box
#: ([1.5, 2.5] x [1.5, 2] x [1.5, 2]).
SEEDS = np.array([[3.0, 3.1, 1.6], [4.2, 2.3, 1.8], [3.6, 1.1, 2.4], [2.5, 2.9, 2.2],
                  [2.2, 1.7, 1.7], [1.8, 2.0, 1.8]])
STEP, STEPS = 0.05, 60


@pytest.fixture(autouse=True)
def _f64(f64_backend):
    """The boxes in f64, as the host's reference."""
    before = get_default_float()
    set_default_float(tack.f64)
    yield
    set_default_float(before)


def _swirl(x):
    """A velocity turning about CENTRE's z axis, rising slowly."""
    r = x - CENTRE
    return np.column_stack([-r[:, 1], r[:, 0], 0.05 * np.ones(len(x))])


def _with_velocity(box, on, velocity=None):
    x = (td.cell_centers(box).values.numpy().reshape(-1, 3) if on == "cells"
         else box.positions())
    v = (velocity or _swirl)(x.astype(np.float64)).astype(box.dtype.numpy_dtype)
    space = td.Constant(box) if on == "cells" else td.H1(box)
    box.fields["v"] = td.Field(space, tack.array(v, tack.vec3(box.dtype)))
    return box


def _hierarchy(on):
    levels = [[_with_velocity(image(lo, cells, h), on) for lo, cells in level]
              for level, h in zip(SPEC, SPACING)]
    return amr_of(levels, [2, 2])


def _paths(out):
    """Each seed's path, a host array of its points, by seed."""
    x = out.geometry.values.numpy().reshape(-1, 3)
    offsets = np.asarray(out.topology.line_offsets.numpy())
    points = np.asarray(out.topology.line_points.numpy())
    seed = out.fields["seed"].values.numpy()
    return {int(seed[c]): x[points[offsets[c]:offsets[c + 1]]] for c in range(len(seed))}


def _reference(amr, seeds):
    """RK4 on the host, the velocity at each stage ``probe``'s: the finest box's."""
    def v(x):
        out = td.probe(amr, x, ["v"])
        return out.fields["v"].values.numpy().reshape(-1, 3).astype(np.float64)

    x = np.asarray(seeds, np.float64)
    trail = [x.copy()]
    for _ in range(STEPS):
        k1 = v(x)
        k2 = v(x + 0.5 * STEP * k1)
        k3 = v(x + 0.5 * STEP * k2)
        k4 = v(x + STEP * k3)
        x = x + (STEP / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        trail.append(x.copy())
    return np.stack(trail, axis=1)


def _finest(amr, x):
    """The finest level whose boxes hold point ``x``."""
    for level in range(amr.num_levels - 1, -1, -1):
        q = np.floor(np.asarray(x) / SPACING[level]).astype(np.int64)
        if any(np.all(q >= box[0]) and np.all(q < box[1]) for box in amr.boxes(level)):
            return level
    return -1


@pytest.mark.parametrize("on", ["cells", "points"])
def test_a_hierarchy_of_one_box_gives_the_boxs_own_paths(on):
    box = _with_velocity(image((0, 0, 0), (8, 4, 4), 1.0), on)
    ours = _paths(td.streamlines(amr_of([[box]]), "v", SEEDS, STEP, STEPS))
    theirs = _paths(td.streamlines(box, "v", SEEDS, STEP, STEPS))
    assert ours.keys() == theirs.keys()
    for s in ours:
        np.testing.assert_array_equal(ours[s], theirs[s])


@pytest.mark.parametrize("on", ["cells", "points"])
def test_paths_across_levels_are_rk4_through_the_finest_box(on):
    """Each stage's velocity is the finest box's at that point: the paths are RK4's on
    the host through ``probe``, through all three levels. Advection and probe use the
    one search the hierarchy keeps."""
    from tack.dataset.algorithms._amr_probe import _search
    from tack.dataset.algorithms._rank_boxes import rank_boxes

    amr = _hierarchy(on)
    ours = _paths(td.streamlines(amr, "v", SEEDS, STEP, STEPS))
    search = amr._lattice_search
    expected = _reference(amr, SEEDS)
    assert _search(amr, rank_boxes(amr)) is search
    assert [k for k in vars(amr) if "search" in k or "mesh" in k] == ["_lattice_search"]
    assert sorted(ours) == list(range(len(SEEDS)))
    for s, path in ours.items():
        assert len(path) == STEPS + 1
        np.testing.assert_allclose(path, expected[s], rtol=0, atol=1e-9)
    visited = {_finest(amr, x) for path in ours.values() for x in path}
    assert visited == {0, 1, 2}


def test_advect_ends_where_the_paths_do_and_resumes():
    """``advect``'s particles are the paths' last points, bit for bit; advected 30
    steps and then on to 60 (``steps`` counts those taken), they end where 60 at
    once do."""
    amr = _hierarchy("cells")
    ends = _paths(td.streamlines(amr, "v", SEEDS, STEP, STEPS))
    moved = td.advect(amr, "v", SEEDS, STEP, STEPS)
    x = moved.positions()
    for s, path in ends.items():
        np.testing.assert_array_equal(x[s], path[-1])
    again = td.advect(amr, "v", td.advect(amr, "v", SEEDS, STEP, 30), STEP, STEPS)
    np.testing.assert_array_equal(again.positions(), x)


def test_a_seed_outside_the_hierarchy_stays():
    amr = _hierarchy("cells")
    moved = td.advect(amr, "v", np.array([[9.0, 2.0, 2.0], [3.0, 3.1, 1.6]]), STEP, 10)
    steps = moved.fields["steps"].values.numpy()
    assert steps.tolist() == [0, 10]
    np.testing.assert_array_equal(moved.positions()[0], [9.0, 2.0, 2.0])


@pytest.mark.parametrize("on", ["cells", "points"])
def test_boxes_holding_their_own_arrays_are_read_in_place(on):
    """Boxes each holding their own arrays, more than ``_MOST_RUNS`` of them (as a
    simulation's boxes in situ), are read through a table of their arrays, not joined
    by a copy: the paths are those of the same boxes in one buffer a level, bit for
    bit."""
    from tack.dataset.algorithms._amr_advection import _MOST_RUNS, hierarchy_mesh
    from tack.dataset.box_set import _BoxTable

    def levels():
        return [[_with_velocity(image(*b, h), on) for lo, cells in level
                 for b in _cut(lo, cells, 1)] for level, h in zip(SPEC, SPACING)]

    apart = td.AMRDataSet(levels(), [2, 2])
    assert sum(1 for _ in apart) > _MOST_RUNS
    _, _, velocity = hierarchy_mesh(apart, "v")
    assert isinstance(velocity.values, _BoxTable)
    ours = _paths(td.streamlines(apart, "v", SEEDS, STEP, STEPS))
    theirs = _paths(td.streamlines(amr_of(levels(), [2, 2]), "v", SEEDS, STEP, STEPS))
    assert ours.keys() == theirs.keys()
    for s in ours:
        np.testing.assert_array_equal(ours[s], theirs[s])


def test_the_search_kept_is_counted_and_released():
    """What advection keeps on the hierarchy (the search, D1 of the AMR memory plan's
    exception) is counted by ``tack.memory_info`` and freed by ``release_search``;
    the next call makes it again, with the same paths."""
    import gc

    amr = _hierarchy("cells")
    gc.collect()
    live = tack.memory_info().live
    first = _paths(td.streamlines(amr, "v", SEEDS, STEP, 10))
    gc.collect()
    assert tack.memory_info().live > live and "_lattice_search" in vars(amr)
    assert amr.release_search() is amr
    gc.collect()
    assert tack.memory_info().live == live
    assert not [k for k in vars(amr) if "search" in k or "advection" in k]
    again = _paths(td.streamlines(amr, "v", SEEDS, STEP, 10))
    for s in first:
        np.testing.assert_array_equal(again[s], first[s])


def test_the_halo_comes_whole_where_it_fits():
    """Over ranks the halo is exchanged whole where its sends and the halo fit the
    room there is (a budget less what is live, else three quarters of the free
    memory) or the room is unknown, and in rounds of at least ``_SEND_BYTES``
    otherwise."""
    from tack.dataset.algorithms import _amr_advection as A

    cpu = tack.device("cpu")
    mib = 1 << 20
    try:
        tack.set_memory_budget(None, cpu)
        free = tack.memory_info(cpu).device_free
        assert A._rounds(256 * mib, 256 * mib, cpu) == 1 or (
            free is not None and 512 * mib > 0.75 * free)
        live = tack.memory_info(cpu).live
        tack.set_memory_budget(live + 1024 * mib, cpu)
        assert A._rounds(256 * mib, 256 * mib, cpu) == 1
        # 256 MiB of halo leave 128 MiB, a round's sends and arrivals 64 MiB each.
        tack.set_memory_budget(live + 384 * mib, cpu)
        assert A._rounds(256 * mib, 256 * mib, cpu) == 4
        tack.set_memory_budget(live, cpu)
        assert A._rounds(256 * mib, 256 * mib, cpu) == 256 * mib // A._SEND_BYTES
    finally:
        tack.set_memory_budget(None, cpu)


def test_what_advection_through_a_hierarchy_refuses():
    amr = _hierarchy("cells")
    with pytest.raises(ValueError, match="no locator"):
        td.streamlines(amr, "v", SEEDS, STEP, 5, locator=object())
    field = next(iter(amr))[1].fields["v"]
    with pytest.raises(TypeError, match="by name"):
        td.advect(amr, field, SEEDS, STEP, 5)
    grown = td.ghost_cells(amr, 1)
    with pytest.raises(NotImplementedError, match="ghost layers"):
        td.streamlines(grown, "v", SEEDS, STEP, 5)


# -- over MPI ranks (``_amr_advection_mpi.py``) ------------------------------------------


def _cut(lo, cells, most=2):
    """A box ``(lo, cells)`` cut into boxes of at most ``most`` cells a side."""
    out = []
    for k in range(0, cells[2], most):
        for j in range(0, cells[1], most):
            for i in range(0, cells[0], most):
                out.append(((lo[0] + i, lo[1] + j, lo[2] + k),
                            (min(most, cells[0] - i), min(most, cells[1] - j),
                             min(most, cells[2] - k))))
    return out


def _uniform(x):
    """A velocity along x, one cell of level 0 a unit of time."""
    return np.column_stack([np.ones(len(x)), np.zeros(len(x)), np.zeros(len(x))])


#: Streamlines whose steps reach past a one-cell halo, each with its deal: RK45 with
#: its default ``max_step`` (twice ``step_size``), and long steps backward along the
#: swirl, whose halo was a cell (the reach's sign).
FAR_STEPS = {
    "rk45": ("blocks", {"velocity": _uniform, "step": 0.9, "steps": 12, "integrator": "rk45",
                        "seeds": np.array([[0.5, 0.5, 0.5], [0.3, 3.5, 3.5], [0.7, 0.5, 3.5],
                                           [0.2, 3.5, 0.5]])}),
    "backward": ("wide", {"step": -1.3, "steps": 8}),
}


def amr_across(world, on, deal="blocks", velocity=_swirl, seeds=SEEDS, step=STEP,
               steps=STEPS, apart=False, **options):
    """Streamlines and advect through SPEC's hierarchy cut into boxes of two cells a
    side, each level's boxes dealt to the ranks (``"blocks"``: in runs, so the global
    order is one process's; ``"cards"``: in turn; ``"idle"``: in runs to every rank but
    the last, which holds none; ``"wide"``: boxes of four cells a side, in runs, so a
    halo holds parts of boxes), from this rank's share of ``seeds``, ``velocity`` on
    the boxes, by ``steps`` of ``step`` (``options`` the rest of advect's):
    each seed's path (its stretches joined) and where advect leaves it, by seed. Each
    level's fields in one buffer, or with ``apart`` each box's its own arrays."""
    from tack.dataset.partitioned import PartitionedDataSet

    levels = []
    for level, h in zip(SPEC, SPACING):
        boxes = [b for lo, cells in level for b in _cut(lo, cells, 4 if deal == "wide" else 2)]
        if deal in ("blocks", "wide") or world.size == 1:
            chosen = np.array_split(np.arange(len(boxes)), world.size)[world.rank]
        elif deal == "idle":                # the last rank holds no box
            chosen = (np.array_split(np.arange(len(boxes)), world.size - 1)[world.rank]
                      if world.rank < world.size - 1 else np.zeros(0, np.int64))
        else:
            chosen = np.arange(len(boxes))[world.rank::world.size]
        levels.append([_with_velocity(image(*boxes[i], h), on, velocity) for i in chosen])
    amr = (td.AMRDataSet(levels, [2, 2], world=world) if apart
           else amr_of(levels, [2, 2], world=world))
    seeds = np.array_split(seeds, world.size)[world.rank]
    lines = td.streamlines(amr, "v", seeds, step, steps, **options)
    stretches = {}
    for part in (lines if isinstance(lines, PartitionedDataSet) else [lines]):
        x = part.geometry.values.numpy().reshape(-1, 3)
        offsets = part.topology.line_offsets.numpy()
        points = part.topology.line_points.numpy()
        segment = (part.fields["segment"].values.numpy() if "segment" in part.fields
                   else np.zeros(len(offsets) - 1, np.int64))
        for c, s in enumerate(part.fields["seed"].values.numpy().tolist()):
            stretches.setdefault(s, []).append(
                (int(segment[c]), x[points[offsets[c]:offsets[c + 1]]].tolist()))
    moved = td.advect(amr, "v", seeds, step, steps, **options)
    layout = amr.__dict__.get("_advection_layout", (None, None))[1]
    if deal == "wide" and step == STEP and layout is not None and layout.receives:
        # The halo is parts of boxes: fewer cells than the boxes they are parts of
        # (steps long enough reach across whole boxes).
        _, level_of, lo, hi = _finest_boxes(amr)
        whole = sum(int(np.prod(np.maximum(hi[g] - lo[g], 1)))
                    for ids in layout.receives.values() for g in ids)
        assert layout.halo_cells < whole, (layout.halo_cells, whole)
    ends = {}
    for part in (moved if isinstance(moved, PartitionedDataSet) else [moved]):
        x = part.geometry.values.numpy().reshape(-1, 3)
        seed = (part.fields["seed"].values.numpy() if "seed" in part.fields
                else np.arange(len(x)))
        for k, s in enumerate(seed.tolist()):
            ends[s] = (x[k].tolist(), int(part.fields["steps"].values.numpy()[k]),
                       int(part.fields["status"].values.numpy()[k]))
    return stretches, ends


def _finest_boxes(amr):
    """Each box's level and its corners in its own level's cells (global order)."""
    from tack.dataset.algorithms._amr_advection import _finest

    scale, level_of, lo, hi = _finest(amr)
    return scale, level_of, lo // scale[level_of], hi // scale[level_of]


def joined(stretches):
    """Each seed's stretches (gathered from every rank) as one path: in order, each
    after the first without the point it starts at, the one before's last."""
    out = {}
    for s, parts in stretches.items():
        path = []
        for k, (_, x) in enumerate(sorted(parts)):
            path.extend(x if k == 0 else x[1:])
        out[s] = path
    return out


def test_amr_advection_across_mpi_ranks(mpiexec):
    """Over 2 and 3 MPI ranks, every rank on this test's device."""
    from tack.runtime.dispatch import get_backend

    script = os.path.join(os.path.dirname(__file__), "_amr_advection_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script, get_backend().name)
        assert run.returncode == 0 and run.stdout.count("ok:") == 15, run.stdout + run.stderr


def test_finite_f32_velocities_and_unbounded_reaches():
    from tack.dataset.algorithms._amr_advection import _fastest, _widths

    values = tack.array(np.array([[1e20, -2e20, 0]], np.float32), tack.vec3(tack.f32))
    assert _fastest(values) == float(np.float32(2e20))
    for reach in (1e30, np.inf):
        np.testing.assert_array_equal(_widths([[1, 1, 1]], reach, 3, [8]), [8])


def test_a_rank_needs_the_finer_boxes_near_its_leaves_only():
    """The halo by leaves (``_halo_pairs`` with the levels' bins): a coarse box held by
    one rank, refined in its middle by boxes of four cells a side held by another,
    needs the fine boxes within a coarse cell of its leaves (the refined region's
    shell) and none deep inside, while the fine boxes' rank needs the coarse box."""
    from tack.dataset.algorithms._amr_advection import _halo_pairs
    from tack.dataset.algorithms._amr_probe import _HierarchySearch, _tables

    fine = [((i, j, k), (4, 4, 4)) for k in range(8, 24, 4) for j in range(8, 24, 4)
            for i in range(8, 24, 4)]
    levels = [[_with_velocity(image((0, 0, 0), (16, 16, 16), 1.0), "cells")],
              [_with_velocity(image(lo, cells, 0.5), "cells") for lo, cells in fine]]
    amr = amr_of(levels, [2])
    boxes = [box for _, box in amr]
    search = _HierarchySearch(_tables(amr, boxes), 3, boxes[0].dtype, boxes[0].device)
    owner = np.array([0] + [1] * len(fine))
    every, _ = _halo_pairs(amr, owner, [1, 1])
    first, second = _halo_pairs(amr, owner, [1, 1], search)
    coarse_needs = sorted(int(b) for a, b in zip(first, second) if a == 0)
    # A fine box is near a coarse leaf where it touches the shell of fine indices
    # [8, 10) or [22, 24) along some axis: one coarse cell inside the refined region.
    shell = [n + 1 for n, (lo, _) in enumerate(fine)
             if any(c in (8, 20) for c in lo)]
    assert coarse_needs == sorted(shell)
    assert len(coarse_needs) < sum(1 for a in every if a == 0) == len(fine)
    # Each fine box's rank needs the coarse box, whose leaves are around it.
    assert {int(a) for a, b in zip(first, second) if b == 0} == set(range(1, len(fine) + 1))


def test_the_halo_by_covered_volume_is_the_halo_by_cells():
    """``_near_leaves`` decides by the volume the next level's boxes cover, or walks the
    cells where a finer box is not on whole coarse cells: either way the pairs it keeps
    are those a walk over the footprint's cells keeps (a cell a leaf where no box of
    the next level holds its first or last child), here with fine boxes on whole coarse
    cells and one off them, and two halo widths."""
    from tack.dataset.algorithms._amr_advection import _finest, _halo_pairs
    from tack.dataset.algorithms._amr_probe import _HierarchySearch, _tables

    # A refined region of fine boxes on whole coarse cells, whose inner boxes are no
    # neighbours of a coarse leaf, and one box off the coarse cells.
    fine = [((i, j, k), (4, 4, 4)) for k in range(8, 24, 4) for j in range(8, 24, 4)
            for i in range(8, 24, 4)] + [((1, 3, 25), (5, 5, 5))]
    levels = [[_with_velocity(image((0, 0, 0), (8, 16, 16), 1.0), "cells"),
               _with_velocity(image((8, 0, 0), (8, 16, 16), 1.0), "cells")],
              [_with_velocity(image(lo, cells, 0.5), "cells") for lo, cells in fine]]
    amr = amr_of(levels, [2])
    boxes = [box for _, box in amr]
    search = _HierarchySearch(_tables(amr, boxes), 3, boxes[0].dtype, boxes[0].device)
    scale, level_of, lo, hi = _finest(amr)
    every = np.concatenate([amr._boxes[level] for level in range(amr.num_levels)])
    # Each box on its own rank, so every pair that meets is a candidate.
    owner = np.arange(len(every))

    def leaf(level, q):
        if level + 1 >= amr.num_levels:
            return True
        r = scale[level] // scale[level + 1]
        finer = every[level_of == level + 1]
        for child in (q * r, q * r + r - 1):
            if np.any(np.all((finer[:, 0] <= child) & (child < finer[:, 1]), axis=1)):
                return False
        return True

    for width in (1, 3):
        widths = [width, width]
        candidates = _halo_pairs(amr, owner, widths)
        kept = set(zip(*(a.tolist() for a in _halo_pairs(amr, owner, widths, search))))
        expected = set()
        for a, b in zip(*candidates):
            la, lb = level_of[a], level_of[b]
            sa, sb = scale[la], scale[lb]
            f_lo = np.maximum(every[b, 0] * sb // sa - width, every[a, 0])
            f_hi = np.minimum(-(-(every[b, 1] * sb) // sa) + width, every[a, 1])
            cells = [np.array(q) for q in np.ndindex(*np.maximum(f_hi - f_lo, 0))]
            if any(leaf(la, f_lo + q) for q in cells):
                expected.add((int(a), int(b)))
        assert kept == expected, (width, sorted(kept ^ expected))
        if width == 1:
            assert len(expected) < len(candidates[0])    # the inner boxes dropped
