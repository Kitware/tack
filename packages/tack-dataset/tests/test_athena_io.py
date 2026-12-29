# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Athena++ ``.athdf`` files written independently from the reader, laid out as
``src/outputs/athena_hdf5.cpp`` lays them out, with values that are functions of the place;
and a small one Athena++ wrote (``data/athena/README.md``)."""

import os
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import tack
import tack.dataset as td
from tack import communication as tc
from tack.io.athena import read_athdf, read_header

pytestmark = pytest.mark.quick

NAMES = ("rho", "press", "vel1", "vel2", "vel3", "r0", "r1", "r2", "r3")
MAGNETIC = ("Bcc1", "Bcc2", "Bcc3")
BLAST = Path(__file__).parent / "data" / "athena" / "blast_2d.athdf"


@pytest.fixture(autouse=True)
def cpu():
    with tack.device("cpu"):
        yield


def octree(root, levels=3):
    """``[(level, place)]`` in Athena++'s Morton order: blocks of a grid of ``root`` blocks,
    some of each level's refined, both halves of each."""
    out = []

    def visit(level, at):
        if level < levels - 1 and (sum(at) + level) % 3 == 1:
            for k in range(2 ** len(at)):
                visit(level + 1, tuple(2 * a + (k >> i & 1) for i, a in enumerate(at)))
        else:
            out.append((level, at))

    for at in np.ndindex(*reversed(root)):
        visit(0, at[::-1])
    return out


def value(v, x):
    """Variable ``v`` at the places ``x`` (``(..., 3)``)."""
    return v + 1.0 + x[..., 0] + 2.0 * x[..., 1] - 3.0 * x[..., 2]


def write_athdf(path, root=(3, 2, 2), n=(4, 4, 4), levels=3, ghosts=0, low=(-1.0, 0.5, 2.0),
                h=0.25, kind="<f4", chunks=None, faces=True, **attributes):
    """A file of ``octree(root)``'s blocks of ``n`` cells; ``attributes`` replace the
    header's (None leaves one out)."""
    d = len(root)
    blocks = octree(root, levels)
    size = np.array([*n[:d], *(1,) * (3 - d)])
    pad = np.array([ghosts] * d + [0] * (3 - d))
    full = size + 2 * pad
    level = np.array([at for at, _ in blocks])
    where = np.array([(*at, 0, 0)[:3] for _, at in blocks])
    step = np.where(np.arange(3) < d, h * 0.5 ** level[:, None], 1.0)
    low = np.array(low)
    begin = low + (where * size - pad) * step
    high = low + np.array([*root, 1, 1][:3]) * size * step[level == 0][0] if d == 3 else \
        low + np.array([*[r * m * h for r, m in zip(root, n)], 1, 1][:3])
    said = {"NumCycles": np.array(7, ">i4"), "Time": np.array(1.25, "<f4"),
            "Coordinates": np.bytes_("cartesian"),
            "RootGridSize": np.array([*[r * m for r, m in zip(root, n)], 1, 1][:3], ">i4"),
            "NumMeshBlocks": np.array(len(blocks), ">i4"), "MeshBlockSize": full.astype(">i4"),
            "MaxLevel": np.array(level.max(), ">i4"), "NumVariables": np.array([9, 3], ">i4"),
            "DatasetNames": np.array(["prim", "B"], "S21"),
            "VariableNames": np.array(NAMES + MAGNETIC, "S21")}
    for a in range(3):
        said[f"RootGridX{a + 1}"] = np.array(
            [low[a], high[a], 1.0], "<f4" if kind == "<f2" else kind)
    said.update(attributes)
    k, j, i = np.meshgrid(*[np.arange(m) for m in full[::-1]], indexing="ij")
    centre = np.stack([i, j, k], -1) + 0.5
    x = begin[:, None, None, None] + centre * step[:, None, None, None]
    with h5py.File(path, "w") as file:
        for name, given in said.items():
            if given is not None:
                file.attrs[name] = given
        file["Levels"] = level.astype(">i4")
        file["LogicalLocations"] = where.astype(">i8")
        if faces:
            for a in range(3):
                file[f"x{a + 1}f"] = (begin[:, a, None] + np.arange(full[a] + 1)
                                      * step[:, a, None]).astype("<f4")
        for name, first, count in (("prim", 0, 9), ("B", 9, 3)):
            data = np.stack([value(first + v, x) for v in range(count)]).astype(kind)
            file.create_dataset(name, data=data, chunks=chunks and (1, *chunks, *full[::-1]),
                                compression="gzip" if chunks else None)
    return blocks


def leaves(amr):
    return [(level, box) for level, pieces in enumerate(amr.levels)
            for k, box in enumerate(pieces) if not amr.added(level)[amr._first[level] + k]]


def check(amr, blocks, n, atol=0.0):
    """The leaves are the file's blocks, with the values of their cells' centres."""
    d = amr.dimension
    assert [(level, tuple((np.array(box.topology.offset[:d]) // n[:d]).tolist()))
            for level, box in leaves(amr)] == sorted(blocks, key=lambda b: b[0])
    amr._check_nesting()
    for _, box in amr:
        dims = [*box.topology.point_dims, 1, 1][:3]
        x = box.world_positions()
        x = np.pad(x, ((0, 0), (0, 3 - x.shape[1]))).reshape(*dims[::-1], 3)
        for a in range(d):              # means of the corners, an axis at a time
            low = np.take(x, range(dims[a] - 1), 2 - a)
            x = (low + np.take(x, range(1, dims[a]), 2 - a)) / 2
        x = x.reshape(-1, 3)
        x[:, d:] = np.array([-1.0, 0.5, 2.0])[d:] + 0.5
        for v, name in enumerate(("rho", "press")):
            np.testing.assert_allclose(box.fields[name].values.numpy(), value(v, x),
                                       rtol=1e-6, atol=atol)
        for name, first in (("vel", 2), ("Bcc", 9)):
            expected = np.stack([value(first + c, x) for c in range(3)], 1)
            np.testing.assert_allclose(box.fields[name].values.numpy(), expected, rtol=1e-6,
                                       atol=atol)
        assert box.time == 1.25


@pytest.mark.parametrize("root", [(5,), (3, 2), (3, 2, 2)])
@pytest.mark.parametrize("dtype", [tack.f32, tack.f64])
def test_reads_the_blocks_and_adds_the_coarser_ones(tmp_path, root, dtype):
    blocks = write_athdf(tmp_path / "a.athdf", root, (4, 6, 2))
    amr = read_athdf(tmp_path / "a.athdf", dtype=dtype)
    d = len(root)
    assert amr.dimension == d and amr.ratios == ((2,) * d + (1,) * (3 - d),) * 2
    assert {box.dtype for _, box in amr} == {dtype}
    assert amr._store is not None                   # made without a DataSet a block
    # Exact values: every one is linear, and so its own average.
    check(amr, blocks, np.array([4, 6, 2]), atol=1e-5)
    assert list(leaves(amr)[0][1].fields) == \
        ["rho", "press", "r0", "r1", "r2", "r3", "vel", "Bcc"]


@pytest.mark.parametrize("options", [
    {"ghosts": 2}, {"kind": "<f8"}, {"kind": ">f8"}, {"chunks": (5,)}, {"faces": False}])
def test_the_forms_a_file_takes(tmp_path, options):
    blocks = write_athdf(tmp_path / "a.athdf", **options)
    header = read_header(tmp_path / "a.athdf")
    assert header.ghosts == options.get("ghosts", 0) and header.block_size == (4, 4, 4)
    assert (header.time, header.cycle, header.num_levels) == (1.25, 7, 3)
    assert header.names == NAMES + MAGNETIC and header.spacing == (0.25,) * 3
    for threads in (None, 1):
        check(read_athdf(tmp_path / "a.athdf", dtype=tack.f64, threads=threads), blocks,
              np.array([4, 4, 4]), atol=1e-5)


def test_half_precision_and_a_general_relativistic_frame(tmp_path):
    blocks = write_athdf(tmp_path / "a.athdf", kind="<f2", Coordinates=np.bytes_("minkowski"))
    check(read_athdf(tmp_path / "a.athdf"), blocks, np.array([4, 4, 4]), atol=0.02)


def test_small_reads_put_every_block_in_its_place(tmp_path, monkeypatch):
    """Stretches of one block, of a few, and with gaps give what one read gives."""
    from tack.io import athena

    blocks = write_athdf(tmp_path / "a.athdf")
    for limit in (1, 700, 5000):
        monkeypatch.setattr(athena, "_READ_BYTES", limit)
        check(read_athdf(tmp_path / "a.athdf", dtype=tack.f64), blocks, np.array([4, 4, 4]),
              atol=1e-5)
    monkeypatch.undo()
    rows = np.array([0, 1, 2, 50, 51, 60])
    assert athena._stretches(rows, 1) == [slice(0, 3), slice(3, 6)]
    assert athena._stretches(rows, 8 << 20) == [slice(0, 2), slice(2, 3), slice(3, 5),
                                                slice(5, 6)]
    assert athena._stretches(rows[:0], 1) == []


def test_fields_and_vectors_asked_for(tmp_path):
    path = tmp_path / "a.athdf"
    write_athdf(path)

    def names(*args, **kwargs):
        return list(next(box for _, box in read_athdf(path, *args, **kwargs)).fields)

    assert names("vel") == ["vel"] and names(["r1", "Bcc"]) == ["r1", "Bcc"]
    assert names([]) == []
    assert names(vectors={}) == list(NAMES + MAGNETIC)
    assert names(["s"], vectors={"s": ("r1", "r2", "r3")}) == ["s"]
    with pytest.raises(KeyError, match="unknown field 'temperature'"):
        names("temperature")
    with pytest.raises(ValueError, match="must be tack.f32 or tack.f64"):
        names(dtype=tack.i32)
    with pytest.raises(ValueError, match="threads must be positive"):
        names(threads=0)


@pytest.mark.parametrize("error, said, options", [
    (NotImplementedError, "spherical_polar coordinates",
     {"Coordinates": np.bytes_("spherical_polar")}),
    (NotImplementedError, "grow along x1", {"RootGridX1": np.array([-1.0, 2.0, 1.1], "<f4")}),
    (NotImplementedError, "one cell along x3",
     {"RootGridSize": np.array([12, 8, 64], ">i4"), "root": (3, 2)}),
    (NotImplementedError, "faces are not where", {"RootGridX2": np.array([0.5, 9, 1.0], "<f4")}),
    (ValueError, "do not fit its root grid.*mesh data", {"ghosts": 2, "faces": False}),
    (ValueError, "no Coordinates, Time", {"Coordinates": None, "Time": None}),
    (ValueError, "names 12 variables", {"NumVariables": np.array([9, 2], ">i4")}),
    (ValueError, "no array 'cons'", {"DatasetNames": np.array(["cons", "B"], "S21")}),
    (ValueError, "more than one along x1", {"RootGridSize": np.array([1, 8, 8], ">i4")})])
def test_refusals(tmp_path, error, said, options):
    write_athdf(tmp_path / "a.athdf", **options)
    with pytest.raises(error, match=said):
        read_athdf(tmp_path / "a.athdf")


def test_a_file_cut_short_is_refused(tmp_path):
    """HDF5 itself refuses one, before a value is read."""
    path = tmp_path / "a.athdf"
    write_athdf(path)
    path.write_bytes(path.read_bytes()[:-1000])
    with pytest.raises(OSError):
        read_athdf(path)


def test_without_h5py(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"tack-dataset\[athena\]"):
        read_header(tmp_path / "a.athdf")


def test_a_file_athena_wrote():
    """An adaptive 2D blast wave: its values are the file's, its reductions the leaves'."""
    amr = read_athdf(BLAST, dtype=tack.f64)
    with h5py.File(BLAST) as file:
        levels, prim, field = file["Levels"][()], file["prim"][()], file["B"][()]
        corner = np.stack([file["x1f"][:, 0], file["x2f"][:, 0]], 1)
        assert next(box for _, box in amr).time == float(file.attrs["Time"])
    order = np.argsort(levels, kind="stable")
    assert [level for level, _ in leaves(amr)] == levels[order].tolist()
    for row, (_, box) in zip(order, leaves(amr)):
        np.testing.assert_allclose(box.world_positions()[0, :2], corner[row], atol=1e-6)
        np.testing.assert_array_equal(box.fields["rho"].values.numpy(), prim[0, row].ravel())
        np.testing.assert_array_equal(box.fields["vel"].values.numpy(),
                                      prim[2:5, row].reshape(3, -1).T)
        np.testing.assert_array_equal(box.fields["Bcc"].values.numpy(),
                                      field[:, row].reshape(3, -1).T)
    area = 4.0 ** -levels.astype(float) / 64
    found = td.integrate(amr, "rho")
    assert found.measure == pytest.approx(4.0, rel=1e-12)
    assert found.values["rho"] == pytest.approx(
        (prim[0].astype("f8").sum(axis=(1, 2, 3)) * area).sum(), rel=1e-12)
    # The mass is what the run began with: a density of 1 over 2 x 2.
    assert found.values["rho"] == pytest.approx(4.0, rel=1e-6)


# -- over ranks ---------------------------------------------------------------------------

def check_ranks(world, path):
    """Every rank's blocks are its own, near each other; together, one process's."""
    one = read_athdf(path, dtype=tack.f64)
    amr = read_athdf(path, dtype=tack.f64, world=world)
    for level in range(one.num_levels):
        known = {tuple(b.reshape(-1)): (box, added) for b, box, added in
                 zip(one.boxes(level), one.levels[level], one.added(level))}
        assert {tuple(b.reshape(-1)) for b in amr.boxes(level)} == set(known)
        first = amr._first[level]
        for b, box, added in zip(amr.boxes(level)[first:], amr.levels[level],
                                 amr.added(level)[first:]):
            other, was = known[tuple(b.reshape(-1))]
            assert added == was
            for name in other.fields:
                np.testing.assert_array_equal(box.fields[name].values.numpy(),
                                              other.fields[name].values.numpy())
            np.testing.assert_array_equal(box.ghosts.cells.numpy(), other.ghosts.cells.numpy())
    held = world._allgather(len(leaves(amr)))
    assert min(held) > 0 and sum(held) == len(leaves(one))
    assert td.integrate(amr, "rho").values["rho"] == pytest.approx(
        td.integrate(one, "rho").values["rho"], rel=1e-12)
    # What one rank finds wrong, every rank raises.
    for bad, error in (({"fields": "none"}, KeyError), ({"dtype": tack.i32}, ValueError)):
        with pytest.raises(error):
            read_athdf(path, world=world, **bad)
    with pytest.raises(OSError):
        read_athdf(path + ".none", world=world)


def test_one_rank(tmp_path):
    write_athdf(tmp_path / "a.athdf")
    check_ranks(tc.World(), str(tmp_path / "a.athdf"))


@pytest.mark.parametrize("ranks", [2, 3])
def test_ranks_read_their_own_blocks(mpiexec, tmp_path, ranks):
    write_athdf(tmp_path / "a.athdf")
    run = mpiexec(ranks, os.path.join(os.path.dirname(__file__), "_athena_io_mpi.py"),
                  str(tmp_path / "a.athdf"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("ok") == ranks
