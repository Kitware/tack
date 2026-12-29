# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Small AMReX plotfiles written independently from the reader, with known cell values."""

import os
from pathlib import Path

import numpy as np
import pytest
from test_structured_incidence import _real

import tack
from tack.dataset import AMRDataSet, Ghosts
from tack.io.amrex import read_header, read_plotfile

pytestmark = pytest.mark.quick

# Byte orders and forms as AMReX writes them (RealDescriptor).
_FORMS = {
    "<f8": "(8, (64 11 52 0 1 12 0 1023)),(8, (8 7 6 5 4 3 2 1))",
    ">f8": "(8, (64 11 52 0 1 12 0 1023)),(8, (1 2 3 4 5 6 7 8))",
    "<f4": "(4, (32 8 23 0 1 9 0 127)),(4, (4 3 2 1))",
    ">f4": "(4, (32 8 23 0 1 9 0 127)),(4, (1 2 3 4))",
}
NAMES = ["density", "velocityx", "velocityy", "velocityz", "p"]
TIME = 12.5
ORIGIN = (-1.0, 0.5, 2.0)
SPACING = 0.5


def value(level, component, i, j, k):
    """The value a test plotfile holds at cell (i, j, k) of a level."""
    return 1000.0 * level + 100.0 * component + i + 0.125 * j + 0.0078125 * k


def boxes_3d():
    # Level 0: 8^3 cells in two boxes; level 1 (ratio 2): two boxes inside.
    return [[((0, 0, 0), (3, 7, 7)), ((4, 0, 0), (7, 7, 7))],
            [((4, 4, 4), (7, 11, 9)), ((8, 4, 4), (11, 7, 9))]]


def boxes_2d():
    return [[((0, 0), (3, 7)), ((4, 0), (7, 7))],
            [((4, 4), (7, 11)), ((8, 4), (11, 7))]]


def write_plotfile(path, levels, dimension=3, dtype="<f8", names=NAMES, ghosts=0,
                   kind=None, files_per_level=2, time=TIME, ratio=2, coordinates=0):
    """A plotfile of ``levels`` (lists of (lo, hi) boxes, inclusive) at ``path``, its
    values ``value(...)``, each level's boxes dealt across ``files_per_level`` FAB
    files."""
    os.makedirs(path)
    kind = kind or (0,) * dimension
    ratio = np.broadcast_to(ratio, dimension)
    finest = len(levels) - 1
    # Level 0's domain holds its boxes; each finer level's is it refined.
    first = np.min([lo for lo, _ in levels[0]], axis=0)
    end = np.max([hi for _, hi in levels[0]], axis=0) + 1
    starts = [first * ratio ** level for level in range(len(levels))]
    ends = [end * ratio ** level for level in range(len(levels))]
    spacings = [SPACING / ratio ** level for level in range(len(levels))]

    def text(v):
        return ",".join(str(int(x)) for x in v)

    lines = ["HyperCLaw-V1.1", str(len(names)), *names, str(dimension), repr(time),
             str(finest), " ".join(repr(o) for o in ORIGIN[:dimension]),
             " ".join(repr(float(ORIGIN[a] + (end - first)[a] * SPACING))
                      for a in range(dimension)),
             " ".join(str(ratio[0]) for _ in range(finest)),
             " ".join(f"(({text(lo)}) ({text(hi - 1)}) ({text([0] * dimension)}))"
                      for lo, hi in zip(starts, ends)),
             " ".join("0" for _ in levels)]
    lines += [" ".join(str(h) for h in spacing) for spacing in spacings]
    lines += [str(coordinates), "0"]
    for level, boxes in enumerate(levels):
        lines += [f"{level} {len(boxes)} {time!r}", "0"]
        for lo, hi in boxes:
            for a in range(dimension):
                lines.append(f"{ORIGIN[a] + (lo[a] - starts[level][a]) * spacings[level][a]} "
                             f"{ORIGIN[a] + (hi[a] + 1 - starts[level][a]) * spacings[level][a]}")
        lines.append(f"Level_{level}/Cell")
    with open(os.path.join(path, "Header"), "w") as f:
        f.write("\n".join(lines) + "\n")

    for level, boxes in enumerate(levels):
        directory = os.path.join(path, f"Level_{level}")
        os.makedirs(directory)
        files = [open(os.path.join(directory, f"Cell_D_{n:05d}"), "wb")
                 for n in range(files_per_level)]
        fabs, lows, highs = [], [], []
        for b, (lo, hi) in enumerate(boxes):
            f = files[b % files_per_level]
            shape = [h - l + 1 for l, h in zip(lo, hi)]
            ijk = np.meshgrid(*[np.arange(l, h + 1) for l, h in zip(lo, hi)], indexing="ij")
            ijk = list(ijk) + [np.zeros(shape, int)] * (3 - dimension)
            data = np.stack([value(level, c, *ijk) for c in range(len(names))])
            flat = data.reshape(len(names), -1, order="F").astype(dtype)   # x fastest
            fabs.append((os.path.basename(f.name), f.tell()))
            f.write(f"FAB ({_FORMS[dtype]})(({text(lo)}) ({text(hi)}) ({text(kind)})) "
                    f"{len(names)}\n".encode())
            f.write(flat.tobytes())
            lows.append(flat.min(axis=1))
            highs.append(flat.max(axis=1))
        for f in files:
            f.close()
        cell = ["1", "1", str(len(names)), str(ghosts), f"({len(boxes)} 0"]
        cell += [f"(({text(lo)}) ({text(hi)}) ({text(kind)}))" for lo, hi in boxes]
        cell += [")", str(len(boxes))]
        cell += [f"FabOnDisk: {name} {offset}" for name, offset in fabs]
        for extremes in (lows, highs):
            cell += ["", f"{len(boxes)},{len(names)}"]
            cell += ["".join(f"{float(v):.17e}," for v in row) for row in extremes]
        with open(os.path.join(directory, "Cell_H"), "w") as f:
            f.write("\n".join(cell) + "\n")
    return path


@pytest.mark.parametrize("d,boxes", [(2, boxes_2d), (3, boxes_3d)])
@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_native_hierarchy(tmp_path, d, boxes, dtype):
    layout = boxes()
    path = write_plotfile(tmp_path / "plt", layout, dimension=d, dtype=dtype)
    data = read_plotfile(path, fields=["velocity", "density", "velocityy"], dtype=_real())
    assert isinstance(data, AMRDataSet)
    assert data.num_levels == 2 and data.dimension == d
    assert data.ratios[0] == (2,) * d + (1,) * (3 - d)
    for level, pieces in enumerate(data.levels):
        for box, (lo, hi) in zip(pieces, layout[level], strict=True):
            assert box.time == TIME and tuple(box.topology.offset) == lo
            h = SPACING / 2**level
            corners = np.array([lo, np.add(hi, 1)])
            np.testing.assert_allclose(box.world_positions()[[0, -1], :d], ORIGIN[:d] + corners * h)
            ijk = np.meshgrid(*[np.arange(l, r + 1) for l, r in zip(lo, hi)], indexing="ij")
            if d == 2:
                ijk = [*ijk, np.zeros_like(ijk[0])]
            expected = value(level, 0, *ijk).ravel(order="F")
            np.testing.assert_array_equal(box.fields["density"].values.numpy(), expected)
            np.testing.assert_array_equal(box.fields["velocity"].values.numpy(),
                                          expected[:, None] + np.array([100, 200, 300]))
            np.testing.assert_array_equal(box.fields["velocityy"].values.numpy(), expected + 200)
    first, second = data.levels[0]
    assert tack.arrays._joined_view([b.fields["density"].values for b in (first, second)]) is not None
    assert np.any(first.ghosts.cells.numpy() & Ghosts.REFINEDCELL)


def test_cpu_field_keeps_read_buffer(tmp_path, monkeypatch):
    from tack.io import amrex

    path = write_plotfile(tmp_path / "plt", boxes_3d())
    owners = {}
    read = amrex.read_columns

    def capture(*args):
        columns = read(*args)
        owners.update(columns)
        return columns

    monkeypatch.setattr(amrex, "read_columns", capture)
    data = read_plotfile(path, ["density", "velocity"], device="cpu")
    for _, box in data:
        assert np.shares_memory(np.from_dlpack(box.fields["density"].values), owners["density"])
    vectors = [box.fields["velocity"].values for _, box in data]
    assert tack.arrays._joined_view(vectors) is not None


@pytest.mark.parametrize("scatter", ["short", "unavailable"])
def test_adjacent_component_reads(tmp_path, monkeypatch, scatter):
    import os

    from tack.io import _amrex

    path = write_plotfile(tmp_path / "plt", boxes_3d(), dtype="<f8")
    if scatter == "short":
        # End a positional read partway through the second destination.
        def short_read(fd, buffers, offset):
            size = buffers[0].nbytes + 3
            raw = os.pread(fd, size, offset)
            buffers[0].view("u1")[:] = np.frombuffer(raw[:buffers[0].nbytes], "u1")
            buffers[1].view("u1")[:3] = np.frombuffer(raw[-3:], "u1")
            return len(raw)

        if not hasattr(os, "pread"):
            pytest.skip("requires positional reads")
        monkeypatch.setattr(os, "preadv", short_read, raising=False)
    else:
        monkeypatch.delattr(os, "preadv", raising=False)

    book = read_plotfile(path, "velocity", threads=1, dtype=_real())
    for level, box in book:
        lo = box.topology.offset
        np.testing.assert_array_equal(box.fields["velocity"].values.numpy()[0],
                                      [value(level, c, *lo) for c in (1, 2, 3)])
    # Exercise byte-limited conversion batches and compare every vector tuple.
    monkeypatch.setattr(_amrex, "READ_BUFFER_BYTES", 80)
    other = read_plotfile(path, "velocity", threads=2, dtype=tack.f32)
    for (_, a), (_, b) in zip(book, other, strict=True):
        np.testing.assert_array_equal(a.fields["velocity"].values.numpy(),
                                      b.fields["velocity"].values.numpy())


def test_selection_and_bad_field_data(tmp_path):
    path = write_plotfile(tmp_path / "plt", boxes_3d())
    np.testing.assert_equal(read_header(path).time, TIME)
    coarse = read_plotfile(path, "velocityx", max_level=0)
    assert coarse.num_levels == 1 and list(coarse.levels[0][0].fields) == ["velocityx"]
    with pytest.raises(KeyError, match="unknown AMReX field"):
        read_plotfile(path, "absent")
    p = path / "Level_1" / "Cell_D_00000"
    p.write_bytes(p.read_bytes()[:-5])
    assert not read_plotfile(path, []).levels[1][0].fields
    with pytest.raises(EOFError, match="short FAB"):
        read_plotfile(path, ["p"])


def test_anisotropic_offset_domain(tmp_path):
    layout = [[((-4, 6), (3, 9))], [((-8, 18), (-1, 23))]]
    path = write_plotfile(tmp_path / "plt", layout, dimension=2, ratio=(2, 3))
    data = read_plotfile(path, ["wind"], vectors={"wind": ("velocityx", "velocityy")})
    assert data.ratios == ((2, 3, 1),)
    assert data.domain == ((-4, 6, 0), (4, 10, 1))
    for level, box in data:
        np.testing.assert_allclose(box.world_positions()[0], [*ORIGIN[:2], 0])
        np.testing.assert_allclose(box.geometry.values._spacing[:2], SPACING / np.array([2, 3]) ** level)
        assert box.fields["wind"].values.numpy().shape == (box.num_cells, 2)


def _many_boxes():
    # Level 0: 4 x 3 x 2 boxes of 4^3 cells; level 1 (ratio 2): three boxes inside.
    level0 = [((4 * i, 4 * j, 4 * k), (4 * i + 3, 4 * j + 3, 4 * k + 3))
              for k in range(2) for j in range(3) for i in range(4)]
    level1 = [((8, 8, 0), (15, 15, 7)), ((16, 4, 4), (23, 11, 11)), ((2, 2, 2), (5, 9, 5))]
    return [level0, level1]


@pytest.mark.parametrize("parts", [2, 3, 5, 8])
def test_space_deal_is_the_renderers_regions(tmp_path, parts):
    """Dealt by space (the default), each rank's boxes are those whose centres lie in its
    region of the kd-tree the volume renderer cuts from the hierarchy's boxes
    (``kd_regions(..., whole=True)`` over ``level0_extents``): a hierarchy read over
    ranks gives the renderer each region's boxes where it wants them."""
    from tack.dataset._kd import kd_regions, level0_extents, owners
    from tack.io._amrex import directory, read_header, space_owners

    path = write_plotfile(tmp_path / "plt", _many_boxes())
    amr = read_plotfile(path, [])
    header = read_header(path)
    dealt = space_owners(directory(path, header), header, parts)
    extents = level0_extents([amr.boxes(level) for level in range(amr.num_levels)],
                             amr.ratios)
    cells = np.concatenate([np.prod(amr.boxes(level)[:, 1] - amr.boxes(level)[:, 0], axis=1)
                            for level in range(amr.num_levels)])
    regions, _ = kd_regions(*amr.domain, extents, cells, parts, whole=True)
    np.testing.assert_array_equal(dealt, owners(extents, regions))
    assert set(dealt.tolist()) == set(range(parts))


@pytest.mark.parametrize("parts", [2, 3, 5, 8])
def test_a_hierarchy_read_carries_its_cuts_and_reads_into_given_ones(tmp_path, parts):
    """Read by space, a hierarchy carries its ``kd_cuts``; read into given cuts (its own
    ``kd_cuts`` of ``parts``), each box goes where the space deal sends it, as
    ``redistribute`` would move it (#707)."""
    import tack.dataset as td
    from tack.io._amrex import cuts_owners, directory, read_header, space_owners

    path = write_plotfile(tmp_path / "plt", _many_boxes())
    amr = read_plotfile(path, [])
    assert amr.cuts is not None and len(amr.cuts.regions) == 1
    assert read_plotfile(path, [], partition="file").cuts is None
    header = read_header(path)
    boxes = directory(path, header)
    cuts = td.kd_cuts(amr, parts=parts)
    np.testing.assert_array_equal(cuts_owners(boxes, header, cuts, parts),
                                  space_owners(boxes, header, parts))
    assert read_plotfile(path, [], partition=cuts).cuts is cuts
    with pytest.raises(ValueError, match="partition must be"):
        read_plotfile(path, [], partition="kd")


@pytest.mark.parametrize("coordinates, kind", [(1, "RZ"), (2, "spherical")])
def test_rz_and_spherical_plotfiles_are_refused(tmp_path, coordinates, kind):
    """The header's coordinate system other than Cartesian (0): an RZ or spherical
    plotfile, as 2D axisymmetric runs write, is refused rather than read as
    Cartesian."""
    path = write_plotfile(tmp_path / "plt", boxes_2d(), dimension=2,
                          coordinates=coordinates)
    with pytest.raises(NotImplementedError, match=f"{kind}.*Cartesian plotfiles"):
        read_plotfile(path, "density")


def test_file_reads_are_shared_among_a_nodes_ranks():
    """By default 16 files a node at once, shared among the node's ranks (counted by
    host name), at least 1 a rank."""
    import socket

    from tack.io._amrex import DEFAULT_THREADS, node_threads

    class Ranks:
        def __init__(self, hosts):
            self.size, self._hosts = len(hosts), hosts

        def _allgather(self, value):
            return self._hosts

    me = socket.gethostname()
    assert node_threads(Ranks([me])) == DEFAULT_THREADS
    assert node_threads(Ranks([me, me, "elsewhere", me])) == DEFAULT_THREADS // 3
    assert node_threads(Ranks([me] * 64)) == 1


def test_distributed_read(tmp_path, mpiexec):
    path = write_plotfile(tmp_path / "plt", [[((0, 0), (7, 7))], [((2, 2), (5, 5))]],
                          dimension=2)
    result = mpiexec(3, Path(__file__).with_name("_amrex_io_mpi.py"), path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_vtk_source(tmp_path):
    vtk = pytest.importorskip("vtkmodules.vtkFiltersPython")
    if not hasattr(vtk, "vtkPythonDataObject"):
        pytest.skip("VTK build has no vtkPythonDataObject")
    from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkDataObjectSummary, vtkOverlappingAMR
    from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline as SDDP

    from tack.interop.vtk.amr_data import vtkTackAMRDataSet
    from tack.interop.vtk.amrex import TackAMReXReader

    write_plotfile(tmp_path / "a", boxes_3d(), time=8.25)
    write_plotfile(tmp_path / "b", boxes_3d(), time=1.5)
    reader = TackAMReXReader()
    reader.SetFileName(tmp_path)
    reader.SetMaxLevel(0)
    reader.UpdateInformation()
    info = reader.GetOutputInformation(0)
    assert info.Get(SDDP.TIME_STEPS()) == (1.5, 8.25)
    selection = reader.GetCellDataArraySelection()
    selection.DisableAllArrays()
    selection.EnableArray("velocity")
    reader.UpdateTimeStep(8.25)
    out = reader.GetOutputDataObject(0)
    assert isinstance(out, vtkTackAMRDataSet) and out.IsDataType("vtkTackAMRDataSet")
    assert out.GetInformation().Get(vtkDataObject.DATA_TIME_STEP()) == 8.25
    assert out.dataset.num_levels == 1 and out.dataset.levels[0][0].time == 8.25
    assert list(out.dataset.levels[0][0].fields) == ["velocity"]
    summary = vtkDataObjectSummary()
    assert out.Describe(summary) and summary.GetKind() == "tack.amr"
    spatial_bounds = [0.0] * 6
    summary.GetBounds(spatial_bounds)
    np.testing.assert_array_equal(spatial_bounds, np.column_stack((ORIGIN, np.array(ORIGIN) + 4)).ravel())
    assert out.GetActualMemorySize() > 0
    assert summary.GetNumberOfElements(vtkDataObject.FIELD_ASSOCIATION_CELLS) == 512
    bounds = [0.0, 0.0]
    assert out.ComputeRange("velocity", vtkDataObject.FIELD_ASSOCIATION_CELLS, 1, bounds)
    assert bounds == [200.0, value(0, 2, 7, 7, 7)]
    converted = vtkOverlappingAMR()
    assert out.ConvertTo(converted)
    assert converted.GetNumberOfLevels() == 1 and converted.GetDataSetAsCartesianGrid(0, 0) is not None
    clone = out.NewInstance()
    clone.ShallowCopy(out)
    assert clone.dataset is out.dataset
    reader.UpdateTimeStep(1.5)
    assert reader.GetOutputDataObject(0).dataset.levels[0][0].time == 1.5
    assert clone.dataset.levels[0][0].time == 8.25
