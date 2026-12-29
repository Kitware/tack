# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Mesh and particle readers over mixed AMReX and openPMD files."""

from pathlib import Path

import numpy as np
import pytest
from test_structured_incidence import _real

import tack
from tack.dataset import units
from tack.io.amrex import read_plotfile
from tack.io.openpmd import read_series, read_steps

pytestmark = pytest.mark.quick


def write_amrex_species(path, n, packed=False, ids=True):
    path.mkdir()
    names = ["id", "cpu", "tag"] if ids else []
    version = "Version_Two_Dot_One_double" if packed else "Version_Two_Dot_Zero_single"
    ids64 = np.arange(n, dtype="i8") + (2**35 if packed else 5)
    header = [version, "2", "1", "weight", "1" if ids else "0", *(["tag"] if ids else []),
              str(int(ids)), str(n), "17", "0", "2"]
    (path / "Level_0").mkdir()
    with (path / "Level_0/DATA_00007").open("wb") as stream:
        for rows in np.array_split(np.arange(n), 2):
            header += [f"7 {len(rows)} {stream.tell()}"]
            if names:
                if packed:
                    word = np.uint64(1 << 63) | (ids64[rows].astype("u8") << 24) | 3
                    high = (word >> 32).astype("u4").view("i4")
                    low = word.astype("u4").view("i4")
                else:
                    high, low = ids64[rows], np.full(len(rows), 3)
                stream.write(np.column_stack((high, low, rows + 7)).astype("i4").tobytes())
            stream.write(np.column_stack((rows + 0.5, 2*rows, rows + 10)).astype(
                "f8" if packed else "f4").tobytes())
    (path / "Header").write_text("\n".join(header) + "\n")
    return ids64


def mixed_amrex(path):
    from test_amrex_io import boxes_2d, write_plotfile
    write_plotfile(path, boxes_2d(), dimension=2)
    write_amrex_species(path / "ions", 7)
    write_amrex_species(path / "electrons", 3, packed=True)
    return path


def test_amrex_particle_storage(tmp_path, monkeypatch):
    from tack.io import _amrex_particles

    # Force several bounded reads within a single on-disk particle chunk.
    monkeypatch.setattr(_amrex_particles, "READ_BUFFER_BYTES", 24)
    path = mixed_amrex(tmp_path / "plt")
    write_amrex_species(path / "tracers", 2, ids=False)
    result = read_plotfile(path, mode="particles", fields=["id", "weight", "tag"],
                           dtype=_real())
    assert list(result) == ["electrons", "ions", "tracers"]
    for species, n, base in (("electrons", 3, 2**35), ("ions", 7, 5), ("tracers", 2, None)):
        cloud = result[species][0]
        assert cloud.time == 12.5
        k = np.arange(n)
        np.testing.assert_array_equal(cloud.world_positions(), np.column_stack((k+0.5, 2*k, 0*k)))
        np.testing.assert_array_equal(cloud.fields["weight"].values.numpy(), 10+k)
        if base is not None:
            np.testing.assert_array_equal(cloud.fields["id"].values.numpy(), base+k)
            np.testing.assert_array_equal(cloud.fields["tag"].values.numpy(), 7+k)
        else:
            assert list(cloud.fields) == ["weight"]
    # The mesh and particle readers open independent payloads.
    p = path / "ions/Level_0/DATA_00007"
    p.write_bytes(p.read_bytes()[:-1])
    assert read_plotfile(path, fields=["density"]).num_levels == 2
    assert list(read_plotfile(path, species="electrons", mode="particles")) == ["electrons"]
    with pytest.raises(EOFError):
        read_plotfile(path, mode="particles")


@pytest.mark.parametrize("mode", ["mesh", "particles"])
def test_amrex_file_workers(tmp_path, monkeypatch, mode):
    from collections import Counter
    from contextlib import contextmanager
    from threading import Barrier, Lock, get_ident

    path = mixed_amrex(tmp_path / "plt")
    serial = read_plotfile(path, mode=mode, threads=1)
    # The first two different file workers must reach a payload read together.
    # Both species have multiple chunks in one file: opening per chunk would
    # also defeat seek ordering and the file-descriptor bound.
    rendezvous = Barrier(2, timeout=10)
    opened, workers, lock = Counter(), set(), Lock()
    original = Path.open

    class Payload:
        def __init__(self, stream):
            self.stream = stream

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def readinto(self, dest):
            ident = get_ident()
            with lock:
                wait = ident not in workers and len(workers) < 2
                workers.add(ident)
            if wait:
                rendezvous.wait()
            return self.stream.readinto(dest)

    @contextmanager
    def open_file(file, *args, **kwargs):
        with original(file, *args, **kwargs) as stream:
            if file.name.startswith(("Cell_D_", "DATA_")):
                with lock:
                    opened[file] += 1
                yield Payload(stream)
            else:
                yield stream

    monkeypatch.setattr(Path, "open", open_file)
    parallel = read_plotfile(path, mode=mode, threads=2)
    assert len(workers) == 2
    assert len(opened) >= 2 and set(opened.values()) == {1}

    def pieces(data):
        if mode == "particles":
            return [cloud for species in data.values() for cloud in species]
        return [box for _, box in data]

    for a, b in zip(pieces(serial), pieces(parallel), strict=True):
        np.testing.assert_array_equal(a.world_positions(), b.world_positions())
        for n in a.fields:
            np.testing.assert_array_equal(a.fields[n].values.numpy(), b.fields[n].values.numpy())

    with pytest.raises(ValueError, match="threads must be positive"):
        read_plotfile(path, fields=[], mode=mode, threads=0)


def test_amrex_vtk_thread_limit(tmp_path, monkeypatch):
    pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from tack.interop.vtk.amrex import TackAMReXReader
    from tack.io import amrex

    calls = []

    def track(*args, **kwargs):
        calls.append(kwargs["threads"])
        return read_plotfile(*args, **kwargs)

    monkeypatch.setattr(amrex, "read_plotfile", track)
    reader = TackAMReXReader(mode="particles", threads=1)
    reader.SetFileName(mixed_amrex(tmp_path / "plt"))
    reader.Update()
    reader.SetNumberOfThreads(2)
    assert reader.GetNumberOfThreads() == reader.number_of_threads == 2
    reader.Update()
    assert calls == [1, 2]
    with pytest.raises(ValueError, match="threads must be positive"):
        reader.SetNumberOfThreads(0)


def mixed_openpmd(path):
    io = pytest.importorskip("openpmd_api")
    if not io.variants["hdf5"]:
        pytest.skip("requires the openPMD HDF5 backend")
    series = io.Series(str(path), io.Access.create)
    for index in (3, 8):
        it = series.snapshots()[index]
        it.time, it.time_unit_SI = index / 2, 2
        mesh = it.meshes["rho"]
        mesh.unit_dimension = {io.Unit_Dimension.M: 1, io.Unit_Dimension.L: -3}
        mesh.axis_labels = ["z", "x"]
        mesh.grid_spacing = [2., 3.]
        mesh.grid_global_offset = [10., 20.]
        a = np.arange(12, dtype="f8").reshape(4, 3) + index
        mesh.reset_dataset(io.Dataset(a.dtype, a.shape))
        mesh.position = [0.5, 0.5]
        mesh.store_chunk(a)
        for name, n in (("electrons", 5), ("ions", 2)):
            sp = it.particles[name]
            for axis, scale in (("x", 1), ("z", 2)):
                col = np.arange(n, dtype="f8") * scale
                c = sp["position"][axis]
                c.reset_dataset(io.Dataset(col.dtype, col.shape))
                c.unit_SI = 2
                c.store_chunk(col)
                c = sp["positionOffset"][axis]
                c.reset_dataset(io.Dataset(col.dtype, col.shape))
                c.make_constant(float(scale))
            ids = np.arange(n, dtype="u8") + 2**54
            sp["id"].reset_dataset(io.Dataset(ids.dtype, ids.shape))
            sp["id"].store_chunk(ids)
            velocity = sp["velocity"]
            velocity.unit_dimension = {io.Unit_Dimension.L: 1, io.Unit_Dimension.T: -1}
            for axis, scale in (("x", 0.5), ("y", 2.0)):
                component = velocity[axis]
                component.reset_dataset(io.Dataset(np.dtype("f8"), [n]))
                component.make_constant(4.0)
                component.unit_SI = scale
        it.close()
    series.close()
    marker = path.with_suffix(".pmd")
    marker.write_text(path.name + "\n")
    return marker


def test_openpmd_native(tmp_path):
    path = mixed_openpmd(tmp_path / "data.h5")
    assert [(s.iteration, s.time) for s in read_steps(path)] == [(3, 3.), (8, 8.)]
    a = read_series(path, "rho", iteration=8)
    box = a.levels[0][0]
    assert units.same(box.fields["rho"].unit, "kg/m**3")
    np.testing.assert_array_equal(box.fields["rho"].values.numpy(), np.arange(12) + 8)
    np.testing.assert_allclose(box.world_positions()[[0, -1]], [[21.5, 0, 11], [27.5, 0, 17]])
    assert box.time == 8
    p = read_series(path, ["id", "velocity"], mode="particles", species=["electrons"], iteration=3)
    assert list(p) == ["electrons"]
    cloud = p["electrons"][0]
    k = np.arange(5)
    np.testing.assert_array_equal(cloud.world_positions(), np.column_stack((2*k+1, 0*k, 4*k+2)))
    np.testing.assert_array_equal(cloud.fields["id"].values.numpy(), 2**54+k.astype("u8"))
    assert cloud.fields["id"].unit == "dimensionless"
    assert units.same(cloud.fields["velocity"].unit, "m/s")
    np.testing.assert_array_equal(cloud.fields["velocity"].values.numpy(), np.tile([2., 8.], (5, 1)))


@pytest.mark.parametrize("kind", ["openpmd", "amrex"])
def test_two_vtk_sources(tmp_path, kind):
    vtk = pytest.importorskip("vtkmodules.vtkFiltersPython")
    if not hasattr(vtk, "vtkPythonDataObject"):
        pytest.skip("requires VTK external data objects")
    from vtkmodules.vtkCommonDataModel import vtkCompositeDataSet
    if kind == "openpmd":
        from tack.interop.vtk.openpmd import TackOpenPMDReader as Reader
        path = mixed_openpmd(tmp_path / "data.h5")
    else:
        from tack.interop.vtk.amrex import TackAMReXReader as Reader
        path = mixed_amrex(tmp_path / "plt")
    mesh, particles = Reader(), Reader(mode="particles")
    for reader in (mesh, particles):
        reader.SetFileName(path)
        assert reader.GetNumberOfOutputPorts() == 1
    particles.GetSpeciesSelection().DisableArray("ions")
    particles.GetPointDataArraySelection().DisableAllArrays()
    particles.GetPointDataArraySelection().EnableArray("id")
    mesh.Update()
    particles.Update()
    assert mesh.GetOutputDataObject(0).IsDataType("vtkTackAMRDataSet")
    out = particles.GetOutputDataObject(0)
    assert out.IsA("vtkPartitionedDataSetCollection") and out.GetNumberOfPartitionedDataSets() == 1
    assert out.GetMetaData(0).Get(vtkCompositeDataSet.NAME()) == "electrons"
    pts = out.GetPartitionedDataSet(0).GetPartition(0)
    assert pts.GetNumberOfPoints() == (5 if kind == "openpmd" else 3)
    assert pts.GetPointData().GetArray("id") is not None
    if kind == "openpmd":
        from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkDataObjectSummary
        from vtkmodules.vtkFiltersCore import vtkExternalDataToDataObject

        # The conversion type must be available even before the first data request.
        fresh = Reader()
        fresh.file_name = path
        convert = vtkExternalDataToDataObject()
        convert.SetInputConnection(fresh.GetOutputPort())
        convert.Update()
        grid = convert.GetOutputDataObject(0).GetPartitionedDataSet(0).GetPartition(0)
        assert grid.GetPointData().GetArray("rho").GetNumberOfTuples() == 12
        summary = vtkDataObjectSummary()
        output = fresh.GetOutputDataObject(0)
        assert output.Describe(summary)
        assert summary.GetNumberOfElements(vtkDataObject.FIELD_ASSOCIATION_POINTS) == 12
        bounds = [0., 0.]
        assert output.ComputeRange("rho", vtkDataObject.FIELD_ASSOCIATION_POINTS, 0, bounds)
        assert bounds == [3., 14.]
        mesh.UpdateTimeStep(8.)
        assert mesh.GetOutputDataObject(0).dataset.levels[0][0].time == 8.


def test_particle_mpi(tmp_path, mpiexec):
    plot = mixed_amrex(tmp_path / "plt")
    pmd = mixed_openpmd(tmp_path / "data.h5")
    proc = mpiexec(3, Path(__file__).with_name("_particle_io_mpi.py"), plot, pmd)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("consistent_units", [True, False])
def test_openpmd_refinement(tmp_path, consistent_units):
    io = pytest.importorskip("openpmd_api")
    if not io.variants["adios2"]:
        pytest.skip("uses ADIOS2 written chunk metadata")
    from tack.dataset import Ghosts

    path = tmp_path / "amr.bp"
    series = io.Series(str(path), io.Access.create)
    it = series.snapshots()[0]
    for lv, n in enumerate((4, 8)):
        mesh = it.meshes["E" if lv == 0 else "E_lvl1"]
        mesh.unit_dimension = {io.Unit_Dimension.L: 1 if consistent_units or lv == 0 else 2}
        # First axis is x, so x must become fastest after reading each block.
        mesh.axis_labels = ["x", "y"]
        mesh.grid_spacing = [1./(1 + lv)] * 2
        mesh.grid_global_offset = [10., 20.]
        for k, name in enumerate(("x", "y")):
            c = mesh[name]
            c.unit_SI = k + 1
            c.reset_dataset(io.Dataset(np.dtype("f8"), [n, n]))
            c.position = [.5, .5]
            for start in (0, 2):
                x, y = np.indices((2, 4))
                a = (1000*lv + 100*k + (x+start)*10 + y).astype("f8")
                c.store_chunk(a, [start, 0], list(a.shape))
    it.close()
    series.close()
    if not consistent_units:
        with pytest.raises(ValueError, match="openPMD mesh 'E' across levels"):
            read_series(path)
        return
    data = read_series(path, dtype=tack.f64)
    assert data.num_levels == 2 and data.ratios == ((2, 2, 1),)
    for lv, box in data:
        dims = np.array(box.topology.point_dims) - 1
        lo = box.topology.offset
        x, y = np.indices(dims)
        expected = (1000*lv + (x+lo[0])*10 + y + lo[1]).ravel(order="F")
        assert box.fields["E"].unit == "m"
        np.testing.assert_array_equal(box.fields["E"].values.numpy(),
                                      np.column_stack((expected, 2*(expected+100))))
    joined = tack.arrays._joined_view([box.fields["E"].values for _, box in data])
    assert joined is not None
    assert sum(np.count_nonzero(b.ghosts.cells.numpy() & Ghosts.REFINEDCELL)
               for b in data.levels[0]) == 4
    # Dealt by space, it carries its cuts, in world coordinates from (10, 20) (#707).
    assert data.cuts is not None and data.cuts.regions[0][0] == 10.0
    assert read_series(path, dtype=tack.f64, partition=data.cuts).cuts is data.cuts
    with pytest.raises(ValueError, match="partition must be"):
        read_series(path, partition="file")


def test_openpmd_refined_chunks_dealt_by_space(tmp_path, mpiexec):
    """A refined series of many chunks read over 3 ranks: each rank's chunks, of both
    levels, lie in its region of the kd-tree the volume renderer cuts
    (``_openpmd_mesh_mpi.py``)."""
    io = pytest.importorskip("openpmd_api")
    if not io.variants["adios2"]:
        pytest.skip("uses ADIOS2 written chunk metadata")
    path = tmp_path / "amr.bp"
    series = io.Series(str(path), io.Access.create)
    it = series.snapshots()[0]
    for lv, (n, step, stop) in enumerate(((16, 4, 16), (32, 4, 16))):
        mesh = it.meshes["rho" if lv == 0 else "rho_lvl1"]
        mesh.axis_labels = ["x", "y"]
        mesh.grid_spacing = [1. / (1 + lv)] * 2
        # Off the world's origin: the cuts it carries and reads into are in world
        # coordinates (#707).
        mesh.grid_global_offset = [3., 5.]
        c = mesh[io.Mesh_Record_Component.SCALAR]
        c.reset_dataset(io.Dataset(np.dtype("f8"), [n, n]))
        c.position = [.5, .5]
        for x in range(0, stop, step):
            for y in range(0, stop, step):
                c.store_chunk(np.full((step, step), float(lv)), [x, y], [step, step])
    it.close()
    series.close()
    result = mpiexec(3, Path(__file__).with_name("_openpmd_mesh_mpi.py"), path)
    assert result.returncode == 0 and "ok" in result.stdout, result.stdout + result.stderr


def test_theta_mode_reconstruction(tmp_path):
    io = pytest.importorskip("openpmd_api")
    if not io.variants["hdf5"]:
        pytest.skip("uses openPMD HDF5")
    path = tmp_path / "rz.h5"
    series = io.Series(str(path), io.Access.create)
    it = series.snapshots()[0]
    mesh = it.meshes["rho"]
    mesh.unit_dimension = {io.Unit_Dimension.M: 0.5}
    mesh.geometry = io.Geometry.thetaMode
    mesh.geometry_parameters = "m=2;imag=-"
    mesh.axis_labels = ["z", "r"]
    mesh.grid_spacing, mesh.grid_global_offset = [2., 1.], [3., 1.]
    coeffs = np.ones((3, 3, 2), dtype="f8")
    coeffs[1] = 2
    coeffs[2] = 3
    mesh.reset_dataset(io.Dataset(coeffs.dtype, coeffs.shape))
    mesh.position = [0., 0.]
    mesh.store_chunk(coeffs)
    it.close()
    series.close()
    box = read_series(path, number_of_thetas=5, dtype=tack.f64).levels[0][0]
    assert units.same(box.fields["rho"].unit, "kg**0.5")
    np.testing.assert_allclose(box.fields["rho"].values.numpy(),
                               np.tile([3., -2., -1., 4., 3.], 6))
    np.testing.assert_allclose(box.world_positions()[:3], [[1,0,3], [0,1,3], [-1,0,3]], atol=1e-14)
