# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Hidden and refined cells left out in place by ``tetrahedralize`` (#403) and
``integrate`` (#404), rather than by extracting the other cells first
(``ghosts.visible``).

Extracting made a structured grid's hexahedra unstructured, which
``tetrahedralize`` splits in 6 by cones, not in 5 by parity, so every AMR box
below the finest level split unlike the finest ones; ``integrate`` extracted
cells that its ``owned_values`` already leaves out.
"""

import numpy as np
import pytest

import tack
import tack.dataset as td
from tack.dataset.ghosts import visible

pytestmark = pytest.mark.quick      # the inner-loop set; see CLAUDE.md, Tests

_MASKED = td.Ghosts.HIDDENCELL | td.Ghosts.REFINEDCELL


def _masked(data, seed=3):
    rng = np.random.default_rng(seed)
    marks = np.zeros(data.num_cells, np.uint8)
    marks[rng.random(data.num_cells) < 0.2] = td.Ghosts.HIDDENCELL
    marks[rng.random(data.num_cells) < 0.2] |= td.Ghosts.REFINEDCELL
    marks[rng.random(data.num_cells) < 0.1] |= td.Ghosts.DUPLICATECELL
    data.ghosts = td.Ghosts(cells=tack.array(marks, tack.u8))
    return data, marks


def _dtypes():
    from tack.runtime.dispatch import get_backend

    return [tack.f32] + ([tack.f64] if get_backend().supports_f64 else [])


def test_a_grid_with_refined_cells_splits_its_other_hexahedra_in_five(backend):
    plain = td.tetrahedralize(td.uniform_grid((7, 6, 5)))
    data, marks = _masked(td.uniform_grid((7, 6, 5)))
    data.fields["c"] = td.Field(td.Constant(data), tack.array(
        np.arange(data.num_cells, dtype=np.float32)))
    out = td.tetrahedralize(data)
    kept = (marks & _MASKED) == 0
    # Each kept hexahedron's 5 tetrahedra, as the grid without marks splits it.
    expected = plain.topology.connectivity.numpy().reshape(-1, 5, 4)[kept].reshape(-1, 4)
    assert np.array_equal(out.topology.connectivity.numpy().reshape(-1, 4), expected)
    assert out.num_points == data.num_points               # the points are the same
    assert np.array_equal(out.fields["c"].values.numpy(),
                          np.repeat(np.flatnonzero(kept), 5).astype(np.float32))
    assert np.array_equal(out.ghosts.cells.numpy(), np.repeat(marks[kept], 5))


@pytest.mark.parametrize("make", [
    lambda: td.tetrahedralize(td.uniform_grid((6, 5, 4))),
    lambda: td.extract_cells(td.uniform_grid((6, 5, 4)), np.arange(60)),
])
def test_other_cells_split_as_the_extracted_ones_did(backend, make):
    data, _ = _masked(make())
    a = td.tetrahedralize(data)
    b = td.tetrahedralize(visible(data))
    corners_a = a.geometry.values.numpy()[a.topology.connectivity.numpy().reshape(-1, 4)]
    corners_b = b.geometry.values.numpy()[b.topology.connectivity.numpy().reshape(-1, 4)]
    assert a.num_cells == b.num_cells and np.array_equal(corners_a, corners_b)
    assert a.num_points == data.num_points


@pytest.mark.parametrize("make", [
    lambda dtype: td.uniform_grid((9, 8, 7), spacing=(0.3, 0.4, 0.5), dtype=dtype),
    lambda dtype: td.tetrahedralize(td.uniform_grid((7, 6, 5), dtype=dtype)),
    lambda dtype: td.as_polyhedra(td.uniform_grid((6, 5, 4), dtype=dtype)),
])
def test_integrate_leaves_masked_cells_out_as_extracting_them_did(backend, make):
    rng = np.random.default_rng(4)
    for dtype in _dtypes():
        data, _ = _masked(make(dtype))
        x = data.geometry.values.numpy().astype(float)
        data.fields["s"] = td.Field(td.H1(data), tack.array(
            (np.sin(x[:, 0]) + x[:, 1] * x[:, 2]).astype(dtype.numpy_dtype)))
        data.fields["v"] = td.Field(td.H1(data), tack.array(x.astype(dtype.numpy_dtype),
                                                           tack.vec(3, dtype)))
        data.fields["c"] = td.Field(td.Constant(data), tack.array(
            rng.random(data.num_cells).astype(dtype.numpy_dtype)))
        a = td.integrate(data)
        b = td.integrate(visible(data))
        assert a.measure == b.measure and set(a.values) == set(b.values)
        for name in b.values:
            assert np.array_equal(np.asarray(a.values[name]), np.asarray(b.values[name])), name


@tack.kernel
def _mark_every_third(marks, bit):
    for i in range(marks.shape[0]):
        if i % 3 == 0:
            marks[i] = tack.u8(bit)


def test_whether_marks_have_a_bit_is_kept_until_they_change():
    """``ghosts._has`` keeps its answer with the marks while their contents' token
    stands, and asks again once a kernel, a fill or a host write has changed them."""
    from tack.dataset.ghosts import _has

    marks = tack.zeros((1000,), tack.u8)
    assert not _has(marks, td.Ghosts.REFINEDCELL)
    assert not _has(marks, td.Ghosts.REFINEDCELL)            # kept
    _mark_every_third(marks, int(td.Ghosts.REFINEDCELL))
    assert _has(marks, td.Ghosts.REFINEDCELL)
    marks.fill(0)
    assert not _has(marks, td.Ghosts.REFINEDCELL)
    marks.fill(int(td.Ghosts.HIDDENCELL))
    assert _has(marks, td.Ghosts.HIDDENCELL) and not _has(marks, td.Ghosts.REFINEDCELL)


def _two_cells_clipped(data):
    """``clip`` of a two-cell image by a point field of ones at 0.5: the visible
    cells' count. The field is on the image's device: VTK's arrays shared without
    a copy are the CPU's whatever the default device (unless it is Metal)."""
    data.fields["f"] = td.Field(td.H1(data), tack.full((data.num_points,), 1.0, tack.f32,
                                                       device=data.device))
    return td.clip(data, "f", 0.5).num_cells


def _numpy_reads():
    """The default device where NumPy can import its arrays through DLPack (the CPU,
    Metal's unified memory), else the CPU: a discrete GPU's are refused there."""
    device = tack.get_default_device()
    return device if device.type in ("cpu", "metal") else tack.device("cpu")


def test_marks_are_scanned_on_their_own_device():
    """``_has`` makes its flags where the marks are, not on the default device: CPU
    marks (NumPy's to export) with a discrete GPU the default were refused (arrays
    on two devices)."""
    from test_dataset_devices import _NoF64CPU

    from tack.dataset.ghosts import _has
    from tack.runtime import dispatch

    marks = tack.zeros((1000,), tack.u8, device="cpu")
    marks.fill(int(td.Ghosts.HIDDENCELL))
    with dispatch.as_device(_NoF64CPU()):
        assert _has(marks, td.Ghosts.HIDDENCELL)


def test_marks_written_through_an_export_are_read_again():
    """Marks handed out through DLPack may be written outside Tack, which changes no
    token: ``_has`` scans them every call, so a cell hidden through the export is
    left out by the next clip (the first clip's answer, kept, let it through)."""
    device = _numpy_reads()
    data = td.uniform_grid((3, 2, 2), device=device)
    data.ghosts = td.Ghosts(cells=tack.zeros((data.num_cells,), tack.u8, device=device))
    assert _two_cells_clipped(data) == 2
    view = np.from_dlpack(data.ghosts.cells)
    view[0] = td.Ghosts.HIDDENCELL
    assert data.ghosts.cells.numpy().tolist() == [int(td.Ghosts.HIDDENCELL), 0]
    assert _two_cells_clipped(data) == 1


def test_marks_vtk_shares_are_read_again():
    """A VTK image imported without a copy: a cell VTK hides after a clip is left
    out by the next one. On the CPU: Metal shares only whole pages of VTK's memory,
    and two marks are copied there."""
    vtk = pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from vtkmodules.vtkCommonCore import vtkUnsignedCharArray

    from tack.interop.vtk import vtk_to_dataset

    image = vtk.vtkImageData(dimensions=(3, 2, 2))
    marks = vtkUnsignedCharArray()
    marks.SetName("vtkGhostType")
    marks.SetNumberOfTuples(image.GetNumberOfCells())
    marks.Fill(0)
    image.GetCellData().AddArray(marks)
    with tack.device("cpu"):
        data = vtk_to_dataset(image, copy=False)
    assert _two_cells_clipped(data) == 2
    marks.SetValue(0, int(td.Ghosts.HIDDENCELL))
    marks.Modified()
    assert data.ghosts.cells.numpy().tolist() == [int(td.Ghosts.HIDDENCELL), 0]
    assert _two_cells_clipped(data) == 1


def test_imports_and_exports_are_flagged_as_shared():
    """``arrays._outside``: an array is shared once exported through DLPack, a view
    of it too, and so is one wrapping another library's memory; a plain one is
    not."""
    from tack.arrays import _outside

    plain = tack.zeros((8,), tack.u8, device=_numpy_reads())
    assert not _outside(plain)
    exported = tack.zeros((8,), tack.u8, device=_numpy_reads())
    np.from_dlpack(exported)
    assert _outside(exported) and _outside(exported[2:5])
    host = np.zeros(8, np.uint8)
    assert _outside(tack.array_from_ptr(host.ctypes.data, (8,), tack.u8, device="cpu"))


def test_a_dlpack_device_query_shares_nothing():
    """Asking an array's DLPack device hands nothing out, so what is kept by its
    token stays kept; a capsule that leaves Tack marks it written outside."""
    from tack.arrays import _outside
    from tack.dataset.ghosts import _has

    marks = tack.zeros((1000,), tack.u8, device=_numpy_reads())
    assert not _has(marks, td.Ghosts.REFINEDCELL)
    marks.__dlpack_device__()
    assert not _outside(marks)
    np.from_dlpack(marks)
    assert _outside(marks)
