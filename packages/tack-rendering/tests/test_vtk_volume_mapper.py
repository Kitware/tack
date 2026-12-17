# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""``tack.interop.vtk.volume.TackVolumeMapper``: Tack's volume renderers in a VTK scene
on WebGPU. The window shows what ``render_over`` draws over the same frame and depth,
for octrees and hierarchies in Tack's and VTK's own data objects. Needs a VTK with
``vtkRenderingVolumeWebGPU`` whose WebGPU windows render (``VTK_GRAPHICS_BACKEND=WEBGPU``
and Dawn where VTK finds it); skipped otherwise."""

import numpy as np
import pytest

pytest.importorskip("vtkmodules.util.vtkWebGPUVolumeMapper")
pytest.importorskip("vtkmodules.vtkRenderingWebGPU")

from test_amr_volume import hierarchy
from test_octree_volume import octree
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkColorTransferFunction,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkVolume,
    vtkVolumeProperty,
)

import tack.rendering as tr
from tack.interop import vtk as iv
from tack.interop.vtk.volume import TackVolumeMapper

SIZE = (160, 120)


def _window():
    window = vtkRenderWindow(size=SIZE)
    window.SetOffScreenRendering(True)
    return window


def _webgpu_renders():
    """Whether a WebGPU window draws here: an actor's colour reaches its pixels."""
    window = _window()
    if window.GetClassName() != "vtkWebGPURenderWindow":
        return False
    renderer = vtkRenderer(background=(0.0, 0.0, 0.0))
    sphere = vtkSphereSource(radius=0.5)
    actor = vtkActor(mapper=vtkPolyDataMapper(input_connection=sphere.output_port))
    actor.property.color = (1.0, 0.0, 0.0)
    actor.property.ambient, actor.property.diffuse = 1.0, 0.0
    renderer.AddActor(actor)
    window.AddRenderer(renderer)
    renderer.ResetCamera()
    window.Render()
    return _pixels(window)[..., 0].max() > 200


def _pixels(window):
    w, h = window.GetSize()
    rgba = vtkUnsignedCharArray()
    window.GetRGBACharPixelData(0, 0, w - 1, h - 1, 0, rgba)
    return np.asarray(rgba).reshape(h, w, 4)[::-1]                    # row 0 at the top


if not _webgpu_renders():
    pytest.skip("no WebGPU window renders here", allow_module_level=True)


def _property(lo=0.0, hi=1.0, unit=0.05):
    color = vtkColorTransferFunction()
    color.AddRGBPoint(lo, 0.2, 0.3, 0.9)
    color.AddRGBPoint(hi, 0.9, 0.3, 0.1)
    opacity = vtkPiecewiseFunction()
    opacity.AddPoint(lo, 0.0)
    opacity.AddPoint(lo + 0.3 * (hi - lo), 0.0)
    opacity.AddPoint(hi, 0.8)
    prop = vtkVolumeProperty()
    prop.SetColor(color)
    prop.SetScalarOpacity(opacity)
    prop.SetScalarOpacityUnitDistance(unit)
    return prop


def _scene(mapper, prop, sphere=True):
    renderer = vtkRenderer(background=(1.0, 1.0, 1.0))
    volume = vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)
    renderer.AddVolume(volume)
    if sphere:
        # In front of the volume's bright part, above its middle: a picture whose
        # depth were upside down would differ.
        source = vtkSphereSource(center=(0.55, 0.72, 0.85), radius=0.12, theta_resolution=24,
                                 phi_resolution=24)
        actor = vtkActor(mapper=vtkPolyDataMapper(input_connection=source.output_port))
        actor.property.color = (0.2, 0.7, 0.2)
        renderer.AddActor(actor)
    window = _window()
    window.AddRenderer(renderer)
    renderer.ResetCamera()
    renderer.GetActiveCamera().Azimuth(30)
    renderer.GetActiveCamera().Elevation(20)
    renderer.GetActiveCamera().Zoom(1.8)
    renderer.ResetCameraClippingRange()
    return window, renderer, volume


def test_the_window_shows_what_render_over_draws():
    """Tack's octree, behind and around an opaque sphere: the window's pixels are the
    Tack renderer's picture blended over the frame VTK drew without the volume, the
    rays ending at its depth."""
    whole = octree()
    mapper = TackVolumeMapper(field="f")
    from tack.interop.vtk.octree_data import vtkTackOctreeGrid

    mapper.SetInputDataObject(vtkTackOctreeGrid(whole))
    prop = _property()
    window, renderer, volume = _scene(mapper, prop)
    volume.VisibilityOff()
    window.Render()
    frame = _pixels(window)
    w, h = SIZE
    z = vtkFloatArray()
    window.GetZbufferData(0, 0, w - 1, h - 1, z)
    depth = np.asarray(z).reshape(h, w)[::-1]
    volume.VisibilityOn()
    window.Render()
    shown = _pixels(window).astype(int)
    made = tr.OctreeRenderer(whole, "f")
    expected = made.render_over(frame, tr.vtk_view(renderer.GetActiveCamera(), w / h), SIZE,
                                tr.vtk_table(prop.GetRGBTransferFunction(0),
                                             prop.GetScalarOpacity(0), 0.0, 1.0),
                                0.0, 1.0, depth=depth, unit_distance=0.05 / made.cell)
    assert (np.abs(shown[..., :3] - frame[..., :3]) > 10).any()       # the volume shows
    assert np.abs(shown[..., :3] - expected[..., :3].astype(int)).max() <= 3
    # The depth matters here: upside down, the sphere would hide another part.
    flipped = made.render_over(frame, tr.vtk_view(renderer.GetActiveCamera(), w / h), SIZE,
                               tr.vtk_table(prop.GetRGBTransferFunction(0),
                                            prop.GetScalarOpacity(0), 0.0, 1.0),
                               0.0, 1.0, depth=depth[::-1], unit_distance=0.05 / made.cell)
    assert np.abs(shown[..., :3] - flipped[..., :3].astype(int)).max() > 20


@pytest.mark.parametrize("kind", ["vtkHyperTreeGrid", "vtkTackAMRDataSet", "vtkOverlappingAMR"])
def test_every_input_draws(kind):
    """An octree as VTK's vtkHyperTreeGrid, and a hierarchy as Tack's or VTK's object:
    each draws, its bounds the mapper's, the camera reset on them."""
    if kind == "vtkHyperTreeGrid":
        data, field = iv.dataset_to_vtk(octree()), "f"
    elif kind == "vtkTackAMRDataSet":
        try:
            from tack.interop.vtk.amr_data import vtkTackAMRDataSet
        except ImportError:
            pytest.skip("VTK build has no vtkPythonDataObject")
        data, field = vtkTackAMRDataSet(hierarchy()), "f"
    else:
        data, field = iv.dataset_to_vtk(hierarchy()), "f"
    mapper = TackVolumeMapper(field=field)
    mapper.SetInputDataObject(data)
    np.testing.assert_allclose(mapper.GetBounds(), (0, 1, 0, 1, 0, 1), atol=1e-9)
    window, _, _ = _scene(mapper, _property(), sphere=False)
    window.Render()
    assert (_pixels(window)[..., :3].min(axis=2) < 245).sum() > 50


def test_the_renderer_is_kept_until_the_data_changes():
    """Frames reuse the Tack renderer (its corner values); a modified input, or another
    field, makes a new one."""
    from tack.interop.vtk.octree_data import vtkTackOctreeGrid

    whole = octree()
    whole.fields["g"] = whole.fields["f"]
    data = vtkTackOctreeGrid(whole)
    mapper = TackVolumeMapper(field="f")
    mapper.SetInputDataObject(data)
    window, _, _ = _scene(mapper, _property(), sphere=False)
    window.Render()
    first = mapper._made[1]
    window.Render()
    assert mapper._made[1] is first
    data.Modified()
    window.Render()
    assert mapper._made[1] is not first
    second = mapper._made[1]
    mapper.field = "g"
    window.Render()
    assert mapper._made[1] is not second


def test_what_the_mapper_refuses():
    from vtkmodules.vtkCommonDataModel import vtkImageData

    mapper = TackVolumeMapper()
    mapper.SetInputDataObject(vtkImageData(dimensions=(2, 2, 2)))
    with pytest.raises(TypeError, match="vtkTackOctreeGrid"):
        mapper._renderer(mapper._input())


def test_the_mapper_over_mpi_ranks(mpiexec):
    """Rank 0's window, every rank's part: the frame protocol through the mapper
    draws what the mapper draws of the whole in one process."""
    import os

    script = os.path.join(os.path.dirname(__file__), "_vtk_mapper_mpi.py")
    for ranks in (2, 3):
        run = mpiexec(ranks, script)
        assert run.returncode == 0 and "ok" in run.stdout, run.stdout + run.stderr
