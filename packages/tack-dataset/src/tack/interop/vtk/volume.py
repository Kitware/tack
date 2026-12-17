# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Tack's volume renderers as a VTK volume mapper, on VTK's WebGPU renderer.

``TackVolumeMapper`` draws an octree (``vtkTackOctreeGrid``, ``vtkHyperTreeGrid``) or
an AMR hierarchy (``vtkTackAMRDataSet``, ``vtkOverlappingAMR``) in a VTK scene with
``tack.rendering``'s ``OctreeRenderer`` or ``AMRRenderer``: VTK draws the opaque
geometry, the mapper reads the depth it left, Tack marches the rays to that depth on
its device, and VTK blends the picture over the frame
(``vtkWebGPUExternalVolumeMapper``). The volume property's color and scalar opacity
functions are the transfer function, its scalar opacity unit distance the opacity's
unit. It needs a VTK with ``vtkRenderingVolumeWebGPU`` (VTK master) and the
tack-rendering package::

    mapper = TackVolumeMapper(field="density")
    mapper.SetInputDataObject(vtkTackOctreeGrid(octree))
    renderer.AddVolume(vtkVolume(mapper=mapper, property=volume_property))
"""

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkDataObjectSummary

try:
    from vtkmodules.util.vtkWebGPUVolumeMapper import VTKPythonWebGPUVolumeMapperBase
except ImportError as exc:
    raise ImportError("TackVolumeMapper requires a VTK build with vtkRenderingVolumeWebGPU "
                      "(vtkWebGPUExternalVolumeMapper)") from exc

__all__ = ["TackVolumeMapper"]


def _data_type(data):
    """``"octree"``, ``"amr"`` or ``None``: what the mapper makes of ``data``."""
    if data is None:
        return None
    if hasattr(data, "IsDataType") and data.IsDataType("vtkTackOctreeGrid"):
        return "octree"
    if hasattr(data, "IsDataType") and data.IsDataType("vtkTackAMRDataSet"):
        return "amr"
    if data.IsA("vtkHyperTreeGrid"):
        return "octree"
    if data.IsA("vtkOverlappingAMR"):
        return "amr"
    return None


def _bounds_of(data):
    """``data``'s bounds, from its own description for Tack's data objects."""
    if hasattr(data, "Describe"):
        summary = vtkDataObjectSummary()
        if data.Describe(summary):
            bounds = [0.0] * 6
            summary.GetBounds(bounds)
            return bounds
    return list(data.GetBounds()) if hasattr(data, "GetBounds") else None


class TackVolumeMapper(VTKPythonWebGPUVolumeMapperBase):
    """A VTK volume mapper drawing octrees and AMR hierarchies with ``tack.rendering``.

    Parameters
    ----------
    field : str, optional
        The cell field drawn; by default the mapper's array name
        (``SelectScalarArray``), else the data's first cell field.
    reconstruction : str, optional
        For an octree, ``OctreeRenderer``'s: ``"corners"`` (default), ``"tents"``
        or ``"leaf"``.
    sample_distance : float, optional
        Step length in local cells (default 0.5).
    macrocells : int, optional
        For an octree, at most this many macrocells along the longest axis
        (default 64).

    Notes
    -----
    The renderer is made when the input, its modification time, the field or
    the reconstruction changes, and kept between frames. The table's range is
    the color function's.

    Over MPI ranks (an input whose Tack data's ``world`` has more than one), rank 0
    has the window: its frames are rendered by every rank's part together through
    ``tack.rendering.Frames`` (plan D12's frame protocol), and composited there.
    The other ranks give the mapper their parts and call ``serve()``, which renders
    the frames rank 0 asks for until rank 0 calls ``stop()``. Each part needs its
    ghost ring, as for the renderers.
    """

    def __init__(self, field=None, reconstruction="corners", sample_distance=0.5,
                 macrocells=64):
        VTKPythonWebGPUVolumeMapperBase.__init__(self)
        self.field = field
        self.reconstruction = reconstruction
        self.sample_distance = float(sample_distance)
        self.macrocells = int(macrocells)
        self._made = (None, None)
        self._frames = None
        self._seen = None
        self._generation = 0
        #: The last picture's parts in ms, from the Tack renderer.
        self.timings = {}

    # -- the input -------------------------------------------------------------------

    def SetInputDataObject(self, *args):
        VTKPythonWebGPUVolumeMapperBase.SetInputDataObject(self, *args)
        self._set_bounds()

    def SetInputConnection(self, *args):
        VTKPythonWebGPUVolumeMapperBase.SetInputConnection(self, *args)
        self._set_bounds()

    def _input(self):
        if self.GetNumberOfInputConnections(0) == 0:
            return None
        self.GetInputAlgorithm().Update()
        return self.GetInputDataObject(0, 0)

    def _set_bounds(self):
        """The bounds VTK's camera and clipping range use: Tack's data objects and
        octrees are no datasets, whose bounds the mapper would read."""
        data = self._input()
        bounds = None if data is None else _bounds_of(data)
        if bounds is not None and bounds[0] <= bounds[1]:
            self.SetBounds(*bounds)

    def _field_of(self, data):
        if self.field:
            return self.field
        name = self.GetArrayName()
        if name:
            return name
        native = getattr(data, "dataset", None)
        if native is not None:
            from tack.dataset import Constant, OctreeDataSet

            if isinstance(native, OctreeDataSet):
                names = list(native.fields)
            else:                                          # an AMRDataSet: a box's fields
                first = next(iter(native), None)
                names = [] if first is None else [
                    n for n, f in first[1].fields.entries() if isinstance(f.space, Constant)]
            if names:
                return names[0]
        cell_data = data.GetCellData() if hasattr(data, "GetCellData") else None
        if cell_data is not None and cell_data.GetNumberOfArrays():
            return cell_data.GetArrayName(0)
        raise ValueError("TackVolumeMapper: the input has no cell field to draw")

    def _renderer(self, data):
        """The Tack renderer of ``data``, made once for its data and modification time."""

        kind = _data_type(data)
        if kind is None:
            raise TypeError("TackVolumeMapper draws a vtkTackOctreeGrid, vtkHyperTreeGrid, "
                            f"vtkTackAMRDataSet or vtkOverlappingAMR, not a "
                            f"{data.GetClassName()}")
        field = self._field_of(data)
        key = (id(data), data.GetMTime(), getattr(data, "dataset", None) and
               id(data.dataset), field, self.reconstruction, self.macrocells)
        if self._made[0] == key:
            return self._made[1]
        made = self._made_for(data, field, self.reconstruction, self.macrocells)
        self._made = (key, made)
        return made

    def _made_for(self, data, field, reconstruction, macrocells):
        """A Tack renderer of ``data`` (collective over ranks)."""
        import tack.rendering as tr
        from tack.interop.vtk import vtk_to_dataset

        native = data.dataset if hasattr(data, "dataset") else vtk_to_dataset(data)
        if _data_type(data) == "octree":
            made = tr.OctreeRenderer(native, field, reconstruction, macrocells)
        else:
            made = tr.AMRRenderer(native, field, macrocells)
        self.SetBounds(*made.bounds)
        return made

    @staticmethod
    def _world_of(data):
        native = getattr(data, "dataset", None)
        return None if native is None else native.world

    def _frames_for(self, world):
        """The frame protocol over ``world``, its renderers made from this rank's input."""
        import tack.rendering as tr

        if self._frames is None or self._frames.world is not world:
            def make(token):
                field, reconstruction, macrocells, _ = token
                return self._made_for(self._input(), field, reconstruction, macrocells)

            self._frames = tr.Frames(world, make)
        return self._frames

    def serve(self):
        """On every rank but 0: renders the frames rank 0's window asks for, this
        rank's part of the data, until rank 0 calls ``stop()``."""
        world = self._world_of(self._input())
        if world is None or world.size == 1:
            return
        self._frames_for(world).serve()

    def stop(self):
        """On rank 0, over ranks: ends the other ranks' ``serve()``."""
        world = self._world_of(self._input())
        if world is not None and world.size > 1 and world.rank == 0:
            self._frames_for(world).stop()

    # -- the picture -----------------------------------------------------------------

    def RenderImage(self, renderer, volume):
        import tack.rendering as tr

        data = self._input()
        if data is None:
            return
        world = self._world_of(data)
        if world is not None and world.size > 1:
            self._render_over_ranks(renderer, volume, data, world)
            return
        made = self._renderer(data)
        prop = volume.GetProperty()
        color, opacity = prop.GetRGBTransferFunction(0), prop.GetScalarOpacity(0)
        lo, hi = color.GetRange()
        if not hi > lo:
            lo, hi = made.range if made.range is not None else (0.0, 1.0)
        table = tr.vtk_table(color, opacity, lo, hi)
        w, h = self.GetDepthSize()
        depth = None
        if w > 0 and h > 0:
            depth = np.asarray(self.GetDepth()).reshape(h, w)[::-1]   # row 0 at the top
        else:
            w, h = renderer.GetSize()
        if w <= 0 or h <= 0:
            return
        # VTK's opacity is per unit of world distance, Tack's per finest cell.
        unit = prop.GetScalarOpacityUnitDistance() / made.cell
        picture = made.render(tr.vtk_view(renderer.GetActiveCamera(), w / h), (w, h), table,
                              lo, hi, depth=depth, unit_distance=unit,
                              sample_distance=self.sample_distance)
        self.timings = dict(made.timings)
        if picture is None:
            return
        rgba = np.ascontiguousarray(picture[::-1], np.float32).reshape(-1, 4)
        self.SetImage(numpy_to_vtk(rgba, deep=True), w, h)

    def _render_over_ranks(self, renderer, volume, data, world):
        """Rank 0's frame, rendered by every rank's part (``tack.rendering.Frames``)."""
        import tack.rendering as tr

        if _data_type(data) is None:
            raise TypeError("TackVolumeMapper draws a vtkTackOctreeGrid or vtkTackAMRDataSet "
                            f"over ranks, not a {data.GetClassName()}")
        field = self._field_of(data)
        seen = (id(data), data.GetMTime(), id(data.dataset))
        if seen != self._seen:
            self._generation += 1
            self._seen = seen
        token = (field, self.reconstruction, self.macrocells, self._generation)
        prop = volume.GetProperty()
        color, opacity = prop.GetRGBTransferFunction(0), prop.GetScalarOpacity(0)
        lo, hi = color.GetRange()
        table = tr.vtk_table(color, opacity, lo, hi)
        if not hi > lo:
            lo = hi = None                              # the renderer's range
        w, h = self.GetDepthSize()
        depth = None
        if w > 0 and h > 0:
            depth = np.asarray(self.GetDepth()).reshape(h, w)[::-1]
        else:
            w, h = renderer.GetSize()
        frames = self._frames_for(world)
        picture = frames.render(tr.vtk_view(renderer.GetActiveCamera(), w / h), (w, h), table,
                                lo, hi, depth, token=token,
                                world_unit_distance=prop.GetScalarOpacityUnitDistance(),
                                sample_distance=self.sample_distance)
        self.timings = dict(frames.renderer.timings)
        if picture is not None:
            rgba = np.ascontiguousarray(picture[::-1], np.float32).reshape(-1, 4)
            self.SetImage(numpy_to_vtk(rgba, deep=True), w, h)
