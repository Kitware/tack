# SPDX-FileCopyrightText: Copyright (c) Kitware Inc.
# SPDX-License-Identifier: BSD-3-Clause

"""Volume rendering in Tack: rays marched by a Tack kernel on Tack's device.

A sampler is a device class whose ``sample(p, first, stop, hint)`` returns ``(value,
size, valid, hint)``: the field's value at ``p``, the size of the data there, which
sets the sampling step, 1 where data contributes at ``p`` (0 in empty space), and
what to hand the ray's next sample (a mesh's sampler keeps its cell there). One march
(``march``) draws any sampler, skipping what the transfer function cannot show by
macrocells and, finer, by divided macrocells. ``VolumeRenderer`` holds a sampler and its macrocells;
``AMRRenderer`` makes them from an ``AMRDataSet``'s cell field, sampled by tent
basis functions across levels (``Tents``), continuous where levels meet;
``OctreeRenderer`` from an ``OctreeDataSet``'s, by the same tents of its leaves
(``OctreeTents``), or trilinear in their values at each leaf's corners
(``corner_values``).

A picture is premultiplied RGBA for a view (a world-to-clip matrix: ``perspective``,
or ``vtk_view`` of a ``vtkCamera``), to blend over a frame drawn with that view
(``blend``, or ``VolumeRenderer.render_over`` on the device); given the frame's
depth buffer, each ray ends at the surface drawn there.

::

    import tack.rendering as tr

    renderer = tr.AMRRenderer(amr, "density")
    view = tr.perspective((3, 2, 4), (0.5, 0.5, 0.5), (0, 1, 0), 30, 4 / 3, 0.1, 20)
    picture = renderer.render(view, (640, 480), table)     # table: (n, 4) RGBA

The package is tack-rendering, which depends on tack-dataset; nothing in it imports
VTK.
"""

from tack.rendering._amr import CodedTents, Tents, amr_tents
from tack.rendering._march import FragmentRecord, macro_words, march, sub_away, visible
from tack.rendering._mesh import MeshRenderer, MeshSampler, orderable
from tack.rendering._octree import OctreeRenderer, OctreeTents, corner_values
from tack.rendering._renderer import (
    AMRRenderer,
    VolumeRenderer,
    blend,
    perspective,
    vtk_table,
    vtk_view,
)

__all__ = [
    "AMRRenderer",
    "CodedTents",
    "FragmentRecord",
    "MeshRenderer",
    "MeshSampler",
    "OctreeRenderer",
    "OctreeTents",
    "Tents",
    "VolumeRenderer",
    "amr_tents",
    "blend",
    "corner_values",
    "macro_words",
    "march",
    "orderable",
    "perspective",
    "sub_away",
    "visible",
    "vtk_table",
    "vtk_view",
]
